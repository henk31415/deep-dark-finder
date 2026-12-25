// Search for giant connected deep darks in Large Biomes worlds without a world border, at y = -64,
// on an NVIDIA card. Minecraft Java 1.19 or later. Build it with build.sh, see README.md for how to
// run it.
//
//   1  seed filter: only seeds whose noise layers are cut near 1/2 go on           seed_filter.h
//   2  windows: low 2 * erosion - continentalness, for copy A and copy B           windows.h
//   3  pairs: where a low window of A and a low window of B lie on each other      windows.h
//   4  first look, quick map, coarse map and path map, from rough to fine          maps.h
//   5  fine map (512-block pixels)                                                 maps.h
//   6  count: 32-block pixels with nearly all noise layers, joined on the processor
//
// Weirdness is not stretched in Large Biomes, so its rivers are much finer than a pixel of the fine
// map. That is why a pixel there only connects when it is deep dark, or nearly, in the middle of a
// river (weirdness 0) too.
//
// The maps are worked out column by column with 64-bit fixed point positions, without double
// precision in any pixel loop. Several batches are in flight at once (-workers): while one batch is
// joined on the processor, the card works on another one.
//
// Positions are in units of 16 blocks. Only the printed ones are in blocks.
#include "seed_filter.h"
#include "noise.h"
#include "windows.h"
#include "maps.h"
#include <fstream>
#include <string>

// deep_dark_rule.c
extern "C" int isDeepDark(float C, float E, float weird);
extern "C" double deepDarkShare(float C, float E);

// The defaults are the best settings so far for finds of more than 1.1 billion blocks, measured on
// an RTX 3080. All sizes and limits of sizes (t3 to t6) are in million blocks.
struct Opt {
    uint64_t start = 0;                                   // -start: first seed
    long seeds = 1L << 32;                                // -seeds: how many
    double secs = 1e18;                                   // -secs: stop after this time
    const char *out = "found.txt";                        // -out: finds are added to this file
    double cut = 0.0130;                                  // -cut: highest score of the seed filter
    double wc = 0.30, w2 = 0.035, wr1 = 0.02, wr2 = 0.01; // weights in the score, see seed_filter.h
    int tS = -1050;            // -tS: highest sum of the two windows of a pair
    int lf = 80;               // -lf: how much higher the scan of every fourth z may be
    double t2 = 1550;          // -t2: limit of the first look, 0 = off
    double t3 = 3200;          // -t3: limit of the quick map, 0 = off
    double t4 = 2400;          // -t4: limit of the coarse map: patch + wt * total
    double tl = 0.01, wt = 1;  // -tl: smallest link of a pixel in a patch there. -wt
    double tp = 5000;          // -tp: limit of the path map, 0 = off
    double la = .01, lb = .04; // -la -lb: smallest link of a pixel in the two patches there
    double t6 = 1300;          // -t6: smallest size that is written out
    // A pixel of the fine map connects when it is deep dark at this weirdness with continentalness
    // raised by dC and erosion lowered by dE
    double weird = 0, dC = 0.1, dE = 0.05;
    int batch = 65536; // -batch: seeds per batch
    bool prof = false; // -prof: time of each step
};

static const char *HELP =
    "deepdark: finds giant connected deep darks in Large Biomes worlds without a world border (y = "
    "-64)\n"
    "\n"
    "  -start N     first seed, written out in digits (0)\n"
    "  -seeds N     how many seeds, 1e12 works too (4294967296)\n"
    "  -secs N      stop after N seconds (never)\n"
    "  -out FILE    finds are added to this file (found.txt)\n"
    "  -seed N      look at this one seed only, without the filter. Can be repeated\n"
    "  -list FILE   look at the seeds in this file only (first number of every line)\n"
    "  -t6 N        write out finds from N million blocks up (1300)\n"
    "\n"
    "  -cut N       highest filter score, higher = more seeds pass (0.0130)\n"
    "  -wc -w2 -wr1 -wr2   weights in the filter score (0.30 0.035 0.02 0.01)\n"
    "  -tS N        highest sum of the two windows of a pair (-1050)\n"
    "  -lf N        how much higher the scan of every fourth z may be (80)\n"
    "  -t2 N        limit of the first look, 0 = off (1550)\n"
    "  -t3 N        limit of the quick map, 0 = off (3200)\n"
    "  -t4 N -wt N  limit of the coarse map: patch + wt * total (2400 1)\n"
    "  -tl N        smallest link of a pixel in that patch (0.01)\n"
    "  -tp N        limit of the path map, 0 = off (5000)\n"
    "  -la N -lb N  smallest link of a pixel in the two patches of the path map (0.01 0.04)\n"
    "               t2, t3, t4, tp and t6 are in million blocks\n"
    "  -weird -dC -dE      a pixel of the fine map connects when it is deep dark at this\n"
    "               weirdness, with this much more continentalness and less erosion (0 0.1 0.05)\n"
    "\n"
    "  -workers N   batches in flight, each needs card memory of its own (3)\n"
    "  -batch N     seeds per batch (65536)\n"
    "  -hostthreads N      processor threads per worker (automatic)\n"
    "  -chunk N     seeds per run of the filter (4294967296)\n"
    "  -prof        one worker, prints the time of each step\n"
    "  -ftest       only checks the fast filter against the plain formula\n";

struct Search {
    Opt o;
    // on the card
    uint32_t *cnt;     // counter of the list that is being filled
    uint64_t *sd;      // the seeds of the batch
    Oct *oc;           // their noises: NOCT per seed
    Win *win;          // step 2: windows
    Cand *cd, *cd2;    // step 3: candidates, and those that pass the first look
    uint8_t *need;     // step 3: does this seed have a candidate?
    int *sl;           //         list of the seeds that do
    Fix *fx0;          // position of the first pixel of a map in every noise
    int *todo;         // step 4: candidates that passed the quick map
    uint32_t *tot;     //         totals of the coarse maps
    Place *dpl;        // step 5: places
    uint8_t *px, *pxc; // pixels of the maps, and of the maps that go to the host
    uint32_t *lab;     // patch labels of the pixels
    uint32_t *lm;      // smallest patch sum that counts, per map; largest patches in paths()
    uint8_t *flg;      // does a map reach it?
    int *ls;           // numbers of the maps that do
    Oct *oc6;          // step 6: FO noises per place
    Ctr *ct;           //         centre of the map of each place
    FCell *cl;         //         cells to draw
    uint32_t *bits;    //         their pixels, one bit each
    float *pt;         // tables: share_table.h,
    uint16_t *tb;      //         coarse map,
    uint8_t *lp;       //         path map,
    uint8_t *lut;      //         fine map,
    uint32_t *lut3;    //         count
    // on the host: copies of cd, px, bits, cl, lm, ls, tot
    Cand *hcd;
    uint8_t *hpx;
    uint32_t *hbits;
    FCell *hcl;
    uint32_t *hlm;
    int *hls;
    uint32_t *htot;
    // room for: cells, places in step 6, windows, candidates, candidates per round of step 4, fine
    // maps per round
    long MC = 1 << 21, MP = 2048, maxR = 1 << 22, maxC = 1 << 20, CH = 1 << 17, CF = 512;
    long fxN = 0;     // size of fx0
    double t[8] = {}; // seconds: filter, windows, pairs, coarse, fine, size, -, waiting
    // counts: seeds kept, windows, candidates, seeds with candidates, coarse hits, places, sized,
    // seeds, saved, coarse maps on the host, fine maps on the host, coarse maps,
    // candidates after the first look, places after the path map
    long n[14] = {};

    // sh: another worker whose read-only tables are used too
    void init(const Search *sh = 0)
    {
        int M = o.batch;
        oc = dalloc<Oct>((size_t)M * NOCT);
        sd = dalloc<uint64_t>(M);
        if (!sh) {
            pt = dalloc<float>(PT_NE * PT_NC);
            toDev(pt, PT_INIT, PT_NE * PT_NC);
            // pixels of the coarse map: what they weigh in a patch, and in the total (see coarseK)
            std::vector<uint16_t> h(PT_NE * PT_NC);
            for (int i = 0; i < PT_NE * PT_NC; i++) {
                const int u = (int)(PT_INIT[i] * 200), k = (int)(PT_LINK[i] * 200);
                h[i] = (PT_LINK[i] >= o.tl ? std::max(1, u) : 0) | k << 8;
            }
            tb = dalloc<uint16_t>(h.size());
            toDev(tb, h.data(), h.size());
            // pixels of the path map (see pathK), interpolated between the points of link_table.h
            std::vector<uint8_t> p(LPE * LPC);
            for (int c = 0; c < LPC; c++)
                for (int e = 0; e < LPE; e++) {
                    const float a = (e + .5f) * .25f, b = std::min(c + .5f, LT_NC - 1.001f);
                    const int i = (int)a, j = (int)b;
                    const float u = a - i, v = b - j;
                    auto look = [&](const float *T) {
                        return (1 - u) * ((1 - v) * T[i * LT_NC + j] + v * T[i * LT_NC + j + 1]) +
                               u * ((1 - v) * T[(i + 1) * LT_NC + j] +
                                    v * T[(i + 1) * LT_NC + j + 1]);
                    };
                    const float k = look(LT_LINK);
                    const int share = std::min(63, (int)(look(LT_SHARE) * 63 + .5f));
                    p[c * LPE + e] = share | (k > o.lb ? 2 : k > o.la ? 1 : 0) << 6;
                }
            lp = dalloc<uint8_t>(p.size());
            toDev(lp, p.data(), p.size());
        }
        cnt = dalloc<uint32_t>(4);
        win = dalloc<Win>(maxR);
        cd = dalloc<Cand>(maxC);
        cd2 = dalloc<Cand>(maxC);
        hcd = halloc<Cand>(maxC);
        size_t P = PXN();
        px = dalloc<uint8_t>(P);
        pxc = dalloc<uint8_t>(P);
        lab = dalloc<uint32_t>(P);
        flg = dalloc<uint8_t>(std::max(CH, CF));
        lm = dalloc<uint32_t>(std::max(CH, CF));
        hlm = halloc<uint32_t>(std::max(CH, CF));
        ls = dalloc<int>(std::max(CH, CF));
        todo = dalloc<int>(CH);
        hls = halloc<int>(std::max(CH, CF));
        hpx = halloc<uint8_t>(P);
        need = dalloc<uint8_t>(M);
        sl = dalloc<int>(M);
        dpl = dalloc<Place>(CF);
        fxN = std::max(std::max(CH * 10, CF * NOCT), MP * FO);
        fx0 = dalloc<Fix>(fxN);
        oc6 = dalloc<Oct>((size_t)MP * FO);
        cl = dalloc<FCell>(MC);
        hcl = halloc<FCell>(MC);
        ct = dalloc<Ctr>(MP);
        bits = dalloc<uint32_t>(MC * 8);
        hbits = halloc<uint32_t>(MC * 8);
        tot = dalloc<uint32_t>(CH);
        htot = halloc<uint32_t>(CH);
        if (sh) {
            pt = sh->pt;
            tb = sh->tb;
            lp = sh->lp;
            lut = sh->lut;
            lut3 = sh->lut3;
            return;
        }
        isDeepDark(0, -.5, 0);
        std::vector<uint8_t> l(LE * LC);
#pragma omp parallel for schedule(dynamic, 4)
        for (int c = 0; c < LC; c++)
            for (int e = 0; e < LE; e++) {
                float C = -.3f + (c + .5f) * .0025f, E = -1.2f + (e + .5f) * .0025f;
                l[c * LE + e] = isDeepDark(C + o.dC, E - o.dE, o.weird)
                                    ? 2 + (int)(200 * deepDarkShare(C, E) + .5)
                                    : deepDarkShare(C + .1f, E - .06f) > 0;
            }
        lut = dalloc<uint8_t>(LE * LC);
        toDev(lut, l.data(), LE * LC);
        std::vector<uint32_t> b3(((long)LC3 * LE3 * LW3 + 31) / 32);
#pragma omp parallel for schedule(dynamic)
        for (long d = 0; d < LC3; d++)
            for (int e = 0; e < LE3; e++)
                for (int w = 0; w < LW3; w++)
                    if (isDeepDark(-.2f + (d + .5f) * .005f, -1.2f + (e + .5f) * .005f,
                                   -1.4f + (w + .5f) * .01f)) {
                        long k = (d * LE3 + e) * LW3 + w;
                        __atomic_fetch_or(&b3[k >> 5], 1u << (k & 31), __ATOMIC_RELAXED);
                    }
        lut3 = dalloc<uint32_t>(b3.size());
        toDev(lut3, b3.data(), b3.size());
    }

    long PXN() const { return CF * FN * FN; } // pixels in px, pxc, hpx

    uint32_t getc()
    {
        uint32_t c;
        toHost(&c, cnt, 1);
        return c;
    }

    void zero()
    {
        uint32_t z = 0;
        toDev(cnt, &z, 1);
    }

    // After a map kernel (k maps of g x g pixels in px): brings those maps to the host whose
    // largest patch of pixels >= lo (4 neighbours) has a sum of (value - s0) of at least hlm[map].
    // The maps go to hpx, their numbers to hls. Returns how many there are
    long gather(long k, long g, int lo, int s0)
    {
        auto cnt = this->cnt;
        auto flg = this->flg;
        auto ls = this->ls;
        auto px = this->px;
        auto pxc = this->pxc;
        auto L = this->lab;
        auto lm = this->lm;
        const long A = g * g;
        const int gi = g;
        toDev(lm, hlm, k);
        zero();
        // runs inside 16 pixels of a row
        parfor(
            k * g * (g / 16), LAMBDA(long i) {
                const uint32_t a = i * 16;
                uint32_t r = NOPX;
#pragma unroll
                for (uint32_t n = 0; n < 16; n++) {
                    if (px[a + n] < lo)
                        r = NOPX;
                    else if (r == NOPX)
                        r = a + n;
                    L[a + n] = r;
                }
            });
        parfor(
            k * A, LAMBDA(long i) {
                if (px[i] < lo) return;
                const int x = i % gi, z = i / gi % gi;
                const bool l = x && px[i - 1] >= lo;
                if (l && !(x & 15)) unite(L, (uint32_t)i, (uint32_t)i - 1);
                // the pixel to the left has not made this link
                if (z && px[i - gi] >= lo && !(l && (x & 15) && px[i - 1 - gi] >= lo))
                    unite(L, (uint32_t)i, (uint32_t)i - gi);
            });
        parfor(
            k * A, LAMBDA(long i) {
                if (L[i] == NOPX) return;
                const uint32_t r = root(L, (uint32_t)i);
                L[i] = r == i ? 0x80000000u | (uint32_t)(px[i] - s0) : r;
            });
        parfor(
            k * A, LAMBDA(long i) {
                const uint32_t r = L[i];
                if (!(r >> 31) && px[i] > s0) atomicAdd(&L[r], (uint32_t)(px[i] - s0));
            });
        parfor(k, LAMBDA(long i) { flg[i] = 0; });
        parfor(
            k * A, LAMBDA(long i) {
                const uint32_t r = L[i];
                if (r != NOPX && r >> 31 && (r & 0x7FFFFFFFu) >= lm[i / A]) flg[i / A] = 1;
            });
        parfor(
            k, LAMBDA(long i) {
                if (flg[i]) ls[atomicAdd(cnt, 1u)] = i;
            });
        syncDev();
        const long np = getc();
        if (!np) return 0;
        const long w = A / 8;
        parfor(
            np * w, LAMBDA(long i) {
                ((uint64_t *)pxc)[i] = ((const uint64_t *)px)[ls[i / w] * w + i % w];
            });
        syncDev();
        toHost(hls, ls, np);
        toHost(hpx, pxc, np * A);
        return np;
    }

    // after pathK (k maps in px): the largest patch (4 neighbours) of each map among the pixels
    // with a link above -la, and among those above -lb. In sums of shares, 63 = a whole pixel, to
    // hlm[2 * map] and hlm[2 * map + 1]. Works like gather
    void paths(long k)
    {
        auto px = this->px;
        auto L = this->lab;
        auto lm = this->lm;
        const long A = FN * FN;
        const int gi = FN;
        parfor(k * 2, LAMBDA(long i) { lm[i] = 0; });
        for (int lv = 0; lv < 2; lv++) {
            const int lo = (lv + 1) << 6;
            parfor(
                k * FN * (FN / 16), LAMBDA(long i) {
                    const uint32_t a = i * 16;
                    uint32_t r = NOPX;
#pragma unroll
                    for (uint32_t n = 0; n < 16; n++) {
                        if (px[a + n] < lo)
                            r = NOPX;
                        else if (r == NOPX)
                            r = a + n;
                        L[a + n] = r;
                    }
                });
            parfor(
                k * A, LAMBDA(long i) {
                    if (px[i] < lo) return;
                    const int x = i % gi, z = i / gi % gi;
                    const bool l = x && px[i - 1] >= lo;
                    if (l && !(x & 15)) unite(L, (uint32_t)i, (uint32_t)i - 1);
                    if (z && px[i - gi] >= lo && !(l && (x & 15) && px[i - 1 - gi] >= lo))
                        unite(L, (uint32_t)i, (uint32_t)i - gi);
                });
            parfor(
                k * A, LAMBDA(long i) {
                    if (L[i] == NOPX) return;
                    const uint32_t r = root(L, (uint32_t)i);
                    L[i] = r == i ? 0x80000000u | (uint32_t)(px[i] & 63) : r;
                });
            parfor(
                k * A, LAMBDA(long i) {
                    const uint32_t r = L[i];
                    if (!(r >> 31)) atomicAdd(&L[r], (uint32_t)(px[i] & 63));
                });
            parfor(
                k * A, LAMBDA(long i) {
                    const uint32_t r = L[i];
                    if (r != NOPX && r >> 31) atomicMax(&lm[i / A * 2 + lv], r & 0x7FFFFFFFu);
                });
        }
        syncDev();
        toHost(hlm, lm, k * 2);
    }

    // smallest pixel sum that is not below a limit in million blocks; step = pixel size in blocks
    static uint32_t limit(double t, double step)
    {
        long q = (long)(t * 1e6 / (step * step) * 200) - 2;
        if (q < 0) q = 0;
        while (q / 200. * step * step * 1e-6 < t) q++;
        return (uint32_t)std::min(q, 0x7FFFFFFFl);
    }

    // one batch; if a list is too short for it, the two halves of it
    void run(const uint64_t *hs, int m, FILE *fo)
    {
        if (runOnce(hs, m, fo)) return;
        if (m == 1) {
            if (FILE *f = fopen("overflow.txt", "a")) {
                fprintf(f, "%lld\n", (long long)hs[0]);
                fclose(f);
            }
            fprintf(stderr, "seed %lld has too many candidates, noted in overflow.txt\n",
                    (long long)hs[0]);
            return;
        }
        run(hs, m / 2, fo);
        run(hs + m / 2, m - m / 2, fo);
    }

    // largest connected patch of values >= lo in a g x g map (4 neighbours). Returns the sum of its
    // values
    static double patch(uint8_t *p, int g, int lo, std::vector<int> &st, double &mx, double &mz)
    {
        double best = 0;
        st.resize(g * g);
        for (int q = 0; q < g * g; q++) {
            if (p[q] < lo) continue;
            int k = 0;
            st[k++] = q;
            long sum = p[q], sx = 0, sz = 0, num = 0;
            p[q] = 0;
            while (k) {
                int t = st[--k], x = t % g, z = t / g;
                num++;
                sx += x;
                sz += z;
                if (x + 1 < g && p[t + 1] >= lo) {
                    sum += p[t + 1];
                    p[t + 1] = 0;
                    st[k++] = t + 1;
                }
                if (x && p[t - 1] >= lo) {
                    sum += p[t - 1];
                    p[t - 1] = 0;
                    st[k++] = t - 1;
                }
                if (z + 1 < g && p[t + g] >= lo) {
                    sum += p[t + g];
                    p[t + g] = 0;
                    st[k++] = t + g;
                }
                if (z && p[t - g] >= lo) {
                    sum += p[t - g];
                    p[t - g] = 0;
                    st[k++] = t - g;
                }
            }
            if (sum > best) {
                best = sum;
                mx = (double)sx / num;
                mz = (double)sz / num;
            }
        }
        return best;
    }

    // Step 6 on the host: joins the pixels of one place (4 neighbours). Returns the size of the
    // largest patch in million blocks, and a pixel that lies well inside it: the middle of its
    // longest row
    static double join(const FCell *c, const uint32_t *b, long nc, int &px, int &pz)
    {
        const int N = FN * 16, Q = N / 64;
        static thread_local std::vector<uint64_t> bm;
        static thread_local std::vector<int> p, x0, x1, zz, ar;
        if (bm.empty()) bm.assign((size_t)N * Q, 0);
        int za = FN, zb = -1;
        p.clear();
        x0.clear();
        x1.clear();
        zz.clear();
        for (long k = 0; k < nc; k++) {
            za = std::min<int>(za, c[k].j);
            zb = std::max<int>(zb, c[k].j);
            for (int r = 0; r < 16; r++)
                bm[(c[k].j * 16l + r) * Q + (c[k].i >> 2)] |=
                    (uint64_t)(b[k * 8 + (r >> 1)] >> ((r & 1) * 16) & 65535)
                    << ((c[k].i & 3) * 16);
        }
        auto fnd = [&](int a) {
            while (p[a] != a) {
                p[a] = p[p[a]];
                a = p[a];
            }
            return a;
        };
        int ps = 0, pe = 0;
        for (int z = za * 16; z < (zb + 1) * 16; z++) {
            const uint64_t *w = &bm[(size_t)z * Q];
            int st = p.size(), open = -1;
            for (int q = 0; q < Q; q++) {
                uint64_t v = w[q];
                if (open < 0 && !v) continue;
                int x = 0;
                while (x < 64) {
                    uint64_t u = (open >= 0 ? ~v : v) >> x;
                    if (!u) break;
                    x += __builtin_ctzll(u);
                    if (open < 0)
                        open = q * 64 + x;
                    else {
                        p.push_back(p.size());
                        x0.push_back(open);
                        x1.push_back(q * 64 + x);
                        zz.push_back(z);
                        open = -1;
                    }
                }
            }
            if (open >= 0) {
                p.push_back(p.size());
                x0.push_back(open);
                x1.push_back(N);
                zz.push_back(z);
            }
            int j = ps, n = p.size();
            for (int i = st; i < n; i++) {
                while (j < pe && x1[j] <= x0[i]) j++;
                for (int t = j; t < pe && x0[t] < x1[i]; t++) {
                    int A = fnd(i), B = fnd(t);
                    if (A < B)
                        p[B] = A;
                    else
                        p[A] = B;
                }
            }
            ps = st;
            pe = n;
        }
        ar.assign(p.size(), 0);
        int best = -1;
        for (size_t i = 0; i < p.size(); i++) {
            int f = fnd(i);
            ar[f] += x1[i] - x0[i];
            if (best < 0 || ar[f] > ar[best]) best = f;
        }
        if (zb >= za) memset(&bm[(size_t)za * 16 * Q], 0, (size_t)(zb + 1 - za) * 16 * Q * 8);
        if (best < 0) return 0;
        int len = 0;
        for (size_t i = 0; i < p.size(); i++)
            if (x1[i] - x0[i] > len && fnd(i) == best) {
                len = x1[i] - x0[i];
                px = (x0[i] + x1[i]) / 2;
                pz = zz[i];
            }
        return ar[best] * 1024e-6;
    }

    // a place on its way to the count, with the cells of the fine map that hang together
    struct Sv {
        int s;
        double x, z;
        float fine, coarse;
        std::vector<FCell> c;
    };

    // step 6 for a list of places; writes the finds to fo
    void sizes(std::vector<Sv> &sv, const uint64_t *hs, FILE *fo)
    {
        for (size_t a = 0; a < sv.size();) {
            size_t b = a;
            long k = 0;
            std::vector<Ctr> hc;
            std::vector<long> at;
            while (b < sv.size() && (long)(b - a) < MP && k + (long)sv[b].c.size() <= MC) {
                at.push_back(k);
                hc.push_back(Ctr{sv[b].x, sv[b].z, sv[b].s});
                for (auto &c : sv[b].c) {
                    hcl[k] = c;
                    hcl[k++].pl = b - a;
                }
                b++;
            }
            at.push_back(k);
            auto oc6 = this->oc6;
            auto fx0 = this->fx0;
            auto ct = this->ct;
            auto sd = this->sd;
            toDev(ct, hc.data(), hc.size());
            toDev(cl, hcl, k);
            parshuf((long)(b - a) * FO, LAMBDA(long i, Oct *&o) {
                o = oc6 + i;
                return octStateF(sd[ct[i / FO].s], i % FO);
            });
            // 2 units = 32 blocks per pixel
            Steps6 st;
            for (int l = 0; l < FO; l++) {
                double a = 2. * freq6(l);
                st.v[l] = (uint64_t)(a * 0x1p56 + .5);
                st.f[l] = a - floor(a);
            }
            parfor((long)(b - a) * FO, LAMBDA(long i) {
                const Ctr &c = ct[i / FO];
                int l = i % FO;
                const Oct &p = oc6[i];
                double f = freq6(l);
                fx0[i] = Fix{fix56((c.x - FN / 2 * (double)FSTEP + 1.) * f + p.a),
                             fix56((c.z - FN / 2 * (double)FSTEP + 1.) * f + p.c)};
            });
            if (k)
                sizeK<<<(unsigned)((k + 7) / 8), 128>>>(oc6, cl, (uint32_t)k, fx0, st, lut3, bits);
            syncDev();
            toHost(hbits, bits, k * 8);
            pk(10);
            std::vector<Place> r(b - a);
#pragma omp parallel for schedule(dynamic)
            for (long i = 0; i < (long)(b - a); i++) {
                int px = 0, pz = 0;
                double m = join(hcl + at[i], hbits + at[i] * 8, at[i + 1] - at[i], px, pz);
                r[i] = Place{sv[a + i].s, (float)m, sv[a + i].x - FN / 2 * FSTEP + px * 2 + 1,
                             sv[a + i].z - FN / 2 * FSTEP + pz * 2 + 1};
            }
            for (size_t i = 0; i < r.size(); i++)
                if (r[i].coarse >= o.t6) {
                    n[8]++;
                    fprintf(fo, "%lld %.0f %.0f %.2f fine %.1f coarse %.1f\n",
                            (long long)hs[r[i].s], r[i].x * 16, r[i].z * 16, r[i].coarse,
                            sv[a + i].fine, sv[a + i].coarse);
                }
            pk(11);
            a = b;
        }
    }

    // hcd: for every seed the candidates with the lowest sums, no two of them closer than 800 units
    // (12,800 blocks). Returns how many
    long merge(long nc, int m)
    {
        std::vector<int> at(m + 1);
        for (long i = 0; i < nc; i++) at[hcd[i].s + 1]++;
        for (int i = 0; i < m; i++) at[i + 1] += at[i];
        std::vector<Cand> c(nc);
        {
            std::vector<int> p(at.begin(), at.end() - 1);
            for (long i = 0; i < nc; i++) c[p[hcd[i].s]++] = hcd[i];
        }
        long k = 0;
        for (int s = 0; s < m; s++) {
            const long a = k;
            std::sort(c.begin() + at[s], c.begin() + at[s + 1], [](const Cand &a, const Cand &b) {
                return a.v != b.v ? a.v < b.v : a.x != b.x ? a.x < b.x : a.z < b.z;
            });
            for (int i = at[s]; i < at[s + 1]; i++) {
                bool dup = false;
                for (long j = a; j < k && !dup; j++)
                    dup = fabs(hcd[j].x - c[i].x) < 800 && fabs(hcd[j].z - c[i].z) < 800;
                if (!dup) hcd[k++] = c[i];
            }
        }
        return k;
    }

    // -prof: clean time of each step, only sensible with one worker and no filter beside it
    double pr[15] = {}, pt0 = 0;

    void pk(int k)
    {
        if (!o.prof) return;
        syncDev();
        double q = now();
        if (k >= 0) pr[k] += q - pt0;
        pt0 = q;
    }

    // steps 2 to 6 for m seeds; false if a list was too short
    bool runOnce(const uint64_t *hs, int m, FILE *fo)
    {
        auto oc = this->oc;
        auto sd = this->sd;
        auto cnt = this->cnt;
        auto win = this->win;
        auto cd = this->cd;
        auto cd2 = this->cd2;
        auto pt = this->pt;
        auto tb = this->tb;
        auto tot = this->tot;
        auto px = this->px;
        auto need = this->need;
        auto sl = this->sl;
        auto dpl = this->dpl;
        auto lut = this->lut;
        auto fx0 = this->fx0;
        auto todo = this->todo;
        Steps stG, stF;
        StepsQ stQ;
        for (int l = 0; l < 8; l++) {
            const double a = 256 * freq(l);
            stQ.v[l] = (uint64_t)(a * 0x1p56 + .5);
            stQ.f[l] = a - floor(a);
            stQ.o[l] =
                (uint64_t)(((.5 - QN / 2) * 256 - (.5 - GN / 2) * GSTEP) * freq(l) * 0x1p56 + .5);
        }
        for (int l = 0; l < NOCT; l++) {
            stG.v[l] = (uint64_t)(GSTEP * freq(l) * 0x1p56 + .5);
            stF.v[l] = (uint64_t)(FSTEP * freq(l) * 0x1p56 + .5);
            double a = GSTEP * freq(l), b = FSTEP * freq(l);
            stG.f[l] = a - floor(a);
            stF.f[l] = b - floor(b);
        }
        pk(-1);
        const int tS = o.tS, tA = (int)floor(tS / 2.);
        uint32_t mR = maxR, mC = maxC;
        double t0 = now(), t1;
        toDev(sd, hs, m);
        parshuf((long)m * 4, LAMBDA(long i, Oct *&o) {
            o = oc + (i >> 2) * NOCT + (i & 3);
            return octState(sd[i >> 2], i & 3);
        });
        pk(0);
        zero();
        scanK<<<m * 2, 32>>>(oc, tA, tA + o.lf, cnt, mR, win);
        syncDev();
        long nw = getc();
        if (nw > maxR) return false;
        pk(1);
        t1 = now();
        t[1] += t1 - t0;
        t0 = t1;
        zero();
        parfor((long)m, LAMBDA(long i) { need[i] = 0; });
        if (nw) pairK<<<(unsigned)nw, 32>>>(oc, win, tS, o.lf, cnt, mC, cd, need);
        syncDev();
        long nc = getc();
        if (nc > maxC) return false;
        pk(2);
        n[2] += nc;
        // first look: only the candidates that pass it leave the card. The 4 noises it needs are
        // all there already
        if (o.t2 > 0) {
            zero();
            parfor((long)m, LAMBDA(long i) { need[i] = 0; });
            long np = 0;
            const long ch = fxN / 4;
            Steps1 st1;
            for (int l = 0; l < 4; l++) {
                const double a = FSTEP1 * freq(l);
                st1.v[l] = (uint64_t)(a * 0x1p56 + .5);
                st1.f[l] = a - floor(a);
            }
            for (long off = 0; off < nc; off += ch) {
                const long k = std::min(ch, nc - off);
                parfor(
                    k * 4, LAMBDA(long i) {
                        const Cand &c = cd[off + (i >> 2)];
                        const int l = i & 3;
                        const Oct &p = oc[(long)c.s * NOCT + l];
                        const double f = freq(l);
                        fx0[i] = Fix{fix56((c.x + (.5 - FN1 / 2) * FSTEP1) * f + p.a),
                                     fix56((c.z + (.5 - FN1 / 2) * FSTEP1) * f + p.c)};
                    });
                firstK<<<(unsigned)((k + 1) / 2), 32>>>(
                    oc, cd + off, (uint32_t)k, fx0, st1, pt,
                    (uint32_t)std::ceil(o.t2 * 200e6 / (16. * FSTEP1 * 16. * FSTEP1)), cnt, cd2,
                    need);
                if (off + ch < nc) syncDev();
            }
            syncDev();
            np = getc();
            toHost(hcd, cd2, np);
            nc = np;
        } else
            toHost(hcd, cd, nc);
        pk(13);
        nc = merge(nc, m);
        toDev(cd, hcd, nc);
        pk(3);
        t1 = now();
        t[2] += t1 - t0;
        t0 = t1;
        zero();
        parfor((long)m, LAMBDA(long i) {
            if (need[i]) sl[atomicAdd(cnt, 1u)] = i;
        });
        syncDev();
        long ns = getc();
        parshuf(
            ns * (NOCT - 4), LAMBDA(long i, Oct *&o) {
                int s = sl[i / (NOCT - 4)], k = 4 + i % (NOCT - 4);
                o = oc + (long)s * NOCT + k;
                return octState(sd[s], k);
            });
        pk(4);
        std::vector<Place> pl;
        const float t4 = o.t4;
        const uint32_t wq = (uint32_t)(4 * o.wt + .5);
        for (long off0 = 0, off = 0, ck = CH; off < nc;) {
            long k = std::min(ck, nc - off);
            off0 = off;
            parfor(
                k * 10, LAMBDA(long i) {
                    const Cand &c = cd[off + i / 10];
                    int l = i % 10;
                    const Oct &p = oc[(long)c.s * NOCT + l];
                    double f = freq(l);
                    fx0[i] = Fix{fix56((c.x + (.5 - GN / 2) * GSTEP) * f + p.a),
                                 fix56((c.z + (.5 - GN / 2) * GSTEP) * f + p.c)};
                });
            long nq = k;
            if (o.t3 > 0) {
                zero();
                quickK<<<(unsigned)((k + 3) / 4), 192>>>(
                    oc, cd + off, (uint32_t)k, fx0, stQ, pt,
                    (uint32_t)std::ceil(o.t3 * 2 * 200e6 / (4096. * 4096.)), cnt, todo);
                syncDev();
                nq = getc();
            } else
                parfor(k, LAMBDA(long i) { todo[i] = i; });
            pk(12);
            zero();
            if (nq)
                coarseK<<<(unsigned)nq, 256>>>(oc, cd + off, todo, fx0, stG, tb,
                                               limit(t4, GSTEP * 16.), wq, cnt,
                                               (uint32_t)CCAP(PXN()), ls, tot, pxc);
            syncDev();
            const long np = getc();
            pk(5);
            // more maps than fit: the same again in smaller parts
            if (np > CCAP(PXN())) {
                ck = k / 2;
                continue;
            }
            toHost(hls, ls, np);
            toHost(htot, tot, np);
            toHost(hpx, pxc, np * GN * GN);
            n[9] += np;
            n[11] += nq;
            off += k;
#pragma omp parallel
            {
                std::vector<int> st;
#pragma omp for schedule(dynamic, 64)
                for (long i = 0; i < np; i++) {
                    double mx = 0, mz = 0,
                           a = (patch(hpx + i * GN * GN, GN, 1, st, mx, mz) + wq / 4. * htot[i]) /
                               200. * (GSTEP * 16.) * (GSTEP * 16.) * 1e-6;
                    if (a < t4) continue;
                    const Cand &c = hcd[off0 + hls[i]];
#pragma omp critical
                    pl.push_back(Place{c.s, (float)a, c.x + (mx - GN / 2 + .5) * GSTEP,
                                       c.z + (mz - GN / 2 + .5) * GSTEP});
                }
            }
            pk(6);
        }
        std::sort(pl.begin(), pl.end(), [](const Place &a, const Place &b) {
            return a.s != b.s             ? a.s < b.s
                   : a.coarse != b.coarse ? a.coarse > b.coarse
                   : a.x != b.x           ? a.x < b.x
                                          : a.z < b.z;
        });
        std::vector<Place> u;
        for (auto &a : pl) {
            bool dup = false;
            for (size_t j = u.size(); j-- > 0 && u[j].s == a.s;)
                if (fabs(u[j].x - a.x) < 1500 && fabs(u[j].z - a.z) < 1500) {
                    dup = true;
                    break;
                }
            if (!dup) u.push_back(a);
        }
        n[4] += pl.size();
        n[5] += u.size();
        // path map of the places: only those where coarse size + the two largest patches reach -tp
        // get the fine map and the count
        if (o.tp > 0) {
            pk(-1);
            size_t kp = 0;
            auto lp = this->lp;
            for (size_t off = 0; off < u.size(); off += CF) {
                const long k = std::min<size_t>(CF, u.size() - off);
                toDev(dpl, u.data() + off, k);
                parfor(
                    k * NOCT, LAMBDA(long i) {
                        const Place &c = dpl[i / NOCT];
                        int l = i % NOCT;
                        const Oct &p = oc[(long)c.s * NOCT + l];
                        double f = freq(l);
                        fx0[i] = Fix{fix56((c.x + (.5 - FN / 2) * FSTEP) * f + p.a),
                                     fix56((c.z + (.5 - FN / 2) * FSTEP) * f + p.c)};
                    });
                pathK<<<(unsigned)(k * 16), 256>>>(oc, dpl, fx0, stF, lp, px);
                paths(k);
                for (long i = 0; i < k; i++) {
                    const double a = (hlm[2 * i] + (double)hlm[2 * i + 1]) / 63 * (FSTEP * 16.) *
                                     (FSTEP * 16.) * 1e-6,
                                 v = a + u[off + i].coarse;
                    if (v >= o.tp) u[kp++] = u[off + i];
                }
            }
            u.resize(kp);
            n[13] += kp;
            pk(14);
        }
        t1 = now();
        t[3] += t1 - t0;
        t0 = t1;
        n[1] += nw;
        n[12] += nc;
        n[3] += ns;
        pk(-1);
        for (size_t off = 0; off < u.size(); off += CF) {
            long k = std::min<size_t>(CF, u.size() - off);
            toDev(dpl, u.data() + off, k);
            parfor(
                k * NOCT, LAMBDA(long i) {
                    const Place &c = dpl[i / NOCT];
                    int l = i % NOCT;
                    const Oct &p = oc[(long)c.s * NOCT + l];
                    double f = freq(l);
                    fx0[i] = Fix{fix56((c.x + (.5 - FN / 2) * FSTEP) * f + p.a),
                                 fix56((c.z + (.5 - FN / 2) * FSTEP) * f + p.c)};
                });
            fineK<<<(unsigned)(k * 16), 256>>>(oc, dpl, fx0, stF, lut, px);
            pk(7);
            for (long i = 0; i < k; i++) hlm[i] = 1; // every map with a patch
            const long np = gather(k, FN, 2, 2);
            std::vector<Sv> res(np);
            n[10] += np;
            pk(8);
#pragma omp parallel
            {
                std::vector<int> st;
#pragma omp for schedule(dynamic, 4)
                for (long i = 0; i < np; i++) {
                    uint8_t *p = hpx + i * FN * FN;
                    std::vector<uint8_t> cp(p, p + FN * FN);
                    const Place &c = u[off + hls[i]];
                    Sv &v = res[i];
                    v = Sv{c.s, c.x, c.z, 0, c.coarse, {}};
                    long bs = 0;
                    int bq = -1;
                    st.resize(FN * FN);
                    auto grow = [&](uint8_t *p, int q, int lo, auto f) {
                        int k = 0;
                        st[k++] = q;
                        f(q, p[q]);
                        p[q] = 0;
                        while (k) {
                            int t = st[--k], x = t % FN, z = t / FN;
                            auto go = [&](int g) {
                                if (p[g] >= lo) {
                                    f(g, p[g]);
                                    p[g] = 0;
                                    st[k++] = g;
                                }
                            };
                            if (x + 1 < FN) go(t + 1);
                            if (x) go(t - 1);
                            if (z + 1 < FN) go(t + FN);
                            if (z) go(t - FN);
                        }
                    };
                    for (int q = 0; q < FN * FN; q++)
                        if (p[q] >= 2) {
                            long s = 0;
                            grow(p, q, 2, [&](int, int w) { s += w - 2; });
                            if (s > bs) {
                                bs = s;
                                bq = q;
                            }
                        }
                    v.fine = bs / 200. * (FSTEP * 16.) * (FSTEP * 16.) * 1e-6;
                    // the cells to draw: everything that hangs together with this patch and may be
                    // deep dark
                    uint64_t mk[FN][FN / 64] = {};
                    grow(cp.data(), bq, 1,
                         [&](int g, int) { mk[g / FN][g % FN >> 6] |= 1ull << (g & 63); });
                    for (int j = 0; j < FN; j++)
                        for (int q = 0; q < FN / 64; q++)
                            for (uint64_t w = mk[j][q]; w; w &= w - 1)
                                v.c.push_back(
                                    FCell{0, (short)(q * 64 + __builtin_ctzll(w)), (short)j});
                }
            }
            std::vector<Sv> sv;
            for (auto &v : res)
                if (!v.c.empty()) {
                    n[6]++;
                    sv.push_back(std::move(v));
                }
            pk(9);
            double t2 = now();
            sizes(sv, hs, fo);
            double t3 = now();
            t[5] += t3 - t2;
            t0 += t3 - t2;
        }
        fflush(fo);
        t[4] += now() - t0;
        t[7] = g_wait;
        return true;
    }

    void report(double tot)
    {
        fprintf(
            stderr,
            "seeds %ld (%.3g/s) kept %ld (1 in %.0f; %.0f/s) | windows %ld (%.2f/seed) | pairs %ld "
            "(%.2f/seed), %ld after the first look, in %ld seeds | coarse maps %ld, hits %ld, "
            "places %ld, %ld after the path map | fine maps joined on the processor: %ld | sized "
            "%ld saved %ld | s: filter %.1f windows %.1f pairs %.1f coarse %.1f fine %.1f size "
            "%.1f | in these steps %.1f waiting for the card, %.1f on the processor | wall %.1f\n",
            n[7], n[7] / tot, n[0], (double)n[7] / std::max(1L, n[0]), n[0] / tot, n[1],
            (double)n[1] / std::max(1L, n[0]), n[2], (double)n[2] / std::max(1L, n[0]), n[12], n[3],
            n[11], n[4], n[5], n[13], n[10], n[6], n[8], t[0], t[1], t[2], t[3], t[4], t[5], t[7],
            t[1] + t[2] + t[3] + t[4] + t[5] - t[7], tot);
    }
};

int main(int argc, char **argv)
{
    Search s;
    Opt &o = s.o;
    std::vector<uint64_t> buf;
    bool one = false, given = false, ftest = false;
    int nwk = 3, hth = 0;
    long chunk = 1L << 32;
    for (int i = 1; i < argc; i++) {
        auto is = [&](const char *k) {
            return !strcmp(argv[i], k) && i + 1 < argc;
        };
        // the value of an option; stops if it is not a number from start to end
        auto bad = [&](const char *hint) {
            fprintf(stderr, "%s %s: %s\n", argv[i - 1], argv[i], hint);
            exit(1);
        };
        auto num = [&] {
            char *e;
            const double v = strtod(argv[++i], &e);
            if (e == argv[i] || *e) bad("not a number (no commas or spaces, please)");
            return v;
        };
        auto seed = [&] {
            char *e;
            const uint64_t v = strtoull(argv[++i], &e, 10);
            if (e == argv[i] || *e) bad("write the seed out in digits, like 100000000000000");
            return v;
        };
        if (is("-start"))
            o.start = seed();
        else if (is("-cut"))
            o.cut = num();
        else if (is("-wc"))
            o.wc = num();
        else if (is("-w2"))
            o.w2 = num();
        else if (is("-tS"))
            o.tS = (int)num();
        else if (is("-t2"))
            o.t2 = num();
        else if (is("-tl"))
            o.tl = num();
        else if (is("-wt"))
            o.wt = num();
        else if (is("-tp"))
            o.tp = num();
        else if (is("-la"))
            o.la = num();
        else if (is("-lb"))
            o.lb = num();
        else if (is("-t3"))
            o.t3 = num();
        else if (is("-t4"))
            o.t4 = num();
        else if (is("-t6"))
            o.t6 = num();
        else if (is("-weird"))
            o.weird = num();
        else if (is("-dC"))
            o.dC = num();
        else if (is("-dE"))
            o.dE = num();
        else if (is("-seeds"))
            o.seeds = (long)num();
        else if (is("-secs"))
            o.secs = num();
        else if (is("-batch"))
            o.batch = (int)std::min(1e6, std::max(1., num()));
        else if (is("-out"))
            o.out = argv[++i];
        else if (is("-workers"))
            nwk = std::max(1, (int)num());
        else if (is("-hostthreads"))
            hth = (int)num();
        else if (is("-chunk"))
            chunk = std::min(1L << 32, std::max(1L, (long)num()));
        else if (is("-seed")) {
            buf.push_back(seed());
            one = true;
        } else if (is("-list")) {
            std::ifstream f(argv[++i]);
            if (!f) {
                fprintf(stderr, "cannot read %s\n", argv[i]);
                return 1;
            }
            std::string b;
            while (std::getline(f, b)) {
                char *e;
                uint64_t x = strtoull(b.c_str(), &e, 10);
                if (e != b.c_str()) buf.push_back(x);
            }
            one = true;
        } else if (is("-wr1"))
            o.wr1 = num();
        else if (is("-wr2"))
            o.wr2 = num();
        else if (!strcmp(argv[i], "-help") || !strcmp(argv[i], "--help") ||
                 !strcmp(argv[i], "-h")) {
            fputs(HELP, stdout);
            return 0;
        } else if (!strcmp(argv[i], "-ftest"))
            ftest = true;
        else if (is("-lf"))
            o.lf = (int)num();
        else if (!strcmp(argv[i], "-prof"))
            o.prof = true;
        else {
            fprintf(stderr, "unknown option %s, or its value is missing (see -help)\n", argv[i]);
            return 1;
        }
    }
    if (o.wt < 0 || o.wt * 4 != floor(o.wt * 4)) {
        fprintf(stderr, "-wt must be a multiple of 0.25\n");
        return 1;
    }
    omp_set_num_threads(std::min(12, omp_get_max_threads()));
    const long CAP = 1 << 24;
    uint64_t *keep = dalloc<uint64_t>(CAP);
    uint32_t *fc = dalloc<uint32_t>(1);
    const FiltP fp = filtParams(o);
    // -ftest: the plain formula (keepSeed on every seed) against filterK, nothing else. The exit
    // code is 0 if both keep the same seeds
    if (ftest) {
        long bad = 0, nk = 0;
        double tr = 0, tf = 0;
        for (long done = 0; done < o.seeds; done += chunk) {
            uint64_t b = o.start + done;
            long n = std::min(chunk, o.seeds - done);
            std::vector<uint64_t> R, F;
            for (int v = 0; v < 2; v++) {
                if (v) {
                    std::vector<uint64_t> z(R.size(), 0);
                    toDev(keep, z.data(), z.size());
                }
                syncDev();
                double a = now();
                {
                    uint32_t z = 0;
                    toDev(fc, &z, 1);
                }
                if (v == 0)
                    parfor(
                        n, LAMBDA(long i) {
                            uint64_t x = b + i;
                            if (keepSeed(x, fp)) {
                                uint32_t c = atomicAdd(fc, 1u);
                                if (c < CAP) keep[c] = x;
                            }
                        });
                else
                    runFilter(b, n, fp, fc, keep, CAP);
                syncDev();
                uint32_t k;
                toHost(&k, fc, 1);
                (v ? tf : tr) += now() - a;
                if (k > CAP) {
                    fprintf(stderr, "seed list full (%u): use a lower -cut\n", k);
                    return 1;
                }
                std::vector<uint64_t> &h = v ? F : R;
                h.resize(k);
                toHost(h.data(), keep, k);
                std::sort(h.begin(), h.end());
            }
            nk += R.size();
            if (R != F) {
                std::vector<uint64_t> d;
                std::set_symmetric_difference(R.begin(), R.end(), F.begin(), F.end(),
                                              std::back_inserter(d));
                bad += d.size() + (d.empty() ? 1 : 0);
                fprintf(stderr,
                        "chunk from %llu: formula %zu, fast filter %zu kept, %zu differ%s%llu\n",
                        (unsigned long long)b, R.size(), F.size(), d.size(),
                        d.empty() ? "" : ", first ", d.empty() ? 0ULL : (unsigned long long)d[0]);
            }
        }
        fprintf(stderr,
                "ftest: %ld seeds from %llu, cut %g: %ld kept by the formula, %ld differences "
                "| formula %.3f s (%.3g seeds/s), fast filter %.3f s (%.3g seeds/s)\n",
                o.seeds, (unsigned long long)o.start, o.cut, nk, bad, tr, o.seeds / tr, tf,
                o.seeds / tf);
        return bad ? 1 : 0;
    }
    s.init();
    FILE *fo = fopen(o.out, "a");
    if (!fo) {
        fprintf(stderr, "cannot write %s\n", o.out);
        return 1;
    }
    double t0 = now(), tl = t0;
    given = one;
    if (o.prof && !one) {
        long nk = 0;
        for (long done = 0; done < o.seeds; done += chunk) {
            long n = std::min(chunk, o.seeds - done);
            uint32_t k = 0;
            toDev(fc, &k, 1);
            runFilter(o.start + done, n, fp, fc, keep, CAP);
            syncDev();
            toHost(&k, fc, 1);
            if (k > CAP) {
                fprintf(stderr, "seed list full (%u): use a lower -cut\n", k);
                return 1;
            }
            buf.resize(nk + k);
            toHost(buf.data() + nk, keep, k);
            nk += k;
        }
        s.t[0] = now() - t0;
        one = true;
    }
    if (one) {
        for (size_t p = 0; p < buf.size(); p += o.batch)
            s.run(buf.data() + p, std::min<size_t>(o.batch, buf.size() - p), fo);
        s.n[0] = buf.size();
        s.n[7] = given ? (long)buf.size() : o.seeds;
        s.report(now() - t0);
        if (o.prof) {
            static const char *nm[15] = {"upload + shuffles 1",
                                         "windows",
                                         "pairs + copy",
                                         "merge (processor)",
                                         "shuffles 2",
                                         "coarse maps",
                                         "coarse copy + processor",
                                         "fine maps",
                                         "fine patches + copy",
                                         "fine (processor)",
                                         "count on the card",
                                         "count (processor)",
                                         "quick maps",
                                         "first look + copy",
                                         "path maps"};
            for (int i = 0; i < 15; i++) fprintf(stderr, "prof %-24s %8.3f s\n", nm[i], s.pr[i]);
        }
        return 0;
    }

    // The main thread runs the filter and cuts the kept seeds into batches. nwk workers take a
    // batch each through steps 2 to 6. from: start of the filter chunk of the first seed of the
    // batch
    struct Batch {
        std::vector<uint64_t> s;
        uint64_t from;
    };

    std::mutex mu;
    std::condition_variable cvq, cvs;
    std::deque<Batch> qu;
    std::multimap<uint64_t, int> open;
    bool fin = false;
    std::vector<Search *> wk;
    std::vector<std::thread> th;
    if (hth <= 0) hth = std::max(1, std::min(12, omp_get_num_procs()) / std::min(nwk, 2));
    wk.push_back(&s);
    for (int i = 1; i < nwk; i++) {
        Search *q = new Search;
        q->o = s.o;
        q->init(&s);
        wk.push_back(q);
    }
    // counters of each worker after its last finished batch (guarded by mu)
    std::vector<Search> snap(nwk);
    auto work = [&](int id) {
        omp_set_num_threads(hth);
        Search &q = *wk[id];
        for (;;) {
            Batch b;
            {
                std::unique_lock<std::mutex> l(mu);
                cvq.wait(l, [&] { return fin || !qu.empty(); });
                if (qu.empty()) return;
                b = std::move(qu.front());
                qu.pop_front();
            }
            cvs.notify_all();
            q.run(b.s.data(), b.s.size(), fo);
            q.n[0] += b.s.size();
            {
                std::lock_guard<std::mutex> l(mu);
                memcpy(snap[id].t, q.t, sizeof q.t);
                memcpy(snap[id].n, q.n, sizeof q.n);
                open.erase(open.find(b.from));
            }
        }
    };
    long seedsDone = 0;
    double tf = 0;
    uint64_t bufFrom = o.start;
    auto rep = [&](bool end) {
        Search a;
        uint64_t nxt;
        {
            std::lock_guard<std::mutex> l(mu);
            for (auto &q : snap) {
                for (int i = 0; i < 8; i++) a.t[i] += q.t[i];
                for (int i = 0; i < 14; i++) a.n[i] += q.n[i];
            }
            nxt = o.start + seedsDone;
            if (!buf.empty()) nxt = std::min(nxt, bufFrom);
            if (!open.empty()) nxt = std::min(nxt, open.begin()->first);
        }
        a.n[7] = seedsDone;
        a.t[0] = tf;
        a.report(now() - t0);
        fprintf(stderr, "next start: %llu%s\n", (unsigned long long)nxt,
                end ? " (all seeds before it are done)" : "");
    };
    for (int i = 0; i < nwk; i++) th.emplace_back(work, i);
    for (long done = 0; done < o.seeds && now() - t0 < o.secs; done += chunk) {
        double a = now();
        uint64_t b = o.start + done;
        long n = std::min(chunk, o.seeds - done);
        {
            uint32_t z = 0;
            toDev(fc, &z, 1);
        }
        runFilter(b, n, fp, fc, keep, CAP);
        syncDev();
        uint32_t k;
        toHost(&k, fc, 1);
        if (k > CAP) {
            fprintf(stderr, "seed list full (%u): use a lower -cut\n", k);
            fflush(fo);
            std::_Exit(1);
        }
        size_t old = buf.size();
        if (!old) bufFrom = b;
        buf.resize(old + k);
        toHost(buf.data() + old, keep, k);
        seedsDone += n;
        tf += now() - a;
        size_t p = 0;
        while (buf.size() - p >= (size_t)o.batch) {
            Batch q{std::vector<uint64_t>(buf.begin() + p, buf.begin() + p + o.batch),
                    p < old ? bufFrom : b};
            p += o.batch;
            {
                std::lock_guard<std::mutex> l(mu);
                open.insert({q.from, 0});
                qu.push_back(std::move(q));
            }
            cvq.notify_one();
        }
        if (p >= old) bufFrom = b;
        buf.erase(buf.begin(), buf.begin() + p);
        // the filter stays about one chunk ahead
        {
            std::unique_lock<std::mutex> l(mu);
            cvs.wait(l, [&] { return (int)qu.size() < nwk; });
        }
        if (now() - tl > 30) {
            rep(false);
            tl = now();
        }
    }
    if (!buf.empty()) {
        std::lock_guard<std::mutex> l(mu);
        open.insert({bufFrom, 0});
        qu.push_back(Batch{buf, bufFrom});
        buf.clear();
    }
    {
        std::lock_guard<std::mutex> l(mu);
        fin = true;
    }
    cvq.notify_all();
    for (auto &x : th) x.join();
    rep(true);
    fclose(fo);
    return 0;
}
