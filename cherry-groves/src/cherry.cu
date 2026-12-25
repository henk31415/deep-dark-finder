// Search for giant cherry groves in normal and in Large Biomes worlds, at y = 256, on an NVIDIA
// card. Minecraft Java 1.20 or later. Build it with build.sh, see README.md for how to run it.
//
//   1  seed filter: only seeds whose noise layers are cut near 1/2 go on           seed_filter.h
//   2  build the noise layers of these seeds                                       noise.h
//   3  windows of high weirdness in copy A and in copy B, and good pairs of them   windows.h
//   4  every place in the world where the two windows of a pair lie on each other,
//      with a score from its climate                                               places.h
//   5  8 x 8 points around it with the whole cherry rule                           places.h
//   6  map of 128 x 128 pixels, largest connected patch                            places.h
//   7  the processor walks through the grove on a 16-block grid and counts the
//      best ones exactly, block for block, with cubiomes                           count.c
//
// Two batches are in flight at once (-workers), and the counts of step 7 run beside the card.
//
// Positions are in units of 4 blocks, as fixed point numbers with 16 bits for the fraction. Only
// the ones in Spot and the printed ones are in blocks.
#include "seed_filter.h"
#include "noise.h"
#include "windows.h"
#include "places.h"
#include "climate_score.h"
#include "count.h"
#include <atomic>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <signal.h>
#include <unistd.h>

// ---- the search -------------------------------------------------------------------
// A value of -1, -9 or -99 means: take the default from defaults(). Sizes are in million blocks
struct Opt {
    int lb = 0;                              // -lb: 1 = Large Biomes
    uint64_t start = 3141592653589793238ULL; // -start: first seed
    long seeds = 0;                          // -seeds: how many, 0 = no end
    double secs = 1e18;                      // -secs: stop after this time
    int batch = 32768;                       // -batch: seeds per batch
    const char *out = 0;                     // -out: finds are added to this file
    bool prof = false;                       // -prof: time of each step
    // step 1: highest score, and the weights in it (see seed_filter.h)
    float cut = -1, w2 = -1, wh = -1, wc = -1;
    float tA = -9, tS = -9;   // step 3: lowest value of a window, of a pair
    float l1 = -99, l2 = -99; // step 4: lowest score of a place on the way, and at the end
    int n0 = -1, n1 = -1;     // step 5: cherry points needed among the first 32, among all 64
    double pst = -1;          //         blocks from point to point
    double mst = -1;          // step 6: blocks per pixel
    double t5 = -1, tj = -1;  //         smallest patch, plain and with small gaps closed
    double tq = -1, t6 = -1;  // step 7: smallest quick count, smallest size that is written out
    double range = 1e9;       // -range: how far from 0, 0 to look, in blocks

    // left: normal worlds, right: Large Biomes
    void defaults()
    {
        auto d = [](auto &v, double n, double l, int lb, double unset) {
            if (v == unset) v = lb ? l : n;
        };
        d(cut, .0303, .0073, lb, -1);
        d(w2, .23, .2, lb, -1);
        d(wh, .45, .06, lb, -1);
        d(wc, .2, 0, lb, -1);
        d(tA, .095, .08, lb, -9);
        d(tS, .24, .195, lb, -9);
        d(l1, 22.3, 20.8, lb, -99);
        d(l2, 25, 24, lb, -99);
        d(n1, 14, 14, lb, -1);
        n1 = std::max(n1, 1);
        if (n0 == -1) n0 = (n1 + 1) / 3;
        d(pst, 320, 640, lb, -1);
        d(mst, 32, 48, lb, -1);
        d(t5, 1.4, 4.6, lb, -1);
        d(t6, 1.9, 6.2, lb, -1);
        d(tq, .95 * t6, .95 * t6, lb, -1);
        d(tj, .95 * t6, .95 * t6, lb, -1);
        if (!out) out = lb ? "finds-large.txt" : "finds-normal.txt";
    }

    // is the patch q on the map big enough for a count? low = size it has to beat
    template <class S>
    bool map(const S &q, double low) const
    {
        return q.a >= std::max(t5, .7 * low) || q.j >= std::max(tj, .95 * low);
    }
};

static const char *HELP =
    "cherry: finds giant cherry groves in normal and Large Biomes worlds (y = 256)\n"
    "\n"
    "  -lb          Large Biomes worlds (without it: normal worlds)\n"
    "  -start N     first seed, written out in digits (3141592653589793238)\n"
    "  -seeds N     how many seeds, 1e12 works too (no end)\n"
    "  -secs N      stop after N seconds (never)\n"
    "  -out FILE    finds are added to this file (finds-normal.txt or finds-large.txt)\n"
    "  -state FILE  the next start is written to this file every 30 seconds\n"
    "  -seed N      look at this one seed only, without the filter. Can be repeated\n"
    "  -t6 N        write out finds from N million blocks up (1.9, or 6.2 with -lb)\n"
    "  -top N       once there are N finds, only write out bigger ones than the N-th biggest (40)\n"
    "  -range N     look only within N blocks of 0, 0 in x and in z (whole world)\n"
    "\n"
    "               below, the second default is for -lb\n"
    "  -cut N       highest filter score, higher = more seeds pass (0.0303, 0.0073)\n"
    "  -w2 -wh -wc  weights in the filter score (0.23 0.45 0.2, 0.2 0.06 0)\n"
    "  -tA N        lowest value of a window (0.095, 0.08)\n"
    "  -tS N        lowest sum of the two windows of a pair (0.24, 0.195)\n"
    "  -l1 N -l2 N  lowest score of a place on the way and at the end (22.3 25, 20.8 24)\n"
    "  -pst N       blocks from point to point in the 8 x 8 points (320, 640)\n"
    "  -n0 N -n1 N  cherry points needed among the first 32 and among all 64 (5 14)\n"
    "  -mst N       blocks per pixel of the map (32, 48)\n"
    "  -t5 N        smallest patch on the map (1.4, 4.6)\n"
    "  -tj N        smallest patch with small gaps closed (0.95 * t6)\n"
    "  -tq N        smallest quick count (0.95 * t6)\n"
    "               t5, tj, tq and t6 are in million blocks\n"
    "\n"
    "  -workers N   batches in flight, each needs card memory of its own (2)\n"
    "  -batch N     seeds per batch (32768)\n"
    "  -count N     processor threads that count (automatic)\n"
    "  -chunk N     seeds per run of the filter (4294967296)\n"
    "  -prof        one worker, prints the time of each step\n"
    "  -ftest       only checks the fast filter against the plain formula\n";

#define NST 5 // places per patch, starting points for the count

// a patch on a map: seed number in the batch, NST places in it in blocks (the first is near its
// middle, the second deepest inside), its size, and its size with small gaps closed (j)
struct Spot {
    int s;
    double x[NST], z[NST], a, j;
};

static volatile sig_atomic_t g_stop = 0;

// Best finds so far. When there are -top of them, only places that can beat the smallest of these
// go through the slow counts, so the processor has less to do as the search goes on.
struct Best {
    std::mutex mu;
    double a = 0;
    std::string line;
    int k = 40;
    std::multiset<double> top;
    std::set<std::string> seen;

    void add(double v)
    {
        top.insert(v);
        while ((int)top.size() > k) top.erase(top.begin());
    }

    double low()
    {
        std::lock_guard<std::mutex> l(mu);
        return (int)top.size() < k ? 0 : *top.begin();
    }
} g_best;

// Counting on the processor, beside the card: a line of patches, biggest first, and threads that
// walk through them. A patch holds on to its batch (Tok). A batch is done when its last patch is
// counted.
struct Tok {
    std::function<void()> f;
    std::atomic<bool> ok{true};

    ~Tok()
    {
        if (ok) f();
    }
};

struct Job {
    uint64_t seed;
    Spot q;
    std::shared_ptr<Tok> tok;
};

struct Pool {
    Opt o;
    FILE *fo = 0;
    std::mutex mu;
    std::condition_variable cv, cvs;
    std::multimap<double, Job, std::greater<double>> line;
    bool fin = false;
    std::vector<std::thread> th;
    long n[4] = {}; // quick counts, exact counts, finds, left out because the limit had risen
    double t = 0;   // seconds spent counting, all threads together

    void open(const Opt &op, FILE *f, int k)
    {
        o = op;
        fo = f;
        for (int i = 0; i < k; i++) th.emplace_back([this] { work(); });
    }

    void push(Job j)
    {
        std::unique_lock<std::mutex> l(mu);
        cvs.wait(l, [&] { return line.size() < 20000; });
        const double a = j.q.a;
        line.emplace(a, std::move(j));
        cv.notify_one();
    }

    void close()
    {
        {
            std::lock_guard<std::mutex> l(mu);
            fin = true;
        }
        cv.notify_all();
        for (auto &x : th) x.join();
        th.clear();
    }

    // Size of the grove at a spot in blocks (0: dropped after the quick count), and a cell u, v of
    // it. q = the quick count in million blocks. More than one start only if the grove found is
    // much smaller than the patch
    static double count(CG *c, const Spot &p, double tq, long *a, double &q, double &u, double &v)
    {
        static const int od[NST] = {1, 0, 2, 3, 4};
        double x = 0, z = 0, f, g;
        const double A = std::max(p.a, p.j);
        q = 0;
        a[0]++;
        for (int k = 0; k < NST && q < .8 * A; k++) {
            const double b = cg_count(c, p.x[od[k]], p.z[od[k]], -4, 128, &f, &g) * 1e-6;
            if (b > q) {
                q = b;
                x = f;
                z = g;
            }
        }
        if (q < tq) return 0;
        double e = q * 1e6;
        u = x;
        v = z;
        a[1]++;
        e = cg_count(c, x, z, 1, 256, &u, &v);
        for (int k = 0; k < NST && e < .5e6 * q; k++) {
            const double b = cg_count(c, p.x[od[k]], p.z[od[k]], 1, 256, &f, &g);
            if (b > e) {
                e = b;
                u = f;
                v = g;
            }
        }
        return e;
    }

    void work()
    {
        CG *c = cg_new(o.lb);
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [&] { return fin || !line.empty(); });
                if (line.empty()) return;
                j = std::move(line.begin()->second);
                line.erase(line.begin());
            }
            cvs.notify_one();
            // stopped by hand: leave the rest of the line, its batches stay open and are done again
            // next time
            if (g_stop) {
                if (j.tok) j.tok->ok = false;
                continue;
            }
            const double low = g_best.low() * 1e-6, t6 = std::max((double)o.t6, low),
                         tq = std::max((double)o.tq, .95 * low);
            long a[4] = {};
            const double t0 = now();
            if (!o.map(j.q, low))
                a[3] = 1;
            else {
                cg_seed(c, j.seed);
                double q, u, v;
                const double e = count(c, j.q, tq, a, q, u, v);
                if (e >= t6 * 1e6) {
                    char b[256];
                    snprintf(b, sizeof b, "%.0f blocks seed %lld at %.0f %.0f %s", e,
                             (long long)j.seed, u, v, o.lb ? "large" : "normal");
                    std::lock_guard<std::mutex> l(g_best.mu);
                    if (g_best.seen.insert(b).second) {
                        a[2] = 1;
                        g_best.add(e);
                        fprintf(fo, "%s\n", b);
                        fflush(fo);
                        fsync(fileno(fo));
                        if (e > g_best.a) {
                            g_best.a = e;
                            g_best.line = b;
                            fprintf(stderr, "NEW BEST: %s\n", b);
                        }
                    }
                }
            }
            {
                std::lock_guard<std::mutex> l(mu);
                for (int i = 0; i < 4; i++) n[i] += a[i];
                t += now() - t0;
            }
        }
    }
};

struct Search {
    Opt o;
    Geo g;
    Gen gn;
    long maxP = 0, maxC = 0, maxM = 0; // room for pairs, places and maps
    // on the card
    uint64_t *sd = 0;      // the seeds of the batch
    Oct *oc = 0;           // their noises, NOCT per seed
    Pair *pr = 0;          // step 3: pairs
    Cand *cd = 0, *ck = 0; // step 4: places, step 5: those that pass
    Map *mp = 0;           // step 6: maps
    int *ls = 0;           //         numbers of the maps that are big enough
    uint32_t *cnt = 0;     // counter of the list that is being filled
    uint32_t *stat = 0;    // counters for the report
    // on the host
    std::vector<Cand> hc;
    std::vector<int> hl;
    Map *hm = 0;
    Pool *pool = 0;
    std::shared_ptr<Tok> tok; // the batch these seeds belong to
    double t[8] = {};         // seconds per step
    // 0 kept seeds, 1 pairs, 2 places after step 4, 3 after step 5, 4 different ones, 5 maps, 6
    // patches, 7 seeds, 11 windows, 12 places looked at, 13 past continentalness, 14 full lists of
    // windows, 15 full lists of pairs
    long n[16] = {};

    void init()
    {
        g = geoOf(o.lb);
        gn = genOf(o.lb);
        const long B = o.batch;
        maxP = std::max(4000000L, B * 700);
        maxC = std::max(1000000L, B * 40);
        maxM = std::max(4096L, B);
        oc = dalloc<Oct>(B * NOCT);
        sd = dalloc<uint64_t>(B);
        pr = dalloc<Pair>(maxP);
        cd = dalloc<Cand>(maxC);
        ck = dalloc<Cand>(maxC);
        mp = dalloc<Map>(maxM);
        hm = halloc<Map>(maxM);
        ls = dalloc<int>(maxM);
        cnt = dalloc<uint32_t>(1);
        stat = dalloc<uint32_t>(8);
        hc.resize(maxC);
        hl.resize(maxM);
    }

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

    // m seeds. If a list gets full, once more in two halves
    void run(const uint64_t *hs, int m)
    {
        if (runOnce(hs, m)) return;
        if (m == 1) {
            fprintf(stderr, "seed %lld has too many candidates, left out\n", (long long)hs[0]);
            return;
        }
        run(hs, m / 2);
        run(hs + m / 2, m - m / 2);
    }

    // Largest connected patch of a map, in pixels: a8 = with 8 neighbours, return value = when
    // pixels up to 2 apart count as neighbours too (a coarse map can break a narrow neck). mx, mz:
    // NST pixels of the second one: the one closest to its middle, the one deepest inside, then
    // some spread over it. Works on runs R of pixels: column x, from a up to b, parent p in the
    // union-find
    static long patch(const Map &M, long tmin, double *mx, double *mz, long &a8)
    {
        struct R {
            short x, a, b;
            int p;
        };

        static thread_local std::vector<R> r;
        static thread_local std::vector<int> st, d, w;
        static thread_local std::vector<long> ar;
        st.assign(GN + 1, 0);
        r.clear();
        long all = 0;
        for (int x = 0; x < GN; x++) {
            st[x] = r.size();
            int open = -1;
            for (int z = 0; z <= GN; z++) {
                const bool c = z < GN && M.b[x][z >> 4] >> (z & 15) & 1;
                if (c && open < 0) open = z;
                if (!c && open >= 0) {
                    r.push_back(R{(short)x, (short)open, (short)z, (int)r.size()});
                    all += z - open;
                    open = -1;
                }
            }
        }
        st[GN] = r.size();
        a8 = 0;
        if (all < tmin) return 0;
        auto f = [&](int a) {
            while (r[a].p != a) {
                r[a].p = r[r[a].p].p;
                a = r[a].p;
            }
            return a;
        };
        auto un = [&](int i, int k) {
            const int A = f(i), B = f(k);
            if (A < B)
                r[B].p = A;
            else
                r[A].p = B;
        };
        auto col = [&](int dx, int g) {
            for (int x = dx; x < GN; x++) {
                int j = st[x - dx];
                for (int i = st[x]; i < st[x + 1]; i++) {
                    while (j < st[x - dx + 1] && r[j].b < r[i].a - g) j++;
                    for (int k = j; k < st[x - dx + 1] && r[k].a <= r[i].b + g; k++) un(i, k);
                }
            }
        };
        int bi = -1;
        auto big = [&]() {
            long best = 0;
            ar.assign(r.size(), 0);
            for (size_t i = 0; i < r.size(); i++) {
                const int k = f(i);
                ar[k] += r[i].b - r[i].a;
                if (ar[k] > best) {
                    best = ar[k];
                    bi = k;
                }
            }
            return best;
        };
        col(1, 0);
        a8 = big();
        col(1, 1);
        col(2, 1);
        for (int x = 0; x < GN; x++)
            for (int i = st[x] + 1; i < st[x + 1]; i++)
                if (r[i].a <= r[i - 1].b + 1) un(i, i - 1);
        const long best = big();
        if (best < tmin) return best;
        double sx = 0, sz = 0;
        for (size_t i = 0; i < r.size(); i++)
            if (f(i) == bi) {
                const double l = r[i].b - r[i].a;
                sx += l * r[i].x;
                sz += l * (r[i].a + r[i].b - 1) * .5;
            }
        sx /= best;
        sz /= best;
        double bd = 1e18;
        const int W = GN + 2;
        d.assign(W * W, 0);
        w.clear();
        for (size_t i = 0; i < r.size(); i++)
            if (f(i) == bi) {
                for (int z = r[i].a; z < r[i].b; z++) d[(r[i].x + 1) * W + z + 1] = 1;
                const double z = std::min<double>(std::max<double>(sz, r[i].a), r[i].b - 1),
                             q = (r[i].x - sx) * (r[i].x - sx) + (z - sz) * (z - sz);
                if (q < bd) {
                    bd = q;
                    mx[0] = r[i].x;
                    mz[0] = floor(z);
                }
            }
        // from the edge inwards: the last pixel reached is the deepest
        const int D[4] = {1, -1, W, -W};
        for (int x = 1; x <= GN; x++)
            for (int z = 1; z <= GN; z++) {
                const int c = x * W + z;
                if (d[c] && !(d[c + 1] && d[c - 1] && d[c + W] && d[c - W])) w.push_back(c);
            }
        for (int c : w) d[c] = 2;
        for (size_t q = 0; q < w.size(); q++)
            for (int k : D)
                if (d[w[q] + k] == 1) {
                    d[w[q] + k] = 2;
                    w.push_back(w[q] + k);
                }
        mx[1] = w.back() / W - 1;
        mz[1] = w.back() % W - 1;
        long c = 0;
        int k = 0;
        for (size_t i = 0; i < r.size() && k < NST - 2; i++)
            if (f(i) == bi) {
                const long l = r[i].b - r[i].a;
                for (; k < NST - 2 && c + l > best * (2 * k + 1) / (2 * (NST - 2)); k++) {
                    mx[k + 2] = r[i].x;
                    mz[k + 2] = r[i].a + best * (2 * k + 1) / (2 * (NST - 2)) - c;
                }
                c += l;
            }
        return best;
    }

    bool runOnce(const uint64_t *hs, int m)
    {
        auto oc = this->oc;
        auto sd = this->sd;
        auto cnt = this->cnt;
        const Gen gn = this->gn;
        double a = now();
        auto pk = [&](int i) {
            if (o.prof) syncDev();
            const double b = now();
            t[i] += b - a;
            a = b;
        };
        toDev(sd, hs, m);
        parshuf((long)m * NOCT, LAMBDA(long i, Oct *&q) {
            q = oc + i;
            const int k = i & (NOCT - 1);
            return octState(sd[i / NOCT], k, gn.f[k >> 1]);
        });
        pk(1);
        {
            uint32_t z[8] = {};
            toDev(stat, z, 8);
        }
        zero();
        const ScanP sp = {o.tA, o.tS};
        if (o.lb) {
            scanL<<<(unsigned)m, 128>>>(oc, sp, cnt, (uint32_t)maxP, pr, stat);
        } else {
            scanN<<<(unsigned)m, 128>>>(oc, sp, cnt, (uint32_t)maxP, pr, stat);
        }
        syncDev();
        const long np = getc();
        if (np > maxP) return false;
        pk(2);
        zero();
        const PlaceP pp = {g,
                           std::min(XMAX, (int64_t)(o.range * 16384)),
                           o.lb ? 9 : 7,
                           o.l1,
                           o.l2,
                           TERMS[o.lb][0],
                           TERMS[o.lb][1],
                           TERMS[o.lb][2],
                           TERMS[o.lb][3],
                           TERMS[o.lb][4]};
        if (np) {
            placeK<<<(unsigned)((np + PCHUNK * PWARPS - 1) / (PCHUNK * PWARPS)), 32 * PWARPS>>>(
                oc, pr, (uint32_t)np, pp, cnt, (uint32_t)maxC, cd, stat);
        }
        syncDev();
        const long nc = getc();
        if (nc > maxC) return false;
        pk(3);
        zero();
        const PointP qp = {g, (int64_t)(o.pst / 4 * 65536), o.n0, o.n1};
        if (nc) {
            pointK<<<(unsigned)nc, 32>>>(oc, cd, qp, cnt, ck);
        }
        syncDev();
        const double low = g_best.low() * 1e-6, t5 = std::max((double)o.t5, .7 * low);
        const long nk = getc();
        toHost(hc.data(), ck, nk);
        pk(4);
        // one of each group of places close together: the one with the most cherry points
        std::sort(hc.begin(), hc.begin() + nk, [](const Cand &a, const Cand &b) {
            return a.s != b.s   ? a.s < b.s
                   : a.v != b.v ? a.v > b.v
                   : a.x != b.x ? a.x < b.x
                                : a.z < b.z;
        });
        long nu = 0;
        const int64_t near = (int64_t)(o.pst * 1.5 / 4 * 65536);
        for (long i = 0; i < nk; i++) {
            bool dup = false;
            for (long j = nu; j-- > 0 && hc[j].s == hc[i].s && !dup;)
                dup = llabs(hc[j].x - hc[i].x) < near && llabs(hc[j].z - hc[i].z) < near;
            if (!dup) hc[nu++] = hc[i];
        }
        toDev(cd, hc.data(), nu);
        zero();
        MapP mq;
        mq.g = g;
        mq.step = (int64_t)(o.mst / 4 * 65536);
        for (int k = 0; k < NOCT; k++) {
            mq.dv[k] = mq.step * g.F[k];
            mq.df[k] = (float)((mq.dv[k] & 0x00FFFFFFFFFFFFFFull) * 0x1p-56);
        }
        mq.lim = (uint32_t)(t5 * 1e6 / (o.mst * o.mst));
        if (nu) {
            mapK<<<(unsigned)nu, 256>>>(oc, cd, mq, cnt, (uint32_t)maxM, ls, mp);
        }
        syncDev();
        const long nm = getc();
        if (nm > maxM) return false;
        toHost(hl.data(), ls, nm);
        toHost(hm, mp, nm);
        uint32_t hst[8];
        toHost(hst, stat, 8);
        pk(5);
        std::vector<Spot> sp1;
#pragma omp parallel for schedule(dynamic, 16)
        for (long i = 0; i < nm; i++) {
            double mx[NST] = {}, mz[NST] = {};
            Spot q;
            long a8;
            const double px = o.mst * o.mst * 1e-6;
            q.j = patch(hm[i], (long)(t5 / px), mx, mz, a8) * px;
            q.a = a8 * px;
            if (!o.map(q, low)) continue;
            const Cand &c = hc[hl[i]];
            q.s = c.s;
            for (int k = 0; k < NST; k++) {
                q.x[k] = c.x / 16384. + (mx[k] - (GN - 1) * .5) * o.mst;
                q.z[k] = c.z / 16384. + (mz[k] - (GN - 1) * .5) * o.mst;
            }
#pragma omp critical
            sp1.push_back(q);
        }
        std::sort(sp1.begin(), sp1.end(), [](const Spot &a, const Spot &b) {
            return a.s != b.s         ? a.s < b.s
                   : a.a != b.a       ? a.a > b.a
                   : a.x[0] != b.x[0] ? a.x[0] < b.x[0]
                                      : a.z[0] < b.z[0];
        });
        std::vector<Spot> u;
        for (auto &q : sp1) {
            bool dup = false;
            for (size_t j = u.size(); j-- > 0 && u[j].s == q.s && !dup;)
                dup = fabs(u[j].x[0] - q.x[0]) < 2 * o.mst && fabs(u[j].z[0] - q.z[0]) < 2 * o.mst;
            if (!dup) u.push_back(q);
        }
        n[1] += np;
        n[2] += nc;
        n[3] += nk;
        n[4] += nu;
        n[5] += nm;
        n[6] += u.size();
        n[11] += hst[0] + hst[1];
        n[14] += hst[2];
        n[15] += hst[3];
        n[12] += hst[4];
        n[13] += hst[5];
        pk(6);
        if (pool)
            for (auto &q : u) pool->push(Job{hs[q.s], q, tok});
        pk(7);
        return true;
    }
};

// one line on stderr: how far, and what happened to a kept seed on average
static void report(const Search &q, double wall, Pool *p)
{
    long c[4] = {}, wait = 0;
    double ct = 0;
    if (p) {
        std::lock_guard<std::mutex> l(p->mu);
        memcpy(c, p->n, sizeof c);
        wait = p->line.size();
        ct = p->t;
    }
    std::lock_guard<std::mutex> l(g_best.mu);
    const long *n = q.n;
    const double k = std::max(1L, n[0]);
    fprintf(stderr,
            "seeds %.4g (%.3g/s) kept %ld (1 in %.0f; %.0f/s) | per kept seed: windows %.1f pairs "
            "%.1f places %.0f, land %.1f, climate %.3f, points %.4f, one of each %.4f, maps %.4f | "
            "patches %ld: quick counts %ld exact %ld finds %ld left out %ld waiting %ld, %.1f "
            "threads busy | full lists %ld %ld | best %s | wall %.0f s\n",
            (double)n[7], n[7] / wall, n[0], (double)n[7] / k, n[0] / wall, n[11] / k, n[1] / k,
            n[12] / k, n[13] / k, n[2] / k, n[3] / k, n[4] / k, n[5] / k, n[6], c[0], c[1], c[2],
            c[3], wait, ct / wall, n[14], n[15], g_best.line.empty() ? "-" : g_best.line.c_str(),
            wall);
}

int main(int argc, char **argv)
{
    Opt o;
    std::vector<uint64_t> one;
    bool ftest = false;
    int nwk = 2, nct = 0;
    long chunk = 1L << 32;
    const char *state = 0;
    for (int i = 1; i < argc; i++) {
        auto is = [&](const char *k) {
            return !strcmp(argv[i], k) && i + 1 < argc;
        };
        auto f = [&] {
            return atof(argv[++i]);
        };
        if (!strcmp(argv[i], "-help") || !strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            fputs(HELP, stdout);
            return 0;
        } else if (!strcmp(argv[i], "-lb"))
            o.lb = 1;
        else if (!strcmp(argv[i], "-prof"))
            o.prof = true;
        else if (!strcmp(argv[i], "-ftest"))
            ftest = true;
        else if (is("-start")) {
            ++i;
            o.start =
                argv[i][0] == '-' ? (uint64_t)strtoll(argv[i], 0, 10) : strtoull(argv[i], 0, 10);
        } else if (is("-seeds"))
            o.seeds = (long)f();
        else if (is("-secs"))
            o.secs = f();
        else if (is("-batch"))
            o.batch = (int)f();
        else if (is("-chunk"))
            chunk = std::min(1L << 32, std::max(1L, (long)f()));
        else if (is("-count"))
            nct = (int)f();
        else if (is("-workers"))
            nwk = std::max(1, (int)f());
        else if (is("-seed")) {
            ++i;
            one.push_back(argv[i][0] == '-' ? (uint64_t)strtoll(argv[i], 0, 10)
                                            : strtoull(argv[i], 0, 10));
        } else if (is("-out"))
            o.out = argv[++i];
        else if (is("-state"))
            state = argv[++i];
        else if (is("-cut"))
            o.cut = f();
        else if (is("-w2"))
            o.w2 = f();
        else if (is("-wh"))
            o.wh = f();
        else if (is("-wc"))
            o.wc = f();
        else if (is("-tA"))
            o.tA = f();
        else if (is("-tS"))
            o.tS = f();
        else if (is("-top"))
            g_best.k = std::max(1, (int)f());
        else if (is("-l1"))
            o.l1 = f();
        else if (is("-l2"))
            o.l2 = f();
        else if (is("-n0"))
            o.n0 = (int)f();
        else if (is("-n1"))
            o.n1 = (int)f();
        else if (is("-pst"))
            o.pst = f();
        else if (is("-mst"))
            o.mst = f();
        else if (is("-t5"))
            o.t5 = f();
        else if (is("-t6"))
            o.t6 = f();
        else if (is("-tq"))
            o.tq = f();
        else if (is("-tj"))
            o.tj = f();
        else if (is("-range"))
            o.range = f();
        else {
            fprintf(stderr, "unknown option %s, or its value is missing (see -help)\n", argv[i]);
            return 1;
        }
    }
    o.defaults();
    if (o.seeds <= 0) o.seeds = 1L << 62;
    const long CAP = 1 << 24;
    uint64_t *keep = dalloc<uint64_t>(CAP);
    uint32_t *fc = dalloc<uint32_t>(1);
    const FiltP fp = filtParams(o);
    // plain formula (keepSeed on every seed) against filterK. Exit code 0 if both keep the same
    // seeds
    if (ftest) {
        long bad = 0, nk = 0;
        double tr = 0, tf = 0;
        if (o.seeds > 1L << 40) o.seeds = 1L << 32;
        for (long done = 0; done < o.seeds; done += chunk) {
            uint64_t b = o.start + done;
            long n = std::min(chunk, o.seeds - done);
            std::vector<uint64_t> R, F;
            for (int v = 0; v < 2; v++) {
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
                bad += d.size() + d.empty();
            }
        }
        fprintf(stderr,
                "filter test: %ld seeds from %llu, cut %g: %ld kept (1 in %.0f), %ld differences | "
                "plain %.3g seeds/s, fast %.3g seeds/s\n",
                o.seeds, (unsigned long long)o.start, o.cut, nk, (double)o.seeds / std::max(1L, nk),
                bad, o.seeds / tr, o.seeds / tf);
        return bad ? 1 : 0;
    }
    const double T0 = now();
    // go on with the finds of an earlier run
    {
        FILE *f = fopen(o.out, "r");
        char b[512];
        if (f) {
            bool cut = false;
            while (fgets(b, sizeof b, f)) {
                cut = !strchr(b, '\n');
                if (cut) break;
                const std::string l(b, strcspn(b, "\n"));
                const double a = atof(b);
                if (a <= 0 || !g_best.seen.insert(l).second) continue;
                g_best.add(a);
                if (a > g_best.a) {
                    g_best.a = a;
                    g_best.line = l;
                }
            }
            fclose(f);
            if (cut) {
                f = fopen(o.out, "a");
                if (f) {
                    fputc('\n', f);
                    fclose(f);
                }
            }
        }
    }
    FILE *fo = fopen(o.out, "a");
    if (!fo) {
        fprintf(stderr, "cannot write %s\n", o.out);
        return 1;
    }
    Pool pool;
    pool.open(o, fo, nct > 0 ? nct : std::max(1, omp_get_num_procs() - nwk - 1));
    if (!one.empty()) {
        Search s;
        s.o = o;
        s.init();
        s.pool = &pool;
        for (size_t p = 0; p < one.size(); p += o.batch)
            s.run(one.data() + p, (int)std::min<size_t>(o.batch, one.size() - p));
        pool.close();
        s.n[0] = s.n[7] = one.size();
        report(s, now() - T0, &pool);
        return 0;
    }
    signal(SIGINT, [](int) { g_stop = 1; });
    signal(SIGTERM, [](int) { g_stop = 1; });
    signal(SIGHUP, [](int) { g_stop = 1; });

    // the main thread runs the filter and cuts the kept seeds into batches, nwk workers take a
    // batch each through steps 2 to 7
    struct Batch {
        std::vector<uint64_t> s;
        std::shared_ptr<Tok> tok;
    };

    // open: for every batch that is not done, the start of the filter chunk of its first seed
    std::mutex mu;
    std::condition_variable cvq, cvs;
    std::deque<Batch> qu;
    std::multiset<uint64_t> open;
    bool fin = false;
    std::vector<Search *> wk;
    std::vector<std::thread> th;
    std::vector<uint64_t> buf;
    if (o.prof) nwk = 1;
    const int hth = std::max(1, omp_get_num_procs() / nwk);
    for (int i = 0; i < nwk; i++) {
        Search *q = new Search;
        q->o = o;
        q->init();
        q->pool = &pool;
        wk.push_back(q);
    }

    struct Snap {
        double t[8] = {};
        long n[16] = {};
    };

    std::vector<Snap> snap(nwk);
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
            q.tok = std::move(b.tok);
            q.run(b.s.data(), b.s.size());
            q.tok.reset();
            q.n[0] += b.s.size();
            {
                std::lock_guard<std::mutex> l(mu);
                memcpy(snap[id].t, q.t, sizeof q.t);
                memcpy(snap[id].n, q.n, sizeof q.n);
            }
        }
    };
    auto token = [&](uint64_t from) {
        {
            std::lock_guard<std::mutex> l(mu);
            open.insert(from);
        }
        return std::shared_ptr<Tok>(new Tok{[&, from] {
            std::lock_guard<std::mutex> l(mu);
            open.erase(open.find(from));
        }});
    };
    long done = 0;
    double tf = 0, tl = T0;
    uint64_t bufFrom = o.start;
    auto rep = [&](bool end) {
        Search a;
        uint64_t nxt;
        {
            std::lock_guard<std::mutex> l(mu);
            for (auto &q : snap) {
                for (int i = 0; i < 8; i++) a.t[i] += q.t[i];
                for (int i = 0; i < 16; i++) a.n[i] += q.n[i];
            }
            nxt = o.start + done;
            if (!buf.empty()) nxt = std::min(nxt, bufFrom);
            if (!open.empty()) nxt = std::min(nxt, *open.begin());
        }
        a.n[7] = done;
        report(a, now() - T0, &pool);
        if (o.prof) {
            static const char *nm[7] = {
                "filter", "octaves", "windows and pairs", "places", "points", "maps", "patches"};
            a.t[0] = tf;
            for (int i = 0; i < 7; i++)
                fprintf(stderr, "prof %-20s %8.3f s  %7.1f ns per kept seed\n", nm[i], a.t[i],
                        a.t[i] * 1e9 / std::max(1L, a.n[0]));
        }
        fprintf(stderr, "next start: %llu%s\n", (unsigned long long)nxt,
                end ? " (all seeds before it are done)" : "");
        if (state) {
            const std::string tmp = std::string(state) + ".new";
            FILE *f = fopen(tmp.c_str(), "w");
            if (f) {
                const bool w = fprintf(f, "%llu\n", (unsigned long long)nxt) > 0;
                if (fclose(f) == 0 && w) rename(tmp.c_str(), state);
            }
        }
    };
    for (int i = 0; i < nwk; i++) th.emplace_back(work, i);
    while (done < o.seeds && now() - T0 < o.secs && !g_stop) {
        const double a = now();
        const uint64_t b = o.start + done;
        const long n = std::min(chunk, o.seeds - done);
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
        {
            std::lock_guard<std::mutex> l(mu);
            if (!old) bufFrom = b;
        }
        buf.resize(old + k);
        toHost(buf.data() + old, keep, k);
        std::sort(buf.begin() + old, buf.end());
        done += n;
        tf += now() - a;
        size_t p = 0;
        while (buf.size() - p >= (size_t)o.batch) {
            Batch q{std::vector<uint64_t>(buf.begin() + p, buf.begin() + p + o.batch),
                    token(p < old ? bufFrom : b)};
            p += o.batch;
            {
                std::lock_guard<std::mutex> l(mu);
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
        Batch q{buf, token(bufFrom)};
        {
            std::lock_guard<std::mutex> l(mu);
            qu.push_back(std::move(q));
            buf.clear();
        }
    }
    {
        std::lock_guard<std::mutex> l(mu);
        fin = true;
    }
    cvq.notify_all();
    for (auto &x : th) x.join();
    pool.close();
    rep(true);
    fclose(fo);
    return g_stop ? 3 : 0; // 3 = stopped by hand
}
