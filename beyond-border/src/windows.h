// Steps 2 and 3: low windows of lattice nodes, and the places where two of them meet.
//
// At a lattice node, the value of a layer is set by the y gradients just below and above the slice.
// A deep dark needs low erosion and high continentalness, so 2 * erosion - continentalness of
// layer 1 is summed over a window of 7 x 7 nodes with pyramid weights: 1 2 3 4 3 2 1 along x and
// along z. The lower the sum, the better the place.
//
// Layer 1 exists twice. Copy A repeats every 256 lattice cells: 2,097,152 blocks. The cells of copy
// B are smaller by 331 / 337, so it lies differently at every repeat of copy A. Step 2 finds the
// low windows of each copy (scanK). Step 3 works out where in the world a low window of one copy
// lies on a low window of the other one (pairK).
#pragma once
#include "noise.h"
#define W 7 // window size in lattice nodes
#define WT(i) ((i) < 4 ? (i) + 1 : 7 - (i))
#define WSUM 16                // sum of the weights
#define UN 4                   // columns per turn of the scan loops
#define BIAS (6 * WSUM * WSUM) // added to a window sum, so that it is never below 0
#define EVERY2 0x00ff00ffu     // every second byte of a word

// a low window: seed number in the batch, first node, copy (0 = A, 1 = B), sum
struct Win {
    int s;
    uint8_t x, z, side;
    int16_t v;
};

// a candidate: seed number in the batch, sum of both copies, place in units of 16 blocks
struct Cand {
    int s;
    int v;
    double x, z;
};

// ---- window sums ------------------------------------------------------------
// Node value of a copy: U0(x, z) = 2 (g[b0 + z] - g[b1 + z]) - (h[c0 + z] - h[c1 + z]).
// g and h = y gradients in the order of the erosion and the continentalness permutation, b0 b1 c0
// c1 = four bytes per column x. So a sum over z needs only one table of 256 sums per permutation.
//
// Tables and columns sit in shared memory:
//   s4[k][q]    byte n = (2 - k) * sum over i < W of WT(i) * (grad[4 q + n + i] + 1): the sums that
//               start at 4 consecutive nodes
//   T[k][TI(j)] byte n = the same sum, starting at node j + 4 n (j is not reduced: 0 .. 255 + 240).
//               The 16 words of a column that threads read at the same time lie side by side, so in
//               different banks of the shared memory
//   col         b0, b1, c0, c1 as 16-bit byte offsets OF4(b) into T. FO4 gives b back. Every group
//               of 64 columns has its own piece of PC4 entries
//
// Bounds: grad + 1 is 0 .. 2, so a byte of T is at most 2 * 2 * WSUM. U = T - T - T + T + 6 WSUM is
// 0 .. 12 WSUM = 192 (one byte), and a window sum + BIAS is 0 .. 12 WSUM^2 = 3072 (16 bits). Fields
// never borrow from or carry into each other.
static_assert(12 * WSUM <= 255 && 24 * WSUM * WSUM <= 65535 && W <= 10,
              "window too large for the packed sums");
#define LISTN 512 // room in the list of hits of a block
// columns kept per group of 64: a piece of its own for each, 4 pieces start 8 banks apart
#define PC4 76
#define COL4 (4 * PC4)
#define OF4(b) ((uint32_t)(((b) & 15) << 7 | (b) >> 4 << 2))
#define FO4(o) (((o) >> 7 & 15) | ((o) >> 2 & 15) << 4)
#define TI(j) (((j) & 15) << 5 | (j) >> 4)

// y part of the gradient + 1 for the 4 hashes in p:
// 0-1 -> 2, 2-3 -> 0, 4-7 -> 1, even 8-14 -> 2, odd 9-15 -> 0
HD static inline uint32_t grad4(uint32_t p)
{
    uint32_t a = p >> 1, b = p >> 2, c = p >> 3, one = b & ~c & 0x01010101u,
             neg = (c & p) | (~c & a), two = (c | ~b) & ~neg & 0x01010101u;
    return one | two << 1;
}

// one running window sum over x: the pyramid of 7 is a box of 4 over a box of 4.
// i = column number modulo UN, a = sums of the column that comes in
struct Slide {
    uint32_t u[UN]; // u[(x + j) % 4] = column x + j, j = 3 .. 6
    uint32_t p[UN]; // p[(x + j) % 4] = box sum of the columns x + j .. x + j + 3, j = 0 .. 3

    __device__ inline uint32_t start(const uint32_t *a)
    {
        uint32_t r = 0;
        for (int j = 0; j < 4; j++) {
            p[j] = a[j] + a[j + 1] + a[j + 2] + a[j + 3];
            r += p[j];
            u[(j + 3) & 3] = a[j + 3];
        }
        return r;
    }

    __device__ inline void step(uint32_t &r, int i, uint32_t a)
    {
        int j = (i + 3) & 3;
        uint32_t q = p[j] + a - u[j];
        u[j] = a;
        r += q - p[i];
        p[i] = q;
    }
};

// what a block keeps in shared memory. p and g are only there while the tables are built
struct Shared {
    uint32_t T[2][512], s4[2][66];
    uint64_t col[COL4];

    union {
        struct {
            uint8_t p[2][256], g[2][256];
        };

        uint16_t list[LISTN];
    };

    uint32_t n;
};

// (hi : lo) >> s, 0 <= s < 32
HD static inline uint32_t fsr(uint32_t lo, uint32_t hi, uint32_t s)
{
#ifdef __CUDA_ARCH__
    return __funnelshift_r(lo, hi, s);
#else
    return (uint32_t)(((uint64_t)hi << 32 | lo) >> s);
#endif
}

// tables and columns of one copy, by all threads of a block. e, c: erosion and continentalness of
// that copy. Ends with a barrier
__device__ static inline void tables(Shared &s, const Oct &e, const Oct &c)
{
    const int t = threadIdx.x, N = blockDim.x;
    for (int i = t; i < 32; i += N) {
        uint64_t a = ((const uint64_t *)e.p)[i], b = ((const uint64_t *)c.p)[i];
        ((uint64_t *)s.p[0])[i] = a;
        ((uint64_t *)s.p[1])[i] = b;
        ((uint64_t *)s.g[0])[i] = grad4((uint32_t)a) | (uint64_t)grad4((uint32_t)(a >> 32)) << 32;
        ((uint64_t *)s.g[1])[i] = grad4((uint32_t)b) | (uint64_t)grad4((uint32_t)(b >> 32)) << 32;
    }
    __syncthreads();
    for (int j = t; j < 64; j += N)
        for (int k = 0; k < 2; k++) {
            uint32_t w[4], v = 0;
            for (int i = 0; i < 3; i++) w[i] = ((const uint32_t *)s.g[k])[(j + i) & 63];
            w[3] = 0;
            for (int i = 0; i < W; i++) v += WT(i) * fsr(w[i >> 2], w[(i >> 2) + 1], 8 * (i & 3));
            v *= 2 - k;
            s.s4[k][j] = v;
            if (j < 2) s.s4[k][64 + j] = v;
        }
    // continentalness lattice against the erosion lattice
    const int dx = (int)floor(c.a - e.a + .5), dz = (int)floor(c.c - e.c + .5);
    for (int j = t; j < COL4; j += N) {
        const int x = j / PC4 * 64 + j % PC4;
        int a = s.p[0][x & 255] + e.h, b = s.p[1][(x + dx) & 255] + c.h;
        uint32_t b0 = s.p[0][a & 255], b1 = s.p[0][(a + 1) & 255],
                 c0 = (s.p[1][b & 255] + dz) & 255, c1 = (s.p[1][(b + 1) & 255] + dz) & 255;
        s.col[j] = (uint64_t)(OF4(c0) | OF4(c1) << 16) << 32 | (OF4(b0) | OF4(b1) << 16);
    }
    __syncthreads();
    // 4 x 4 bytes, turned
    for (int j = t; j < 64; j += N)
        for (int k = 0; k < 2; k++) {
            uint32_t A[4], O[4];
            for (int r = 0; r < 4; r++) A[r] = s.s4[k][(j + r) & 63];
            const uint32_t a = (A[0] & EVERY2) | (A[1] & EVERY2) << 8,
                           b = (A[0] >> 8 & EVERY2) | (A[1] & ~EVERY2),
                           c = (A[2] & EVERY2) | (A[3] & EVERY2) << 8,
                           d = (A[2] >> 8 & EVERY2) | (A[3] & ~EVERY2);
            O[0] = (a & 65535) | c << 16;
            O[1] = (b & 65535) | d << 16;
            O[2] = a >> 16 | (c & 0xffff0000u);
            O[3] = b >> 16 | (d & 0xffff0000u);
            for (int r = 0; r < 4; r++) {
                s.T[k][TI(4 * j + r)] = O[r];
                if (256 + 4 * j + r < 496) s.T[k][TI(256 + 4 * j + r)] = O[r];
            }
        }
    if (t == 0) s.n = 0;
    __syncthreads();
}

// window sums + BIAS at columns x, x + 1, x + 2 (x = 0 .. 255) and z .. z + 3:
// z and z + 2 in A, z + 1 and z + 3 in B
__device__ static inline void trio(const Shared &s, int x, int z, uint32_t *A, uint32_t *B)
{
    for (int k = 0; k < 3; k++) A[k] = B[k] = 0;
    auto at = [&](int k, uint32_t o) {
        const uint32_t j = (FO4(o) + z) & 255;
        return fsr(s.s4[k][j >> 2], s.s4[k][(j >> 2) + 1], 8 * (j & 3));
    };
    for (int i = 0; i < W + 2; i++) {
        const uint64_t c = s.col[(x >> 6) * PC4 + (x & 63) + i];
        const uint32_t e = (uint32_t)c, f = (uint32_t)(c >> 32),
                       u = at(0, e & 65535) - at(0, e >> 16) - at(1, f & 65535) + at(1, f >> 16) +
                           6 * WSUM * 0x01010101u,
                       a = u & EVERY2, b = u >> 8 & EVERY2;
        for (int k = 0; k < 3; k++)
            if (i >= k && i - k < W) {
                A[k] += WT(i - k) * a;
                B[k] += WT(i - k) * b;
            }
    }
}

// limit v as a window sum + BIAS
HD static inline int biased(int v)
{
    return v + BIAS < -1 ? -1 : v + BIAS > 2 * BIAS ? 2 * BIAS : v + BIAS;
}

// column sums over z of 8 windows at column c: word n = 0, 1, and in it the first and third window
// in a, the second and fourth in b, 16 bits each
#define COLSUM(c, n, a, b)                                                                       \
    {                                                                                            \
        const uint32_t e_ = (uint32_t)(c) + q, f_ = (uint32_t)((c) >> 32) + q;                   \
        const char *p0_ = (const char *)s.T[0] + 4 * (n), *p1_ = (const char *)s.T[1] + 4 * (n); \
        const uint32_t u_ = *(const uint32_t *)(p0_ + (e_ & 65535)) -                            \
                            *(const uint32_t *)(p0_ + (e_ >> 16)) -                              \
                            *(const uint32_t *)(p1_ + (f_ & 65535)) +                            \
                            *(const uint32_t *)(p1_ + (f_ >> 16)) + 6 * WSUM * 0x01010101u;      \
        a = u_ & EVERY2;                                                                         \
        b = u_ >> 8 & EVERY2;                                                                    \
    }

// ---- step 2: low windows ----------------------------------------------------
// All windows of one copy with a sum <= tA. A window sum changes slowly from node to node, so a low
// window shows up at the nearest multiple of 4 in z too. So the scan only looks at every fourth z,
// with the looser limit tL, and around every hit the 4 windows z - 2 .. z + 1 are worked out
// exactly. A few windows are missed this way.
//
// A block is one copy of one seed. A thread takes 64 columns and 2 words of 4 values of z.
__global__ void scanK(const Oct *oc, int tA, int tL, uint32_t *cnt, uint32_t cap, Win *win)
{
    __shared__ Shared s;
    const int t = threadIdx.x, N = blockDim.x, sd = blockIdx.x >> 1, side = blockIdx.x & 1;
    const Oct *oo = oc + (long)sd * NOCT + side;
    tables(s, oo[0], oo[2]);
    // word m of a column: z = 16 m + 0, 4, 8, 12. The running sums start at 0x7fff - limit, so bit
    // 15 of a field stays 0 exactly when window sum + BIAS <= limit
    const int TA = biased(tA), TL = biased(tL), m0 = (t & 7) * 2, x0 = (t >> 3) * 64,
              y0 = (t >> 3) * PC4;
    const uint32_t K = (uint32_t)(0x7fff - TL) * 0x00010001u, H = 0x80008000u, q = m0 * 0x00040004u;
    Slide ra[2], rb[2];
    uint32_t A[2], B[2];
    {
        uint32_t a[2][W], b[2][W];
        for (int i = 0; i < W; i++) {
            const uint64_t c = s.col[y0 + i];
            for (int n = 0; n < 2; n++) COLSUM(c, n, a[n][i], b[n][i])
        }
        for (int n = 0; n < 2; n++) {
            A[n] = K + ra[n].start(a[n]);
            B[n] = K + rb[n].start(b[n]);
        }
    }
    for (int x = 0; x < 64; x += UN) {
        uint64_t c[UN];
#pragma unroll
        for (int i = 0; i < UN; i++) c[i] = s.col[y0 + x + W + i];
#pragma unroll
        for (int i = 0; i < UN; i++) {
            // rare
            if ((A[0] & A[1] & B[0] & B[1] & H) != H)
                for (int n = 0; n < 2; n++)
                    for (int l = 0; l < 4; l++)
                        if (!((l & 1 ? B[n] : A[n]) >> (l & 2 ? 31 : 15) & 1)) {
                            uint32_t k = atomicAdd(&s.n, 1u);
                            if (k < LISTN) s.list[k] = (x0 + x + i) << 8 | (16 * (m0 + n) + 4 * l);
                        }
            for (int n = 0; n < 2; n++) {
                uint32_t a, b;
                COLSUM(c[i], n, a, b) ra[n].step(A[n], i, a);
                rb[n].step(B[n], i, b);
            }
        }
    }
    __syncthreads();
    // list too short: all places
    const bool all = s.n > LISTN;
    const int m = all ? 256 * 64 : s.n;
    for (int k = t; k < m; k += N) {
        const int l = all ? k << 2 : (int)s.list[k], x = l >> 8;
        for (int h = 0; h < 2; h++) {
            const int z = (l & 255) - 3 + 2 * h;
            uint32_t A[3], B[3];
            trio(s, (x - 1) & 255, z, A, B);
            for (int n = 1; n < 3; n++) {
                auto get = [&](int d, int y) {
                    return (int)((y & 1 ? B[d] : A[d]) >> (y & 2 ? 16 : 0) & 65535);
                };
                const int v = get(1, n);
                if (v > TA) continue;
                const uint32_t c = atomicAdd(cnt, 1u);
                if (c < cap)
                    win[c] =
                        Win{sd, (uint8_t)x, (uint8_t)(z + n), (uint8_t)side, (int16_t)(v - BIAS)};
            }
        }
    }
}

// ---- step 3: where two low windows meet --------------------------------------
// There is no world border here, so every way in which the two copies can lie on each other occurs.
//
// Copy A repeats every 256 cells (2,097,152 blocks), and the whole map every 331 of those
// (694,157,312 blocks = 337 repeats of copy B). n repeats further, copy B has moved by 6 n / 331 of
// its own period. So all 331 x 331 line-ups of the two copies occur, once each, and they are only
// 256 / 331 = 0.77 cells apart. That means that any low window of one copy meets any low window of
// the other copy somewhere, and there is no need to walk through the repeats: this kernel scans the
// other copy for all windows that are low enough, and works out where they meet.
//
// A block is one window w with sum v <= tS / 2, so every pair is found from its lower half. The sum
// of a pair is v + the window sum of the other copy, interpolated between its 4 nodes around the
// exact line-up. Pairs with a sum <= tS are written out. loose: how much higher the scan of every
// fourth z may be.
//
// Seen from copy B there are 337 steps of 256 / 337 of a cell of copy A. -55 * 6 = 1 (mod 331) and
// 56 * -6 = 1 (mod 337) turn a step number into a number of repeats.

// everything but temperature repeats after this distance: 694,157,312 blocks
#define PERIOD 43384832.

__global__ void pairK(const Oct *oc, const Win *win, int tS, int loose, uint32_t *cnt, uint32_t cap,
                      Cand *cd, uint8_t *need)
{
    __shared__ Shared s;
    const int t = threadIdx.x, N = blockDim.x;
    const Win w = win[blockIdx.x];
    const Oct *oo = oc + (long)w.s * NOCT, &a = oo[w.side], &b = oo[1 - w.side];
    tables(s, b, oo[3 - w.side]);
    const int TA = biased(tS - w.v), m0 = (t & 7) * 2, x0 = (t >> 3) * 64, y0 = (t >> 3) * PC4;
    uint32_t K = (uint32_t)(0x7fff - biased(tS - w.v + loose)) * 0x00010001u;
    const uint32_t H = 0x80008000u, q = m0 * 0x00040004u;
    // The card is slow with doubles, so they are only used for the start (U, V) and for the places
    // that are written. In between floats do: their error of 6e-5 cells is half a block, and only
    // the weights of the interpolation see it
    const double R = w.side ? 331. / 337. : 337. / 331., own = w.x + (W - 1) / 2. - a.a,
                 owz = w.z + (W - 1) / 2. - a.c;
    const int M = w.side ? 337 : 331, inv = w.side ? 56 : -55;
    const float st = 256.f / M, ts = M / 256.f;
    // first node of the window at repeat 0, in the other copy's lattice
    const double U = own * R + b.a - (W - 1) / 2., V = owz * R + b.c - (W - 1) / 2.;
    const int Ui = (int)floor(U), Vi = (int)floor(V);
    const float Uf = (float)(U - Ui), Vf = (float)(V - Vi);
    // step number -> repeats, the copy nearest to 0
    auto rep = [&](int k) {
        int n = k % M * inv % M;
        if (n < 0) n += M;
        return n > M / 2 ? n - M : n;
    };
    // A very low window fits with hundreds of others, more than the list can hold. Going through
    // all places instead would keep the whole card waiting for one block. So such a block does its
    // columns in P = 8 parts, each with its own list, and with a looser limit, because these
    // windows matter most
    for (int P = 1, p = 0; p < P; p++) {
        Slide ra[2], rb[2];
        uint32_t A[2], B[2];
        {
            uint32_t a[2][W], b[2][W];
            for (int i = 0; i < W; i++) {
                const uint64_t c = s.col[y0 + i];
                for (int n = 0; n < 2; n++) COLSUM(c, n, a[n][i], b[n][i])
            }
            for (int n = 0; n < 2; n++) {
                A[n] = K + ra[n].start(a[n]);
                B[n] = K + rb[n].start(b[n]);
            }
        }
        for (int x = 0; x < 64; x += UN) {
            uint64_t c[UN];
#pragma unroll
            for (int i = 0; i < UN; i++) c[i] = s.col[y0 + x + W + i];
#pragma unroll
            for (int i = 0; i < UN; i++) {
                // rare
                if ((A[0] & A[1] & B[0] & B[1] & H) != H && (P == 1 || x >> 3 == p))
                    for (int n = 0; n < 2; n++)
                        for (int l = 0; l < 4; l++)
                            if (!((l & 1 ? B[n] : A[n]) >> (l & 2 ? 31 : 15) & 1)) {
                                uint32_t k = atomicAdd(&s.n, 1u);
                                if (k < LISTN)
                                    s.list[k] = (x0 + x + i) << 8 | (16 * (m0 + n) + 4 * l);
                            }
                for (int n = 0; n < 2; n++) {
                    uint32_t a, b;
                    COLSUM(c[i], n, a, b) ra[n].step(A[n], i, a);
                    rb[n].step(B[n], i, b);
                }
            }
        }
        __syncthreads();
        const bool all = s.n > LISTN;
        if (all && P == 1) {
            __syncthreads();
            if (t == 0) s.n = 0;
            __syncthreads();
            P = 8;
            p = -1;
            K = (uint32_t)(0x7fff - biased(tS - w.v + 2 * loose)) * 0x00010001u;
            continue;
        }
        // still too short: all places of this part
        const int m = all ? 256 * 64 : s.n;
        for (int k = t; k < m; k += N) {
            const int l = all ? k << 2 : (int)s.list[k], x = l >> 8;
            if (all && (x & 63) >> 3 != p) continue;
            for (int h = 0; h < 2; h++) {
                const int z = (l & 255) - 3 + 2 * h;
                uint32_t A[3], B[3];
                trio(s, (x - 1) & 255, z, A, B);
                for (int n = 1; n < 3; n++) {
                    auto get = [&](int d, int y) {
                        return (int)((y & 1 ? B[d] : A[d]) >> (y & 2 ? 16 : 0) & 65535);
                    };
                    const int v = get(1, n);
                    if (v > TA) continue;
                    // node (x, z + n) minus the window
                    const float fx = (float)(x - Ui) - Uf, fz = (float)(((z + n) & 255) - Vi) - Vf;
                    const int i0 = (int)ceilf((fx - 1) * ts), j0 = (int)ceilf((fz - 1) * ts);
                    for (int i = i0; i * st < fx + 1; i++)
                        for (int j = j0; j * st < fz + 1; j++) {
                            const float dx = i * st - fx, dz = j * st - fz;
                            const int ex = dx < 0 ? -1 : 1, ez = dz < 0 ? -1 : 1;
                            const float px = fabsf(dx), pz = fabsf(dz);
                            // the other 3 nodes around the line-up
                            const int c1 = get(1 + ex, n), c2 = get(1, n + ez),
                                      c3 = get(1 + ex, n + ez);
                            // only from the lowest of the 4, so once
                            if (c1 < v || c2 < v || c3 < v || (c1 == v && ex < 0) ||
                                (c2 == v && ez < 0) || (c3 == v && ez < 0))
                                continue;
                            const float sum = (1 - px) * ((1 - pz) * v + pz * c2) +
                                              px * ((1 - pz) * c1 + pz * c3);
                            if (sum > TA) continue;
                            const uint32_t c = atomicAdd(cnt, 1u);
                            if (c >= cap) continue;
                            double X = own + 256 * rep(i), Z = owz + 256 * rep(j);
                            const double g = w.side ? 512. * (331. / 337.) : 512.;
                            X *= g;
                            Z *= g;
                            // the copy nearest to 0, the same one from both sides
                            X -= PERIOD * rint(X * (1. / PERIOD));
                            Z -= PERIOD * rint(Z * (1. / PERIOD));
                            cd[c] = Cand{w.s, w.v + (int)ceilf(sum) - BIAS, X, Z};
                            need[w.s] = 1;
                        }
                }
            }
        }
        if (P > 1) {
            __syncthreads();
            if (t == 0) s.n = 0;
            __syncthreads();
        }
    }
}
