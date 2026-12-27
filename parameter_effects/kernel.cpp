/* Update of the notebook model with every parameter free, vectorised over lattice sites.
 *
 * The deterministic part of a round follows advance_at_gamma in plot_spatial_snapshots.ipynb
 * operation by operation, so that without exploration all final arrays agree bit for bit
 * (tests/test_parameter_effects.py). Exploring agents are drawn by geometric skips, which gives
 * the same distribution as one test per agent from a different random stream.
 *
 * Arrays have `rows` rows of `stride` doubles. Sites are columns PAD .. PAD + cols - 1 and the
 * columns next to them hold periodic images.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

#define PAD 8
#define W 8
typedef double vec __attribute__((vector_size(64)));
typedef int64_t ivec __attribute__((vector_size(64)));

static uint64_t rng[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t draw(void) { /* xoshiro256++ */
    uint64_t out = rotl(rng[0] + rng[3], 23) + rng[0], t = rng[1] << 17;
    rng[2] ^= rng[0]; rng[3] ^= rng[1]; rng[1] ^= rng[2]; rng[0] ^= rng[3];
    rng[2] ^= t; rng[3] = rotl(rng[3], 45);
    return out;
}
static inline double uniform_open0(void) { return ((draw() >> 11) + 1) * 0x1.0p-53; } /* (0, 1] */
extern "C" void seed_kernel(uint64_t s) { /* splitmix64 */
    for (int k = 0; k < 4; k++) {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        rng[k] = z ^ (z >> 31);
    }
}

static inline vec get(const double *p) { return *(const vec *)p; }
static inline vec getu(const double *p) { vec v; memcpy(&v, p, 64); return v; }
static inline void put(double *p, vec v) { *(vec *)p = v; }
static inline vec all(double x) { return (vec){x, x, x, x, x, x, x, x}; }
#define PICK(mask, a, b) ((mask) ? (a) : (b))
static inline int any(ivec m) {
#ifdef __AVX512F__
    return _mm512_test_epi64_mask((__m512i)m, (__m512i)m) != 0;
#else
    int64_t s = 0; for (int k = 0; k < W; k++) s |= m[k]; return s != 0;
#endif
}

struct Field {
    double *Q[3][2], *env, *next, *action, *share, *count;
    int rows, cols, stride;
    double alpha, gamma, threshold, delta, D, r_min, r_max, cost, low, high;
    ivec tail;
    vec env_sum; ivec n0, n2, moves;   /* tallies of the current block */
};
static const ivec full = {-1, -1, -1, -1, -1, -1, -1, -1};

static inline void wrap(double *row, int cols) { row[PAD - 1] = row[PAD + cols - 1]; row[PAD + cols] = row[PAD]; }

static void choose(Field &f, int r) {
    const vec third = all(f.low), two = all(f.high);
    for (int c = PAD; c < PAD + f.cols; c += W) {
        size_t i = (size_t)r * f.stride + c;
        vec n = get(f.env + i), qd = get(f.Q[2][0] + i), qc = get(f.Q[2][1] + i);
        ivec top = n >= two;
        if (__builtin_expect(any(~top), 0)) {
            ivec low = n < third;
            qd = PICK(top, qd, PICK(low, get(f.Q[0][0] + i), get(f.Q[1][0] + i)));
            qc = PICK(top, qc, PICK(low, get(f.Q[0][1] + i), get(f.Q[1][1] + i)));
        }
        put(f.action + i, PICK(qc > qd, all(1), all(0)));
    }
}

static void environment(Field &f, int r) {
    size_t here = (size_t)r * f.stride, down = (size_t)((r + 1) % f.rows) * f.stride;
    size_t up = (size_t)((r + f.rows - 1) % f.rows) * f.stride;
    const double *action = f.action, *env = f.env;
    const vec one = all(1), zero = all(0);
    for (int c = PAD; c < PAD + f.cols; c += W) {
        size_t i = here + c;
        vec a = get(action + i), n = get(env + i);
        put(f.count + i, get(f.count + i) + a);
        vec x = (a + getu(action + i + 1) + getu(action + i - 1)
                 + get(action + down + c) + get(action + up + c)) * all(0.2);
        put(f.share + i, (all(f.r_min) + all(f.r_max - f.r_min) * n) * all(f.cost) * x);
        vec m = n + all(f.delta) * (x - all(f.threshold));
        if (f.D > 0) {
            vec lap = all(-4.0) * n + getu(env + i + 1) + getu(env + i - 1)
                      + get(env + down + c) + get(env + up + c);
            m = m + all(f.D) * lap;
        }
        put(f.next + i, PICK(m > one, one, PICK(m < zero, zero, m)));
    }
    wrap(f.share + here, f.cols);
    if (f.D > 0) wrap(f.next + here, f.cols);
}

static void learn(Field &f, int r) {
    size_t here = (size_t)r * f.stride, down = (size_t)((r + 1) % f.rows) * f.stride;
    size_t up = (size_t)((r + f.rows - 1) % f.rows) * f.stride;
    const double *share = f.share;
    const vec third = all(f.low), two = all(f.high), zero = all(0);
    const vec keep = all(1.0 - f.alpha), alpha = all(f.alpha), gamma = all(f.gamma);
    for (int c = PAD; c < PAD + f.cols; c += W) {
        size_t i = here + c;
        vec a = get(f.action + i), n = get(f.env + i), m = get(f.next + i);
        ivec live = c + W > PAD + f.cols ? f.tail : full;
        vec gross = get(share + i) + getu(share + i + 1) + getu(share + i - 1)
                    + get(share + down + c) + get(share + up + c);
        vec reward = gross * all(0.2) - all(f.cost) * a;
        ivec top = n >= two, top2 = m >= two, coop = a > all(0.5);
        vec qd = get(f.Q[2][0] + i), qc = get(f.Q[2][1] + i);
        f.env_sum += PICK(live, m, zero);
        if (__builtin_expect(any(~(top & top2) & live), 0)) {
            ivec low = n < third, low2 = m < third, mid = ~top & ~low;
            vec d0 = get(f.Q[0][0] + i), c0 = get(f.Q[0][1] + i);
            vec d1 = get(f.Q[1][0] + i), c1 = get(f.Q[1][1] + i);
            vec nd = PICK(top2, qd, PICK(low2, d0, d1)), nc = PICK(top2, qc, PICK(low2, c0, c1));
            vec od = PICK(top, qd, PICK(low, d0, d1)), oc = PICK(top, qc, PICK(low, c0, c1));
            vec v = keep * PICK(coop, oc, od) + alpha * (reward + gamma * PICK(nc > nd, nc, nd));
            put(f.Q[2][0] + i, PICK(top & ~coop, v, qd)); put(f.Q[2][1] + i, PICK(top & coop, v, qc));
            put(f.Q[1][0] + i, PICK(mid & ~coop, v, d1)); put(f.Q[1][1] + i, PICK(mid & coop, v, c1));
            put(f.Q[0][0] + i, PICK(low & ~coop, v, d0)); put(f.Q[0][1] + i, PICK(low & coop, v, c0));
            f.n0 -= low2 & live; f.n2 -= top2 & live;
            f.moves -= ((top ^ top2) | (low ^ low2)) & live;
        } else {
            vec v = keep * PICK(coop, qc, qd) + alpha * (reward + gamma * PICK(qc > qd, qc, qd));
            put(f.Q[2][0] + i, PICK(coop, qd, v)); put(f.Q[2][1] + i, PICK(coop, v, qc));
            f.n2 -= live;
        }
    }
}

/* One synchronous round. The three stages follow each other down the rows, so that a row is
 * still cached when the next stage needs it. A stage starts on a row only after the previous
 * stage has finished with its neighbours, and env is replaced after the last row. */
static inline void sweep(Field &f, double epsilon, double log_stay) {
    const int R = f.rows;
    double at = epsilon > 0 ? floor(log(uniform_open0()) / log_stay) : INFINITY;
    for (int r = 0; r < R; r++) {
        choose(f, r);
        double *row = f.action + (size_t)r * f.stride + PAD;
        for (double first = (double)r * f.cols; at < first + f.cols;
             at += 1 + floor(log(uniform_open0()) / log_stay))
            row[(int)(at - first)] = (double)(draw() >> 63);
        wrap(row - PAD, f.cols);
        if (r >= 2) environment(f, r - 1);
        if (r >= 4) learn(f, r - 2);
    }
    environment(f, R - 1); environment(f, 0);
    learn(f, R - 2); learn(f, R - 1); learn(f, 0); learn(f, 1);
    double *swap = f.env; f.env = f.next; f.next = swap;
}

/* trace: per block mean cooperation, mean environment, share of agents in states 0 and 2, and
 * state changes per agent and round. patches: per block cooperative actions in 2 x 2 patches.
 * low, high: boundaries of the three observed states (1/3 and 2/3 in the model).
 * env_patches (may be null): 250 * mean environment of the patch at the end of the block. */
extern "C" void advance(double *q, double *env, double *action, int rows, int cols, int stride,
             double alpha, double gamma, double epsilon, double theta, double delta, double D,
             double r_min, double r_max, double cost, double low, double high, int64_t blocks, int block,
             double *trace, uint8_t *patches, uint8_t *env_patches) {
    const size_t size = (size_t)rows * stride;
    const int64_t sites = (int64_t)rows * cols;
    const double log_stay = epsilon > 0 ? log1p(-epsilon) : 0;
    double *work = (double *)aligned_alloc(64, 3 * size * 8);
    memset(work, 0, 3 * size * 8);
    Field f;
    for (int s = 0; s < 3; s++) for (int a = 0; a < 2; a++) f.Q[s][a] = q + (2 * s + a) * size;
    f.env = env; f.action = action; f.share = work; f.next = work + size; f.count = work + 2 * size;
    f.rows = rows; f.cols = cols; f.stride = stride; f.alpha = alpha; f.gamma = gamma;
    f.threshold = 1.0 / (1.0 + theta); f.delta = delta; f.D = D;
    f.r_min = r_min; f.r_max = r_max; f.cost = cost; f.low = low; f.high = high;
    for (int k = 0; k < W; k++) f.tail[k] = k < (cols % W ? cols % W : W) ? -1 : 0;
    for (int r = 0; r < rows; r++) wrap(env + (size_t)r * stride, cols);

    for (int64_t b = 0; b < blocks; b++) {
        memset(f.count, 0, size * 8);
        f.env_sum = all(0); f.n0 = f.n2 = f.moves = (ivec){0};
        for (int t = 0; t < block; t++) sweep(f, epsilon, log_stay);
        double total = 0, e = 0; int64_t s0 = 0, s2 = 0, mv = 0;
        for (int k = 0; k < W; k++) { e += f.env_sum[k]; s0 += f.n0[k]; s2 += f.n2[k]; mv += f.moves[k]; }
        for (int r = 0; r < rows; r += 2) for (int c = 0; c < cols; c += 2) {
            size_t i = (size_t)r * stride + PAD + c, j = i + stride;
            size_t k = b * (sites / 4) + (size_t)(r / 2) * (cols / 2) + c / 2;
            double p = f.count[i] + f.count[i + 1] + f.count[j] + f.count[j + 1];
            total += p;
            if (patches) {
                patches[k] = (uint8_t)p;
                if (env_patches) env_patches[k] = (uint8_t)(62.5 * (f.env[i] + f.env[i + 1] + f.env[j] + f.env[j + 1]) + 0.5);
            }
        }
        double all_rounds = (double)sites * block;
        trace[5 * b] = total / all_rounds; trace[5 * b + 1] = e / all_rounds;
        trace[5 * b + 2] = s0 / all_rounds; trace[5 * b + 3] = s2 / all_rounds;
        trace[5 * b + 4] = mv / all_rounds;
    }
    if (f.env != env) memcpy(env, f.env, size * 8);
    free(work);
}
