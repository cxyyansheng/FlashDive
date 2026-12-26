/* Image registration for a point already supplied by the VLM. No class, color or size priors. */
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>

enum { WIDTH = 80, VIEW = 256, LAST = VIEW - WIDTH };

static int clip(int n, int lo, int hi) {
    return n < lo ? lo : n > hi ? hi : n;
}

static unsigned char luma(const unsigned char *v) {
    return (v[0] + 2 * v[1] + v[2]) / 4;
}

static int difference(const uint8_t *p, const uint8_t *q, int stride, int limit) {
    int err = 0;
    for (int y = 0; y < WIDTH; y += stride) {
        for (int x = 0; x < WIDTH; x += stride) {
            err += abs((int)p[y * WIDTH + x] - (int)q[y * VIEW + x]);
        }
        if (err > limit) break;
    }
    return err;
}

/* Input is one full 1000-square BGRX frame and a newer VIEW-square BGRX crop centered on the model point.
   Return a relative displacement only if the patch is informative and its best match is distinct. */
int displacement(const uint8_t *previous, const uint8_t *crop, int x, int y, int *result, double *scores) {
    if (!previous || !crop || !result || !scores || x <= 0 || x >= 1000 || y <= 0 || y >= 1000) return 0;
    const int l = clip(x - WIDTH / 2, 0, 1000 - WIDTH);
    const int t = clip(y - WIDTH / 2, 0, 1000 - WIDTH);
    const int u = clip(x - VIEW / 2, 0, 1000 - VIEW);
    const int v = clip(y - VIEW / 2, 0, 1000 - VIEW);
    uint8_t patch[WIDTH * WIDTH], next[VIEW * VIEW];
    int sum = 0;
    for (int i = 0; i < WIDTH; ++i) {
        for (int j = 0; j < WIDTH; ++j) {
            const uint8_t a = luma(previous + 4 * ((i + t) * 1000 + l + j));
            patch[i * WIDTH + j] = a;
            sum += a;
        }
    }
    int mean = sum / (WIDTH * WIDTH), reference = 0;
    for (int i = 0; i < WIDTH * WIDTH; ++i) reference += abs((int)patch[i] - mean);
    if (reference < 3 * WIDTH * WIDTH) return 0;
    for (int i = 0; i < VIEW * VIEW; ++i) next[i] = luma(crop + 4 * i);
    enum { STEP = 4, DIM = LAST / STEP + 1 };
    int best = INT_MAX, bx = 0, by = 0;
    int coarse[DIM * DIM];
    for (int i = 0; i <= LAST; i += STEP) {
        for (int j = 0; j <= LAST; j += STEP) {
            int cost = difference(patch, next + i * VIEW + j, STEP, reference / 16) * 16;
            coarse[(i / STEP) * DIM + j / STEP] = cost;
            if (cost < best) {
                best = cost;
                bx = j;
                by = i;
            }
        }
    }
    int other = INT_MAX;
    for (int i = 0; i <= LAST; i += STEP) {
        for (int j = 0; j <= LAST; j += STEP) {
            if (abs(i - by) <= 12 && abs(j - bx) <= 12) continue;
            int cost = coarse[(i / STEP) * DIM + j / STEP];
            if (cost < other) other = cost;
        }
    }
    int rx = bx, ry = by;
    best = INT_MAX;
    for (int i = clip(by - 4, 0, LAST); i <= clip(by + 4, 0, LAST); ++i) {
        for (int j = clip(bx - 4, 0, LAST); j <= clip(bx + 4, 0, LAST); ++j) {
            int cost = difference(patch, next + i * VIEW + j, 1, best);
            if (cost < best) {
                best = cost;
                rx = j;
                ry = i;
            }
        }
    }
    scores[0] = 1.0 - (double)best / reference;
    scores[1] = (double)(other - best) / reference;
    result[0] = rx + u - l;
    result[1] = ry + v - t;
    return scores[0] >= 0.65 && scores[1] >= 0.11;
}
