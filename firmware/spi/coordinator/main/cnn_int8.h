// Header-only INT8 CNN kernels, CHW layout, output-channel slicing.
// Same code runs on PC (verification) and on ESP32-S3 (Worker/Coordinator).
#ifndef CNN_INT8_H
#define CNN_INT8_H
#include <stdint.h>
#include <string.h>

static inline int8_t q_requant(int32_t acc, int32_t mult, int shift)
{
    int64_t v = (int64_t)acc * mult;
    v += (int64_t)1 << (shift - 1);
    v >>= shift;
    if (v < 0) v = 0;          // ReLU folded into the clamp
    if (v > 127) v = 127;
    return (int8_t)v;
}

// 3x3 conv, stride 1, zero padding 1, ReLU, then 2x2 max pool (stride 2).
// Slice form: w and b already point at THIS node's slice.
// in:  [cin][h][w]            (full input activation)
// w:   [nco][cin][3][3]       (this node's output channels only)
// b:   [nco] int32
// out: [nco][h/2][w/2]        (this node's channel slice, contiguous)
static void conv3x3_relu_pool_slice(const int8_t *in, int cin, int h, int wd,
                                    const int8_t *w, const int32_t *b,
                                    int32_t mult, int shift, int nco, int8_t *out)
{
    // Row-oriented: for each pair of conv rows (one pooled output row) accumulate in int32,
    // with borders handled by index ranges instead of per-pixel checks. Integer sums are
    // order-independent, so the result is bit-identical to the naive kernel.
    int oh = h / 2, ow = wd / 2;
    int32_t acc[2][128];
    for (int co = 0; co < nco; co++) {
        const int8_t *wc = w + (size_t)co * cin * 9;
        int8_t *oc = out + (size_t)co * oh * ow;
        for (int y = 0; y < oh; y++) {
            for (int r = 0; r < 2; r++)
                for (int x = 0; x < wd; x++) acc[r][x] = b[co];
            for (int ci = 0; ci < cin; ci++) {
                const int8_t *ic = in + (size_t)ci * h * wd;
                const int8_t *wk = wc + ci * 9;
                for (int r = 0; r < 2; r++) {
                    int32_t *a = acc[r];
                    for (int ky = 0; ky < 3; ky++) {
                        int iy = 2 * y + r + ky - 1;
                        if (iy < 0 || iy >= h) continue;
                        const int8_t *row = ic + (size_t)iy * wd;
                        int32_t w0 = wk[ky * 3], w1 = wk[ky * 3 + 1], w2 = wk[ky * 3 + 2];
                        a[0] += row[0] * w1 + row[1] * w2;
                        for (int x = 1; x < wd - 1; x++)
                            a[x] += row[x - 1] * w0 + row[x] * w1 + row[x + 1] * w2;
                        a[wd - 1] += row[wd - 2] * w0 + row[wd - 1] * w1;
                    }
                }
            }
            for (int x = 0; x < ow; x++) {
                int8_t v0 = q_requant(acc[0][2 * x], mult, shift), v1 = q_requant(acc[0][2 * x + 1], mult, shift);
                int8_t v2 = q_requant(acc[1][2 * x], mult, shift), v3 = q_requant(acc[1][2 * x + 1], mult, shift);
                int8_t m = v0 > v1 ? v0 : v1, n = v2 > v3 ? v2 : v3;
                oc[y * ow + x] = m > n ? m : n;
            }
        }
    }
}

// Absolute-index form (w: [cout_total][cin][3][3], b: [cout_total]); computes channels co0..co1-1.
static void conv3x3_relu_pool(const int8_t *in, int cin, int h, int wd,
                              const int8_t *w, const int32_t *b,
                              int32_t mult, int shift,
                              int co0, int co1, int8_t *out)
{
    conv3x3_relu_pool_slice(in, cin, h, wd, w + (size_t)co0 * cin * 9, b + co0,
                            mult, shift, co1 - co0, out);
}

// Global average pool: [c][h][w] -> [c], rounded integer mean.
static void global_avg_pool(const int8_t *in, int c, int h, int w, int8_t *out)
{
    int n = h * w;
    for (int ci = 0; ci < c; ci++) {
        int32_t s = 0;
        const int8_t *p = in + (size_t)ci * n;
        for (int i = 0; i < n; i++) s += p[i];
        out[ci] = (int8_t)((s + n / 2) / n);
    }
}

// Fully connected: logits[o] = bias[o] + sum_i w[o][i]*in[i]  (int32 logits, no ReLU)
static void fc_logits(const int8_t *in, int nin, const int8_t *w, const int32_t *b,
                      int nout, int32_t *logits)
{
    for (int o = 0; o < nout; o++) {
        int32_t acc = b[o];
        for (int i = 0; i < nin; i++) acc += (int32_t)in[i] * w[(size_t)o * nin + i];
        logits[o] = acc;
    }
}

#endif
