// Raspberry Pi baseline: same INT8 model, same kernels, same golden images as the ESP32 cluster.
// Build:  gcc -O2 -DMODEL_B -o bench_B pi_bench.c      (use -DMODEL_A for model A)
// Usage:  ./bench_A [reps]        latency test with golden check (default 200)
//         ./bench_A -t SECONDS    run inferences back to back for SECONDS (for the power meter), print the count
// Needs model_A.h / model_B.h, cluster.h and cnn_int8.h in the same folder.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "cluster.h"
#ifdef MODEL_B
#include "model_B.h"
#define MP(x) MB_##x
#define NAME "B"
#else
#include "model_A.h"
#define MP(x) MA_##x
#define NAME "A"
#endif

static const cl_model_t MODEL = {
    .ch = { MP(COUT1), MP(COUT2), MP(COUT3) }, .cin = { MP(CIN1), MP(CIN2), MP(CIN3) },
    .W = { MP(W1), MP(W2), MP(W3) }, .B = { MP(B1), MP(B2), MP(B3) },
    .mult = { MP(MULT1), MP(MULT2), MP(MULT3) }, .shift = { MP(SHIFT1), MP(SHIFT2), MP(SHIFT3) },
    .fcw = MP(FCW), .fcb = MP(FCB), .nclass = MP(NCLASS),
};

static int64_t now_us(void *ctx)
{
    (void)ctx;
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000;
}

int main(int argc, char **argv)
{
    int8_t *a = malloc(24576), *b = malloc(24576);
    if (argc > 2 && !strcmp(argv[1], "-t")) {          // timed run for the power meter
        double secs = atof(argv[2]); long n = 0; int mm = 0;
        int64_t t0 = now_us(NULL), tlast = t0;
        while (now_us(NULL) - t0 < (int64_t)(secs * 1e6)) {
            int g = n % MP(NGOLD); int32_t lg[38]; int64_t us;
            cl_infer_local(&MODEL, MP(GOLD_IMG) + (size_t)g * 12288, lg, a, b, now_us, NULL, &us);
            if (memcmp(lg, MP(GOLD_LOGITS) + (size_t)g * 38, sizeof lg)) mm++;
            n++;
            if (now_us(NULL) - tlast > 60000000) { tlast = now_us(NULL); fprintf(stderr, "  %.0f s, %ld inferences\n", (tlast - t0) / 1e6, n); }
        }
        double el = (now_us(NULL) - t0) / 1e6;
        printf("Raspberry Pi, model %s, timed run: %ld inferences in %.2f s (%.3f ms each), golden mismatches %d\n", NAME, n, el, el * 1000 / n, mm);
        return mm != 0;
    }
    int reps = argc > 1 ? atoi(argv[1]) : 200;
    int mism = 0, correct = 0;
    int64_t tot = 0, mn = 1 << 30, mx = 0;
    for (int i = 0; i < reps; i++) {
        int g = i % MP(NGOLD);
        int32_t lg[38]; int64_t us;
        cl_infer_local(&MODEL, MP(GOLD_IMG) + (size_t)g * 12288, lg, a, b, now_us, NULL, &us);
        if (memcmp(lg, MP(GOLD_LOGITS) + (size_t)g * 38, sizeof lg)) mism++;
        int am = 0; for (int k = 1; k < 38; k++) if (lg[k] > lg[am]) am = k;
        if (am == MP(GOLD_LABEL)[g]) correct++;
        tot += us; if (us < mn) mn = us; if (us > mx) mx = us;
    }
    printf("Raspberry Pi, model %s, %d inferences: golden mismatches %d | correct %d/%d | avg %lld us, min %lld, max %lld\n",
           NAME, reps, mism, correct, reps, (long long)(tot / reps), (long long)mn, (long long)mx);
    return mism != 0;
}
