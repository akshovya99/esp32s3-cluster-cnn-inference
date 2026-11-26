// Cluster Coordinator over SPI (SPI2 master): single-node baseline, then sharded inference with NW_FIRST..NW_LAST Workers.
// Select the model by changing MODEL_SEL ('A' or 'B'); Workers need no change.
// Pins: 11 / 12 / 13 shared bus lines; CS 4 / 5 / 6 and READY 15 / 16 / 17 for Workers 1 / 2 / 3.
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "driver/spi_master.h"
#include "driver/gpio.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_rom_sys.h"
#include "esp_err.h"
#include "spi_link.h"      // sets CL_CHUNK and includes cluster.h

#define MODEL_SEL 'B'
#define REPS      10          // inferences per Worker count (cycling through the golden images)
#define NW_FIRST  1
#define NW_LAST   3
#define CLK_HZ    20000000    // 20 MHz: passed with 3 Workers (10 MHz also passes)

// Power measurement mode: 1 = run timed phases for a USB power meter instead of the normal test.
#define POWER_TEST 1
#define PHASE_S    600         // seconds per measured phase
#define GAP_S      30         // pause between phases (read / note the meter)

#define PIN_MOSI  11
#define PIN_MISO  13
#define PIN_SCK   12

#if MODEL_SEL == 'B'
#include "model_B.h"
#define MP(x) MB_##x
#define MAXACT 24576
#else
#include "model_A.h"
#define MP(x) MA_##x
#define MAXACT 24576
#endif

static const int CS_PINS[3]  = {4, 5, 6};
static const int RDY_PINS[3] = {15, 16, 17};

static const cl_model_t MODEL = {
    .ch = { MP(COUT1), MP(COUT2), MP(COUT3) },
    .cin = { MP(CIN1), MP(CIN2), MP(CIN3) },
    .W = { MP(W1), MP(W2), MP(W3) },
    .B = { MP(B1), MP(B2), MP(B3) },
    .mult = { MP(MULT1), MP(MULT2), MP(MULT3) },
    .shift = { MP(SHIFT1), MP(SHIFT2), MP(SHIFT3) },
    .fcw = MP(FCW), .fcb = MP(FCB), .nclass = MP(NCLASS),
};

static spi_device_handle_t dev[3];
static SemaphoreHandle_t sem;
static cl_coord_t C;
static sl_master_t M;
static int g_nw = 1;

static int64_t c_now(void *ctx) { (void)ctx; return esp_timer_get_time(); }

// ---- SPI bus HAL for the link layer
static int x_xfer(int w, const uint8_t *tx, uint8_t *rx, int n, void *ctx)
{
    (void)ctx;
    spi_transaction_t t = { .length = (size_t)n * 8, .tx_buffer = tx, .rx_buffer = rx };
    return spi_device_polling_transmit(dev[w], &t);
}
static int x_ready_get(int w, void *ctx) { (void)ctx; return gpio_get_level(RDY_PINS[w]); }
static int x_ready_wait(int w, int level, int timeout_us, void *ctx)
{
    (void)ctx;
    int64_t start = esp_timer_get_time(), end = start + timeout_us;
    while (gpio_get_level(RDY_PINS[w]) != level) {
        int64_t now = esp_timer_get_time();
        if (now > end) return 0;
        if (now - start > 1500) vTaskDelay(1);      // long waits: yield (tick is 1 ms)
    }
    return 1;
}

// ---- cluster.h HAL
static int c_send(int w, const uint8_t *buf, int n, void *ctx) { (void)ctx; return sl_exchange(&M, w, buf, n, M.send_wait_us); }
static int c_wait(int ms, void *ctx)
{
    (void)ctx;
    int64_t start = esp_timer_get_time(), end = start + (int64_t)ms * 1000;
    for (;;) {
        if (xSemaphoreTake(sem, 0) == pdTRUE) return 1;
        if (sl_poll(&M, g_nw) > 0) continue;
        int64_t now = esp_timer_get_time();
        if (now >= end) return 0;
        if (now - start > 1500) vTaskDelay(1);      // spin briefly for low latency, then sleep a tick
    }
}
static void c_drain(void *ctx) { (void)ctx; while (xSemaphoreTake(sem, 0) == pdTRUE) {} }
static void c_signal(void *ctx) { (void)ctx; xSemaphoreGive(sem); }

static int8_t *bufA, *bufB;

static void __attribute__((noinline)) single_one(int g, int32_t *lg, int8_t *b1, int8_t *b2, int64_t *us)
{
    cl_infer_local(&MODEL, MP(GOLD_IMG) + (size_t)g * 12288, lg, b1, b2, c_now, NULL, us);
}

void app_main(void)
{
    for (int w = 0; w < 3; w++) {
        gpio_config_t g = { .pin_bit_mask = 1ULL << RDY_PINS[w], .mode = GPIO_MODE_INPUT, .pull_down_en = GPIO_PULLDOWN_ENABLE };
        gpio_config(&g);
    }
    spi_bus_config_t bus = { .mosi_io_num = PIN_MOSI, .miso_io_num = PIN_MISO, .sclk_io_num = PIN_SCK,
                             .quadwp_io_num = -1, .quadhd_io_num = -1, .max_transfer_sz = SL_BUF };
    ESP_ERROR_CHECK(spi_bus_initialize(SPI2_HOST, &bus, SPI_DMA_CH_AUTO));
    for (int w = 0; w < 3; w++) {
        spi_device_interface_config_t d = { .clock_speed_hz = CLK_HZ, .mode = 0, .spics_io_num = CS_PINS[w], .queue_size = 1 };
        ESP_ERROR_CHECK(spi_bus_add_device(SPI2_HOST, &d, &dev[w]));
    }

    uint8_t *mtx = heap_caps_malloc(SL_BUF, MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL);
    uint8_t *mrx = heap_caps_malloc(SL_BUF, MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL);
    if (!mtx || !mrx) { printf("out of memory (SPI buffers)\n"); return; }
    sem = xSemaphoreCreateBinary();
    cl_coord_hal_t hal = { c_send, c_now, c_wait, c_drain, c_signal, NULL };
    if (cl_coord_init(&C, hal) != 0) { printf("out of memory (result buffers)\n"); return; }
    sl_master_hal_t bh = { x_xfer, x_ready_get, x_ready_wait, NULL };
    sl_master_init(&M, bh, &C, mtx, mrx);

    bufA = (int8_t *)malloc(MAXACT);
    bufB = (int8_t *)malloc(MAXACT);
    int8_t *bufL1 = (int8_t *)malloc(MAXACT), *bufL2 = (int8_t *)malloc(MAXACT);
    if (!bufA || !bufB || !bufL1 || !bufL2) { printf("out of memory (activation buffers)\n"); return; }

    const int ngold = MP(NGOLD);
    printf("SPI cluster inference, model %c at %d Hz: channels %d/%d/%d, %d golden images, %d inferences per run\n",
           MODEL_SEL, CLK_HZ, MODEL.ch[0], MODEL.ch[1], MODEL.ch[2], ngold, REPS);
    printf("READY idle levels W1 W2 W3: %d %d %d | free heap %u B\n", gpio_get_level(RDY_PINS[0]), gpio_get_level(RDY_PINS[1]),
           gpio_get_level(RDY_PINS[2]), (unsigned)esp_get_free_heap_size());
    vTaskDelay(pdMS_TO_TICKS(1000));


#if POWER_TEST
    // ---- power measurement: all boards stay powered; each phase runs continuously for PHASE_S seconds.
    // Note the meter's accumulated mWh at every "START" and "END" line below.
    {
        int32_t lg[38];
        int64_t n_done;
        for (int ph = 0; ph <= NW_LAST + 1; ph++) {          // 0 = idle, 1 = single node, 2.. = cluster with nw = ph-1 Workers
            for (int s2 = GAP_S; s2 > 0; s2--) { if (s2 % 5 == 0) printf("  next phase starts in %d s\n", s2); vTaskDelay(pdMS_TO_TICKS(1000)); }
            int nw = ph - 1;
            if (nw >= 1) {
                g_nw = nw;
                if (cl_setup(&C, &MODEL, nw)) { printf("phase %d: SETUP FAILED\n", ph); continue; }
            }
            const char *name = ph == 0 ? "IDLE" : (ph == 1 ? "SINGLE" : "CLUSTER");
            n_done = 0;
            int bad = 0;
            int64_t t0 = esp_timer_get_time(), end = t0 + (int64_t)PHASE_S * 1000000;
            printf("POWER phase=%s workers=%d START (read meter now)\n", name, nw >= 1 ? nw : 0);
            while (esp_timer_get_time() < end) {
                if (ph == 0) { vTaskDelay(pdMS_TO_TICKS(100)); continue; }
                int g = (int)(n_done % ngold);
                if (ph == 1) {
                    int64_t us;
                    single_one(g, lg, bufL1, bufL2, &us); if (n_done % 20 == 0) printf("single inf %lld us\n", (long long)us);
                    if (n_done % 5 == 0) printf("single inf %lld us\n", (long long)us);
                    vTaskDelay(1);
                } else {
                    cl_stats_t st;
                    if (cl_infer(&C, &MODEL, nw, MP(GOLD_IMG) + (size_t)g * 12288, lg, &st, bufA, bufB)) { bad++; continue; }
                }
                if (memcmp(lg, MP(GOLD_LOGITS) + (size_t)g * 38, sizeof lg)) bad++;
                n_done++;
            }
            int64_t el = esp_timer_get_time() - t0;
            printf("POWER phase=%s workers=%d END (read meter now) | elapsed %lld ms | inferences %lld | errors %d\n",
                   name, nw >= 1 ? nw : 0, (long long)(el / 1000), (long long)n_done, bad);
        }
        printf("POWER test done\n");
        return;
    }
#endif

    // ---- single-node baseline (also checks our C kernels against the Python golden logits)
    {
        int mism = 0, correct = 0;
        int64_t tot = 0, mx = 0;
        for (int i = 0; i < ngold; i++) {
            int32_t lg[38]; int64_t us;
            single_one(i, lg, bufL1, bufL2, &us);
            if (memcmp(lg, MP(GOLD_LOGITS) + (size_t)i * 38, sizeof lg)) mism++;
            int am = 0; for (int k = 1; k < 38; k++) if (lg[k] > lg[am]) am = k;
            if (am == MP(GOLD_LABEL)[i]) correct++;
            tot += us; if (us > mx) mx = us;
        }
        printf("single node (this board): golden mismatches %d/%d | correct class %d/%d | avg %lld us, max %lld us\n",
               mism, ngold, correct, ngold, (long long)(tot / ngold), (long long)mx);
    }

    // ---- cluster
    for (int nw = NW_FIRST; nw <= NW_LAST; nw++) {
        g_nw = nw;
        int64_t t0 = esp_timer_get_time();
        int rc = cl_setup(&C, &MODEL, nw);
        int64_t setup_us = esp_timer_get_time() - t0;
        if (rc) { printf("%d worker(s): SETUP FAILED (%d)\n", nw, rc); continue; }
        int ok = 0, fail = 0, mism = 0;
        int64_t tot = 0, send = 0, comp = 0, fetch = 0, mx = 0;
        uint32_t retx0 = C.retx, cs0 = C.csfail, f0 = C.frames;
        uint32_t px0 = M.peeks, xc0 = M.xchgs, bh0 = M.bad_hdr, bs0 = M.bad_sum, to0 = M.timeouts;
        for (int i = 0; i < REPS; i++) {
            int g = i % ngold;
            int32_t lg[38];
            cl_stats_t st;
            int res = cl_infer(&C, &MODEL, nw, MP(GOLD_IMG) + (size_t)g * 12288, lg, &st, bufA, bufB);
            if (res) { fail++; continue; }
            ok++;
            if (memcmp(lg, MP(GOLD_LOGITS) + (size_t)g * 38, sizeof lg)) mism++;
            tot += st.total_us; send += st.send_us; comp += st.compute_us; fetch += st.fetch_us;
            if (st.total_us > mx) mx = st.total_us;
        }
        printf("%d worker(s): setup %lld ms | ok %d fail %d golden mismatches %d | avg %lld us (send %lld, compute %lld, fetch %lld), max %lld us\n",
               nw, (long long)(setup_us / 1000), ok, fail, mism,
               ok ? (long long)(tot / ok) : 0, ok ? (long long)(send / ok) : 0, ok ? (long long)(comp / ok) : 0,
               ok ? (long long)(fetch / ok) : 0, (long long)mx);
        printf("    frames %u, resent chunks %u, checksum retries %u | SPI peeks %u, exchanges %u, bad headers %u, bad checksums %u, timeouts %u\n",
               (unsigned)(C.frames - f0), (unsigned)(C.retx - retx0), (unsigned)(C.csfail - cs0),
               (unsigned)(M.peeks - px0), (unsigned)(M.xchgs - xc0), (unsigned)(M.bad_hdr - bh0), (unsigned)(M.bad_sum - bs0),
               (unsigned)(M.timeouts - to0));
    }
    printf("done\n");
}

