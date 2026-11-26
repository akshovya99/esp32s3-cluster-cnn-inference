// Cluster Coordinator (ESP-NOW): single-node baseline, then 1/2/3-Worker sharded inference.
// Select the model by changing MODEL_SEL ('A' or 'B'); Workers need no change.
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "nvs_flash.h"
#include "esp_netif.h"
#include "esp_event.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_rom_sys.h"
#include "cluster.h"

#define MODEL_SEL 'B'
#define REPS 10          // inferences per Worker count (cycling through the golden images)

#if MODEL_SEL == 'B'
#include "model_B.h"
#define MP(x) MB_##x
#define MAXACT 24576
#else
#include "model_A.h"
#define MP(x) MA_##x
#define MAXACT 24576
#endif

static const uint8_t MACS[3][6] = {
    {0x28, 0x84, 0x85, 0x86, 0x81, 0xe4},
    {0x7c, 0x4f, 0xad, 0x17, 0x9c, 0xac},
    {0x84, 0xc7, 0xbb, 0x57, 0x40, 0xa0},
};

static const cl_model_t MODEL = {
    .ch = { MP(COUT1), MP(COUT2), MP(COUT3) },
    .cin = { MP(CIN1), MP(CIN2), MP(CIN3) },
    .W = { MP(W1), MP(W2), MP(W3) },
    .B = { MP(B1), MP(B2), MP(B3) },
    .mult = { MP(MULT1), MP(MULT2), MP(MULT3) },
    .shift = { MP(SHIFT1), MP(SHIFT2), MP(SHIFT3) },
    .fcw = MP(FCW), .fcb = MP(FCB), .nclass = MP(NCLASS),
};

static SemaphoreHandle_t sem, txsem;
static volatile uint32_t mac_fail;
static cl_coord_t C;

static void on_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len)
{
    int w = -1;
    for (int i = 0; i < 3; i++) if (memcmp(info->src_addr, MACS[i], 6) == 0) w = i;
    if (w < 0) return;
    cl_coord_on_packet(&C, w, data, len);
}

static void on_sent(const esp_now_send_info_t *info, esp_now_send_status_t status)
{
    (void)info;
    if (status != ESP_NOW_SEND_SUCCESS) mac_fail++;
    xSemaphoreGive(txsem);
}

static int c_send(int w, const uint8_t *buf, int n, void *ctx)
{
    (void)ctx;
    xSemaphoreTake(txsem, 0);
    for (int t = 0; t < 20000; t++) {
        esp_err_t r = esp_now_send(MACS[w], buf, n);
        if (r == ESP_OK) { xSemaphoreTake(txsem, pdMS_TO_TICKS(50)); return 0; }
        if (r != ESP_ERR_ESPNOW_NO_MEM) return -1;
        esp_rom_delay_us(100);
    }
    return -1;
}
static int64_t c_now(void *ctx) { (void)ctx; return esp_timer_get_time(); }
static int c_wait(int ms, void *ctx)
{
    (void)ctx;
    TickType_t t = pdMS_TO_TICKS(ms);
    if (t < 1) t = 1;
    return xSemaphoreTake(sem, t) == pdTRUE;
}
static void c_drain(void *ctx) { (void)ctx; while (xSemaphoreTake(sem, 0) == pdTRUE) {} }
static void c_signal(void *ctx) { (void)ctx; xSemaphoreGive(sem); }

static int8_t *bufA, *bufB;

void app_main(void)
{
    esp_err_t r = nvs_flash_init();
    if (r == ESP_ERR_NVS_NO_FREE_PAGES || r == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ESP_ERROR_CHECK(nvs_flash_init());
    }
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_channel(1, WIFI_SECOND_CHAN_NONE));

    sem = xSemaphoreCreateBinary();
    txsem = xSemaphoreCreateBinary();
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_send_cb(on_sent));
    ESP_ERROR_CHECK(esp_now_register_recv_cb(on_recv));
    for (int w = 0; w < 3; w++) {
        esp_now_peer_info_t peer = {0};
        memcpy(peer.peer_addr, MACS[w], 6);
        peer.channel = 0;
        peer.ifidx = WIFI_IF_STA;
        peer.encrypt = false;
        ESP_ERROR_CHECK(esp_now_add_peer(&peer));
        esp_now_rate_config_t rc = { .phymode = WIFI_PHY_MODE_HT20, .rate = WIFI_PHY_RATE_MCS7_LGI };
        ESP_ERROR_CHECK(esp_now_set_peer_rate_config(MACS[w], &rc));
    }
    cl_coord_hal_t hal = { c_send, c_now, c_wait, c_drain, c_signal, NULL };
    if (cl_coord_init(&C, hal) != 0) { printf("out of memory (result buffers)\n"); return; }
    bufA = (int8_t *)malloc(MAXACT);
    bufB = (int8_t *)malloc(MAXACT);
    int8_t *bufL1 = (int8_t *)malloc(MAXACT), *bufL2 = (int8_t *)malloc(MAXACT);
    if (!bufA || !bufB || !bufL1 || !bufL2) { printf("out of memory (activation buffers)\n"); return; }

    const int ngold = MP(NGOLD);
    printf("cluster inference, model %c: channels %d/%d/%d, %d golden images, %d inferences per run\n",
           MODEL_SEL, MODEL.ch[0], MODEL.ch[1], MODEL.ch[2], ngold, REPS);
    printf("free heap %u B\n", (unsigned)esp_get_free_heap_size());
    vTaskDelay(pdMS_TO_TICKS(1000));

    // ---- single-node baseline (also checks our C kernels against the Python golden logits)
    {
        int mism = 0, correct = 0;
        int64_t tot = 0, mx = 0;
        for (int i = 0; i < ngold; i++) {
            int32_t lg[38]; int64_t us;
            cl_infer_local(&MODEL, MP(GOLD_IMG) + (size_t)i * 12288, lg, bufL1, bufL2, c_now, NULL, &us);
            if (memcmp(lg, MP(GOLD_LOGITS) + (size_t)i * 38, sizeof lg)) mism++;
            int am = 0; for (int k = 1; k < 38; k++) if (lg[k] > lg[am]) am = k;
            if (am == MP(GOLD_LABEL)[i]) correct++;
            tot += us; if (us > mx) mx = us;
        }
        printf("single node (this board, no radio): golden mismatches %d/%d | correct class %d/%d | avg %lld us, max %lld us\n",
               mism, ngold, correct, ngold, (long long)(tot / ngold), (long long)mx);
    }

    // ---- cluster
    for (int nw = 1; nw <= 3; nw++) {
        int64_t t0 = esp_timer_get_time();
        int rc = cl_setup(&C, &MODEL, nw);
        int64_t setup_us = esp_timer_get_time() - t0;
        if (rc) { printf("%d worker(s): SETUP FAILED (%d)\n", nw, rc); continue; }
        int ok = 0, fail = 0, mism = 0;
        int64_t tot = 0, send = 0, comp = 0, fetch = 0, mx = 0;
        uint32_t retx0 = C.retx, cs0 = C.csfail, f0 = C.frames, mf0 = mac_fail;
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
        printf("    frames %u, resent chunks %u, checksum retries %u, link-level send failures %u\n",
               (unsigned)(C.frames - f0), (unsigned)(C.retx - retx0), (unsigned)(C.csfail - cs0), (unsigned)(mac_fail - mf0));
    }
    printf("done\n");
}
