// Model-agnostic cluster Worker (ESP-NOW). It stores whatever the Coordinator sends and computes its slice.
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "nvs_flash.h"
#include "esp_netif.h"
#include "esp_event.h"
#include "esp_wifi.h"
#include "esp_mac.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_rom_sys.h"
#include "cluster.h"

#define MAXP 1470
typedef struct { uint8_t mac[6]; int len; uint8_t data[MAXP]; } pkt_t;

static QueueHandle_t q;
static SemaphoreHandle_t txsem;
static volatile uint32_t rx_total, q_drop, mac_fail;
static uint8_t reply_mac[6];
static cl_worker_t W;

static void on_recv(const esp_now_recv_info_t *info, const uint8_t *data, int len)
{
    static pkt_t p;
    rx_total++;
    if (len < CL_HDR || len > MAXP) return;
    memcpy(p.mac, info->src_addr, 6);
    p.len = len;
    memcpy(p.data, data, len);
    if (xQueueSend(q, &p, 0) != pdTRUE) q_drop++;
}

static void on_sent(const esp_now_send_info_t *info, esp_now_send_status_t status)
{
    (void)info;
    if (status != ESP_NOW_SEND_SUCCESS) mac_fail++;
    xSemaphoreGive(txsem);
}

static void ensure_peer(const uint8_t *mac)
{
    if (esp_now_is_peer_exist(mac)) return;
    esp_now_peer_info_t peer = {0};
    memcpy(peer.peer_addr, mac, 6);
    peer.channel = 0;
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    esp_now_rate_config_t rc = { .phymode = WIFI_PHY_MODE_HT20, .rate = WIFI_PHY_RATE_MCS7_LGI };
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(mac, &rc));
}

static int w_send(const uint8_t *buf, int n, void *ctx)
{
    (void)ctx;
    xSemaphoreTake(txsem, 0);
    for (int t = 0; t < 2000; t++) {
        esp_err_t r = esp_now_send(reply_mac, buf, n);
        if (r == ESP_OK) { xSemaphoreTake(txsem, pdMS_TO_TICKS(50)); return 0; }
        if (r != ESP_ERR_ESPNOW_NO_MEM) return -1;
        esp_rom_delay_us(100);
    }
    return -1;
}

static int64_t w_now(void *ctx) { (void)ctx; return esp_timer_get_time(); }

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

    q = xQueueCreate(32, sizeof(pkt_t));
    txsem = xSemaphoreCreateBinary();
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_send_cb(on_sent));
    ESP_ERROR_CHECK(esp_now_register_recv_cb(on_recv));

    cl_worker_hal_t hal = { w_send, w_now, NULL };
    cl_worker_init(&W, hal);

    uint8_t me[6];
    esp_read_mac(me, ESP_MAC_WIFI_STA);
    printf("cluster worker ready, MAC %02x:%02x:%02x:%02x:%02x:%02x\n", me[0], me[1], me[2], me[3], me[4], me[5]);

    static pkt_t p;
    uint16_t last_out = 0;
    int have_last = 0;
    for (;;) {
        if (xQueueReceive(q, &p, portMAX_DELAY) != pdTRUE) continue;
        memcpy(reply_mac, p.mac, 6);
        ensure_peer(p.mac);
        cl_worker_handle(&W, p.data, p.len);
        if (W.out_valid && (!have_last || W.out_id != last_out)) {
            last_out = W.out_id; have_last = 1;
            printf("layer computed: %u us, out %d B | model memory held %d B | rx %u q_drop %u mac_fail %u\n",
                   (unsigned)W.last_compute_us, W.out_len, cl_worker_mem(&W),
                   (unsigned)rx_total, (unsigned)q_drop, (unsigned)mac_fail);
        }
    }
}
