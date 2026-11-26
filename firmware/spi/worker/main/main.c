// Model-agnostic cluster Worker over SPI (SPI2 slave). Same compute code as the ESP-NOW Worker.
// Pins: 11 / 12 / 13 shared bus lines, 10 = chip select from the Coordinator, 15 = READY out.
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/spi_slave.h"
#include "driver/gpio.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_rom_sys.h"
#include "esp_err.h"
#include "spi_link.h"      // sets CL_CHUNK and includes cluster.h

#define PIN_MOSI  11
#define PIN_MISO  13
#define PIN_SCK   12
#define PIN_CS    10
#define PIN_READY 15

static cl_worker_t W;
static sl_worker_t L;

static int w_send(const uint8_t *buf, int n, void *ctx) { (void)ctx; return sl_worker_send(&L, buf, n); }
static int64_t w_now(void *ctx) { (void)ctx; return esp_timer_get_time(); }

void app_main(void)
{
    uint8_t *tx = heap_caps_malloc(SL_BUF, MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL);
    uint8_t *rx = heap_caps_malloc(SL_BUF, MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL);
    if (!tx || !rx) { printf("out of memory (SPI buffers)\n"); return; }
    memset(tx, 0, SL_BUF); memset(rx, 0, SL_BUF);

    gpio_config_t io = { .pin_bit_mask = 1ULL << PIN_READY, .mode = GPIO_MODE_OUTPUT };
    gpio_config(&io);
    gpio_set_level(PIN_READY, 0);

    spi_bus_config_t bus = { .mosi_io_num = PIN_MOSI, .miso_io_num = PIN_MISO, .sclk_io_num = PIN_SCK,
                             .quadwp_io_num = -1, .quadhd_io_num = -1, .max_transfer_sz = SL_BUF };
    spi_slave_interface_config_t slv = { .mode = 0, .spics_io_num = PIN_CS, .queue_size = 1, .flags = 0 };
    ESP_ERROR_CHECK(spi_slave_initialize(SPI2_HOST, &bus, &slv, SPI_DMA_CH_AUTO));
    gpio_set_pull_mode(PIN_CS, GPIO_PULLUP_ONLY);

    cl_worker_hal_t hal = { w_send, w_now, NULL };
    cl_worker_init(&W, hal);
    sl_worker_init(&L, &W);
    printf("spi cluster worker ready (frame %d B, buffer %d B)\n", SL_FRAME_MAX, SL_BUF);

    uint16_t last_out = 0;
    int have_last = 0;
    for (;;) {
        if (!L.staged) sl_worker_stage(&L, tx);
        spi_slave_transaction_t t = { .length = SL_BUF * 8, .tx_buffer = tx, .rx_buffer = rx };
        ESP_ERROR_CHECK(spi_slave_queue_trans(SPI2_HOST, &t, portMAX_DELAY));
        esp_rom_delay_us(20);                       // let the driver arm the DMA before the Coordinator sees READY
        gpio_set_level(PIN_READY, 1);
        spi_slave_transaction_t *r;
        ESP_ERROR_CHECK(spi_slave_get_trans_result(SPI2_HOST, &r, portMAX_DELAY));
        gpio_set_level(PIN_READY, 0);
        sl_worker_done(&L, rx, (int)(r->trans_len / 8));

        if (W.out_valid && (!have_last || W.out_id != last_out)) {
            last_out = W.out_id; have_last = 1;
            printf("layer computed: %u us, out %d B | model memory held %d B | exch %u peek %u empty %u badhdr %u badsum %u\n",
                   (unsigned)W.last_compute_us, W.out_len, cl_worker_mem(&W),
                   (unsigned)L.xchgs, (unsigned)L.peeks, (unsigned)L.empty, (unsigned)L.bad_hdr, (unsigned)L.bad_sum);
        }
    }
}
