// SPI link layer for the cluster protocol (header-only, hardware independent).
// It moves the same frames that cluster.h moved over ESP-NOW, so cluster.h is unchanged.
//
// Why this design (lessons from the SPI debugging):
//  * The Worker has NO alternating "receive phase / reply phase" state. Every transaction is treated the
//    same way from what it contains, so a glitch cannot leave a Worker permanently out of step.
//  * Every transaction carries a header with a magic byte, a length and checks, so a damaged one is
//    dropped and the reliability layer in cluster.h retransmits.
//
// One exchange with a Worker (Coordinator side):
//   1. PEEK:  clock 8 bytes. The Worker answers with the header of the frame it has staged (length, checks).
//             A transaction of 8 bytes or fewer is a peek: the Worker keeps its staged frame.
//   2. FULL:  clock 8 + max(our frame, its frame) bytes. Both sides send a frame at the same time.
//             A longer transaction consumes the Worker's staged frame.
//   Empty (0-byte) transactions, e.g. chip-select glitches, are ignored by the Worker.
//   The Worker raises READY while a transaction is queued and drops it when the transaction ends.
#ifndef SPI_LINK_H
#define SPI_LINK_H
#include <stdint.h>
#include <string.h>
#ifndef CL_CHUNK
#define CL_CHUNK 4096      // payload bytes per frame; Coordinator and Workers must use the same value
#endif
#include "cluster.h"

#define SL_HDR        8
#define SL_FRAME_MAX  (CL_HDR + CL_CHUNK)
#define SL_BUF        ((SL_HDR + SL_FRAME_MAX + 3) & ~3)
#define SL_MAGIC_M    0x3C      // Coordinator -> Worker
#define SL_MAGIC_W    0xC3      // Worker -> Coordinator
#define SL_RING       3

static inline uint32_t sl_sum(const uint8_t *p, int n)
{
    uint32_t s = 0x1234567u;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t w; memcpy(&w, p + i, 4);
        s = ((s << 5) | (s >> 27)) ^ w;
        s += 0x9E3779B9u;
    }
    for (; i < n; i++) s = ((s << 5) | (s >> 27)) ^ p[i];
    return s;
}

static inline void sl_put_hdr(uint8_t *b, uint8_t magic, uint16_t len, uint32_t fsum)
{
    b[0] = magic; b[1] = (uint8_t)len; b[2] = (uint8_t)(len >> 8);
    b[3] = (uint8_t)(magic ^ b[1] ^ b[2] ^ 0x5A);
    memcpy(b + 4, &fsum, 4);
}

static inline int sl_get_hdr(const uint8_t *b, uint8_t magic, uint16_t *len, uint32_t *fsum)
{
    if (b[0] != magic) return 0;
    if (b[3] != (uint8_t)(magic ^ b[1] ^ b[2] ^ 0x5A)) return 0;
    uint16_t l = (uint16_t)(b[1] | (b[2] << 8));
    if (l > SL_FRAME_MAX) return 0;
    *len = l;
    memcpy(fsum, b + 4, 4);
    return 1;
}

// ============================================================================ Worker side
typedef struct {
    cl_worker_t *W;
    uint8_t ring[SL_RING][SL_FRAME_MAX]; int ring_len[SL_RING]; int rh, rn;
    int staged;                    // tx buffer currently holds a valid header (+frame)
    int staged_len;                // length of the frame in the tx buffer (0 = idle)
    uint32_t peeks, xchgs, empty, bad_hdr, bad_sum, ring_drop;
} sl_worker_t;

static inline void sl_worker_init(sl_worker_t *L, cl_worker_t *W)
{
    memset(L, 0, sizeof *L);
    L->W = W;
}

// HAL send for cl_worker_t: queue a frame for the next exchange.
static inline int sl_worker_send(sl_worker_t *L, const uint8_t *buf, int n)
{
    if (n <= 0 || n > SL_FRAME_MAX) return -1;
    if (L->rn == SL_RING) { L->ring_drop++; return -1; }
    int t = (L->rh + L->rn) % SL_RING;
    memcpy(L->ring[t], buf, n);
    L->ring_len[t] = n;
    L->rn++;
    return 0;
}

// Fill the transaction transmit buffer (must be called before queueing when !staged).
static inline void sl_worker_stage(sl_worker_t *L, uint8_t *tx)
{
    if (L->rn > 0) {
        int n = L->ring_len[L->rh];
        memcpy(tx + SL_HDR, L->ring[L->rh], n);
        sl_put_hdr(tx, SL_MAGIC_W, (uint16_t)n, sl_sum(tx + SL_HDR, n));
        L->staged_len = n;
    } else {
        sl_put_hdr(tx, SL_MAGIC_W, 0, 0);
        L->staged_len = 0;
    }
    L->staged = 1;
}

// Call after a transaction ended. rx holds nbytes clocked in by the Coordinator.
static inline void sl_worker_done(sl_worker_t *L, const uint8_t *rx, int nbytes)
{
    if (nbytes <= 0) { L->empty++; return; }          // chip-select glitch: ignore, stay as we are
    if (nbytes <= SL_HDR) { L->peeks++; return; }     // peek: keep the staged frame
    L->xchgs++;
    if (L->staged_len > 0 && L->rn > 0) { L->rh = (L->rh + 1) % SL_RING; L->rn--; }
    L->staged = 0;                                    // our frame went out; stage the next one
    uint16_t mlen; uint32_t fsum;
    if (!sl_get_hdr(rx, SL_MAGIC_M, &mlen, &fsum)) { L->bad_hdr++; return; }
    if (mlen == 0) return;
    if (SL_HDR + mlen > nbytes) { L->bad_hdr++; return; }
    if (sl_sum(rx + SL_HDR, mlen) != fsum) { L->bad_sum++; return; }
    cl_worker_handle(L->W, rx + SL_HDR, mlen);
}

// ============================================================================ Coordinator side
typedef struct {
    int (*xfer)(int w, const uint8_t *tx, uint8_t *rx, int nbytes, void *ctx);   // one full-duplex transaction
    int (*ready_get)(int w, void *ctx);                                           // current READY level
    int (*ready_wait)(int w, int level, int timeout_us, void *ctx);              // 1 if level reached in time
    void *ctx;
} sl_master_hal_t;

typedef struct {
    sl_master_hal_t hal;
    cl_coord_t *C;
    uint8_t *tx, *rx;                       // DMA-capable buffers of SL_BUF bytes each
    uint32_t peeks, xchgs, delivered, bad_hdr, bad_sum, timeouts;
    int send_wait_us;
} sl_master_t;

static inline void sl_master_init(sl_master_t *M, sl_master_hal_t hal, cl_coord_t *C, uint8_t *tx, uint8_t *rx)
{
    memset(M, 0, sizeof *M);
    M->hal = hal; M->C = C; M->tx = tx; M->rx = rx;
    M->send_wait_us = 300000;
}

// One exchange with Worker w: send `frame` (may be NULL / 0 bytes) and take whatever the Worker has staged.
// Returns 0 on success (including "nothing to do"), -1 on timeout or unusable header.
static inline int sl_exchange(sl_master_t *M, int w, const uint8_t *frame, int mlen, int wait_us)
{
    uint16_t wlen = 0; uint32_t wsum = 0;
    int ok = 0;
    for (int attempt = 0; attempt < 3 && !ok; attempt++) {
        if (!M->hal.ready_wait(w, 1, wait_us, M->hal.ctx)) { M->timeouts++; return -1; }
        memset(M->tx, 0, SL_HDR);
        M->hal.xfer(w, M->tx, M->rx, SL_HDR, M->hal.ctx);
        M->peeks++;
        M->hal.ready_wait(w, 0, 2000, M->hal.ctx);
        if (sl_get_hdr(M->rx, SL_MAGIC_W, &wlen, &wsum)) ok = 1; else M->bad_hdr++;
    }
    if (!ok) return -1;
    if (mlen == 0 && wlen == 0) return 0;

    int n = SL_HDR + (mlen > wlen ? mlen : wlen);
    n = (n + 3) & ~3;
    if (mlen) {
        memcpy(M->tx + SL_HDR, frame, mlen);
        sl_put_hdr(M->tx, SL_MAGIC_M, (uint16_t)mlen, sl_sum(frame, mlen));
    } else {
        sl_put_hdr(M->tx, SL_MAGIC_M, 0, 0);
    }
    if (!M->hal.ready_wait(w, 1, wait_us, M->hal.ctx)) { M->timeouts++; return -1; }
    M->hal.xfer(w, M->tx, M->rx, n, M->hal.ctx);
    M->xchgs++;
    M->hal.ready_wait(w, 0, 2000, M->hal.ctx);

    if (wlen > 0) {
        uint16_t l2; uint32_t s2;
        if (!sl_get_hdr(M->rx, SL_MAGIC_W, &l2, &s2) || l2 != wlen || s2 != wsum) { M->bad_hdr++; return 0; }
        if (sl_sum(M->rx + SL_HDR, wlen) != wsum) { M->bad_sum++; return 0; }
        M->delivered++;
        cl_coord_on_packet(M->C, w, M->rx + SL_HDR, wlen);
    }
    return 0;
}

// Poll every Worker whose READY line is up. Returns the number of frames delivered.
static inline int sl_poll(sl_master_t *M, int nw)
{
    uint32_t before = M->delivered;
    for (int w = 0; w < nw; w++)
        if (M->hal.ready_get(w, M->hal.ctx)) sl_exchange(M, w, NULL, 0, 2000);
    return (int)(M->delivered - before);
}

#endif
