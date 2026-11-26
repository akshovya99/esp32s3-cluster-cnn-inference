// Portable cluster protocol + sharded inference (header-only).
// Runs unchanged on ESP32-S3 (ESP-NOW HAL) and on a PC (simulated radio).
//
// Roles
//   Coordinator: holds the model, sends each Worker its weight slice once, then per layer
//                sends the input activation, tells the Workers to RUN, and pulls results back.
//   Worker:      model-agnostic. Stores what it is sent, computes its output-channel slice.
//
// Reliability: every payload chunk is whitened with a key from (transfer id, chunk, attempt),
// so a retransmission is a different bit pattern on the air (a fixed pattern that fails once
// would otherwise fail every time). Whole buffers are verified with FNV-1a 32.
#ifndef CLUSTER_H
#define CLUSTER_H
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include "cnn_int8.h"

#ifndef CL_CHUNK
#define CL_CHUNK    1400      // payload bytes per frame (the SPI build overrides this)
#endif
#define CL_MAXCH    32
#define CL_MAXW     3
#define CL_ROUNDS   30
#define CL_RES_CAP  25600
#define CL_HDR      10

typedef struct __attribute__((packed)) {
    uint8_t  type, attempt;
    uint16_t id, seq, len;
    uint8_t  kind, aux;
} cl_hdr_t;

typedef struct { int32_t cin, h, w, nco, mult, shift, pad; } cl_cfg_t;   // 28 bytes, then int32 bias[nco]

enum { T_DATA = 1, T_POLL = 2, T_ACK = 3, T_RUN = 4, T_DONE = 5, T_GET = 6, T_RES = 7 };
enum { K_WEIGHTS = 1, K_CFG = 2, K_INPUT = 3 };

static inline uint32_t cl_fnv(const uint8_t *p, int n)
{
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}

static inline void cl_whiten(uint8_t *d, int n, uint16_t id, uint16_t seq, uint8_t attempt)
{
    uint32_t x = 0x9E3779B9u ^ ((uint32_t)id * 2654435761u) ^ ((uint32_t)seq * 0x85EBCA6Bu)
               ^ ((uint32_t)attempt * 0xC2B2AE35u);
    if (x == 0) x = 1;
    for (int i = 0; i < n; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        d[i] ^= (uint8_t)(x >> 8);
    }
}

static inline int cl_nch(int len) { return (len + CL_CHUNK - 1) / CL_CHUNK; }
static inline uint32_t cl_full(int nch) { return nch >= 32 ? 0xFFFFFFFFu : ((1u << nch) - 1u); }

// ============================================================================ Worker
typedef struct {
    int (*send)(const uint8_t *buf, int n, void *ctx);      // to the Coordinator
    int64_t (*now_us)(void *ctx);
    void *ctx;
} cl_worker_hal_t;

typedef struct {
    cl_worker_hal_t hal;
    uint16_t cur_id; int have_id; uint32_t got; int len; uint8_t *dest;
    uint8_t *wbuf[3]; int wlen[3];
    uint8_t *cfgbuf[3]; int cfglen[3];
    uint8_t *in_buf; int in_cap;
    uint8_t *out_buf; int out_cap; int out_len; uint16_t out_id; int out_valid; uint32_t out_fnv;
    uint32_t last_compute_us;
    uint8_t txbuf[CL_HDR + CL_CHUNK];
} cl_worker_t;

static inline int cl_worker_mem(const cl_worker_t *W)   // bytes of model + activation memory held by this Worker
{
    int m = W->in_cap + W->out_cap;
    for (int l = 0; l < 3; l++) m += W->wlen[l] + W->cfglen[l];
    return m;
}

static inline void cl_worker_init(cl_worker_t *W, cl_worker_hal_t hal)
{
    memset(W, 0, sizeof *W);
    W->hal = hal;
}

static inline void cl_worker_handle(cl_worker_t *W, const uint8_t *pkt, int n)
{
    if (n < CL_HDR) return;
    cl_hdr_t h;
    memcpy(&h, pkt, CL_HDR);
    const uint8_t *pl = pkt + CL_HDR;
    int plen = n - CL_HDR;

    if (h.type == T_DATA) {
        if (!W->have_id || h.id != W->cur_id) {
            // stale frame of an older transfer; except the first transfer of a setup (layer-0 config),
            // which also resynchronizes ids after the Coordinator restarted
            if (W->have_id && (int16_t)(h.id - W->cur_id) < 0 && !(h.kind == K_CFG && h.aux == 0)) return;
#if (CL_CHUNK * CL_MAXCH) < 65535
            if (h.len == 0 || h.len > CL_CHUNK * CL_MAXCH) return;
#else
            if (h.len == 0) return;      // len is 16 bits, so it cannot exceed the limit anyway
#endif
            uint8_t *d = NULL;
            if (h.kind == K_WEIGHTS && h.aux < 3) {
                free(W->wbuf[h.aux]); W->wbuf[h.aux] = d = (uint8_t *)malloc(h.len); W->wlen[h.aux] = d ? h.len : 0;
            } else if (h.kind == K_CFG && h.aux < 3) {
                free(W->cfgbuf[h.aux]); W->cfgbuf[h.aux] = d = (uint8_t *)malloc(h.len); W->cfglen[h.aux] = d ? h.len : 0;
            } else if (h.kind == K_INPUT) {
                if (h.len > W->in_cap) { free(W->in_buf); W->in_buf = (uint8_t *)malloc(h.len); W->in_cap = W->in_buf ? h.len : 0; }
                d = W->in_buf;
            }
            if (!d) { W->have_id = 0; return; }
            W->cur_id = h.id; W->have_id = 1; W->got = 0; W->len = h.len; W->dest = d;
        }
        if (h.len != W->len) return;
        int nch = cl_nch(W->len);
        if (h.seq >= nch) return;
        int off = (int)h.seq * CL_CHUNK;
        int clen = W->len - off; if (clen > CL_CHUNK) clen = CL_CHUNK;
        if (plen != clen) return;
        memcpy(W->dest + off, pl, clen);
        cl_whiten(W->dest + off, clen, h.id, h.seq, h.attempt);
        W->got |= 1u << h.seq;

    } else if (h.type == T_POLL) {
        uint32_t got = 0, cs = 0;
        if (W->have_id && h.id == W->cur_id) {
            got = W->got;
            if (got == cl_full(cl_nch(W->len))) cs = cl_fnv(W->dest, W->len);
        }
        cl_hdr_t a = { T_ACK, 0, h.id, 0, 0, 0, 0 };
        memcpy(W->txbuf, &a, CL_HDR); memcpy(W->txbuf + CL_HDR, &got, 4); memcpy(W->txbuf + CL_HDR + 4, &cs, 4);
        W->hal.send(W->txbuf, CL_HDR + 8, W->hal.ctx);

    } else if (h.type == T_RUN) {
        int l = h.aux;
        if (!(W->out_valid && W->out_id == h.id)) {
            if (l >= 3 || !W->wbuf[l] || !W->cfgbuf[l] || !W->in_buf) return;
            cl_cfg_t cfg;
            memcpy(&cfg, W->cfgbuf[l], sizeof cfg);
            if (W->in_cap < cfg.cin * cfg.h * cfg.w) return;
            const int32_t *bias = (const int32_t *)(W->cfgbuf[l] + sizeof cfg);
            int outlen = cfg.nco * (cfg.h / 2) * (cfg.w / 2);
            if (outlen > W->out_cap) { free(W->out_buf); W->out_buf = (uint8_t *)malloc(outlen); W->out_cap = W->out_buf ? outlen : 0; }
            if (!W->out_buf) return;
            int64_t t0 = W->hal.now_us(W->hal.ctx);
            conv3x3_relu_pool_slice((const int8_t *)W->in_buf, cfg.cin, cfg.h, cfg.w, (const int8_t *)W->wbuf[l], bias,
                                    cfg.mult, cfg.shift, cfg.nco, (int8_t *)W->out_buf);
            W->last_compute_us = (uint32_t)(W->hal.now_us(W->hal.ctx) - t0);
            W->out_len = outlen; W->out_id = h.id; W->out_valid = 1;
            W->out_fnv = cl_fnv(W->out_buf, outlen);
        }
        cl_hdr_t a = { T_DONE, 0, h.id, 0, (uint16_t)W->out_len, 0, h.aux };
        memcpy(W->txbuf, &a, CL_HDR); memcpy(W->txbuf + CL_HDR, &W->out_fnv, 4); memcpy(W->txbuf + CL_HDR + 4, &W->last_compute_us, 4);
        W->hal.send(W->txbuf, CL_HDR + 8, W->hal.ctx);

    } else if (h.type == T_GET) {
        if (!(W->out_valid && W->out_id == h.id)) return;
        if (h.seq >= cl_nch(W->out_len)) return;
        int off = (int)h.seq * CL_CHUNK;
        int clen = W->out_len - off; if (clen > CL_CHUNK) clen = CL_CHUNK;
        cl_hdr_t a = { T_RES, h.attempt, h.id, h.seq, (uint16_t)W->out_len, 0, h.aux };
        memcpy(W->txbuf, &a, CL_HDR);
        memcpy(W->txbuf + CL_HDR, W->out_buf + off, clen);
        cl_whiten(W->txbuf + CL_HDR, clen, h.id, h.seq, h.attempt);
        W->hal.send(W->txbuf, CL_HDR + clen, W->hal.ctx);
    }
}

// ============================================================================ Coordinator
typedef struct {
    int (*send)(int w, const uint8_t *buf, int n, void *ctx);   // may block until the radio has taken the frame
    int64_t (*now_us)(void *ctx);
    int (*wait)(int timeout_ms, void *ctx);                      // wait for the arrival signal; 1 if signalled
    void (*drain)(void *ctx);
    void (*signal)(void *ctx);                                   // called from the receive path
    void *ctx;
} cl_coord_hal_t;

typedef struct {
    volatile uint16_t ack_id; volatile uint32_t ack_got, ack_fnv; volatile int ack_valid;
    volatile uint16_t done_id; volatile uint32_t done_fnv, done_us; volatile uint16_t done_len; volatile int done_valid;
    uint16_t res_id; volatile uint32_t res_got; int res_len; uint8_t *res_buf;
} cl_cw_t;

typedef struct {
    cl_coord_hal_t hal;
    cl_cw_t w[CL_MAXW];
    uint16_t next_id;
    uint8_t txbuf[CL_HDR + CL_CHUNK];
    uint32_t retx, csfail, frames;
} cl_coord_t;

typedef struct {
    int ch[3], cin[3];
    const int8_t *W[3]; const int32_t *B[3];
    int32_t mult[3]; int shift[3];
    const int8_t *fcw; const int32_t *fcb; int nclass;
} cl_model_t;

typedef struct {
    int64_t total_us, send_us, compute_us, fetch_us;     // compute_us = sum over layers of the slowest Worker
} cl_stats_t;

static inline int cl_coord_init(cl_coord_t *c, cl_coord_hal_t hal)
{
    memset(c, 0, sizeof *c);
    c->hal = hal;
    c->next_id = 1;
    for (int w = 0; w < CL_MAXW; w++) {
        c->w[w].res_buf = (uint8_t *)malloc(CL_RES_CAP);
        if (!c->w[w].res_buf) return -1;
    }
    return 0;
}

// Called from the radio receive path with the sender's Worker index.
static inline void cl_coord_on_packet(cl_coord_t *c, int w, const uint8_t *pkt, int n)
{
    if (w < 0 || w >= CL_MAXW || n < CL_HDR) return;
    cl_hdr_t h;
    memcpy(&h, pkt, CL_HDR);
    cl_cw_t *x = &c->w[w];
    if (h.type == T_ACK && n >= CL_HDR + 8) {
        uint32_t g, f;
        memcpy(&g, pkt + CL_HDR, 4); memcpy(&f, pkt + CL_HDR + 4, 4);
        x->ack_got = g; x->ack_fnv = f; x->ack_id = h.id; x->ack_valid = 1;
        c->hal.signal(c->hal.ctx);
    } else if (h.type == T_DONE && n >= CL_HDR + 8) {
        uint32_t f, u;
        memcpy(&f, pkt + CL_HDR, 4); memcpy(&u, pkt + CL_HDR + 4, 4);
        x->done_fnv = f; x->done_us = u; x->done_len = h.len; x->done_id = h.id; x->done_valid = 1;
        c->hal.signal(c->hal.ctx);
    } else if (h.type == T_RES) {
        if (h.id != x->res_id || h.len != x->res_len) return;
        int nch = cl_nch(x->res_len);
        if (h.seq >= nch) return;
        int off = (int)h.seq * CL_CHUNK;
        int clen = x->res_len - off; if (clen > CL_CHUNK) clen = CL_CHUNK;
        if (n - CL_HDR != clen) return;
        memcpy(x->res_buf + off, pkt + CL_HDR, clen);
        cl_whiten(x->res_buf + off, clen, h.id, h.seq, h.attempt);
        x->res_got |= 1u << h.seq;
        c->hal.signal(c->hal.ctx);
    }
}

static inline void cl_tx_hdr(cl_coord_t *c, int w, cl_hdr_t h, const uint8_t *payload, int plen)
{
    memcpy(c->txbuf, &h, CL_HDR);
    if (plen) memcpy(c->txbuf + CL_HDR, payload, plen);
    c->frames++;
    c->hal.send(w, c->txbuf, CL_HDR + plen, c->hal.ctx);
}

static inline int cl_poll(cl_coord_t *c, int w, uint16_t id, int attempt, uint32_t *got, uint32_t *fnv)
{
    c->hal.drain(c->hal.ctx);
    c->w[w].ack_valid = 0;
    cl_hdr_t h = { T_POLL, (uint8_t)attempt, id, 0, 0, 0, 0 };
    cl_tx_hdr(c, w, h, NULL, 0);
    int64_t end = c->hal.now_us(c->hal.ctx) + 80000;
    for (;;) {
        if (c->w[w].ack_valid && c->w[w].ack_id == id) { *got = c->w[w].ack_got; *fnv = c->w[w].ack_fnv; return 1; }
        int64_t left = end - c->hal.now_us(c->hal.ctx);
        if (left <= 0) return 0;
        c->hal.wait((int)(left / 1000) > 20 ? 20 : (int)(left / 1000) + 1, c->hal.ctx);
    }
}

// Reliably send one buffer to each of nw Workers (buffers may differ, lengths may differ).
static int cl_send_blobs(cl_coord_t *c, int nw, int kind, int aux, const uint8_t *const data[], const int lens[])
{
    uint16_t id[CL_MAXW]; uint32_t miss[CL_MAXW], expect[CL_MAXW], full[CL_MAXW];
    int nch[CL_MAXW], done[CL_MAXW], remaining = nw, maxn = 0;
    for (int w = 0; w < nw; w++) {
        id[w] = c->next_id++;
        nch[w] = cl_nch(lens[w]);
        full[w] = cl_full(nch[w]);
        miss[w] = full[w];
        expect[w] = cl_fnv(data[w], lens[w]);
        done[w] = 0;
        if (nch[w] > maxn) maxn = nch[w];
    }
    static uint8_t chunk[CL_CHUNK];
    for (int round = 0; round < CL_ROUNDS && remaining > 0; round++) {
        for (int q = 0; q < maxn; q++)
            for (int w = 0; w < nw; w++) {
                if (done[w] || !((miss[w] >> q) & 1u)) continue;
                int off = q * CL_CHUNK, clen = lens[w] - off; if (clen > CL_CHUNK) clen = CL_CHUNK;
                memcpy(chunk, data[w] + off, clen);
                cl_whiten(chunk, clen, id[w], (uint16_t)q, (uint8_t)round);
                cl_hdr_t h = { T_DATA, (uint8_t)round, id[w], (uint16_t)q, (uint16_t)lens[w], (uint8_t)kind, (uint8_t)aux };
                cl_tx_hdr(c, w, h, chunk, clen);
                if (round > 0) c->retx++;
            }
        for (int w = 0; w < nw; w++) {
            if (done[w]) continue;
            uint32_t got, fnv;
            if (!cl_poll(c, w, id[w], round, &got, &fnv)) continue;
            miss[w] = full[w] & ~got;
            if (miss[w] == 0) {
                if (fnv == expect[w]) { done[w] = 1; remaining--; }
                else { c->csfail++; miss[w] = full[w]; }
            }
        }
    }
    return remaining == 0 ? 0 : -1;
}

// Tell every Worker to compute layer `layer`, wait for DONE, then pull the result slices into out.
static int cl_run_fetch(cl_coord_t *c, int nw, int layer, uint8_t *out, int *out_total, uint32_t *compute_us)
{
    uint16_t rid[CL_MAXW];
    int64_t t0 = c->hal.now_us(c->hal.ctx), last = t0;
    for (int w = 0; w < nw; w++) {
        rid[w] = c->next_id++;
        c->w[w].done_valid = 0;
        cl_hdr_t h = { T_RUN, 0, rid[w], 0, 0, 0, (uint8_t)layer };
        cl_tx_hdr(c, w, h, NULL, 0);
    }
    int resend = 0;
    for (;;) {
        int nd = 0;
        for (int w = 0; w < nw; w++) if (c->w[w].done_valid && c->w[w].done_id == rid[w]) nd++;
        if (nd == nw) break;
        int64_t now = c->hal.now_us(c->hal.ctx);
        if (now - t0 > 30000000) return -1;
        if (now - last > 500000) {
            last = now; resend++;
            for (int w = 0; w < nw; w++)
                if (!(c->w[w].done_valid && c->w[w].done_id == rid[w])) {
                    cl_hdr_t h = { T_RUN, (uint8_t)resend, rid[w], 0, 0, 0, (uint8_t)layer };
                    cl_tx_hdr(c, w, h, NULL, 0);
                }
        }
        c->hal.wait(50, c->hal.ctx);
    }
    uint32_t cmax = 0;
    for (int w = 0; w < nw; w++) {
        c->w[w].res_id = rid[w]; c->w[w].res_len = c->w[w].done_len; c->w[w].res_got = 0;
        if (c->w[w].done_us > cmax) cmax = c->w[w].done_us;
    }
    *compute_us = cmax;

    int complete[CL_MAXW] = { 0 }, remaining = nw;
    for (int round = 0; round < CL_ROUNDS && remaining > 0; round++) {
        for (int w = 0; w < nw; w++) {
            if (complete[w]) continue;
            int nch = cl_nch(c->w[w].res_len);
            for (int q = 0; q < nch; q++) {
                if ((c->w[w].res_got >> q) & 1u) continue;
                cl_hdr_t h = { T_GET, (uint8_t)round, rid[w], (uint16_t)q, 0, 0, (uint8_t)layer };
                cl_tx_hdr(c, w, h, NULL, 0);
                if (round > 0) c->retx++;
            }
        }
        int64_t end = c->hal.now_us(c->hal.ctx) + 40000;
        for (;;) {
            int all = 1;
            for (int w = 0; w < nw; w++)
                if (!complete[w] && c->w[w].res_got != cl_full(cl_nch(c->w[w].res_len))) all = 0;
            if (all) break;
            int64_t left = end - c->hal.now_us(c->hal.ctx);
            if (left <= 0) break;
            c->hal.wait(5, c->hal.ctx);
        }
        for (int w = 0; w < nw; w++) {
            if (complete[w]) continue;
            if (c->w[w].res_got == cl_full(cl_nch(c->w[w].res_len))) {
                if (cl_fnv(c->w[w].res_buf, c->w[w].res_len) == c->w[w].done_fnv) { complete[w] = 1; remaining--; }
                else { c->csfail++; c->w[w].res_got = 0; }
            }
        }
    }
    if (remaining > 0) return -1;
    int tot = 0;
    for (int w = 0; w < nw; w++) { memcpy(out + tot, c->w[w].res_buf, c->w[w].res_len); tot += c->w[w].res_len; }
    *out_total = tot;
    return 0;
}

// Send each Worker its weight slice, bias and per-layer configuration (once per experiment).
static int cl_setup(cl_coord_t *c, const cl_model_t *m, int nw)
{
    int hh = 64;
    for (int l = 0; l < 3; l++) {
        if (m->ch[l] % nw) return -2;
        int per = m->ch[l] / nw;
        static uint8_t cfgb[CL_MAXW][sizeof(cl_cfg_t) + 4 * 128];
        const uint8_t *cd[CL_MAXW], *wd[CL_MAXW];
        int cl_[CL_MAXW], wl[CL_MAXW];
        for (int w = 0; w < nw; w++) {
            cl_cfg_t cfg = { m->cin[l], hh, hh, per, m->mult[l], m->shift[l], 0 };
            memcpy(cfgb[w], &cfg, sizeof cfg);
            memcpy(cfgb[w] + sizeof cfg, m->B[l] + (size_t)w * per, 4 * per);
            cd[w] = cfgb[w]; cl_[w] = (int)sizeof cfg + 4 * per;
            wd[w] = (const uint8_t *)(m->W[l] + (size_t)w * per * m->cin[l] * 9);
            wl[w] = per * m->cin[l] * 9;
        }
        if (cl_send_blobs(c, nw, K_CFG, l, cd, cl_) != 0) return -1;
        if (cl_send_blobs(c, nw, K_WEIGHTS, l, wd, wl) != 0) return -1;
        hh /= 2;
    }
    return 0;
}

// One inference over the cluster. bufA/bufB: scratch of at least 24576 bytes each.
static int cl_infer(cl_coord_t *c, const cl_model_t *m, int nw, const int8_t *img, int32_t *logits,
                    cl_stats_t *st, int8_t *bufA, int8_t *bufB)
{
    int64_t t_start = c->hal.now_us(c->hal.ctx);
    memset(st, 0, sizeof *st);
    int h = 64;
    memcpy(bufA, img, (size_t)m->cin[0] * h * h);
    int8_t *cur = bufA, *nxt = bufB;
    for (int l = 0; l < 3; l++) {
        int inlen = m->cin[l] * h * h;
        const uint8_t *d[CL_MAXW] = { (const uint8_t *)cur, (const uint8_t *)cur, (const uint8_t *)cur };
        int lens[CL_MAXW] = { inlen, inlen, inlen };
        int64_t t0 = c->hal.now_us(c->hal.ctx);
        if (cl_send_blobs(c, nw, K_INPUT, l, d, lens) != 0) return -1;
        int64_t t1 = c->hal.now_us(c->hal.ctx);
        int outtot = 0; uint32_t cu = 0;
        if (cl_run_fetch(c, nw, l, (uint8_t *)nxt, &outtot, &cu) != 0) return -2;
        int64_t t2 = c->hal.now_us(c->hal.ctx);
        st->send_us += t1 - t0;
        st->compute_us += cu;
        st->fetch_us += (t2 - t1) - cu;
        int8_t *t = cur; cur = nxt; nxt = t;
        h /= 2;
    }
    int8_t feat[128];
    global_avg_pool(cur, m->ch[2], h, h, feat);
    fc_logits(feat, m->ch[2], m->fcw, m->fcb, m->nclass, logits);
    st->total_us = c->hal.now_us(c->hal.ctx) - t_start;
    return 0;
}

// Single-node baseline: the whole model on this node, no radio.
static void cl_infer_local(const cl_model_t *m, const int8_t *img, int32_t *logits, int8_t *bufA, int8_t *bufB,
                           int64_t (*now_us)(void *), void *ctx, int64_t *us)
{
    int64_t t0 = now_us(ctx);
    int h = 64;
    memcpy(bufA, img, (size_t)m->cin[0] * h * h);
    int8_t *cur = bufA, *nxt = bufB;
    for (int l = 0; l < 3; l++) {
        conv3x3_relu_pool_slice(cur, m->cin[l], h, h, m->W[l], m->B[l], m->mult[l], m->shift[l], m->ch[l], nxt);
        int8_t *t = cur; cur = nxt; nxt = t;
        h /= 2;
    }
    int8_t feat[128];
    global_avg_pool(cur, m->ch[2], h, h, feat);
    fc_logits(feat, m->ch[2], m->fcw, m->fcb, m->nclass, logits);
    *us = now_us(ctx) - t0;
}

#endif
