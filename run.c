/* Runs mathllm.bin. Plain C, no libraries beyond the standard one.
 * PC / Raspberry Pi:  gcc -O2 -o run run.c -lm   then   ./run mathllm.bin "ln 7.30="
 * ESP32-S3: put the file in flash and point `buf` at it (see README.md). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static const char *CHARS = "\n =+-*/^.0123456789lngsqex";
typedef struct { const int8_t *q; const float *s; } QT;
static int V, D, NL, NH, FF, BLK;
static const float *POS, *NF;
static QT TOK;
typedef struct { const float *n1, *n2; QT wq, wk, wv, wo, w1, w2; } Layer;
static Layer *LY;
static float *kc, *vc;

static const uint8_t *cur;
static const float *rf(int n) { const float *p = (const float *)cur; cur += 4 * n; return p; }
static QT rq(int rows, int cols) {
    QT t; t.q = (const int8_t *)cur;
    int n = rows * cols; cur += n + ((4 - n % 4) % 4);
    t.s = rf(rows); return t;
}
static void mv(const QT *w, const float *x, float *y, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const int8_t *q = w->q + (size_t)r * cols; float a = 0;
        for (int c = 0; c < cols; c++) a += q[c] * x[c];
        y[r] = a * w->s[r];
    }
}
static void rmsn(const float *x, const float *w, float *o, int n) {
    float ss = 0; for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float k = 1.0f / sqrtf(ss / n + 1e-5f);
    for (int i = 0; i < n; i++) o[i] = x[i] * k * w[i];
}

/* run one token at position pos, return logits */
static void step(int tok, int pos, float *logits) {
    int hd = D / NH;
    float *x = malloc(4 * D), *h = malloc(4 * D), *q = malloc(4 * D), *k = malloc(4 * D), *v = malloc(4 * D),
          *a = malloc(4 * D), *o = malloc(4 * D), *f = malloc(4 * FF), *sc = malloc(4 * BLK);
    for (int i = 0; i < D; i++) x[i] = (float)TOK.q[(size_t)tok * D + i] * TOK.s[tok] + POS[(size_t)pos * D + i];
    for (int l = 0; l < NL; l++) {
        Layer *L = &LY[l];
        rmsn(x, L->n1, h, D);
        mv(&L->wq, h, q, D, D); mv(&L->wk, h, k, D, D); mv(&L->wv, h, v, D, D);
        memcpy(kc + ((size_t)l * BLK + pos) * D, k, 4 * D);
        memcpy(vc + ((size_t)l * BLK + pos) * D, v, 4 * D);
        for (int hh = 0; hh < NH; hh++) {
            float mx = -1e30f;
            for (int t = 0; t <= pos; t++) {
                const float *kk = kc + ((size_t)l * BLK + t) * D + hh * hd; float s = 0;
                for (int i = 0; i < hd; i++) s += q[hh * hd + i] * kk[i];
                sc[t] = s / sqrtf((float)hd); if (sc[t] > mx) mx = sc[t];
            }
            float sum = 0; for (int t = 0; t <= pos; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
            for (int i = 0; i < hd; i++) {
                float s = 0;
                for (int t = 0; t <= pos; t++) s += sc[t] * vc[((size_t)l * BLK + t) * D + hh * hd + i];
                a[hh * hd + i] = s / sum;
            }
        }
        mv(&L->wo, a, o, D, D); for (int i = 0; i < D; i++) x[i] += o[i];
        rmsn(x, L->n2, h, D);
        mv(&L->w1, h, f, FF, D); for (int i = 0; i < FF; i++) if (f[i] < 0) f[i] = 0;
        mv(&L->w2, f, o, D, FF); for (int i = 0; i < D; i++) x[i] += o[i];
    }
    rmsn(x, NF, h, D);
    mv(&TOK, h, logits, V, D);
    free(x); free(h); free(q); free(k); free(v); free(a); free(o); free(f); free(sc);
}

int main(int argc, char **argv) {
    if (argc < 3) { printf("usage: run mathllm.bin \"ln 7.30=\"\n"); return 1; }
    FILE *fp = fopen(argv[1], "rb"); if (!fp) { printf("can't open %s\n", argv[1]); return 1; }
    fseek(fp, 0, SEEK_END); long n = ftell(fp); fseek(fp, 0, SEEK_SET);
    uint8_t *buf = malloc(n); if (fread(buf, 1, n, fp) != (size_t)n) return 1; fclose(fp);
    if (memcmp(buf, "MLM1", 4)) { printf("bad file\n"); return 1; }
    const int32_t *hdr = (const int32_t *)(buf + 4);
    V = hdr[0]; D = hdr[1]; NL = hdr[2]; NH = hdr[3]; FF = hdr[4]; BLK = hdr[5];
    cur = buf + 4 + 28;
    POS = rf(BLK * D); TOK = rq(V, D);
    LY = malloc(sizeof(Layer) * NL);
    for (int l = 0; l < NL; l++) {
        Layer *L = &LY[l];
        L->n1 = rf(D); L->wq = rq(D, D); L->wk = rq(D, D); L->wv = rq(D, D); L->wo = rq(D, D);
        L->n2 = rf(D); L->w1 = rq(FF, D); L->w2 = rq(D, FF);
    }
    NF = rf(D);
    kc = calloc((size_t)NL * BLK * D, 4); vc = calloc((size_t)NL * BLK * D, 4);
    float *lg = malloc(4 * V);
    int pos = 0, tok = 0, plen = (int)strlen(argv[2]);
    char outb[64]; int on = 0;
    printf("%s", argv[2]);
    for (; pos < BLK - 1; pos++) {
        if (pos < plen) { const char *c = strchr(CHARS, argv[2][pos]); tok = c ? (int)(c - CHARS) : 1; }
        step(tok, pos, lg);
        if (pos >= plen - 1) {
            int best = 0; for (int i = 1; i < V - 1; i++) if (lg[i] > lg[best]) best = i;
            tok = best; if (best == 0) break;
            outb[on++] = CHARS[best];
        }
    }
    outb[on] = 0;
    /* + - * answers come out with backwards digits: flip them (not for logs, e^x, /, or equations) */
    if (argv[2][0] >= '0' && argv[2][0] <= '9' && !strpbrk(argv[2], "x/^")) {
        int s = (outb[0] == '-'), e2 = on - 1;
        while (s < e2) { char t = outb[s]; outb[s] = outb[e2]; outb[e2] = t; s++; e2--; }
    }
    printf("%s\n", outb); return 0;
}
