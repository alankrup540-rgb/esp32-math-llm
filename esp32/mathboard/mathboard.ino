// MathBoard: runs the math model (mathllm.bin) on an ESP32-S3 and serves a web page for your phone.
// The board makes its own Wi-Fi network called "MathBoard" (open, no internet needed).
// Join it on your phone, then open http://192.168.4.1
//
// Board settings (Arduino IDE, Tools menu): Board "ESP32S3 Dev Module", PSRAM "OPI PSRAM", Flash Size "8MB (64Mb)".
// The model file is NOT part of this sketch: flash_model.bat writes it into the "model" partition.
#include <WiFi.h>
#include <WebServer.h>
#include <esp_partition.h>
#include <math.h>
#include <string.h>

// ---------- model ----------
static const char *CHARS_V2 = "\n =+-*.0123456789lngsq";            // older model (V = 23)
static const char *CHARS_V3 = "\n =+-*/^.0123456789lngsqex";        // newer model (V = 27)
static const char *CHARS = CHARS_V3;

struct QT { const int8_t *q; const float *s; };
struct Layer { const float *n1, *n2; QT wq, wk, wv, wo, w1, w2; };

static int V, D, NL, NH, FF, BLK;
static const float *POS, *NF;
static QT TOK;
static Layer *LY;
static float *kc, *vc;                       // key/value memory (in PSRAM)
static float *bx, *bh, *bq, *bk, *bv, *ba, *bo, *bf, *bsc, *blg;
static const uint8_t *cur;
static bool modelOK = false;

static const float *rf(int n) { const float *p = (const float *)cur; cur += 4 * n; return p; }
static QT rq(int rows, int cols) {
  QT t; t.q = (const int8_t *)cur;
  int n = rows * cols; cur += n + ((4 - n % 4) % 4);
  t.s = rf(rows); return t;
}

// read the layout of the file; returns pointer to the end of the model
static const uint8_t *parse(const uint8_t *buf) {
  const int32_t *h = (const int32_t *)(buf + 4);
  V = h[0]; D = h[1]; NL = h[2]; NH = h[3]; FF = h[4]; BLK = h[5];
  cur = buf + 4 + 28;
  POS = rf(BLK * D); TOK = rq(V, D);
  for (int l = 0; l < NL; l++) {
    Layer *L = &LY[l];
    L->n1 = rf(D); L->wq = rq(D, D); L->wk = rq(D, D); L->wv = rq(D, D); L->wo = rq(D, D);
    L->n2 = rf(D); L->w1 = rq(FF, D); L->w2 = rq(D, FF);
  }
  NF = rf(D);
  return cur;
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

// feed one character at position pos; result scores are in blg
static void step(int tok, int pos) {
  int hd = D / NH;
  for (int i = 0; i < D; i++) bx[i] = (float)TOK.q[(size_t)tok * D + i] * TOK.s[tok] + POS[(size_t)pos * D + i];
  for (int l = 0; l < NL; l++) {
    Layer *L = &LY[l];
    rmsn(bx, L->n1, bh, D);
    mv(&L->wq, bh, bq, D, D); mv(&L->wk, bh, bk, D, D); mv(&L->wv, bh, bv, D, D);
    memcpy(kc + ((size_t)l * BLK + pos) * D, bk, 4 * D);
    memcpy(vc + ((size_t)l * BLK + pos) * D, bv, 4 * D);
    for (int hh = 0; hh < NH; hh++) {
      float mx = -1e30f;
      for (int t = 0; t <= pos; t++) {
        const float *kk = kc + ((size_t)l * BLK + t) * D + hh * hd; float s = 0;
        for (int i = 0; i < hd; i++) s += bq[hh * hd + i] * kk[i];
        bsc[t] = s / sqrtf((float)hd); if (bsc[t] > mx) mx = bsc[t];
      }
      float sum = 0; for (int t = 0; t <= pos; t++) { bsc[t] = expf(bsc[t] - mx); sum += bsc[t]; }
      for (int i = 0; i < hd; i++) {
        float s = 0;
        for (int t = 0; t <= pos; t++) s += bsc[t] * vc[((size_t)l * BLK + t) * D + hh * hd + i];
        ba[hh * hd + i] = s / sum;
      }
    }
    mv(&L->wo, ba, bo, D, D); for (int i = 0; i < D; i++) bx[i] += bo[i];
    rmsn(bx, L->n2, bh, D);
    mv(&L->w1, bh, bf, FF, D); for (int i = 0; i < FF; i++) if (bf[i] < 0) bf[i] = 0;
    mv(&L->w2, bf, bo, D, FF); for (int i = 0; i < D; i++) bx[i] += bo[i];
    yield();
  }
  rmsn(bx, NF, bh, D);
  mv(&TOK, bh, blg, V, D);
}

static bool loadModel() {
  if (!psramFound()) { Serial.println("ERROR: no PSRAM. In Tools set PSRAM to 'OPI PSRAM'."); return false; }
  const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!p) { Serial.println("ERROR: no 'model' partition. Is partitions.csv next to the sketch?"); return false; }
  const void *mapped; esp_partition_mmap_handle_t hnd;
  if (esp_partition_mmap(p, 0, p->size, ESP_PARTITION_MMAP_DATA, &mapped, &hnd) != ESP_OK) {
    Serial.println("ERROR: could not read the model partition."); return false;
  }
  const uint8_t *fb = (const uint8_t *)mapped;
  if (memcmp(fb, "MLM1", 4) != 0) { Serial.println("ERROR: no model in the partition yet. Run flash_model.bat."); return false; }
  const int32_t *h = (const int32_t *)(fb + 4);
  if (h[0] != 23 && h[0] != 27) { Serial.println("ERROR: unknown model type."); return false; }
  if (h[2] < 1 || h[2] > 32 || h[1] > 1024 || h[4] > 8192 || h[5] > 128) { Serial.println("ERROR: model header looks wrong."); return false; }
  LY = (Layer *)malloc(sizeof(Layer) * h[2]);
  size_t used = parse(fb) - fb;                       // how many bytes the model really uses
  uint8_t *mem = (uint8_t *)ps_malloc(used);
  if (!mem) { Serial.println("ERROR: not enough PSRAM for the model."); return false; }
  memcpy(mem, fb, used);                               // copy to fast PSRAM
  parse(mem);
  CHARS = (V == 23) ? CHARS_V2 : CHARS_V3;
  kc = (float *)ps_malloc((size_t)NL * BLK * D * 4); vc = (float *)ps_malloc((size_t)NL * BLK * D * 4);
  bx = (float *)malloc(4 * D); bh = (float *)malloc(4 * D); bq = (float *)malloc(4 * D); bk = (float *)malloc(4 * D);
  bv = (float *)malloc(4 * D); ba = (float *)malloc(4 * D); bo = (float *)malloc(4 * D);
  bf = (float *)malloc(4 * FF); bsc = (float *)malloc(4 * BLK); blg = (float *)malloc(4 * V);
  if (!kc || !vc || !bx || !bf || !blg) { Serial.println("ERROR: out of memory."); return false; }
  Serial.printf("Model loaded: %u bytes, %d layers, width %d, %s\n", (unsigned)used, NL, D, V == 23 ? "v2 (no equations)" : "v3");
  return true;
}

// ask the model. q is like "ln 7.30=" (the = is added if missing)
static String ask(String q) {
  if (!modelOK) return "Model not loaded. Check the Serial Monitor.";
  q.trim(); q.toLowerCase();
  if (q.length() == 0 || (int)q.length() > BLK - 4) return "Type a question, for example: ln 7.30=";
  for (unsigned i = 0; i < q.length(); i++) {
    char c = q[i];
    if (c == '\n' || c == 0 || !strchr(CHARS, c)) return String("This model doesn't know the character '") + c + "'.";
  }
  if (q[q.length() - 1] != '=') q += "=";
  int plen = q.length(), tok = 0, on = 0;
  char outb[40];
  uint32_t t0 = millis();
  for (int pos = 0; pos < BLK - 1; pos++) {
    if (pos < plen) tok = (int)(strchr(CHARS, q[pos]) - CHARS);
    step(tok, pos);
    if (pos >= plen - 1) {
      int best = 0; for (int i = 1; i < V - 1; i++) if (blg[i] > blg[best]) best = i;
      if (best == 0) break;                       // newline = answer finished
      outb[on++] = CHARS[best]; tok = best;
      if (on >= 30) break;
    }
  }
  outb[on] = 0;
  // + - * answers come out with backwards digits: flip them back
  if (isdigit((unsigned char)q[0]) && !strpbrk(q.c_str(), "x/^")) {
    int s = (outb[0] == '-'), e = on - 1;
    while (s < e) { char t = outb[s]; outb[s] = outb[e]; outb[e] = t; s++; e--; }
  }
  if (on == 0) return "(no answer)";
  return String(outb) + "\n(" + String((millis() - t0) / 1000.0, 1) + " s)";
}

// ---------- web page ----------
static const char PAGE[] PROGMEM = R"HTML(<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1">
<title>MathBoard</title><style>
body{font-family:system-ui;margin:16px;max-width:520px;background:#111;color:#eee}
input{width:100%;font-size:22px;padding:10px;box-sizing:border-box;border-radius:8px;border:0}
button{font-size:16px;margin:4px 4px 0 0;padding:10px 12px;border-radius:8px;border:0;background:#2a6;color:#fff}
#a{font-size:34px;margin:18px 0;min-height:80px;white-space:pre-line}
small{color:#999}</style></head><body>
<h2>MathBoard</h2>
<input id=q placeholder="ln 7.30=" autocapitalize=off autocomplete=off>
<button onclick="go(q.value)">Ask</button>
<div id=a></div>
<small>Tap an example:</small><br>
<button onclick="ex('ln 7.30=')">ln</button><button onclick="ex('lg 250=')">log10</button>
<button onclick="ex('l7 4.00=')">log base 7</button><button onclick="ex('sq 12.5=')">sqrt</button>
<button onclick="ex('ex -0.85=')">e^x</button><button onclick="ex('2^x=9.00 x=')">2^x = 9</button>
<button onclick="ex('3x+5=20 x=')">3x+5=20</button><button onclick="ex('355/113=')">divide</button>
<button onclick="ex('123+456=')">add</button><button onclick="ex('12*34=')">multiply</button>
<p><small>Format: type the question ending in =. Numbers up to 3 digits (0.100 to 999). e^x: x from -5 to 5.
Equations: ax+b=c x= (a 2-9). Powers: b^x=n x= (b 2-9).</small></p>
<script>
function ex(s){q.value=s;go(s)}
function go(s){a.textContent='thinking...';
fetch('/ask?q='+encodeURIComponent(s)).then(r=>r.text()).then(t=>{a.textContent=t}).catch(e=>{a.textContent='no connection'})}
</script></body></html>)HTML";

WebServer server(80);

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\nMathBoard starting...");
  modelOK = loadModel();
  if (modelOK) {
    uint32_t t0 = millis();
    String a = ask("ln 7.30=");
    Serial.printf("Self-test: ln 7.30= -> %s   (should be 1.988)\n", a.c_str());
    (void)t0;
  }
  WiFi.mode(WIFI_AP);
  WiFi.softAP("MathBoard");                    // open network, no internet, only reaches this board
  Serial.print("Wi-Fi network: MathBoard   Page: http://");
  Serial.println(WiFi.softAPIP());
  server.on("/", []() { server.send_P(200, "text/html", PAGE); });
  server.on("/ask", []() { server.send(200, "text/plain", ask(server.arg("q"))); });
  server.begin();
}

void loop() {
  server.handleClient();
}
