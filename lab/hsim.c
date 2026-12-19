// Порт simulate() з Harness.kt (реплей застосунку v28.1) для довільних сигналів: вхід (лімітний/ринковий), стоп, трейл 2.6×ATR14(1H), тайм-ліміт.
// Без піраміди. reason: 0 SL_SAMEBAR, 1 SL, 2 TRAIL, 3 TRAIL_BE+, 4 TIME, 5 UNFILLED, 6 OPEN(кінець даних)
#include <math.h>
#include <stdint.h>
void hsim(int n, const int64_t *qs, const int64_t *gstart, const int64_t *gend, const int *d, const double *mk, const double *sl0,
          const double *fillpen, const double *stopslip, const int *market, const int *maxh, const double *trmult, const double *tr_start_R,
          const int64_t *T, const double *O, const double *H, const double *L, const double *C,
          int64_t *out_j, double *out_px, int *out_reason, int64_t *out_be)
{
    for (int e = 0; e < n; e++) {
        int64_t q = qs[e] + 1;                      // бар входу (fb)
        int dd = d[e];                              // +1 лонг, -1 шорт
        double m = mk[e], sl = sl0[e];
        out_j[e] = q; out_px[e] = 0.0; out_reason[e] = 5; out_be[e] = -1;
        if (q > gend[e]) { out_reason[e] = 6; continue; }
        int filled;
        if (market[e]) filled = 1;
        else if (dd > 0) filled = (L[q] <= m * (1.0 - fillpen[e]));
        else filled = (H[q] >= m * (1.0 + fillpen[e]));
        if (!filled) { out_reason[e] = 5; continue; }
        double ss = stopslip[e];
        int64_t fillT = T[q] + (market[e] ? 60 : 1800);
        double effsl = sl;
        int64_t be = -1;
        // стоп на барі входу
        int hit0 = (dd > 0) ? (L[q] <= sl) : (H[q] >= sl);
        if (hit0) { out_j[e] = q; out_px[e] = (dd > 0) ? sl * (1.0 - ss) : sl * (1.0 + ss); out_reason[e] = 0; continue; }
        int done = 0;
        for (int64_t j = q + 1; j <= gend[e]; j++) {
            int hit = (dd > 0) ? (L[j] <= effsl) : (H[j] >= effsl);
            if (hit) {
                double px = (dd > 0) ? (effsl < O[j] ? effsl : O[j]) : (effsl > O[j] ? effsl : O[j]);
                px = (dd > 0) ? px * (1.0 - ss) : px * (1.0 + ss);
                out_j[e] = j; out_px[e] = px; out_reason[e] = (effsl == sl) ? 1 : ((be >= 0) ? 3 : 2); done = 1; break;
            }
            int64_t endT = T[j] + 3600;
            if (endT - fillT >= (int64_t)maxh[e] * 3600) { out_j[e] = j; out_px[e] = C[j]; out_reason[e] = 4; done = 1; break; }
            if (trmult[e] > 0.0) {
                double s = 0.0;
                for (int64_t k = j - 13; k <= j; k++) {
                    double pc = (k - 1 >= gstart[e]) ? C[k - 1] : C[k];
                    double a1 = H[k] - L[k], a2 = fabs(H[k] - pc), a3 = fabs(L[k] - pc);
                    double x = a1 > a2 ? a1 : a2; if (a3 > x) x = a3; s += x;
                }
                double atr = s / 14.0; double fl = C[j] * 0.004; if (atr < fl) atr = fl;
                double risk = fabs(m - sl); double r0 = m * 0.005; if (risk < r0) risk = r0;
                double closedR = (dd > 0) ? (C[j] - m) / risk : (m - C[j]) / risk;
                if (closedR >= tr_start_R[e]) {
                    double cand = (dd > 0) ? C[j] - atr * trmult[e] : C[j] + atr * trmult[e];
                    int valid = (dd > 0) ? (C[j] - cand >= atr * 0.35) : (cand - C[j] >= atr * 0.35);
                    int improves = (dd > 0) ? (cand > effsl * 1.0005) : (cand < effsl * 0.9995);
                    if (valid && improves) {
                        effsl = cand;
                        if (be < 0 && ((dd > 0) ? (effsl >= m) : (effsl <= m))) be = endT;
                    }
                }
            }
        }
        if (!done) { out_j[e] = gend[e]; out_reason[e] = 6; }
        out_be[e] = be;
    }
}
