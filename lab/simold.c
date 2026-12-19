// Швидкий симулятор скобки (стоп / ціль / трейл / час) для подій у відносній формі.
// Логіка 1:1 з common.sim_one (Python), щоб результати були порівнянні з попередніми тестами.
#include <math.h>
#include <stdint.h>

// kind: 0 = стоп, 1 = ціль, 2 = час
void sim_events(int ne,
                const int64_t *q0, const int64_t *gend, const int *d,
                const double *dist_pct, const double *tgt_R, const int *H, const double *trail,
                const double *trail_after_R,
                const double *O, const double *Hh, const double *Ll, const double *C, const double *A,
                double entry_slip, double exit_slip, double tk, double mk, int limit_entry, double pen,
                int64_t *out_j, double *out_R, int *out_kind)
{
    for (int e = 0; e < ne; e++) {
        int64_t s = q0[e];
        int dd = d[e];
        double entry = O[s];
        double dist = dist_pct[e] * entry;
        double stop = entry - dd * dist;
        double tgt = (tgt_R[e] > 0.0) ? entry + dd * tgt_R[e] * dist : NAN;
        int64_t last = s + H[e] - 1;
        if (last > gend[e]) last = gend[e];
        double cur = stop;
        int kind = 2;
        double fee_out = tk;
        double ex = 0.0;
        int64_t j = s;
        int exited = 0;
        double tr = trail[e];
        double armR = trail_after_R[e];
        int armed = (armR <= 0.0);
        for (j = s; j <= last; j++) {
            if (dd > 0) {
                if (Ll[j] <= cur) { double px = cur < O[j] ? cur : O[j]; ex = px * (1.0 - exit_slip); kind = 0; fee_out = tk; exited = 1; break; }
                if (!isnan(tgt) && Hh[j] >= tgt * (1.0 + pen)) { ex = tgt; kind = 1; fee_out = mk; exited = 1; break; }
                if (tr > 0.0) {
                    if (!armed && (C[j] - entry) >= armR * dist) armed = 1;
                    if (armed) { double ns = C[j] - tr * A[j]; if (ns > cur) cur = ns; }
                }
            } else {
                if (Hh[j] >= cur) { double px = cur > O[j] ? cur : O[j]; ex = px * (1.0 + exit_slip); kind = 0; fee_out = tk; exited = 1; break; }
                if (!isnan(tgt) && Ll[j] <= tgt * (1.0 - pen)) { ex = tgt; kind = 1; fee_out = mk; exited = 1; break; }
                if (tr > 0.0) {
                    if (!armed && (entry - C[j]) >= armR * dist) armed = 1;
                    if (armed) { double ns = C[j] + tr * A[j]; if (ns < cur) cur = ns; }
                }
            }
        }
        if (!exited) { j = last; ex = C[j] * (1.0 - dd * exit_slip); kind = 2; fee_out = tk; }
        double es = limit_entry ? 0.0 : entry_slip;
        double ent = entry * (1.0 + dd * es);
        double fee_in = limit_entry ? mk : tk;
        double R = (dd * (ex - ent) - (fee_in + fee_out) * entry) / dist;
        out_j[e] = j; out_R[e] = R; out_kind[e] = kind;
    }
}
