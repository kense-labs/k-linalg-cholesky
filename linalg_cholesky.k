namespace linalg_cholesky;

import std;
import math;
import .internal.linalg_cholesky_core;

struct CholeskyResult {
    ok:        bool    = false,
    rc:        i64     = 0,
    n:         i64     = 0,
    l:         f64[36] = [0.0; 36],
    recon_err: f64     = 0.0,
}

fn cholesky_diagnostic(rc: i64) -> const u8[:] {
    if rc == 0 { return "ok"; }
    if rc == 1 { return "invalid matrix order"; }
    if rc == 2 { return "input size mismatch"; }
    if rc == 3 { return "matrix is not symmetric"; }
    return "matrix is not positive definite";
}

fn factor_spd(a: const f64[:], n: i64) -> CholeskyResult {
    if n < 1 || n > 6 {
        return CholeskyResult { ok: false, rc: 1, .. };
    }
    if a.len != n * n {
        return CholeskyResult { ok: false, rc: 2, .. };
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if abs(a[i * n + j] - a[j * n + i]) > 1.0e-9 {
                return CholeskyResult { ok: false, rc: 3, .. };
            }
        }
    }
    var out = CholeskyResult { ok: true, rc: 0, n: n, .. };
    for i in 0..n {
        for j in 0..(i + 1) {
            var s = a[i * n + j];
            for k in 0..j {
                s -= out.l[i * n + k] * out.l[j * n + k];
            }
            if i == j {
                if s <= 1.0e-12 {
                    return CholeskyResult { ok: false, rc: 4, .. };
                }
                out.l[i * n + i] = sqrt(s);
            } else {
                out.l[i * n + j] = s / out.l[j * n + j];
            }
        }
    }
    out.recon_err = linalg_cholesky_core::llt_error(a, out.l[..], n);
    return out;
}
