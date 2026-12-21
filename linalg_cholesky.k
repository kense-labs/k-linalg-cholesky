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

inline fn cholesky_diagnostic(rc: i64) -> const u8[:] {
    if rc == 0 { return "ok"; }
    if rc == 1 { return "invalid matrix order"; }
    if rc == 2 { return "input size mismatch"; }
    if rc == 3 { return "matrix is not symmetric"; }
    return "matrix is not positive definite";
}

inline fn factor_spd(a: const f64[:], n: i64) -> CholeskyResult {
    if n < 1 || n > 6 {
        return CholeskyResult { ok: false, rc: 1, .. };
    }
    if a.len != n * n {
        return CholeskyResult { ok: false, rc: 2, .. };
    }
    var am: f64[64] = [0.0; 64];
    for idx in 0..a.len { am[idx & 63] = a[idx]; }
    for i in 0..n {
        for j in (i + 1)..n {
            if abs(am[(i * n + j) & 63] - am[(j * n + i) & 63]) > 1.0e-9 {
                return CholeskyResult { ok: false, rc: 3, .. };
            }
        }
    }
    var lm: f64[64] = [0.0; 64];
    for i in 0..n {
        let in_off = i * n;
        for j in 0..(i + 1) {
            let jn_off = j * n;
            var s = am[(in_off + j) & 63];
            for k in 0..j {
                s -= lm[(in_off + k) & 63] * lm[(jn_off + k) & 63];
            }
            if i == j {
                if s <= 1.0e-12 {
                    return CholeskyResult { ok: false, rc: 4, .. };
                }
                lm[(in_off + i) & 63] = sqrt(s);
            } else {
                lm[(in_off + j) & 63] = s / lm[(jn_off + j) & 63];
            }
        }
    }
    var out = CholeskyResult { ok: true, rc: 0, n: n, recon_err: linalg_cholesky_core::llt_error(am, lm, n), .. };
    let nn = n * n;
    for idx in 0..out.l.len {
        if idx < nn { out.l[idx] = lm[idx]; }
    }
    return out;
}
