namespace linalg_cholesky_core;

import std;
import math;

inline fn llt_error(a: const f64[64]&, l: const f64[64]&, n: i64) -> f64 {
    var mx = 0.0;
    for i in 0..n {
        let in_off = i * n;
        for j in 0..n {
            let jn_off = j * n;
            var s = 0.0;
            for k in 0..n { s += l[(in_off + k) & 63] * l[(jn_off + k) & 63]; }
            let d = abs(s - a[(in_off + j) & 63]);
            if d > mx { mx = d; }
        }
    }
    return mx;
}
