namespace linalg_cholesky_core;

import std;
import math;

fn llt_error(a: const f64[:], l: const f64[:], n: i64) -> f64 {
    var mx = 0.0;
    for i in 0..n {
        for j in 0..n {
            var s = 0.0;
            for k in 0..n { s += l[i * n + k] * l[j * n + k]; }
            let d = abs(s - a[i * n + j]);
            if d > mx { mx = d; }
        }
    }
    return mx;
}
