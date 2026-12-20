import std;
import math;
import linalg_cholesky from "..";

fn main() {
    let a = [4.0, 2.0, 2.0, 5.0];
    let r = linalg_cholesky::factor_spd(a[..], 2);
    assert(r.ok && abs(r.l[0] - 2.0) < 1.0e-12 && abs(r.l[2] - 1.0) < 1.0e-12 && abs(r.l[3] - 2.0) < 1.0e-12 && r.recon_err < 1.0e-12);

    let non_spd = [1.0, 2.0, 2.0, 1.0];
    let bad = linalg_cholesky::factor_spd(non_spd[..], 2);
    assert(!bad.ok && bad.rc == 4);
    assert(linalg_cholesky::cholesky_diagnostic(bad.rc) == "matrix is not positive definite");

    let id = [9.0, 0.0, 0.0, 16.0];
    let r2 = linalg_cholesky::factor_spd(id[..], 2);
    assert(r2.ok && abs(r2.l[0] - 3.0) < 1.0e-12 && abs(r2.l[3] - 4.0) < 1.0e-12);
    print("E2E OK");
}
