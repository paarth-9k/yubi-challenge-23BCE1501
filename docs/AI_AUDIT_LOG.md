# AI Assistance Audit Log

This log records real defects encountered during development when a test failed due to our own wrong logic or assumption, along with symptom, root cause, fix, and regression test.

## Incident 1: Global Non-Locality in `NATURAL_CUBIC_ZERO` Curve Bootstrapping

- **Symptom**: `tests/invariants/test_inv_10.py::test_inv_10_curve_and_bootstrap[NATURAL_CUBIC_ZERO]` failed with par-bond repricing error `2.96e-6 > 1e-10` (while `LINEAR_ZERO` and `LOG_LINEAR_DF` passed).
- **Root Cause**: Pillar-by-pillar sequential bootstrapping assumes local interpolation: solving pillar `k+1` must not alter `DF(t)` for `t <= t_k`. A natural cubic spline is global — adding pillar `k+1` shifts spline second derivatives on earlier intervals `[0, t_k]`, breaking par repricing on earlier benchmarks.
- **Fix**: Added a global multi-dimensional root refinement step (`scipy.optimize.root`) after the initial sequential pass in `src/yubi_bonds/curves/bootstrap.py` when `method == InterpMethod.NATURAL_CUBIC_ZERO`, solving all pillar zero rates simultaneously to `tol=1e-13`.
- **Regression Test**: `tests/invariants/test_inv_10.py::test_inv_10_curve_and_bootstrap` (parametrized over all three `InterpMethod` values, asserting `< 1e-10` repricing error on every benchmark pillar).
