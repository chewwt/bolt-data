"""
Confidence intervals for Spearman's rho.

Provides `spearman_ci()` for use in other scripts, and a small CLI that reads a
CSV of ground-truth / predicted columns, RECOMPUTES Spearman rho (so you can
confirm it matches a reported/table value), and reports a confidence interval.

Two CI methods:
  - fisher  : analytic, via Fisher z-transform with the Bonett-Wright (2000)
              standard error for Spearman rho, SE_z = sqrt((1 + rho^2/2)/(n-3)).
  - bootstrap: percentile CI from resampling (x, y) pairs with replacement.

Examples (run from repo root):

  # Data-mixture emulator val set (3 outputs -> 3 rho + CIs), check against README
  python -m bolt_data.common.spearman_ci \\
      --csv bolt_data/data_mixture/out_qwen4b/val_set_residuals_FeatureNet_run3014.csv \\
      --true_col gt_0,gt_1,gt_2 --pred_col predicted_0,predicted_1,predicted_2 \\
      --labels ifeval,math,code --expected 0.721,0.779,0.721 --n_boot 5000

  # Single-output emulator residuals CSV
  python -m bolt_data.common.spearman_ci \\
      --csv path/to/val_set_residuals.csv --true_col gt --pred_col predicted \\
      --expected 0.905
"""
import argparse

import numpy as np
from scipy.stats import norm, spearmanr


def spearman_ci(y_true, y_pred, alpha=0.05, method="fisher", n_boot=5000, seed=0):
    """Spearman rho and a (1 - alpha) confidence interval.

    Returns dict with keys: rho, ci_low, ci_high, n, method, alpha.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    n = len(y_true)
    if n < 4:
        raise ValueError(f"need at least 4 paired points for a CI, got {n}")

    rho = float(spearmanr(y_true, y_pred).statistic)

    if method == "fisher":
        z = np.arctanh(np.clip(rho, -0.999999, 0.999999))
        se_z = np.sqrt((1.0 + rho**2 / 2.0) / (n - 3))  # Bonett & Wright (2000)
        z_crit = norm.ppf(1.0 - alpha / 2.0)
        ci_low, ci_high = np.tanh([z - z_crit * se_z, z + z_crit * se_z])
    elif method == "bootstrap":
        rng = np.random.default_rng(seed)
        boot = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            boot[b] = spearmanr(y_true[idx], y_pred[idx]).statistic
        ci_low, ci_high = np.nanpercentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    else:
        raise ValueError(f"unknown method {method!r} (use 'fisher' or 'bootstrap')")

    return dict(rho=rho, ci_low=float(ci_low), ci_high=float(ci_high),
                n=n, method=method, alpha=alpha)


def _split(s):
    return [c.strip() for c in s.split(",")] if s else []


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="CSV with true & predicted columns")
    p.add_argument("--true_col", required=True,
                   help="ground-truth column(s), comma-separated for multi-output")
    p.add_argument("--pred_col", required=True,
                   help="predicted column(s), comma-separated (paired with --true_col)")
    p.add_argument("--labels", default="", help="optional names per output pair")
    p.add_argument("--expected", default="",
                   help="optional expected rho per output, to confirm the match")
    p.add_argument("--alpha", type=float, default=0.05, help="1-alpha CI (default 95%%)")
    p.add_argument("--n_boot", type=int, default=0,
                   help="if >0, also report a bootstrap percentile CI")
    p.add_argument("--tol", type=float, default=1e-3,
                   help="max |rho - expected| to count as a match (default 1e-3)")
    args = p.parse_args()

    import pandas as pd
    df = pd.read_csv(args.csv)

    true_cols, pred_cols = _split(args.true_col), _split(args.pred_col)
    if len(true_cols) != len(pred_cols):
        p.error("--true_col and --pred_col must have the same number of columns")
    labels = _split(args.labels) or [f"output{i}" for i in range(len(true_cols))]
    expected = [float(e) for e in _split(args.expected)] if args.expected else []

    conf = int(round((1 - args.alpha) * 100))
    print(f"file: {args.csv}   ({len(df)} rows)\n")
    all_ok = True
    for i, (tc, pc) in enumerate(zip(true_cols, pred_cols)):
        r = spearman_ci(df[tc], df[pc], alpha=args.alpha, method="fisher")
        line = (f"{labels[i]:>8s}: rho = {r['rho']:.4f}   "
                f"{conf}% CI (fisher) = [{r['ci_low']:.4f}, {r['ci_high']:.4f}]   n={r['n']}")
        if expected:
            diff = abs(r["rho"] - expected[i])
            ok = diff <= args.tol
            all_ok &= ok
            line += f"   expected {expected[i]:.4f}  ->  {'MATCH' if ok else f'MISMATCH (d={diff:.4f})'}"
        print(line)
        if args.n_boot > 0:
            rb = spearman_ci(df[tc], df[pc], alpha=args.alpha,
                             method="bootstrap", n_boot=args.n_boot)
            print(f"{'':>8s}  {conf}% CI (bootstrap, {args.n_boot}) = "
                  f"[{rb['ci_low']:.4f}, {rb['ci_high']:.4f}]")

    if expected:
        print("\n" + ("All rho match expected." if all_ok else "Some rho DID NOT match."))


if __name__ == "__main__":
    main()
