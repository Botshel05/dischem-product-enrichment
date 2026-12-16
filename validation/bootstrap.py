"""Paired bootstrap over validation products: how often does version X beat version Y?

  python bootstrap.py <gold.csv> <val_masked.csv> <val_full.csv> <name=pred.csv> [<name=pred.csv> ...] [--out results.csv]

Each product's overall score (mean over its scored fields, see evaluate.py) is computed for every version, then
products are resampled with replacement 5,000 times (seed 0). For every pair against the first version listed, it reports
the mean gain, a 95% interval and the share of resamples where the gain is positive.
The prediction files are not in this repository because they contain text derived from the competition data.
"""
import argparse
import numpy as np
import pandas as pd
import evaluate as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold"); ap.add_argument("masked"); ap.add_argument("full")
    ap.add_argument("preds", nargs="+", help="name=path; the first one is the reference")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    per = {}
    for item in a.preds:
        name, path = item.split("=", 1)
        _, df = E.score(path, a.gold, a.masked, a.full, quiet=True)
        per[name] = df.set_index("id")["overall"]
    names = list(per)
    ref = per[names[0]]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ref), size=(a.n, len(ref)))
    rows = []
    for name in names[1:]:
        d = (per[name] - ref).loc[ref.index].values
        bs = d[idx].mean(axis=1)
        rows.append({"version": name, "vs": names[0], "mean_gain": d.mean(), "ci95_low": np.percentile(bs, 2.5),
                     "ci95_high": np.percentile(bs, 97.5), "p_gain_positive": (bs > 0).mean(), "n_products": len(d)})
    res = pd.DataFrame(rows).round(4)
    print(res.to_string(index=False))
    if a.out:
        res.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
