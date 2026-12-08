"""Out-of-fold RMSE: the validation files of one experiment in, one pooled RMSE out.

    python scripts/oof.py models/reference
    python scripts/oof.py models/my_try --pred prediction --target target
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def pick(columns, wanted, keys):
    if wanted:
        return wanted if wanted in columns else None
    for c in columns:
        if any(k == c.lower() or k in c.lower() for k in keys):
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="the --out folder of the experiment, e.g. models/reference")
    ap.add_argument("--pattern", default="*_val.csv")
    ap.add_argument("--pred", help="prediction column (guessed if omitted)")
    ap.add_argument("--target", help="label column (guessed if omitted)")
    a = ap.parse_args()

    files = sorted(Path(a.folder).glob(a.pattern))
    if not files:
        sys.exit(f"no {a.pattern} in {a.folder}")
    if len(files) != 4:
        print(f"warning: {len(files)} validation files, expected 4")

    df = pd.concat([pd.read_csv(f).assign(file=f.name) for f in files], ignore_index=True)
    if "eval_ok" in df.columns:
        df = df[df["eval_ok"] == 1]
    pred = pick(df.columns, a.pred, ("pred",))
    target = pick(df.columns, a.target, ("target", "label", "usability", "score", "y_true"))
    if pred is None or target is None or pred == target:
        sys.exit(f"columns are {list(df.columns)}: name them with --pred and --target")

    if "image_id" in df.columns and df["image_id"].duplicated().any():
        print("warning: some photographs are in more than one validation file")

    for name, g in df.groupby("file"):
        print(f"{name:45s} n={len(g):4d}  RMSE {rmse(g[target], g[pred]):.4f}")

    if "family" in df.columns:
        print("\nby family (worst first):")
        fam = df.groupby("family").apply(lambda g: pd.Series({"n": len(g), "rmse": rmse(g[target], g[pred])}))
        print(fam.sort_values("rmse", ascending=False).to_string(float_format="%.4f"))

    print(f"\nout-of-fold RMSE ({len(df)} photographs): {rmse(df[target], df[pred]):.4f}")


if __name__ == "__main__":
    main()
