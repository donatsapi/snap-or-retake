"""Out-of-fold RMSE: the validation files of one experiment in, one pooled RMSE out.

    python scripts/oof.py models/reference
    python scripts/oof.py models/resnet18_lr models/resnet18_lr_768   # an ensemble: predictions averaged

Only eval_ok photographs count. Every folder must hold the four fold files of one experiment.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def load(folder, pattern):
    files = sorted(Path(folder).glob(pattern))
    if len(files) != 4:
        sys.exit(f"{len(files)} validation files in {folder}, expected 4")
    df = pd.concat([pd.read_csv(f).assign(fold=f.name.split("_fold")[1][0]) for f in files],
                   ignore_index=True)
    if df["image_id"].duplicated().any():
        sys.exit(f"some photographs are in more than one validation file of {folder}")
    return df.set_index("image_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+",
                    help="the --out folder of an experiment; several folders = an ensemble, predictions averaged")
    ap.add_argument("--pattern", default="*_fold[0-9]_*_val.csv")
    a = ap.parse_args()

    runs = [load(f, a.pattern) for f in a.folders]
    df = runs[0].copy()
    for r in runs[1:]:
        if set(r.index) != set(df.index):
            sys.exit("the experiments do not cover the same photographs")
    df["pred"] = np.mean([r.loc[df.index, "pred"].to_numpy() for r in runs], axis=0)
    df = df[df["eval_ok"] == 1]

    for k, g in df.groupby("fold"):
        print(f"fold {k}  n={len(g):4d}  RMSE {rmse(g['usability'], g['pred']):.4f}")

    print("\nby family (worst first):")
    fam = df.groupby("family")[["usability", "pred"]].apply(
        lambda g: pd.Series({"n": len(g), "rmse": rmse(g["usability"], g["pred"])}))
    print(fam.sort_values("rmse", ascending=False).to_string(float_format="%.4f"))

    print(f"\nout-of-fold RMSE ({len(df)} photographs): {rmse(df['usability'], df['pred']):.4f}")


if __name__ == "__main__":
    main()
