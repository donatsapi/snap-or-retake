"""Re-predict the validation folds of an experiment from its four fold checkpoints.

    python scripts/predict_val.py models/resnet18_lr --out models/resnet18_lr_tta --tta

Writes one *_val.csv per fold into --out, in the format train.py writes, so that
scripts/oof.py measures them. Each checkpoint predicts only the fold it was not
trained on.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from src.data import TARGET, Photos, assign_folds, cache_path, train_table
from src.evaluate import predict, rmse
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-predict the validation folds of one experiment")
    ap.add_argument("folder", help="the --out folder of the four fold runs")
    ap.add_argument("--out", required=True, help="where the new *_val.csv files go")
    ap.add_argument("--tta", action="store_true", help="also predict the mirrored photograph and average")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    cks = sorted(Path(a.folder).glob("*_fold[0-9]_*.pt"))
    if len(cks) != 4:
        raise SystemExit(f"{len(cks)} fold checkpoints in {a.folder}, expected 4")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for ck in cks:
        k = int(ck.stem.split("_fold")[1][0])
        model, cfg = load_checkpoint(ck)
        df = train_table(cfg)
        df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
        va = df[df["fold"] == k]
        dl = DataLoader(Photos([cache_path(cfg, "train", i) for i in va["image_id"]],
                               size=cfg["data"]["image_size"]),
                        batch_size=a.batch_size, num_workers=a.workers)
        p = predict(model, dl, cfg["train"]["amp"], tta=a.tta)
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / f"{ck.stem}_val.csv", index=False)
        ok = res["eval_ok"] == 1
        print(f"{ck.name}: fold {k}, RMSE {rmse(res.loc[ok, TARGET], res.loc[ok, 'pred']):.4f} "
              f"on {int(ok.sum())} photographs (eval_ok)")


if __name__ == "__main__":
    main()
