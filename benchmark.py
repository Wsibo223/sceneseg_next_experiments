from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.models import MODEL_INFO

DEFAULT_MODELS_6 = [
    "deeplabv3_r50", "deeplabv3plus_r50", "pspnet_r50", "segformer_b0", "scenesegnet"
]
DEFAULT_MODELS_150 = ["deeplabv3_r50", "deeplabv3plus_r50", "segformer_b0", "scenesegnet"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--task", choices=["ade20k6", "ade20k150"], required=True)
    p.add_argument("--out_root", required=True)
    p.add_argument("--models", nargs="+", choices=list(MODEL_INFO), default=None)
    p.add_argument("--gpu", default="0")
    p.add_argument("--img_size", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--early_stop", type=int, default=18)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--max_val", type=int, default=0)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def recommended_batch(model: str, size: int) -> int:
    info = MODEL_INFO[model]
    return info.recommended_batch_384 if size <= 384 else info.recommended_batch_512


def accumulation_for(batch: int, target_effective: int = 48) -> int:
    return max(1, round(target_effective / batch))


def main():
    args = parse_args()
    models = args.models or (DEFAULT_MODELS_6 if args.task == "ade20k6" else DEFAULT_MODELS_150)
    img_size = args.img_size or (384 if args.task == "ade20k6" else 512)
    epochs = args.epochs or (90 if args.task == "ade20k6" else 80)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    for model in models:
        out_dir = out_root / model
        done = out_dir / "best_metrics.json"
        if done.exists() and not args.force:
            print(f"[SKIP] {model}: {done} exists")
            continue
        batch = recommended_batch(model, img_size)
        accum = accumulation_for(batch)
        lr = 6e-5 if model == "segformer_b0" else 1e-4
        cmd = [
            sys.executable, "train.py",
            "--data_root", args.data_root,
            "--task", args.task,
            "--model", model,
            "--out_dir", str(out_dir),
            "--img_size", str(img_size),
            "--epochs", str(epochs),
            "--batch_size", str(batch),
            "--accum_steps", str(accum),
            "--workers", str(args.workers),
            "--lr", str(lr),
            "--early_stop", str(args.early_stop),
            "--seed", str(args.seed),
            "--precision", "fp16",
        ]
        if args.max_train:
            cmd += ["--max_train", str(args.max_train)]
        if args.max_val:
            cmd += ["--max_val", str(args.max_val)]
        print("\n[RUN]", " ".join(cmd))
        result = subprocess.run(cmd, cwd=Path(__file__).resolve().parent, env=env)
        if result.returncode != 0:
            raise SystemExit(f"Training failed for {model} with code {result.returncode}")

    rows = []
    for model in models:
        path = out_root / model / "best_metrics.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        print("No completed results found.")
        return
    df = pd.DataFrame(rows)
    preferred = [
        "model", "display_name", "architecture_year", "architecture_source", "code_source",
        "epoch", "pixel_acc", "miou", "miou_fg", "mean_acc", "checkpoint",
    ]
    class_cols = [c for c in df.columns if c.startswith("iou_")]
    cols = [c for c in preferred if c in df.columns] + class_cols
    df = df[cols].sort_values("miou_fg" if args.task == "ade20k6" else "miou", ascending=False)
    df.to_csv(out_root / "benchmark_results.csv", index=False)
    (out_root / "benchmark_results.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    print("\n", df.to_string(index=False))
    print(f"\nSaved: {out_root / 'benchmark_results.csv'}")


if __name__ == "__main__":
    main()
