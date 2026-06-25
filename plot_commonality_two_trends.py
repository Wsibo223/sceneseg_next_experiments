#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate two simple trend plots from pixel_similarity_by_resolution.csv

Default input:
 /home/wsb/cv_project/sceneseg_next_experiments/outputs/commonality_matrix_epoch43/pixel_similarity_by_resolution.csv

Outputs:
 1) same_class_difference_trend.png / .pdf
 2) diff_over_same_ratio_trend.png / .pdf
 3) commonality_trend_summary.csv
"""

from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_CSV = (
    "/home/wsb/cv_project/sceneseg_next_experiments/"
    "outputs/commonality_matrix_epoch43/"
    "pixel_similarity_by_resolution.csv"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=DEFAULT_CSV, help="input csv path")
    parser.add_argument("--out_dir", default="", help="output directory")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def find_mae_col(columns):
    for c in columns:
        if c.strip().lower() == "normalized_mae":
            return c
    for c in columns:
        if "mae" in c.lower():
            return c
    raise KeyError(f"Cannot find MAE column. Columns are: {columns}")


def prepare_data(csv_path: Path):
    df = pd.read_csv(csv_path)

    mae_col = find_mae_col(df.columns.tolist())
    df = df.rename(columns={mae_col: "normalized_mae"})

    # Ignore 1x1 because it is degenerate for cosine similarity
    order = ["12x12", "6x6", "3x3", "1x1"]
    df = df[df["resolution"].isin(order)].copy()
    df["resolution"] = pd.Categorical(df["resolution"], categories=order, ordered=True)

    same_df = (
        df[df["pair"].str.contains("same class", case=False, na=False)]
        [["resolution", "normalized_mae"]]
        .rename(columns={"normalized_mae": "same_class_nmae"})
    )

    diff_df = (
        df[df["pair"].str.contains("different class", case=False, na=False)]
        [["resolution", "normalized_mae"]]
        .rename(columns={"normalized_mae": "different_class_nmae"})
    )

    summary = same_df.merge(diff_df, on="resolution", how="inner").sort_values("resolution")
    summary["diff_over_same_ratio"] = (
        summary["different_class_nmae"] / summary["same_class_nmae"]
    )

    first_same = float(summary.iloc[0]["same_class_nmae"])
    summary["same_class_drop_pct_vs_12x12"] = (
        (first_same - summary["same_class_nmae"]) / first_same * 100.0
    )
    return summary.reset_index(drop=True)


def plot_same_class(summary: pd.DataFrame, out_dir: Path, dpi: int):
    x = [r.replace("x", "×") for r in summary["resolution"].astype(str).tolist()]
    y = summary["same_class_nmae"].tolist()
    drop = summary["same_class_drop_pct_vs_12x12"].tolist()

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker="o", linewidth=2)

    for i, (yy, dd) in enumerate(zip(y, drop)):
        if i == 0:
            txt = f"{yy:.3f}"
        else:
            txt = f"{yy:.3f}\n(-{dd:.1f}%)"
        plt.text(i, yy + 0.015, txt, ha="center", fontsize=9)

    plt.xlabel("Matrix resolution after average pooling")
    plt.ylabel("Same-class normalized MAE")
    plt.title("Same-class difference decreases after pooling")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    png_path = out_dir / "same_class_difference_trend.png"
    pdf_path = out_dir / "same_class_difference_trend.pdf"
    plt.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()


def plot_ratio(summary: pd.DataFrame, out_dir: Path, dpi: int):
    x = [r.replace("x", "×") for r in summary["resolution"].astype(str).tolist()]
    y = summary["diff_over_same_ratio"].tolist()

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker="o", linewidth=2)

    for i, yy in enumerate(y):
        plt.text(i, yy + max(y) * 0.03, f"{yy:.2f}", ha="center", fontsize=9)

    plt.xlabel("Matrix resolution after average pooling")
    plt.ylabel("Different-class / same-class difference ratio")
    plt.title("Cross-class separability becomes clearer")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    png_path = out_dir / "diff_over_same_ratio_trend.png"
    pdf_path = out_dir / "diff_over_same_ratio_trend.pdf"
    plt.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()


def main():
    args = parse_args()
    csv_path = Path(args.csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else csv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = prepare_data(csv_path)

    plot_same_class(summary, out_dir, args.dpi)
    plot_ratio(summary, out_dir, args.dpi)

    csv_out = out_dir / "commonality_trend_summary.csv"
    summary.to_csv(csv_out, index=False)

    print("Done.")
    print("Input :", csv_path)
    print("Out dir:", out_dir)
    print("Saved :")
    print(" -", out_dir / "same_class_difference_trend.png")
    print(" -", out_dir / "same_class_difference_trend.pdf")
    print(" -", out_dir / "diff_over_same_ratio_trend.png")
    print(" -", out_dir / "diff_over_same_ratio_trend.pdf")
    print(" -", csv_out)


if __name__ == "__main__":
    main()
