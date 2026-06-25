#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simple trend line plot for pixel_similarity_by_resolution.csv

Default input:
 /home/wsb/cv_project/sceneseg_next_experiments/outputs/commonality_matrix_epoch43/pixel_similarity_by_resolution.csv

Outputs:
 1) pixel_similarity_trend_simple.png
 2) pixel_similarity_trend_simple.pdf
 3) pixel_similarity_trend_summary.csv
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

    order = ["12x12", "6x6", "3x3"]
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
    summary["ratio_diff_over_same"] = (
        summary["different_class_nmae"] / summary["same_class_nmae"]
    )
    return summary.reset_index(drop=True)


def main():
    args = parse_args()
    csv_path = Path(args.csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else csv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = prepare_data(csv_path)

    x = [r.replace("x", "×") for r in summary["resolution"].astype(str).tolist()]
    y_same = summary["same_class_nmae"].tolist()
    y_diff = summary["different_class_nmae"].tolist()

    plt.figure(figsize=(8, 5))
    plt.plot(x, y_same, marker="o", linewidth=2, label="A-B same class")
    plt.plot(x, y_diff, marker="o", linewidth=2, label="A-C different class")

    for i, y in enumerate(y_same):
        plt.text(i, y + 0.015, f"{y:.3f}", ha="center", fontsize=9)
    for i, y in enumerate(y_diff):
        plt.text(i, y + 0.015, f"{y:.3f}", ha="center", fontsize=9)

    plt.xlabel("Matrix resolution after average pooling")
    plt.ylabel("Normalized MAE")
    plt.title("Pixel similarity trend")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    png_path = out_dir / "pixel_similarity_trend_simple.png"
    pdf_path = out_dir / "pixel_similarity_trend_simple.pdf"
    csv_out = out_dir / "pixel_similarity_trend_summary.csv"

    plt.savefig(png_path, dpi=args.dpi, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    summary.to_csv(csv_out, index=False)

    print("Done.")
    print("Input:", csv_path)
    print("PNG  :", png_path)
    print("PDF  :", pdf_path)
    print("CSV  :", csv_out)


if __name__ == "__main__":
    main()
