#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
根据 pixel_similarity_by_resolution.csv 绘制“共性—特性权衡”分析图。

默认输入：
/home/wsb/cv_project/sceneseg_next_experiments/outputs/commonality_matrix_epoch43/pixel_similarity_by_resolution.csv

输出：
1. commonality_specificity_analysis.png
2. commonality_specificity_analysis.pdf
3. commonality_specificity_summary.csv

图中只使用 12×12、6×6、3×3，自动排除 1×1：
- 1×1 已经失去空间结构；
- 单标量余弦相似度会退化为 1，不适合解释该问题。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_CSV = (
    "/home/wsb/cv_project/sceneseg_next_experiments/"
    "outputs/commonality_matrix_epoch43/"
    "pixel_similarity_by_resolution.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=DEFAULT_CSV, help="输入 CSV 路径")
    parser.add_argument(
        "--out_dir",
        default="",
        help="输出目录；默认与输入 CSV 位于同一目录",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG 输出分辨率",
    )
    return parser.parse_args()


def find_mae_column(columns: list[str]) -> str:
    """兼容 normalized_mae 或误带其他字符串的列名。"""
    exact_candidates = [
        "normalized_mae",
        "normalized_MAE",
        "nmae",
        "NMAE",
    ]
    for candidate in exact_candidates:
        if candidate in columns:
            return candidate

    fuzzy = [
        column
        for column in columns
        if "mae" in column.lower()
    ]
    if len(fuzzy) == 1:
        return fuzzy[0]
    if not fuzzy:
        raise KeyError(
            "CSV 中没有找到 normalized_mae 列。现有列："
            + ", ".join(columns)
        )
    raise KeyError(
        "发现多个可能的 MAE 列，请手动检查："
        + ", ".join(fuzzy)
    )


def prepare_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required = {"resolution", "pair"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"CSV 缺少列：{sorted(missing)}")

    mae_col = find_mae_column(df.columns)
    df = df.rename(columns={mae_col: "normalized_mae"})

    # 只保留具有空间结构的三种分辨率。
    order = ["12x12", "6x6", "3x3"]
    df = df[df["resolution"].isin(order)].copy()
    df["resolution"] = pd.Categorical(
        df["resolution"],
        categories=order,
        ordered=True,
    )

    same = (
        df[df["pair"].str.contains("same class", case=False, na=False)]
        [["resolution", "normalized_mae"]]
        .rename(columns={"normalized_mae": "same_class_nmae"})
    )
    different = (
        df[df["pair"].str.contains("different class", case=False, na=False)]
        [["resolution", "normalized_mae"]]
        .rename(columns={"normalized_mae": "different_class_nmae"})
    )

    summary = same.merge(different, on="resolution", how="inner")
    summary = summary.sort_values("resolution").reset_index(drop=True)
    summary["separation_ratio"] = (
        summary["different_class_nmae"]
        / summary["same_class_nmae"]
    )

    if len(summary) != 3:
        raise ValueError(
            "没有正确获得 12x12、6x6、3x3 的同类和异类数据。"
        )

    return summary


def percent_drop(first: float, last: float) -> float:
    return (first - last) / first * 100.0


def setup_chinese_font() -> None:
    # 按常见 Linux 中文字体顺序回退。
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Source Han Sans CN",
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def plot_analysis(
    summary: pd.DataFrame,
    output_png: Path,
    output_pdf: Path,
    dpi: int,
) -> None:
    setup_chinese_font()

    resolutions = summary["resolution"].astype(str).tolist()
    same = summary["same_class_nmae"].to_numpy()
    different = summary["different_class_nmae"].to_numpy()
    ratio = summary["separation_ratio"].to_numpy()

    drop = percent_drop(same[0], same[-1])
    ratio_gain = ratio[-1] / ratio[0]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5.8),
        gridspec_kw={"width_ratios": [1.15, 1]},
    )

    # 左图：同类与异类的 nMAE。
    ax = axes[0]
    x = np.arange(len(resolutions))

    ax.plot(
        x,
        same,
        marker="o",
        markersize=8,
        linewidth=2.4,
        label="同类区域 A–B",
    )
    ax.plot(
        x,
        different,
        marker="s",
        markersize=7,
        linewidth=2.4,
        linestyle="--",
        label="异类区域 A–C",
    )

    for index, value in enumerate(same):
        ax.annotate(
            f"{value:.4f}",
            (x[index], value),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )
    for index, value in enumerate(different):
        ax.annotate(
            f"{value:.4f}",
            (x[index], value),
            xytext=(0, -18),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )

    ax.annotate(
        f"同类差异下降 {drop:.1f}%",
        xy=(x[-1], same[-1]),
        xytext=(x[0] + 0.35, same[0] + 0.18),
        arrowprops={
            "arrowstyle": "->",
            "linewidth": 1.6,
        },
        fontsize=11,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [item.replace("x", "×") for item in resolutions]
    )
    ax.set_xlabel("平均池化后的矩阵分辨率")
    ax.set_ylabel("归一化平均绝对误差（nMAE）")
    ax.set_title("局部细节减少后，同类区域差异显著缩小")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="center right")
    ax.set_ylim(0, max(different) * 1.14)

    # 右图：异类/同类差异比。
    ax = axes[1]
    bars = ax.bar(
        x,
        ratio,
        width=0.55,
    )

    for bar, value in zip(bars, ratio):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.35,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.annotate(
        f"由 {ratio[0]:.2f} 提升至 {ratio[-1]:.2f}\n"
        f"相对提升 {ratio_gain:.2f} 倍",
        xy=(x[-1], ratio[-1]),
        xytext=(x[0] + 0.2, ratio[-1] * 0.68),
        arrowprops={
            "arrowstyle": "->",
            "linewidth": 1.6,
        },
        fontsize=11,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [item.replace("x", "×") for item in resolutions]
    )
    ax.set_xlabel("平均池化后的矩阵分辨率")
    ax.set_ylabel("异类差异 ÷ 同类差异")
    ax.set_title("类别间相对可分性持续增强")
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, ratio.max() * 1.22)

    fig.suptitle(
        "空间聚合抑制局部特性，并突出类别共性",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "注：仅展示 12×12、6×6、3×3；1×1 已失去空间结构，因此不纳入分析。",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.055, 1, 0.93))
    fig.savefig(
        output_png,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        output_pdf,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到输入文件：{csv_path}")

    output_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else csv_path.parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = prepare_data(csv_path)

    summary_path = output_dir / "commonality_specificity_summary.csv"
    png_path = output_dir / "commonality_specificity_analysis.png"
    pdf_path = output_dir / "commonality_specificity_analysis.pdf"

    summary.to_csv(summary_path, index=False)
    plot_analysis(summary, png_path, pdf_path, args.dpi)

    drop = percent_drop(
        summary.loc[0, "same_class_nmae"],
        summary.loc[len(summary) - 1, "same_class_nmae"],
    )

    print("\n处理完成")
    print(f"输入 CSV：{csv_path}")
    print(f"汇总数据：{summary_path}")
    print(f"PNG 图：  {png_path}")
    print(f"PDF 图：  {pdf_path}")
    print()
    print(
        "同类区域差异："
        f"{summary.loc[0, 'same_class_nmae']:.4f} → "
        f"{summary.loc[len(summary)-1, 'same_class_nmae']:.4f}"
    )
    print(f"下降比例：{drop:.1f}%")
    print(
        "异类/同类差异比："
        f"{summary.loc[0, 'separation_ratio']:.2f} → "
        f"{summary.loc[len(summary)-1, 'separation_ratio']:.2f}"
    )


if __name__ == "__main__":
    main()
