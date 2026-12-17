#!/usr/bin/env python3
"""Create decision-oriented summary figures for the FusionStor research report."""

import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/exploration/assets/summary"
SYNC = ROOT / "test_results_large/BertBase_b128_s512_g58"
ASYNC = ROOT / "test_results_large/BertBase_b128_s512_g58_async"
ATTENTION = ROOT / "test_results_large/BertBase_b128_s512_g58_async_attention"
OPTIMIZED = ROOT / "test_results_large/BertBase_b128_s512_g58_async_attention_cache28"
INCEPTION = ROOT / "test_results_large/InceptionV3_b512_h299_g58"


def rows(base, tag):
    path = base / "online" / f"{tag}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summary(base, tag, warmup=3):
    data = rows(base, tag)
    steady = data[warmup:] or data
    return {
        "median_ms": statistics.median(row["step_time_ms"] for row in steady),
        "peak_reserved_mb": max(row["peak_reserved_mb"] for row in data),
        "peak_allocated_mb": max(row["peak_allocated_mb"] for row in data),
    }


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = {"Subject": "FusionStor measured JSONL; see docs/exploration/FusionStor_Research_Report.md"}
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata=metadata)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", metadata=metadata)
    plt.close(fig)


def plot_memory_optimization():
    tags = ["AscendHook", "UNLIMITED", "L2_g44"]
    labels = ["L0 AscendHook", "L1 Unlimited", "L2 target=44GB"]
    variants = [
        ("Synchronous", SYNC, "#4C78A8"),
        ("Asynchronous (FFN only)", ASYNC, "#F28E2B"),
        ("Asynchronous + Q/K/V", ATTENTION, "#B07AA1"),
        ("Q/K/V + drain + cache28", OPTIMIZED, "#59A14F"),
    ]
    times = [[summary(base, tag)["median_ms"] for tag in tags] for _, base, _ in variants]
    memory = [[summary(base, tag)["peak_reserved_mb"] / 1024 for tag in tags] for _, base, _ in variants]
    x = np.arange(len(tags))
    width = 0.20
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, values, title, ylabel, fmt in [
        (axes[0], times, "(a) Median training step time", "Time (ms)", "{:.0f}"),
        (axes[1], memory, "(b) Peak reserved memory", "Reserved (GiB)", "{:.1f}"),
    ]:
        for index, ((label, _, color), values_for_variant) in enumerate(zip(variants, values)):
            bars = ax.bar(x + (index - 1) * width, values_for_variant, width,
                          label=label, color=color, zorder=3)
            for bar, value in zip(bars, values_for_variant):
                ax.text(bar.get_x() + bar.get_width()/2, value + ax.get_ylim()[1]*0.008,
                        fmt.format(value), ha="center", va="bottom", fontsize=6)
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", zorder=0)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
        ax.set_ylim(0, max(map(max, values)) * 1.20)
    fig.subplots_adjust(wspace=0.28)
    save(fig, "fig05_async_memory_optimization")


def plot_reserved_growth():
    variants = [
        ("Synchronous", SYNC, "#4C78A8"),
        ("Asynchronous (FFN only)", ASYNC, "#E15759"),
        ("Asynchronous + Q/K/V", ATTENTION, "#B07AA1"),
        ("Q/K/V + drain + cache28", OPTIMIZED, "#59A14F"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for label, base, color in variants:
        values = [row["peak_reserved_mb"] / 1024 for row in rows(base, "UNLIMITED")]
        ax.plot(range(1, len(values)+1), values, label=label, color=color, linewidth=1.5)
    ax.axhline(28, color="#666666", linestyle="--", linewidth=1.0,
               label="Cache trigger target (28GiB, configuration)")
    ax.set_title("L1 Unlimited: per-iteration peak Reserved")
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Peak Reserved (GiB)")
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    save(fig, "fig06_l1_reserved_growth")


def plot_correctness():
    variants = [("Sync", SYNC), ("Async", ASYNC), ("Async+cache28", OPTIMIZED)]
    tags = ["AscendHook", "UNLIMITED", "L2_g44"]
    labels = ["L0", "L1", "L2 g44"]
    values = []
    for _, base in variants:
        baseline = [row["loss"] for row in rows(base, "baseline")]
        values.append([
            max(abs(row["loss"] - reference) for row, reference in zip(rows(base, tag), baseline))
            for tag in tags
        ])
    x = np.arange(len(tags))
    width = 0.25
    colors = ["#4C78A8", "#F28E2B", "#59A14F"]
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    for index, ((label, _), color) in enumerate(zip(variants, colors)):
        bars = ax.bar(x + (index-1)*width, values[index], width, label=label, color=color, zorder=3)
        for bar, value in zip(bars, values[index]):
            ax.text(bar.get_x()+bar.get_width()/2, value*1.15, f"{value:.1e}",
                    ha="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 1e-5)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Maximum |loss - baseline| (absolute)")
    ax.set_title("End-to-end numerical consistency over 20 batches")
    ax.grid(axis="y", which="both", zorder=0)
    ax.legend()
    save(fig, "fig07_bert_loss_consistency")


def main():
    setup_style()
    plot_memory_optimization()
    plot_reserved_growth()
    plot_correctness()
    summary_data = {
        "sources": [str(SYNC), str(ASYNC), str(ATTENTION), str(OPTIMIZED), str(INCEPTION)],
        "figures": sorted(path.name for path in OUT.glob("*.png")),
    }
    (OUT / "summary_sources.json").write_text(json.dumps(summary_data, indent=2) + "\n")
    print(f"[REPORT-PLOTS] Wrote {OUT}")


if __name__ == "__main__":
    main()
