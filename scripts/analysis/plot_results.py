#!/usr/bin/env python3
"""Generate thesis Results-chapter figures from formalized JSON + cyto_bench."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FORM = ROOT / "results" / "formalized"
ARCH = ROOT / "archive" / "ungated_mcp" / "results" / "formalized"
CYTO_CSV = ROOT / "results" / "latency" / "cyto_bench.csv"
OUT_DIR = ROOT / "docs" / "Project_Definition__Master_Thesis_" / "images"

# Table 1 (paper) baselines — DEV for development plots, TEST for held-out plots
T5_EX, T5_EXSOFT = 36.7, 47.0
GPT4_EX, GPT4_EXSOFT = 40.4, 53.0
T5_EX_TEST, T5_EXSOFT_TEST = 33.9, 46.3
GPT4_EX_TEST, GPT4_EXSOFT_TEST = 38.9, 53.0

MODEL_FILES = {
    "qwen3.8:27b": "qwen3_8_27b",
    "qwen2.5-coder:32b": "qwen2_5-coder_32b",
    "qwen2.5-coder:14b": "qwen2_5-coder_14b",
    "qwen3-coder:30b": "qwen3-coder_30b",
    "qwen2.5-coder:7b": "qwen2_5-coder_7b",
}

# Colourful palette consistent with multi-series thesis figures
MODEL_COLORS = {
    "qwen3.8:27b": "#e41a1c",
    "qwen2.5-coder:32b": "#377eb8",
    "qwen2.5-coder:14b": "#4daf4a",
    "qwen3-coder:30b": "#984ea3",
    "qwen2.5-coder:7b": "#ff7f00",
}

KS = [5, 10, 15, 20, 25, 30, 40, 50, 100, 150, 200]


def load_scores(method: str, model_file: str, split: str = "dev", base: Path | None = None) -> dict | None:
    base = base or FORM
    path = base / method / f"{model_file}_{split}.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return data["scores"]


def method_for_k(k: int) -> str:
    return "rag_few_shot" if k == 5 else f"rag_few_shot_k{k}"


def load_cyto() -> list[dict]:
    import csv

    rows: list[dict] = []
    with CYTO_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.35, linestyle="--")


def _series_for_metric(
    metric: str, *, split: str = "dev"
) -> dict[str, tuple[list[int], list[float]]]:
    out: dict[str, tuple[list[int], list[float]]] = {}
    for label, fname in MODEL_FILES.items():
        xs: list[int] = []
        ys: list[float] = []
        for k in KS:
            scores = load_scores(method_for_k(k), fname, split=split)
            if scores is None:
                continue
            xs.append(k)
            ys.append(float(scores[metric]))
        if xs:
            out[label] = (xs, ys)
    return out


def _plot_k_metric(
    metric: str,
    *,
    split: str,
    marker: str,
    ylabel: str,
    t5: float,
    gpt4: float,
    ylim: tuple[float, float],
    out_name: str,
) -> Path:
    series = _series_for_metric(metric, split=split)
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for label, (xs, ys) in series.items():
        ax.plot(
            xs,
            ys,
            f"{marker}-",
            color=MODEL_COLORS[label],
            linewidth=2.1,
            markersize=5.5,
            label=label,
        )
    ax.axhline(
        t5,
        color="#7b241c",
        linestyle=":",
        linewidth=1.6,
        label=f"OverpassT5 ({t5})",
    )
    ax.axhline(
        gpt4,
        color="#1a1a1a",
        linestyle="-.",
        linewidth=1.6,
        label=f"GPT-4 ({gpt4})",
    )
    ax.set_xlabel("Retrieved exemplars $k$")
    ax.set_ylabel(ylabel)
    scored_ks = sorted({k for xs, _ in series.values() for k in xs})
    xticks = scored_ks if split == "test" and scored_ks else KS
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(k) for k in xticks], rotation=45, ha="right")
    ax.set_ylim(*ylim)
    style_axes(ax)
    ax.legend(loc="lower right", fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    out = OUT_DIR / out_name
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_k_exsoft() -> Path:
    return _plot_k_metric(
        "EXSOFT",
        split="dev",
        marker="o",
        ylabel="EXSOFT (%)",
        t5=T5_EXSOFT,
        gpt4=GPT4_EXSOFT,
        ylim=(38, 58),
        out_name="rag_k_exsoft_curve.png",
    )


def plot_k_ex() -> Path:
    return _plot_k_metric(
        "EX",
        split="dev",
        marker="s",
        ylabel="EX (%)",
        t5=T5_EX,
        gpt4=GPT4_EX,
        ylim=(28, 48),
        out_name="rag_k_ex_curve.png",
    )


def plot_k_exsoft_test() -> Path:
    return _plot_k_metric(
        "EXSOFT",
        split="test",
        marker="o",
        ylabel="EXSOFT (%)",
        t5=T5_EXSOFT_TEST,
        gpt4=GPT4_EXSOFT_TEST,
        ylim=(38, 58),
        out_name="rag_k_exsoft_curve_test.png",
    )


def plot_k_ex_test() -> Path:
    return _plot_k_metric(
        "EX",
        split="test",
        marker="s",
        ylabel="EX (%)",
        t5=T5_EX_TEST,
        gpt4=GPT4_EX_TEST,
        ylim=(28, 48),
        out_name="rag_k_ex_curve_test.png",
    )


def plot_mcp_flips() -> Path:
    # Verified paired flips vs matched RAG k=20 on DEV for qwen3.8:27b
    labels = ["ungated MCP $k$=20"]
    fixed = [19]
    broken = [129]
    unchanged = [852]
    x = np.arange(len(labels))
    width = 0.45
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.bar(x, fixed, width, label="Fixed ($0\\to1$)", color="#1e8449")
    ax.bar(x, broken, width, bottom=fixed, label="Broken ($1\\to0$)", color="#922b21")
    ax.bar(
        x,
        unchanged,
        width,
        bottom=np.array(fixed) + np.array(broken),
        label="Unchanged",
        color="#aeb6bf",
    )
    for i, (f, b) in enumerate(zip(fixed, broken)):
        ax.text(i, f / 2, str(f), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(i, f + b / 2, str(b), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of DEV examples ($N=1000$)")
    ax.set_ylim(0, 1100)
    style_axes(ax)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    out = OUT_DIR / "mcp_ex_flips.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_mcp_vs_rag() -> Path:
    # Matched comparisons for 27B where available
    ungated_path = ARCH / "rag_mcp_k20" / "qwen3_8_27b_dev_ungated.json"
    gated_path = ARCH / "rag_mcp_k20" / "qwen3_8_27b_dev.json"
    with ungated_path.open(encoding="utf-8") as f:
        ungated = json.load(f)["scores"]
    with gated_path.open(encoding="utf-8") as f:
        gated = json.load(f)["scores"]
    items = [
        ("RAG $k$=20", load_scores("rag_few_shot_k20", "qwen3_8_27b")),
        ("Ungated MCP $k$=20", ungated),
        ("Gated MCP $k$=20", gated),
        ("RAG $k$=30", load_scores("rag_few_shot_k30", "qwen3_8_27b")),
        ("RAG $k$=40", load_scores("rag_few_shot_k40", "qwen3_8_27b")),
        ("Live MCP $k$=40", load_scores("rag_mcp_k40", "qwen3_8_27b")),
        ("RAG $k$=150", load_scores("rag_few_shot_k150", "qwen3_8_27b")),
    ]

    labels = [a for a, _ in items]
    ex = [s["EX"] for _, s in items]
    soft = [s["EXSOFT"] for _, s in items]
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    ax.bar(x - width / 2, ex, width, label="EX", color="#2874a6")
    ax.bar(x + width / 2, soft, width, label="EXSOFT", color="#1b4f72")
    ax.axhline(T5_EXSOFT, color="#7b241c", linestyle=":", linewidth=1.2)
    ax.axhline(GPT4_EXSOFT, color="#6c3483", linestyle="-.", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("27B: plain RAG vs ungated / gated / live MCP (DEV)")
    ax.set_ylim(0, 65)
    style_axes(ax)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    out = OUT_DIR / "mcp_vs_rag_bars.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_latency_vs_k() -> Path:
    rows = load_cyto()
    locked = [
        "qwen3.8:27b",
        "qwen2.5-coder:32b",
        "qwen2.5-coder:14b",
        "qwen3-coder:30b",
        "qwen2.5-coder:7b",
    ]
    colours = {
        "qwen3.8:27b": "#1b4f72",
        "qwen2.5-coder:32b": "#6c3483",
        "qwen2.5-coder:14b": "#b9770e",
        "qwen3-coder:30b": "#117a65",
        "qwen2.5-coder:7b": "#1e8449",
    }
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for model in locked:
        xs, ys = [], []
        for k in KS:
            method = "rag_few_shot" if k == 5 else f"rag_few_shot_k{k}"
            matches = [
                r
                for r in rows
                if r["method"] == method and r["model"] == model and r["status"] in ("ok", "partial")
            ]
            if matches:
                xs.append(k)
                ys.append(float(matches[0]["mean_s"]))
        if xs:
            ax.plot(xs, ys, "o-", color=colours[model], linewidth=1.8, markersize=5, label=model)
    ax.set_xlabel("Retrieved exemplars $k$")
    ax.set_ylabel("Mean seconds / example (Cyto bench, $n=50$)")
    ax.set_title("Inference cost vs retrieval depth on Cyto")
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS], rotation=45, ha="right")
    style_axes(ax)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    out = OUT_DIR / "cyto_latency_vs_k.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_latency_mcp() -> Path:
    rows = load_cyto()
    # Prefer Cyto RAG vs MCP where both exist; MCP rows may be on other GPUs — still report as bench
    pairs = [
        ("RAG $k$=5\n27B", "rag_few_shot", "qwen3.8:27b"),
        ("MCP $k$=5\n27B", "mcp", "qwen3.8:27b"),
        ("RAG $k$=40\n27B", "rag_few_shot_k40", "qwen3.8:27b"),
        ("MCP $k$=40\n27B", "rag_mcp_k40", "qwen3.8:27b"),
        ("RAG $k$=5\n7B", "rag_few_shot", "qwen2.5-coder:7b"),
        ("MCP $k$=5\n7B", "mcp", "qwen2.5-coder:7b"),
        ("RAG $k$=50\n7B", "rag_few_shot_k50", "qwen2.5-coder:7b"),
        ("MCP $k$=50\n7B", "rag_mcp_k50", "qwen2.5-coder:7b"),
        ("14B-lora FT", "finetuned_lora", "qwen2.5-coder:14b-lora"),
        ("qwen3.5:9b\nRAG $k$=5", "rag_few_shot", "qwen3.5:9b"),
        ("starcoder2:15b\nRAG $k$=5", "rag_few_shot", "starcoder2:15b"),
    ]
    labels, means, colours = [], [], []
    for lab, method, model in pairs:
        match = next((r for r in rows if r["method"] == method and r["model"] == model), None)
        if not match:
            continue
        labels.append(lab)
        means.append(float(match["mean_s"]))
        if "MCP" in lab:
            colours.append("#922b21")
        elif "lora" in lab or "qwen3.5" in lab or "starcoder" in lab:
            colours.append("#7d3c98")
        else:
            colours.append("#1b4f72")
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    x = np.arange(len(labels))
    ax.bar(x, means, color=colours)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Mean seconds / example")
    ax.set_title("Cyto latency: RAG vs MCP and costly not-pursued / FT cells")
    style_axes(ax)
    for i, v in enumerate(means):
        ax.text(i, v + max(means) * 0.01, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    out = OUT_DIR / "cyto_latency_mcp.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outs = [
        plot_k_exsoft(),
        plot_k_ex(),
        plot_k_exsoft_test(),
        plot_k_ex_test(),
        plot_mcp_flips(),
        plot_mcp_vs_rag(),
        plot_latency_vs_k(),
        plot_latency_mcp(),
    ]
    for p in outs:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
