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

# Table 1 (paper) DEV baselines — use everywhere in plots
T5_EX, T5_EXSOFT = 36.7, 47.0
GPT4_EX, GPT4_EXSOFT = 40.4, 53.0

MODEL_FILES = {
    "qwen3.8:27b": "qwen3_8_27b",
    "qwen2.5-coder:7b": "qwen2_5-coder_7b",
    "qwen2.5-coder:14b": "qwen2_5-coder_14b",
    "qwen2.5-coder:32b": "qwen2_5-coder_32b",
    "qwen3-coder:30b": "qwen3-coder_30b",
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


def plot_k_ablation() -> Path:
    ks_27, ex_27, soft_27 = [], [], []
    ks_7, ex_7, soft_7 = [], [], []
    for k in KS:
        s27 = load_scores(method_for_k(k), MODEL_FILES["qwen3.8:27b"])
        if s27:
            ks_27.append(k)
            ex_27.append(s27["EX"])
            soft_27.append(s27["EXSOFT"])
        s7 = load_scores(method_for_k(k), MODEL_FILES["qwen2.5-coder:7b"])
        if s7:
            ks_7.append(k)
            ex_7.append(s7["EX"])
            soft_7.append(s7["EXSOFT"])

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.plot(ks_27, soft_27, "o-", color="#1b4f72", linewidth=2.2, markersize=6, label="27B EXSOFT")
    ax.plot(ks_27, ex_27, "s--", color="#2874a6", linewidth=1.6, markersize=5, label="27B EX")
    ax.plot(ks_7, soft_7, "o-", color="#196f3d", linewidth=1.8, markersize=5, label="7B EXSOFT")
    ax.plot(ks_7, ex_7, "s--", color="#27ae60", linewidth=1.4, markersize=4, label="7B EX")
    ax.axhline(T5_EXSOFT, color="#7b241c", linestyle=":", linewidth=1.4, label=f"OverpassT5 EXSOFT ({T5_EXSOFT})")
    ax.axhline(GPT4_EXSOFT, color="#6c3483", linestyle="-.", linewidth=1.4, label=f"GPT-4 EXSOFT ({GPT4_EXSOFT})")
    ax.axhline(T5_EX, color="#7b241c", linestyle=":", linewidth=0.9, alpha=0.55)
    ax.axhline(GPT4_EX, color="#6c3483", linestyle="-.", linewidth=0.9, alpha=0.55)
    # Annotate peaks
    peak_ex_k = ks_27[int(np.argmax(ex_27))]
    peak_soft_k = ks_27[int(np.argmax(soft_27))]
    ax.annotate(
        f"EX peak $k$={peak_ex_k}",
        xy=(peak_ex_k, max(ex_27)),
        xytext=(peak_ex_k + 18, max(ex_27) - 4),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#2874a6", lw=0.8),
        color="#2874a6",
    )
    ax.annotate(
        f"EXSOFT peak $k$={peak_soft_k}",
        xy=(peak_soft_k, max(soft_27)),
        xytext=(peak_soft_k - 70, max(soft_27) + 2.5),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=0.8),
        color="#1b4f72",
    )
    ax.set_xlabel("Retrieved exemplars $k$")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("RAG $k$-ablation on OverpassNL DEV (formalised)")
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS], rotation=45, ha="right")
    ax.set_ylim(28, 60)
    style_axes(ax)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    out = OUT_DIR / "rag_k_ablation_curve.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_k_oqs() -> Path:
    ks, oqs_27, oqs_7 = [], [], []
    for k in KS:
        s27 = load_scores(method_for_k(k), MODEL_FILES["qwen3.8:27b"])
        s7 = load_scores(method_for_k(k), MODEL_FILES["qwen2.5-coder:7b"])
        if s27:
            ks.append(k)
            oqs_27.append(s27["OQS"])
            oqs_7.append(s7["OQS"] if s7 else np.nan)
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.plot(ks, oqs_27, "o-", color="#1b4f72", linewidth=2.0, label="27B OQS")
    ax.plot(ks, oqs_7, "o-", color="#196f3d", linewidth=1.6, label="7B OQS")
    ax.axhline(71.7, color="#7b241c", linestyle=":", linewidth=1.3, label="OverpassT5 OQS (71.7)")
    ax.axhline(73.2, color="#6c3483", linestyle="-.", linewidth=1.3, label="GPT-4 OQS (73.2)")
    ax.set_xlabel("Retrieved exemplars $k$")
    ax.set_ylabel("OQS")
    ax.set_title("Structural OQS vs retrieval depth $k$ (DEV)")
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS], rotation=45, ha="right")
    style_axes(ax)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    out = OUT_DIR / "rag_k_oqs_curve.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_mcp_flips() -> Path:
    # Verified paired flips vs matched RAG on DEV for qwen3.8:27b
    labels = ["ungated MCP $k$=5", "ungated MCP $k$=10"]
    fixed = [45, 36]
    broken = [119, 131]
    unchanged = [836, 833]
    x = np.arange(len(labels))
    width = 0.55
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    b1 = ax.bar(x, fixed, width, label="Fixed ($0\\to1$)", color="#1e8449")
    b2 = ax.bar(x, broken, width, bottom=fixed, label="Broken ($1\\to0$)", color="#922b21")
    b3 = ax.bar(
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
    ax.set_title("Paired EX flips: ungated MCP vs matched RAG (27B)")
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
        plot_k_ablation(),
        plot_k_oqs(),
        plot_mcp_flips(),
        plot_mcp_vs_rag(),
        plot_latency_vs_k(),
        plot_latency_mcp(),
    ]
    for p in outs:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
