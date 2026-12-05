#!/usr/bin/env python3
"""Extract QLoRA train loss vs epoch for 7B/14B/32B and write plots under results/figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "checkpoints"
OUT_DIR = ROOT / "results" / "figures"
MODELS = {
    "qwen2_5-coder_7b": "Qwen2.5-Coder-7B",
    "qwen2_5-coder_14b": "Qwen2.5-Coder-14B",
    "qwen2_5-coder_32b": "Qwen2.5-Coder-32B",
}


def avg(xs: list[float]) -> float | None:
    return float(sum(xs) / len(xs)) if xs else None


def load_model(name: str) -> dict:
    base = CKPT / name
    st = json.loads((base / "trainer_state.json").read_text(encoding="utf-8"))
    hist = [h for h in st.get("log_history", []) if "loss" in h]
    e1 = [float(h["loss"]) for h in hist if float(h["epoch"]) < 1.0]
    e2 = [float(h["loss"]) for h in hist if float(h["epoch"]) >= 1.0]
    train_loss_final = None
    for h in reversed(st.get("log_history", [])):
        if "train_loss" in h:
            train_loss_final = float(h["train_loss"])
            break
    tr_path = base / "train_results.json"
    train_results = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.is_file() else {}
    epochs = [float(h["epoch"]) for h in hist]
    losses = [float(h["loss"]) for h in hist]
    lrs = [float(h.get("learning_rate") or 0.0) for h in hist]
    # smooth for readability (rolling mean over ~5% of points, min 3)
    w = max(3, len(losses) // 20)
    if len(losses) >= w:
        kernel = np.ones(w) / w
        smooth = np.convolve(losses, kernel, mode="valid")
        smooth_x = epochs[w - 1 :]
    else:
        smooth, smooth_x = losses, epochs
    return {
        "name": name,
        "label": MODELS[name],
        "epochs": epochs,
        "losses": losses,
        "lrs": lrs,
        "smooth_x": list(smooth_x),
        "smooth_y": list(map(float, smooth)),
        "mean_epoch1": avg(e1),
        "mean_epoch2": avg(e2),
        "n_e1": len(e1),
        "n_e2": len(e2),
        "n_logs": len(hist),
        "train_loss_final": train_loss_final or train_results.get("train_loss"),
        "train_runtime": train_results.get("train_runtime"),
        "global_step": st.get("global_step"),
        "max_steps": st.get("max_steps"),
        "epoch_end": st.get("epoch"),
        "first": hist[0] if hist else None,
        "last": hist[-1] if hist else None,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {name: load_model(name) for name in MODELS}

    # --- console / JSON summary ---
    summary = {}
    for name, d in data.items():
        summary[name] = {
            "label": d["label"],
            "n_log_points": d["n_logs"],
            "max_steps": d["max_steps"],
            "epoch_end": d["epoch_end"],
            "mean_loss_epoch_1_[0,1)": d["mean_epoch1"],
            "mean_loss_epoch_2_[1,2]": d["mean_epoch2"],
            "n_points_epoch1": d["n_e1"],
            "n_points_epoch2": d["n_e2"],
            "train_loss_full_run_mean": d["train_loss_final"],
            "train_runtime_seconds": d["train_runtime"],
            "first_logged": d["first"],
            "last_logged": d["last"],
        }
        print(f"==== {d['label']} ====")
        print(f"  steps={d['max_steps']}  log_points={d['n_logs']}  end_epoch={d['epoch_end']}")
        print(f"  mean loss epoch 1: {d['mean_epoch1']:.4f}  (n={d['n_e1']})")
        print(f"  mean loss epoch 2: {d['mean_epoch2']:.4f}  (n={d['n_e2']})")
        print(f"  full-run train_loss: {d['train_loss_final']}")
        print(f"  first: epoch={d['first']['epoch']} loss={d['first']['loss']}")
        print(f"  last:  epoch={d['last']['epoch']} loss={d['last']['loss']}")

    (OUT_DIR / "ft_loss_by_epoch_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    colors = {
        "qwen2_5-coder_7b": "#1f77b4",
        "qwen2_5-coder_14b": "#ff7f0e",
        "qwen2_5-coder_32b": "#2ca02c",
    }

    # --- Figure 1: raw + smooth overlay, all models ---
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=160)
    for name, d in data.items():
        c = colors[name]
        ax.plot(d["epochs"], d["losses"], color=c, alpha=0.25, linewidth=0.8, label=None)
        ax.plot(
            d["smooth_x"],
            d["smooth_y"],
            color=c,
            linewidth=2.0,
            label=f"{d['label']} (smoothed)",
        )
    ax.axvline(1.0, color="#666", linestyle="--", linewidth=1, label="Epoch boundary")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss (token CE, logging_steps mean)")
    ax.set_title("QLoRA SFT training loss vs epoch (7B / 14B / 32B)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(0, 2.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p1 = OUT_DIR / "ft_loss_vs_epoch_all.png"
    fig.savefig(p1)
    plt.close(fig)

    # --- Figure 2: three panels ---
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=160, sharey=True)
    for ax, (name, d) in zip(axes, data.items()):
        c = colors[name]
        ax.plot(d["epochs"], d["losses"], color=c, alpha=0.35, linewidth=0.7)
        ax.plot(d["smooth_x"], d["smooth_y"], color=c, linewidth=2.0)
        ax.axvline(1.0, color="#666", linestyle="--", linewidth=1)
        ax.set_title(d["label"], fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_xlim(0, 2.05)
        ax.grid(True, alpha=0.3)
        ax.text(
            0.98,
            0.95,
            f"ep1̄={d['mean_epoch1']:.3f}\nep2̄={d['mean_epoch2']:.3f}\n"
            f"run̄={d['train_loss_final']:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#ccc"),
        )
    axes[0].set_ylabel("Training loss")
    fig.suptitle("Per-model QLoRA loss curves (2 epochs)", fontsize=12, y=1.02)
    fig.tight_layout()
    p2 = OUT_DIR / "ft_loss_vs_epoch_panels.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: bar mean loss by epoch ---
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    labels = [data[n]["label"].replace("Qwen2.5-Coder-", "") for n in MODELS]
    x = np.arange(len(labels))
    wbar = 0.35
    m1 = [data[n]["mean_epoch1"] for n in MODELS]
    m2 = [data[n]["mean_epoch2"] for n in MODELS]
    ax.bar(x - wbar / 2, m1, wbar, label="Epoch 1 mean", color="#4c78a8")
    ax.bar(x + wbar / 2, m2, wbar, label="Epoch 2 mean", color="#f58518")
    for i, n in enumerate(MODELS):
        ax.scatter(
            [i],
            [data[n]["train_loss_final"]],
            color="black",
            zorder=5,
            marker="D",
            s=35,
            label="Full-run mean" if i == 0 else None,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean training loss")
    ax.set_title("Mean CE loss by epoch (logging_steps averages)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    p3 = OUT_DIR / "ft_loss_epoch_means.png"
    fig.savefig(p3)
    plt.close(fig)

    print("Wrote:")
    print(" ", p1)
    print(" ", p2)
    print(" ", p3)
    print(" ", OUT_DIR / "ft_loss_by_epoch_summary.json")


if __name__ == "__main__":
    main()
