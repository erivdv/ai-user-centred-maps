#!/usr/bin/env python3
"""Build docs/RESULTS_AND_DECISIONS.md from results/formalized + generation progress."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "docs" / "results_matrix_raw.json"
OUT = ROOT / "docs" / "RESULTS_AND_DECISIONS.md"

METRICS = ["chrF", "KVS", "TreeS", "OQS", "EM", "EX", "EXSOFT"]


def fmt(x, pct: bool = False) -> str:
    if x is None:
        return "NaN"
    if pct:
        return f"{100.0 * float(x):.1f}"
    return f"{float(x):.4f}"


def row_md(r: dict) -> str:
    return (
        f"| {r['model']} | {fmt(r.get('chrF'))} | {fmt(r.get('KVS'))} | {fmt(r.get('TreeS'))} | "
        f"{fmt(r.get('OQS'))} | {fmt(r.get('EM'), True)} | {fmt(r.get('EX'), True)} | "
        f"{fmt(r.get('EXSOFT'), True)} |"
    )


HEADER = """# Results, open runs, and decision narrative

**Purpose.** One document for (1) every **scored** result in this workspace, (2) every late experiment that is **in progress / deferred / abandoned**, shown as **NaN** until formalize+score finishes, and (3) a continuous **why**-story of selections.

**Metric convention.** Means over **n = 1000** formalized examples unless noted. **EX / EM / EXSOFT** as **percent** (×100). **OQS / chrF / KVS / TreeS** in \\([0,1]\\).  
**NaN** = not available yet (incomplete gens, unscored, deferred, or abandoned).

**Sources (2026-11-07 snapshot).** `results/formalized/**`, `queries/generations/**`, FT curves in `docs/figures/`, raw rows in `docs/results_matrix_raw.json`. Infra log: `docs/PROJECT_HISTORY.md`.

---

## 1. Decision narrative (always *why*)

### Act I — Reproduce OverpassNL with open weights

**Why OverpassNL.** Public Text-to-OverpassQL benchmark with train/dev/test and execution metrics against a frozen OSM/Overpass dump → comparable to Staniek et al.

**Why open-weight + Ollama first.** Reproducible local inference on ALAN (Slurm) and Cyto; one submit path for many models; no closed API dependency for the core eval.

**Why a wide early model ladder (1B–16B + extras).** Needed a scaling / family ablation: is the bottleneck size, code pretraining, or prompting? Those runs justify later **dropping** the long tail.

### Act II — Prompting hierarchy

| Method | Why introduced | Why kept or demoted |
|--------|----------------|---------------------|
| `zero_shot` | Lower bound: instruction-only OverpassQL | Kept as baseline; EX collapses vs RAG |
| `few_shot` (k=5 fixed) | Staniek-style ICL, controllable | Kept as ablation; loses to RAG because exemplars are not query-specific |
| `rag_few_shot` (k=5, MiniLM) | Retrieve **relevant** train NL→Overpass pairs | **Primary selection metric** — best EX/OQS |

**Decision rule.** Rank formalized **dev EX** under `rag_few_shot`. That ranking—not parameter count marketing—selects the locked set.

### Act III — Lock top-5; stop pursuing the long tail

| Rank | Model | Approx RAG EX (dev) | Why locked |
|------|-------|---------------------|------------|
| 1 | `qwen3.8:27b` | 34.6% | Best overall ICL |
| 2 | `qwen2.5-coder:14b` | 34.0% | Strong coder mid-size |
| 3 | `qwen2.5-coder:32b` | 33.6% | Large coder |
| 4 | `qwen3-coder:30b` | 32.3% | Strong; FT later fails |
| 5 | `qwen2.5-coder:7b` | 31.4% | Smallest top tier; best FT upside |

**Why not pursue FT/MCP/viz lock for Gemma, Llama, Phi, OpenChat, StarCoder2, DeepSeek, Apertus, tiny Qwens, …** Their RAG EX sits clearly below this cluster; GPU-days are reserved for top-5 + late methods. They remain in §3 as **completed ICL**, not as product focus.

### Act IV — Fine-tune only where adapters train

**Why QLoRA + LLaMA-Factory.** PEFT SFT on OverpassNL train fits lab GPUs.

| Target | Why tried | Outcome | Why |
|--------|-----------|---------|-----|
| 7B Instruct + bnb | Smallest locked coder | **OK** | Fits ALAN; FT+RAG gives clearest lift |
| 14B Instruct-AWQ | #2 RAG | **OK** | After GPTQ tooling abandoned |
| 32B Instruct-AWQ | #3 RAG | **OK on Cyto** | Needs ~48GB |
| 27B | Best RAG | **Abandoned** → NaN FT | `qwen3_5`/VL stack + VRAM |
| 30B-A3B | In top-5 | **Abandoned** → NaN FT | PEFT-incompatible AWQ; bnb OOM; DeepSpeed not pursued |

**Why `finetuned_lora` and `finetuned_lora_rag`.** FT alone often lagged base RAG (esp. 14B); adding RAG exemplars recovers EX → both methods reported.

**Why no validation loss during FT.** `val_size: 0`; selection stays on **dev EX**, not train CE (see `docs/figures/ft_loss_*.png`).

### Act V — Machine roles

| Machine | Why used for |
|---------|----------------|
| ALAN | Bulk Ollama ICL, 7B/14B FT, `rag_few_shot_k10` gens |
| Cyto | Paper Overpass EX, 32B FT, MapLibre, **real MCP** (Node), scoring |
| Cyto GPU1 | Untouched (root vLLM) — why: shared service |

### Act VI — Late methods (k=10, MCP)

**Why `rag_few_shot_k10`.** Stress-test whether more exemplars help top-5 (context vs signal).

**Why MCP refine.** Schema/tag tools may fix errors RAG drafts miss; soft-fail to RAG if servers down.

**Why MCP on Cyto not ALAN compute.** Node often missing on Slurm GPU images → “MCP” would silently be RAG.

**Why MCP time-box = {27b,14b,7b} × {rag_mcp, rag_mcp_k10} × dev.** Full 5×2×2×1000 ≈ multi-day/week; deadline forces a slice → other cells **NaN**.

**Why k10 can show gens=1000 but metrics=NaN.** Generation finished; formalize+OQS/EX on Cyto not written into `results/formalized/` yet.

### Act VII — Blanks that are intentional

| Blank | Why NaN |
|-------|---------|
| ICL **test** tables | Dev used for selection; test not fully present/scored in this sync |
| 27B/30B FT | Abandoned |
| MCP / k10 scores | In progress or pending score |
| MCP test / 32b·30b MCP | Explicitly deferred |

---

## 2. Headline board (scored DEV)

| Rank | Method | Model | OQS | EX (%) | EXSOFT (%) | Why it matters |
|------|--------|-------|-----|--------|------------|----------------|
| 1 | rag_few_shot | qwen3_8_27b | 0.695 | **34.6** | 46.6 | Best ICL; no FT |
| 2 | rag_few_shot | qwen2_5-coder_14b | 0.693 | 34.0 | 45.5 | Locked #2 |
| 3 | finetuned_lora_rag | qwen2_5-coder_7b-lora | 0.698 | 33.8 | 44.9 | Best FT story |
| 4 | rag_few_shot | qwen2_5-coder_32b | 0.695 | 33.6 | 46.1 | Locked #3 |
| 4≈ | finetuned_lora_rag | qwen2_5-coder_32b-lora | 0.693 | 33.6 | 44.7 | FT+RAG ≈ RAG |
| 6 | finetuned_lora_rag | qwen2_5-coder_14b-lora | 0.694 | 33.5 | 45.5 | |
| 7 | rag_few_shot | qwen3-coder_30b | 0.691 | 32.3 | 44.2 | No FT |
| 8 | rag_few_shot | qwen2_5-coder_7b | 0.681 | 31.4 | 41.0 | Base before FT |

Paper reference (Staniek OverpassT5, their setting): ~**71.7 OQS**.

---

## 3. Complete scored tables

"""


def build_scored_tables(raw: list[dict]) -> str:
    chunks: list[str] = []
    for method in [
        "zero_shot",
        "few_shot",
        "rag_few_shot",
        "finetuned_lora",
        "finetuned_lora_rag",
    ]:
        for split in ["dev", "test"]:
            rows = [r for r in raw if r["method"] == method and r["split"] == split]
            if not rows:
                continue
            rows.sort(key=lambda x: (-(x.get("EX") if x.get("EX") is not None else -1.0), x["model"]))
            chunks.append(f"### `{method}` — **{split}** (n=1000, formalized)\n")
            chunks.append("| Model | chrF | KVS | TreeS | OQS | EM (%) | EX (%) | EXSOFT (%) |")
            chunks.append("|-------|------|-----|-------|-----|--------|--------|------------|")
            for r in rows:
                chunks.append(row_md(r))
            chunks.append("")
    return "\n".join(chunks)


PROGRESS = """
## 4. In-progress / deferred / abandoned (NaN matrix)

### 4.1 `rag_few_shot_k10` (ALAN gens → score pending)

| Model | Split | Generations | Formalized+score | OQS | EX | EXSOFT | Why |
|-------|-------|-------------|------------------|-----|----|--------|-----|
| qwen3.8:27b | dev | **complete (1000)** | pending | NaN | NaN | NaN | Top-5 k10; score on Cyto next |
| qwen2.5-coder:14b | dev | **complete (1000)** | pending | NaN | NaN | NaN | same |
| qwen2.5-coder:32b | dev | **complete (1000)** | pending | NaN | NaN | NaN | same (ctx=8192 fix) |
| qwen3-coder:30b | dev | **complete (1000)** | pending | NaN | NaN | NaN | same |
| qwen2.5-coder:7b | dev | **complete (1000)** | pending | NaN | NaN | NaN | finished first on ALAN |
| (all five) | test | missing / skipped | — | NaN | NaN | NaN | **Why skip:** wall-time; dev first |

### 4.2 MCP methods (Cyto `mcp-infer`)

| Model | Method | Split | Generations | OQS | EX | EXSOFT | Why |
|-------|--------|-------|-------------|-----|----|--------|-----|
| qwen3.8:27b | rag_mcp | dev | partial (~6/1000) | NaN | NaN | NaN | In scoped Cyto loop |
| qwen2.5-coder:7b | rag_mcp | dev | partial (~32/1000) | NaN | NaN | NaN | In scoped Cyto loop |
| qwen2.5-coder:14b | rag_mcp | dev | pending in loop | NaN | NaN | NaN | Scoped in |
| qwen2.5-coder:32b | rag_mcp | dev | out of scope | NaN | NaN | NaN | **Why:** time-box 3 models |
| qwen3-coder:30b | rag_mcp | dev | out of scope | NaN | NaN | NaN | **Why:** time-box 3 models |
| (scoped three) | rag_mcp_k10 | dev | not started / no dir | NaN | NaN | NaN | After `rag_mcp` |
| (all) | rag_mcp* | test | skipped | NaN | NaN | NaN | **Why:** defer test |

### 4.3 ICL test split

| Method | Split | Status | OQS | EX | EXSOFT | Why NaN |
|--------|-------|--------|-----|----|--------|---------|
| zero_shot | test | not in this results sync | NaN | NaN | NaN | Dev used for selection; test not frozen here |
| few_shot | test | not in this results sync | NaN | NaN | NaN | same |
| rag_few_shot | test | not in this results sync | NaN | NaN | NaN | same |

### 4.4 Fine-tune rows that will stay empty

| Model | Method | OQS | EX | EXSOFT | Why |
|-------|--------|-----|----|--------|-----|
| qwen3.8:27b | finetuned_lora / _rag | NaN | NaN | NaN | FT abandoned (`qwen3_5` / VRAM) |
| qwen3-coder:30b | finetuned_lora / _rag | NaN | NaN | NaN | FT abandoned (AWQ/PEFT/OOM) |

---

## 5. How to read “completed vs NaN”

```text
generate → queries/generations/<method>/…
    ↓ formalize
queries/formalized/…
    ↓ score_oqs / score_ex / fill_missing_scores
results/formalized/…   ← ONLY this layer fills the numeric tables above
```

If gens exist but `results/formalized/<method>/` does not, the thesis table must show **NaN**, not a guessed EX.

**Next scoring commands (Cyto, after gens finish):**

```bash
export OVERPASS_CACHE_MAX_MB=8192
for METHOD in rag_few_shot_k10 rag_mcp rag_mcp_k10; do
  python scripts/formalize.py --method "$METHOD" --split dev || true
  python scripts/fill_missing_scores.py --source formalized --method "$METHOD" --split dev --oqs-only
  python scripts/fill_missing_scores.py --source formalized --method "$METHOD" --split dev --ex-only
done
```

Then re-run `python scripts/build_results_doc.py` to refresh this file.

---

## 6. FT training loss (context for FT decisions)

| Model | Mean CE epoch 1 | Mean CE epoch 2 | Full-run train_loss | Why mention |
|-------|-----------------|-----------------|---------------------|-------------|
| 7B | 0.337 | 0.194 | 0.265 | Fits train hardest; still needs RAG for best EX |
| 14B | 0.370 | 0.280 | 0.324 | |
| 32B | 0.429 | 0.292 | 0.359 | Higher train CE ≠ worse EX automatically |

Plots: `docs/figures/ft_loss_vs_epoch_all.png`, `ft_loss_vs_epoch_panels.png`, `ft_loss_epoch_means.png`.

---

## 7. One-page “why” cheat sheet

1. **Why RAG > few-shot > zero-shot?** Exemplar relevance.  
2. **Why top-5?** Dev RAG EX ranking + compute budget.  
3. **Why FT only 7/14/32?** Only those adapters trained; 27/30 failed for stack/VRAM.  
4. **Why FT+RAG?** FT alone often worse than RAG; RAG-on-adapter recovers.  
5. **Why ALAN vs Cyto?** Throughput vs local Overpass/MCP/48GB.  
6. **Why k10 unscored NaN?** Gens done, EX pipeline not yet.  
7. **Why MCP NaN / partial?** Running on Cyto; scoped; test deferred.  
8. **Why long-tail models still in §3?** Completed evidence for scaling; not pursued further.

---

*End. Update §4 when Cyto scoring lands; keep NaN cells until numbers exist.*
"""


def main() -> None:
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    body = HEADER + build_scored_tables(raw) + PROGRESS
    OUT.write_text(body, encoding="utf-8")
    print(f"Wrote {OUT} ({len(body)} chars, {len(raw)} scored rows)")


if __name__ == "__main__":
    main()
