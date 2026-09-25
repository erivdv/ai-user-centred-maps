# AI for User-Centred Digital Maps

Text-to-OverpassQL benchmark on the [OverpassNL](https://github.com/raphael-sch/OverpassNL) dataset, using Ollama for generation and a local paper Overpass server for execution metrics.

## Layout

```
prompts/                 # prompt templates (zero_shot.txt, …)
queries/
  generations/{method}/  # model outputs (wrapped JSON; gitignored except means)
  formalized/{method}/   # post-processed preds
  not_pursued/           # abandoned / incomplete runs
results/
  generations/{method}/  # scored summaries (OQS + EX)
  formalized/{method}/
cache/                   # Overpass / Nominatim caches (gitignored)
scripts/                 # CLIs
src/                     # shared library
docker-compose.yml       # paper Overpass on :12345
submit.sh                # ALAN: submit jobs for missing generations
docs/                    # OVERPASS.md, BASELINES.md
```

Full generation payloads under `queries/generations/` and `queries/not_pursued/` are **local/cluster artifacts** (gitignored). Tracked: `mean_inference_summary.json` in those folders, plus scored `results/`.

## Setup

```bash
pip install -r requirements.txt
ollama pull llama3.2:3b

# Paper Overpass (EX/EXSOFT) — set path to the folder that CONTAINS db/
export OVERPASS_PAPER_DB=/path/to/overpass-paper
docker compose up -d
```

On Windows PowerShell: `$env:OVERPASS_PAPER_DB="D:\osm\overpass-paper"`.

Details: [docs/OVERPASS.md](docs/OVERPASS.md). Paper baselines: [docs/BASELINES.md](docs/BASELINES.md).

## Pipeline

```bash
# 1. Infer → queries/generations/zero_shot/{model}_{split}.json
python scripts/infer.py --model llama3.2:3b --split dev --resume

# 2. Formalize → queries/formalized/zero_shot/
python scripts/formalize.py --model llama3.2:3b
# all models with a generations file:
python scripts/formalize.py

# 3. OQS scores (chrF, KVS, TreeS, OQS, EM) → results/...
python scripts/score_oqs.py --model llama3.2:3b --source generations
python scripts/score_oqs.py --model llama3.2:3b --source formalized

# 4. EX / EXSOFT (requires docker compose Overpass) — merges into the same summary
python scripts/score_ex.py --source formalized          # all models
python scripts/score_ex.py --model llama3.2:3b --source formalized

# 5. MapLibre: paste a custom OverpassQL query
python scripts/maplibre.py
```

### Formalize

Deterministic semantic cleanup (no LLM) before OQS/EX: inject `({{bbox}})` when unbounded; soften bare `area[…]` / `(area)` and wire orphan geocode pivots; drop absurd `around:` (>500 km); reject junk. Extraction / `[out:json]` / timeout are handled by `extract_query` and `prepare_query`. Rows store `formalize_ops`. Re-run after rule changes.

ALAN — submit inference only for models in `settings.yaml` that still lack a complete generations file:

```bash
./submit.sh          # dev
./submit.sh test
DRY_RUN=1 ./submit.sh
```

## Generation file

`queries/generations/zero_shot/{model}_{split}.json`:

```json
{
  "model": "deepseek-coder-v2:16b",
  "split": "dev",
  "gpu": "tesla",
  "n": 1000,
  "mean_inference_seconds": 14.38,
  "rows": [
    {
      "index": 0,
      "nl": "...",
      "gold_query": "...",
      "raw_output": "...",
      "pred_query": "...",
      "bbox": "...",
      "model": "deepseek-coder-v2:16b",
      "gpu": "tesla",
      "inference_seconds": 6.8488
    }
  ]
}
```

Means overview: `queries/generations/zero_shot/mean_inference_summary.json`.

## Summary schema

```json
{
  "model": "qwen3:1.7b",
  "split": "dev",
  "gpu": "2080ti",
  "mean_inference_seconds": 84.69,
  "errors": 331,
  "scores": {
    "chrF": 17.26,
    "KVS": 18.37,
    "TreeS": 14.82,
    "OQS": 16.81,
    "EM": 0.0,
    "EX": null,
    "EXSOFT": null
  },
  "rows": [ ... ]
}
```

Score order: chrF → KVS → TreeS → OQS → EM → EX → EXSOFT. Missing scores are JSON `null`.
