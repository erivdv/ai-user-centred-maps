# AI for User-Centred Digital Maps

Text-to-OverpassQL benchmark on [OverpassNL](https://github.com/raphael-sch/OverpassNL), using Ollama for generation and paper Overpass for EX/EXSOFT.

## Layout

```
prompts/                          # zero_shot.txt, …
queries/{generations,formalized}/ # model outputs (local artifacts)
results/                          # scored summaries
cache/                            # Overpass / Nominatim caches
scripts/                          # CLIs (infer, formalize, score_*, deploy, maplibre)
src/                              # library
viz/                              # MapLibre UI
overpass/paper/                   # Docker image for paper dump
docker-compose.yml                # Local paper Overpass (+ local Nominatim/convert via settings)
docker-compose.local-eval.yml     # Cyto: Overpass + Nominatim fully local
submit.sh                         # ALAN: METHOD=zero_shot|few_shot|rag_few_shot|rag_few_shot_k10|rag_mcp|rag_mcp_k10
```

## Two Docker stacks

| Machine | Compose | Local services | Public APIs |
|---------|---------|----------------|-------------|
| This PC | `docker-compose.yml` | Paper Overpass `:18081` | Nominatim + convert (defaults in `settings.yaml`) |
| Cyto | `docker-compose.local-eval.yml` | Overpass `:18081` + Nominatim `:18080` | none (export local URLs) |

### Desktop (this PC)

```powershell
$env:OVERPASS_PAPER_DB="D:\osm\overpass-paper"   # folder that contains db/
docker compose up -d --build
# settings.yaml already points Nominatim/convert at public APIs
python scripts/score_ex.py --source formalized
```

### Cyto (fully local EX/EXSOFT)

```bash
bash scripts/deploy.sh
export OVERPASS_INTERPRETER_URL=http://127.0.0.1:18081/api/interpreter
export OVERPASS_NOMINATIM_URL=http://127.0.0.1:18080/search
export OVERPASS_CONVERT_URL=http://127.0.0.1:18081/api/convert
python scripts/score_oqs.py --source formalized
python scripts/score_ex.py --source formalized
```

## Setup
```bash
pip install -r requirements.txt
ollama pull llama3.2:3b
bash scripts/fetch_maplibre.sh
```

## Pipeline

```bash
python -m src.infer --model llama3.2:3b --split dev --resume
python scripts/formalize.py --model llama3.2:3b   # or all models: python scripts/formalize.py
python scripts/score_oqs.py --source formalized
python scripts/score_ex.py --source formalized
python scripts/maplibre.py --no-open-browser
```

## Fine-tuning (QLoRA top-5 OQS)

QLoRA top RAG models on ALAN: `./submit_ft.sh` then `./submit_infer_hf.sh` (zero-shot LoRA) and `METHOD=finetuned_lora_rag ./submit_infer_hf.sh` (RAG+LoRA). Score on Cyto with `fill_missing_scores --method ft`.

## RAG k=10 + MCP

See [MCP_RAG.md](MCP_RAG.md). Short version:

```bash
# Cyto: start both MCP servers
bash scripts/start_mcp_servers.sh

# ALAN: top-5 EX models
TOP5=1 METHOD=rag_few_shot_k10 ./submit.sh dev
TOP5=1 METHOD=rag_mcp ./submit.sh dev
TOP5=1 METHOD=rag_mcp_k10 ./submit.sh dev
```

### MapLibre NL → Overpass

Locked top-5 EX models + methods in the UI (`settings.yaml` → `viz.models` / `viz.methods`):
Zero shot, Few shot, RAG few shot, Fine-tuning, Fine-tuning + RAG.
OQS / EX / EXSOFT are shown from `results/formalized/…_dev.json`.
Fine-tuning options are disabled unless `checkpoints/lora/<adapter>/` exists (7B/14B/32B).

```bash
# No manual ollama serve — the viz starts/stops Ollama (ICL) or an HF+LoRA worker (FT).
python scripts/maplibre.py --host 127.0.0.1 --port 8765 --no-open-browser
# From your laptop: ssh -L 8765:127.0.0.1:8765 …

# In the UI: pick Model (or None to free the GPU immediately) + Method,
# enter NL → Generate (uses map view bounds if bbox empty) → Run on map.
# Click features for OSM tags; if a `panoramax` (or image URL) tag exists, the popup shows it.
```

ALAN — submit inference for models in `settings.yaml` still missing a complete generations file:

```bash
./submit.sh          # dev
./submit.sh test
DRY_RUN=1 ./submit.sh
```

## Summary schema

Scores: chrF → KVS → TreeS → OQS → EM → EX → EXSOFT. Missing values are JSON `null`.
