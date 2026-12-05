# AI for User-Centred Digital Maps

Text-to-OverpassQL on [OverpassNL](https://github.com/raphael-sch/OverpassNL): open-weight LLMs (Ollama ICL + QLoRA), paper Overpass for **OQS / EX / EXSOFT**, MapLibre demo, RAG k-ablation, optional **MCP** refine (gated).

## Layout

```
prompts/           method templates
queries/           generations + formalized
results/           scored JSON (formalized, latency)
archive/           not_pursued and other parked artefacts
scripts/           role-split CLIs - see scripts/README.md
  inference/       HF + LoRA batch infer
  eval/            formalize + OQS/EX
  app/             MapLibre, deploy, MCP
  analysis/        reports, latency, SFT data
  cluster/         ALAN Slurm submitters
src/               library
viz/               MapLibre UI
ft/llama_factory/  QLoRA YAMLs
checkpoints/       LoRA adapters (gitignored; 7B/14B/32B)
submit.sh          -> scripts/cluster/submit.sh
settings.yaml      config (paths via env - see below)
```

OSM databases, Nominatim, and planet tiles live outside git (e.g. `/data/...` or `$DATA_ROOT`).

## Machines

| Host | Use |
|------|-----|
| **ALAN** | Bulk ICL (`./submit.sh` -> `scripts/cluster/`), 7B/14B FT, RAG k-ablation gens |
| **Cyto** | Paper/updated Overpass + Nominatim, EX/OQS, 32B FT, MapLibre, **MCP** |
| Any Linux | Infer + score a new model with Ollama/HF (no Slurm required) |

Ports: MapLibre **4110**, Overpass **4111**, Nominatim **4112**, Convert **4113**, Ollama **4114**, HF worker **4115**, MCP tagging **4116**, Grab MCP **4117**.

MapLibre **OK / X** saves NL-OverpassQL pairs under `pair_feedback/dataset.{confirmed,rejected}.*` (same line format as train). Confirmed pairs feed RAG in the UI only (`viz.include_confirmed_exemplars`); batch eval keeps `retrieval.include_confirmed: false`.

## Quick start

Public Overpass (no local OSM DB):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
npm install
bash scripts/app/fetch_maplibre.sh
ollama pull qwen2.5-coder:7b
export OVERPASS_INTERPRETER_URL=https://overpass-api.de/api/interpreter
export OVERPASS_NOMINATIM_URL=https://nominatim.openstreetmap.org/search
export OVERPASS_CONVERT_URL=https://overpass-api.de/api/convert
python scripts/app/maplibre.py --host 127.0.0.1 --port 4110 --no-open-browser
```

Local stack (Overpass `db/nodes.bin` + Nominatim under `$DATA_ROOT`):

```bash
export DATA_ROOT=$HOME/osm-stack
export OVERPASS_PAPER_DB=$DATA_ROOT/overpass-updated   # or overpass-paper
export NOMINATIM_DATA=$DATA_ROOT/nominatim
bash scripts/app/deploy.sh
export OVERPASS_INTERPRETER_URL=http://127.0.0.1:4111/api/interpreter
export OVERPASS_NOMINATIM_URL=http://127.0.0.1:4112/search
export OVERPASS_CONVERT_URL=http://127.0.0.1:4113/api/convert
export OVERPASS_CACHE_MAX_MB=8192
python scripts/app/maplibre.py --host 127.0.0.1 --port 4110 --no-open-browser
```

Footer health: `Overpass: paper|updated|public | Nominatim: local|public | Ollama: ok|down` (from `OVERPASS_BACKEND` / `OVERPASS_PAPER_DB` and Nominatim/Ollama URLs).

### Paper vs updated Overpass

| Use | Mount / env |
|-----|-------------|
| Benchmark EX / OQS | Paper dump -> `OVERPASS_PAPER_DB` to the paper DB (or `OVERPASS_BACKEND=paper`) |
| MapLibre demo | Updated OSM -> `OVERPASS_PAPER_DB=$DATA_ROOT/overpass-updated` |

## Test a new model

```bash
ollama pull <model>
python -m src.infer --method rag_few_shot --model <model> --split dev --resume
python scripts/eval/formalize.py --method rag_few_shot --model <model> --split dev
python scripts/eval/fill_missing_scores.py --source formalized --method rag_few_shot --split dev
```

See [`scripts/README.md`](scripts/README.md). ALAN: `METHOD=rag_few_shot_k30 ./submit.sh`.

## Methods

`zero_shot` | `few_shot` | `rag_few_shot` | `rag_few_shot_k{10,15,20,25,30,40,50,100,150,200}` | `mcp` | `rag_mcp_k{40,50}` | `finetuned_lora` | `finetuned_lora_rag`

## Status

- Best DEV EXSOFT: `rag_few_shot_k150` x `qwen3.8:27b` ~ **56.3%**
- Best TEST EXSOFT: `rag_few_shot_k150` x `qwen3.8:27b` ~ **55.8%**
- RAG k-ablation k in {5...200}; incomplete large-k under `archive/not_pursued/`
- MCP refine gated (ungated underperformed RAG on DEV)
- FT completed for 7B/14B/32B only
