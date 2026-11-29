# AI for User-Centred Digital Maps

Text-to-OverpassQL on [OverpassNL](https://github.com/raphael-sch/OverpassNL): open-weight LLMs (Ollama ICL + QLoRA), paper Overpass for **OQS / EX / EXSOFT**, MapLibre demo, RAG k-ablation, optional **MCP** refine (gated).

## Layout

```
prompts/           method templates
queries/           generations + formalized
results/           scored JSON
archive/           test_holdout (gitignored); ungated MCP backups
scripts/           infer, formalize, score_*, MCP, maplibre, deploy
src/               library
viz/               MapLibre UI
ft/llama_factory/  QLoRA YAMLs
checkpoints/       LoRA adapters (gitignored; 7B/14B/32B)
submit.sh          ALAN Ollama ICL
```

## Machines

| Host | Use |
|------|-----|
| **ALAN** | Bulk ICL (`submit.sh`), 7B/14B FT, RAG k-ablation gens |
| **Cyto** | Paper Overpass+Nominatim, EX/OQS, 32B FT, MapLibre, **MCP** (GPU0). Do not kill GPU1 vLLM |
| Laptop | Dev / docs |

Ports: MapLibre **4110**, Overpass **4111**, Nominatim **4112**, Convert **4113**, Ollama **4114**, HF worker **4115**, MCP tagging **4116**, Grab MCP **4117**.

MapLibre **✓ / ✗** saves NL–OverpassQL pairs to `dataset/dataset.confirmed.*` or `dataset.rejected.*` (same line format as train). Confirmed pairs feed RAG in the UI only (`viz.include_confirmed_exemplars`); batch eval keeps `retrieval.include_confirmed: false`.

## Quick start (any machine)

**From empty server → working app:** follow **[docs/MAPLIBRE_DEMO_REPRODUCE.md](docs/MAPLIBRE_DEMO_REPRODUCE.md)** (public APIs, or local Overpass/Nominatim from a Geofabrik PBF, or the [paper Overpass dump](https://www.cl.uni-heidelberg.de/~rschuman/files/overpassnl/db_dump/)).

Fastest smoke test (public Overpass, no local OSM DB):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/fetch_maplibre.sh
ollama pull qwen2.5-coder:7b
export OVERPASS_INTERPRETER_URL=https://overpass-api.de/api/interpreter
export OVERPASS_NOMINATIM_URL=https://nominatim.openstreetmap.org/search
export OVERPASS_CONVERT_URL=https://overpass-api.de/api/convert
python scripts/maplibre.py --host 127.0.0.1 --port 4110 --no-open-browser
```

Local stack (after you have `db/nodes.bin` + Nominatim PBF under `$DATA_ROOT`):

```bash
export DATA_ROOT=$HOME/osm-stack
export OVERPASS_PAPER_DB=$DATA_ROOT/overpass-updated   # or overpass-paper
export NOMINATIM_DATA=$DATA_ROOT/nominatim
bash scripts/deploy.sh
export OVERPASS_INTERPRETER_URL=http://127.0.0.1:4111/api/interpreter
export OVERPASS_NOMINATIM_URL=http://127.0.0.1:4112/search
export OVERPASS_CONVERT_URL=http://127.0.0.1:4113/api/convert
export OVERPASS_CACHE_MAX_MB=8192
python scripts/maplibre.py --host 127.0.0.1 --port 4110 --no-open-browser
```

## Methods

`zero_shot` · `few_shot` · `rag_few_shot` · `rag_few_shot_k{10,15,20,25}` · `mcp` · `rag_mcp` · `rag_mcp_k{10,20}` · `finetuned_lora` · `finetuned_lora_rag`

## Status (2026-11-20)

- **Best scored DEV EX:** `rag_few_shot_k25` × `qwen3.8:27b` ≈ **38.8%** (OQS ≈ 72.4). k20 ≈ 38.7%.
- RAG k=5 still used historically to **lock top-5** models (~34.6% EX for 27b).
- Ungated MCP (**rag_mcp** / **rag_mcp_k10**) scored lower than matched RAG (~27% EX) → refine is **gated** in settings; gated `rag_mcp_k20` re-infer in progress on Cyto.
- **Test** gens/results parked in `archive/test_holdout/` until best **dev** method is locked — do not claim test yet.
- FT: 7B/14B/32B only (27B/30B FT abandoned).
