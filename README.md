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

Ports: Overpass **18081**, Nominatim **18080**, MapLibre **8765**, Ollama **11434**, MCP tagging **3001**, Grab MCP **8888**.

## Quick start

```bash
pip install -r requirements.txt
bash scripts/fetch_maplibre.sh
bash scripts/deploy.sh   # Cyto paper stack
export OVERPASS_INTERPRETER_URL=http://127.0.0.1:18081/api/interpreter
export OVERPASS_NOMINATIM_URL=http://127.0.0.1:18080/search
export OVERPASS_CONVERT_URL=http://127.0.0.1:18081/api/convert
export OVERPASS_CACHE_MAX_MB=8192
```

Demo (updated OSM): see [MAPLIBRE_DEMO_REPRODUCE.md](docs/MAPLIBRE_DEMO_REPRODUCE.md).  
MapLibre: `python scripts/maplibre.py --host 127.0.0.1 --port 8765 --no-open-browser`

## Methods

`zero_shot` · `few_shot` · `rag_few_shot` · `rag_few_shot_k{10,15,20,25}` · `mcp` · `rag_mcp` · `rag_mcp_k{10,20}` · `finetuned_lora` · `finetuned_lora_rag`

## Status (2026-11-20)

- **Best scored DEV EX:** `rag_few_shot_k25` × `qwen3.8:27b` ≈ **38.8%** (OQS ≈ 72.4). k20 ≈ 38.7%.
- RAG k=5 still used historically to **lock top-5** models (~34.6% EX for 27b).
- Ungated MCP (**rag_mcp** / **rag_mcp_k10**) scored lower than matched RAG (~27% EX) → refine is **gated** in settings; gated `rag_mcp_k20` re-infer in progress on Cyto.
- **Test** gens/results parked in `archive/test_holdout/` until best **dev** method is locked — do not claim test yet.
- FT: 7B/14B/32B only (27B/30B FT abandoned).
