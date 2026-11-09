# AI for User-Centred Digital Maps

Text-to-OverpassQL on [OverpassNL](https://github.com/raphael-sch/OverpassNL): open-weight LLMs (Ollama ICL + QLoRA), paper Overpass for **OQS / EX / EXSOFT**, MapLibre demo, optional **RAG k=10** and **MCP** refine.

## Docs (start here)

| Doc | Role |
|-----|------|
| [RESULTS_AND_DECISIONS.md](RESULTS_AND_DECISIONS.md) | All scored tables + NaN for pending + **why** decisions |
| [PROJECT_HISTORY.md](PROJECT_HISTORY.md) | Full lab log (machines, FT, failures, MCP/k10) |
| [MCP_RAG.md](MCP_RAG.md) | RAG k=10 + MCP ops (Cyto-first) |
| [CITATIONS.md](CITATIONS.md) | Papers / artefacts to cite |

## Layout

```
prompts/           method templates
queries/           generations + formalized
results/           scored JSON
scripts/           infer helpers, formalize, score_*, MCP, maplibre, deploy
src/               library
viz/               MapLibre UI
ft/llama_factory/  QLoRA YAMLs
checkpoints/       LoRA adapters (gitignored; 7B/14B/32B)
submit.sh          ALAN Ollama ICL
submit_ft.sh       QLoRA
submit_infer_hf.sh HF + LoRA infer
```

## Machines

| Host | Use |
|------|-----|
| **ALAN** | Bulk ICL (`submit.sh`), 7B/14B FT, `rag_few_shot_k10` gens |
| **Cyto** | Paper Overpass+Nominatim, EX/OQS, 32B FT, MapLibre, **MCP infer** (GPU0). Do not kill GPU1 vLLM |
| Laptop | Dev / docs |

Ports (local): Overpass **18081**, Nominatim **18080**, MapLibre **8765**, Ollama **11434**, MCP tagging **3001** (if 3000 busy), Grab MCP **8888**.

## Quick start

```bash
pip install -r requirements.txt
bash scripts/fetch_maplibre.sh

# Cyto geo stack
bash scripts/deploy.sh
export OVERPASS_INTERPRETER_URL=http://127.0.0.1:18081/api/interpreter
export OVERPASS_NOMINATIM_URL=http://127.0.0.1:18080/search
export OVERPASS_CONVERT_URL=http://127.0.0.1:18081/api/convert
export OVERPASS_CACHE_MAX_MB=8192
```

### Generate → formalize → score

```bash
# ALAN example
TOP5=1 METHOD=rag_few_shot_k10 ./submit.sh dev

# Cyto: fill any missing OQS/EX after gens exist
python scripts/formalize.py --method rag_mcp --split dev
python scripts/fill_missing_scores.py --source formalized --method all --split dev --oqs-only
python scripts/fill_missing_scores.py --source formalized --method all --split dev --ex-only --refill-partial
```

### MapLibre

```bash
python scripts/maplibre.py --host 127.0.0.1 --port 8765 --no-open-browser
# laptop: ssh -L 8765:127.0.0.1:8765 …
```

### Fine-tuning

Adapters: Qwen2.5-Coder **7B / 14B / 32B** only (27B/30B FT abandoned).  
`./submit_ft.sh` → `./submit_infer_hf.sh` / `METHOD=finetuned_lora_rag ./submit_infer_hf.sh`.  
FT env: `requirements-ft.txt`.

## Methods

`zero_shot` · `few_shot` · `rag_few_shot` · `rag_few_shot_k10` · `rag_mcp` · `rag_mcp_k10` · `finetuned_lora` · `finetuned_lora_rag`

## Status (2026-11-09)

- ICL zero/few/RAG + FT/FT+RAG: scored on formalized (see RESULTS doc).
- Top-5 `rag_few_shot_k10` **dev** gens: done → formalize/score if still missing.
- Cyto MCP scoped DEV gens (**27b, 14b, 7b** × `rag_mcp` + `rag_mcp_k10`): **done** → formalize + OQS/EX.
- Best scored DEV EX so far: **rag_few_shot × qwen3.8:27b ≈ 34.6%**.
