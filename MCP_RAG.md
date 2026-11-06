# RAG k=10 + MCP (tagging-schema + Grab osm-mcp)

Push this repo (`git pull` on ALAN/Cyto) before running the commands below.

## New methods

| Method | Meaning |
|--------|---------|
| `rag_few_shot` | sBERT RAG, **k=5** (existing) |
| `rag_few_shot_k10` | sBERT RAG, **k=10** |
| `rag_mcp` | RAG k=5 + refine via **both** MCP servers |
| `rag_mcp_k10` | RAG k=10 + MCP refine |

MCP servers:

1. [@gander-tools/osm-tagging-schema-mcp](https://github.com/gander-mcp/osm-tagging-schema-mcp) — HTTP `:3000`
2. [GRABOSM/osm-mcp](https://github.com/GRABOSM/osm-mcp) — HTTP REST `:8888`

Top-5 EX models (default `TOP5=1`): `qwen3.8:27b`, `qwen2.5-coder:14b`, `qwen2.5-coder:32b`, `qwen3-coder:30b`, `qwen2.5-coder:7b`.

---

## Cyto — MCP servers + scoring

```bash
cd ~/ai-user-centred-maps
source .venv/bin/activate
git pull

# Node ≥20 required
node -v
bash scripts/start_mcp_servers.sh
bash scripts/start_mcp_servers.sh --status

# After ALAN gens are pulled: formalize + score
for METHOD in rag_few_shot_k10 rag_mcp rag_mcp_k10; do
  for SPLIT in dev test; do
    python scripts/formalize.py --method "$METHOD" --split "$SPLIT" || true
  done
done

export OVERPASS_CACHE_MAX_MB=8192
python scripts/fill_missing_scores.py --source formalized --method rag_few_shot_k10 --split dev --oqs-only
python scripts/fill_missing_scores.py --source formalized --method rag_mcp --split dev --oqs-only
python scripts/fill_missing_scores.py --source formalized --method rag_mcp_k10 --split dev --oqs-only
# EX when Overpass is up:
python scripts/fill_missing_scores.py --source formalized --method rag_few_shot_k10 --split dev --ex-only
# …
```

MapLibre (optional): start MCP, then `python scripts/maplibre.py --no-open-browser` and pick **RAG + MCP** in the UI.

Stop MCP: `bash scripts/start_mcp_servers.sh --stop`

---

## ALAN — generate (top-5)

```bash
cd ~/ai-user-centred-maps
source .venv/bin/activate
git pull

# 1) RAG k=10 (no MCP)
TOP5=1 METHOD=rag_few_shot_k10 ./submit.sh dev
TOP5=1 METHOD=rag_few_shot_k10 ./submit.sh test

# 2) RAG + MCP (job starts MCP sidecars; needs node/npm on compute image)
TOP5=1 METHOD=rag_mcp ./submit.sh dev
TOP5=1 METHOD=rag_mcp ./submit.sh test
TOP5=1 METHOD=rag_mcp_k10 ./submit.sh dev
TOP5=1 METHOD=rag_mcp_k10 ./submit.sh test

squeue -u $USER
# progress: wc -l queries/generations/rag_*/qwen*_*.jsonl

# Or one model:
MODELS='qwen3.8:27b' METHOD=rag_mcp_k10 ./submit.sh dev
```

If MCP fails on ALAN (no Node on GPU nodes), run **MCP infer on Cyto** instead (Ollama + MCP there) and keep ALAN for `rag_few_shot_k10` only.

### Cyto MCP infer (fallback)

```bash
bash scripts/start_mcp_servers.sh
ollama serve &   # or rely on existing
for MODEL in 'qwen3.8:27b' 'qwen2.5-coder:14b' 'qwen2.5-coder:32b' 'qwen3-coder:30b' 'qwen2.5-coder:7b'; do
  for METHOD in rag_mcp rag_mcp_k10; do
    for SPLIT in dev test; do
      python -m src.infer --env local --model "$MODEL" --method "$METHOD" --split "$SPLIT" --resume
    done
  done
done
```

Then push gens and score on Cyto as above.
