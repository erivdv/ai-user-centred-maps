# AI for User-Centred Digital Maps

Text-to-OverpassQL benchmark on [OverpassNL](https://github.com/raphael-sch/OverpassNL), using Ollama for generation and a local paper Overpass (+ Nominatim) stack for scoring.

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
docker-compose.local-eval.yml     # canonical: Overpass + Nominatim (localhost)
docker-compose.yml                # Overpass-only shortcut
submit.sh                         # ALAN: METHOD=zero_shot|few_shot|rag_few_shot
```

## Local eval stack (cyto)

```bash
# after paper DB + .env.local-eval exist:
bash scripts/deploy.sh
export OVERPASS_INTERPRETER_URL=http://127.0.0.1:12345/api/interpreter
export OVERPASS_NOMINATIM_URL=http://127.0.0.1:8080/search
export OVERPASS_CONVERT_URL=http://127.0.0.1:12345/api/convert
python scripts/score_oqs.py --source formalized
python scripts/score_ex.py --source formalized
```

## Setup
```bash
pip install -r requirements.txt
ollama pull llama3.2:3b

# Overpass-only (quick):
export OVERPASS_PAPER_DB=/path/to/folder/containing/db
docker compose up -d
bash scripts/fetch_maplibre.sh
```

Windows PowerShell: `$env:OVERPASS_PAPER_DB="D:\osm\overpass-paper"`.

## Pipeline

```bash
python -m src.infer --model llama3.2:3b --split dev --resume
python scripts/formalize.py --model llama3.2:3b   # or all models: python scripts/formalize.py
python scripts/score_oqs.py --source formalized
python scripts/score_ex.py --source formalized
python scripts/maplibre.py --no-open-browser
```

ALAN — submit inference for models in `settings.yaml` still missing a complete generations file:

```bash
./submit.sh          # dev
./submit.sh test
DRY_RUN=1 ./submit.sh
```

## Summary schema

Scores: chrF → KVS → TreeS → OQS → EM → EX → EXSOFT. Missing values are JSON `null`.
