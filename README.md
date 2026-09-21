# AI for User-Centred Digital Maps

Text-to-OverpassQL benchmark using Ollama and the [OverpassNL](https://github.com/raphael-sch/OverpassNL) dataset.

## Setup

```powershell
pip install -r requirements.txt
ollama pull llama3.2:3b
```

## Commands

### `demo` — one example, printed to the terminal

```powershell
python run.py demo --index 29
python run.py demo --index 0 --model llama3.2:3b
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--index` | `0` | Example number in the split |
| `--split` | `dev` | `dev` or `test` |
| `--model` | `llama3.2:3b` | Ollama model name |
| `--env` | `local` | `local` or `alan` (Ollama host from settings) |

**Output (terminal only):**
- Natural language input
- Generated OverpassQL
- Gold OverpassQL
- Scores: EM, chrF, KVS, TreeS, OQS, EX, EXSOFT
- Execution counts (how many OSM elements gold vs model returned)

No file is written.

---

### `infer` — generate queries for a split

```powershell
python run.py infer --split dev --limit 50 --resume
python run.py infer --split dev --model qwen2.5-coder:7b --env alan
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--split` | `dev` | `dev` or `test` |
| `--model` | from `settings.yaml` | Ollama model |
| `--limit` | all | Max number of examples |
| `--resume` | off | Skip examples already in the output file |
| `--env` | `local` | `local` or `alan` |

**Output file:** `results/raw/{model}_{split}.jsonl`

Example: `llama3.2:3b` + `dev` → `results/raw/llama3_2_3b_dev.jsonl`

Each line is one JSON object:

```json
{
  "index": 0,
  "nl": "castle in Deutschland",
  "gold_query": "...",
  "bbox": "...",
  "raw_output": "...",
  "pred_query": "...",
  "model": "llama3.2:3b",
  "inference_seconds": 1.234,
  "gpu": "2080ti"
}
```

---

### `eval` — score a saved jsonl

```powershell
python run.py eval --split dev --model llama3.2:3b --no-execution
python run.py eval --split dev --model llama3.2:3b --limit 100
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--split` | `dev` | Which jsonl to load |
| `--model` | `llama3.2:3b` | Must match the inference file name |
| `--limit` | all | Score only the first N rows |
| `--no-execution` | off | Skip EX/EXSOFT (faster, Tier-A only) |
| `--execution-only` | off | Only EX/EXSOFT; keep Tier-A from prior summary |

**Input file:** `results/raw/{model}_{split}.jsonl`  
**Output file:** `results/raw/{model}_{split}_summary.json`

The summary contains:
- `summary` — mean EM, chrF, KVS, TreeS, OQS, EX, EXSOFT, #Errors, `gpu`
- `rows` — per-example scores (includes `gpu`)
- `reference_baselines` — OverpassT5 / GPT-4 numbers from the paper

Stamp GPU on existing ALAN jsonls (uses the same size→partition rules as `submit.sh`):

```bash
python run.py backfill-gpu
```

Typical workflow:

```powershell
python run.py infer --split dev --limit 50 --resume
python run.py eval --split dev --no-execution
```

---

## ALAN (sbatch)

Model list: `settings.yaml` → `environments.alan.models`.  
Thinking ablation list: `settings.yaml` → `thinking_models`.

Results:

- no think (default): `results/raw/{model}_{split}.jsonl`
- think: `results/raw/{model}_{split}_think.jsonl`

Each prediction row stores `think`, `think_api`, and `had_thinking`.

```bash
cd ~/ai-user-centred-maps
git pull
chmod +x submit.sh infer.sh submit_all.sh submit_think_ablation.sh pull_all.sh
sed -i 's/\r$//' submit.sh infer.sh submit_all.sh submit_think_ablation.sh pull_all.sh

./pull_all.sh
source .venv/bin/activate

# Standard benchmark (no thinking) — same filenames as before
SKIP_DONE=1 ./submit_all.sh dev

# Think vs no-think for models in thinking_models
./submit_think_ablation.sh dev

squeue -u $USER
```

One model:

```bash
./submit.sh qwen3.5:9b dev nothink    # -> qwen3_5_9b_dev.jsonl
./submit.sh qwen3.5:9b dev think      # -> qwen3_5_9b_dev_think.jsonl
./submit.sh qwen2.5-coder:32b dev
```

| Size pattern | Partition | Memory | Time |
|--------------|-----------|--------|------|
| ≤3B / phi4-mini | `2080ti` | 16G | 6h (10h if think) |
| 7B–9B | `2080ti` | 24G | 12h |
| 14B–32B | `tesla` | 32G | 14h |

`infer.sh`: per-job Ollama → pull → warmup → `infer --resume --think|--no-think` → `eval --no-execution`.
