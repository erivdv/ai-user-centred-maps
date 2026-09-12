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
  "model": "llama3.2:3b"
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

**Input file:** `results/raw/{model}_{split}.jsonl`  
**Output file:** `results/raw/{model}_{split}_summary.json`

The summary contains:
- `summary` — mean EM, chrF, KVS, TreeS, OQS, EX, EXSOFT, #Errors
- `rows` — per-example scores
- `reference_baselines` — OverpassT5 / GPT-4 numbers from the paper

Typical workflow:

```powershell
python run.py infer --split dev --limit 50 --resume
python run.py eval --split dev --no-execution
```

---

## ALAN (sbatch)

Picks partition/memory from the model name and creates `logs/` before Slurm opens the log file:

```bash
chmod +x submit.sh infer.sh
./submit.sh llama3.2:3b dev
./submit.sh qwen2.5-coder:7b dev
./submit.sh llama3.1:8b dev
./submit.sh qwen2.5-coder:14b dev
```

| Model | Partition | Memory | Time |
|-------|-----------|--------|------|
| 3B | `1080ti` | 16G | 6h |
| 7B / 8B | `1080ti` | 24G | 6h |
| 14B+ | `tesla` | 32G | 8h |

`infer.sh` then: starts Ollama, waits until ready, `ollama pull`s the model, runs `infer --resume`, then `eval --no-execution` (Tier-A only; no slow EX/EXSOFT).