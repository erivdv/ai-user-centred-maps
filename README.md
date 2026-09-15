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
  "inference_seconds": 1.234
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

Model list: `settings.yaml` → `environments.alan.models`.

```bash
cd ~/ai-user-centred-maps
git pull
chmod +x submit.sh infer.sh submit_all.sh pull_all.sh check_gpu.sh
sed -i 's/\r$//' submit.sh infer.sh submit_all.sh pull_all.sh check_gpu.sh

# Optional but recommended: prove GPU offload before burning the queue
srun --partition=1080ti --gres=gpu:1 --mem=16G --time=00:20:00 --pty bash
./check_gpu.sh qwen2.5-coder:1.5b
# Expect: offloaded N/N layers (N>0), VRAM delta >> 50 MiB, warmup << 60s

./pull_all.sh
source .venv/bin/activate
# Cancel stuck CPU-fallback jobs first: scancel -u $USER
SKIP_DONE=1 ./submit_all.sh dev
squeue -u $USER
```

One model: `./submit.sh qwen2.5-coder:32b dev`

| Size pattern | Partition | Memory | Time |
|--------------|-----------|--------|------|
| ≤3B / phi4-mini | `1080ti` | 16G | 6h |
| 7B–9B | `1080ti` | 24G | 6h |
| 14B–32B | `tesla` | 32G | 10h |

`infer.sh` now **aborts** if Ollama loads on CPU (`offloaded 0/N`, tiny VRAM delta, or warmup >120s). Without GPU, prompt eval is ~1 tok/s (see Gemma3 log: 64s for 78 tokens) and a full `dev` run takes many hours.

If the GPU gate fails on `1080ti` (Pascal): use an Ollama build that ships **CUDA 12** libs for CC 6.1, or move jobs to `tesla` (Volta+). Do not raise HTTP timeouts — that only hides CPU fallback.
