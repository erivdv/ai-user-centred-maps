# Scripts

| Folder | Purpose |
|--------|---------|
| `inference/` | HF + LoRA batch infer (`infer_hf.py`). Ollama ICL: `python -m src.infer` |
| `eval/` | Formalize, OQS/EX, fill missing scores |
| `app/` | MapLibre, deploy, MCP |
| `analysis/` | Reports, latency, SFT data |
| `cluster/` | ALAN Slurm (`sbatch`, `/scratch`) |

## Test a new model

```bash
ollama pull <model>
python -m src.infer --method rag_few_shot --model <model> --split dev --resume
python scripts/eval/formalize.py --method rag_few_shot --model <model> --split dev
python scripts/eval/fill_missing_scores.py --source formalized --method rag_few_shot --split dev
```

## MapLibre

```bash
bash scripts/app/fetch_maplibre.sh
python scripts/app/maplibre.py --host 127.0.0.1 --port 4110 --no-open-browser
```

## ALAN

```bash
METHOD=rag_few_shot_k30 ./submit.sh
bash scripts/cluster/submit_ft.sh
METHOD=finetuned_lora bash scripts/cluster/submit_infer_hf.sh
```
