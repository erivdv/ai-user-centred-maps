#!/usr/bin/env python3
"""Long-lived HF + optional LoRA generate worker for MapLibre FT methods.

Usage:
  python viz/hf_worker.py --base MODEL --adapter DIR --port 4115 [--load-in-4bit]

POST /generate  JSON {\"prompt\": \"...\", \"max_new_tokens\": 1024}
GET  /health
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.infer import SYSTEM_PROMPT  # noqa: E402

_model = None
_tokenizer = None
_device_ready = False
_load_error: str | None = None


def _build_chat_prompt(tokenizer, user_text: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    return f"{SYSTEM_PROMPT}\n\n{user_text}\n"


def load_model(base: str, adapter: Path | None, load_in_4bit: bool) -> None:
    global _model, _tokenizer, _device_ready, _load_error
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    try:
        _tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token

        load_kwargs: dict = {
            "trust_remote_code": True,
            "device_map": "auto" if torch.cuda.is_available() else None,
        }
        if load_in_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16
                if torch.cuda.is_available()
                else torch.float32,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif torch.cuda.is_available():
            load_kwargs["torch_dtype"] = torch.float16

        _model = AutoModelForCausalLM.from_pretrained(base, **load_kwargs)
        if adapter is not None:
            from peft import PeftModel

            if not adapter.is_dir():
                raise SystemExit(f"Missing adapter: {adapter}")
            _model = PeftModel.from_pretrained(_model, str(adapter))
        _model.eval()
        _device_ready = True
        _load_error = None
        print("HF worker ready", flush=True)
    except Exception as exc:
        _load_error = str(exc)
        _device_ready = False
        traceback.print_exc()
        raise


def generate_text(prompt: str, max_new_tokens: int = 1024) -> str:
    import torch

    if _model is None or _tokenizer is None:
        raise RuntimeError(_load_error or "model not loaded")
    chat = _build_chat_prompt(_tokenizer, prompt)
    inputs = _tokenizer(chat, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(_model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=_tokenizer.pad_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[-1] :]
    return _tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/health"):
            return self._json(
                200 if _device_ready else 503,
                {"ok": _device_ready, "error": _load_error},
            )
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/generate":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON"})
        prompt = (body.get("prompt") or "").strip()
        if not prompt:
            return self._json(400, {"error": "prompt required"})
        if not _device_ready:
            return self._json(503, {"error": _load_error or "model not ready"})
        try:
            text = generate_text(prompt, int(body.get("max_new_tokens") or 1024))
            return self._json(200, {"text": text})
        except Exception as exc:
            return self._json(500, {"error": str(exc)})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--port", type=int, default=4115)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()

    load_model(args.base, args.adapter, args.load_in_4bit)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"HF worker listening on http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
