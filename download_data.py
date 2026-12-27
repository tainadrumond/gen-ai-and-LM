"""
Downloads everything wanda.ipynb needs.

    python genai/download_data.py

Everything lands in ~/.cache/huggingface, and the notebook then reads it offline.

Total: ~260 MB (model ~250 MB, dataset ~12 MB).
"""

import os
import time

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL = "facebook/opt-125m"
DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1")


def step(title, fn):
    print(f"\n>>> {title}", flush=True)
    t0 = time.time()
    try:
        fn()
    except Exception as e:
        print(f"    FAILED: {type(e).__name__}: {e}")
        raise
    print(f"    ok ({time.time() - t0:.0f}s)", flush=True)


def main():
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"endpoint: {os.environ['HF_ENDPOINT']}")

    step("tokenizer",
         lambda: AutoTokenizer.from_pretrained(MODEL, use_fast=False))

    step(f"model {MODEL}",
         lambda: AutoModelForCausalLM.from_pretrained(MODEL))

    step("wikitext-2 train split",
         lambda: load_dataset(*DATASET, split="train"))

    step("wikitext-2 test split",
         lambda: load_dataset(*DATASET, split="test"))

    cache = os.path.expanduser("~/.cache/huggingface")
    total = sum(
        os.path.getsize(os.path.join(r, f))
        for r, _, fs in os.walk(cache)
        for f in fs
    )
    print(f"\nALL DOWNLOADED. Cache at {cache}: {total / 1e6:.0f} MB")

if __name__ == "__main__":
    main()
