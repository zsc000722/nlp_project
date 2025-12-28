import json
from pathlib import Path
from typing import Dict, Optional, Tuple

def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

def detect_keys(sample: Dict, src_key: Optional[str], tgt_key: Optional[str]) -> Tuple[str, str]:
    if src_key and tgt_key:
        return src_key, tgt_key

    # common names first
    candidates = ["zh", "chinese", "src", "source", "input", "sentence_zh", "text_zh"]
    targets   = ["en", "english", "tgt", "target", "output", "sentence_en", "text_en"]
    for ck in candidates:
        if ck in sample and isinstance(sample[ck], str):
            for tk in targets:
                if tk in sample and isinstance(sample[tk], str):
                    return ck, tk

    # fallback: first two string fields
    keys = [k for k, v in sample.items() if isinstance(v, str)]
    if len(keys) < 2:
        raise ValueError(f"Cannot detect src/tgt keys from sample: {sample}")
    return keys[0], keys[1]

def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)
