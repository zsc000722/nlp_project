import argparse
import json
import subprocess
import sys
from sacrebleu.metrics import BLEU
from sacrebleu import corpus_bleu


import math
from collections import Counter

def ngram_counts(tokens, n):
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))

def clipped_precision(preds, refs, n):
    num = 0
    den = 0
    for pred, ref in zip(preds, refs):
        p_tokens = pred.split()
        r_tokens = ref.split()

        p_ngrams = ngram_counts(p_tokens, n)
        r_ngrams = ngram_counts(r_tokens, n)

        for ng, cnt in p_ngrams.items():
            num += min(cnt, r_ngrams.get(ng, 0))
        den += sum(p_ngrams.values())

    return num / den if den > 0 else 0.0

def bleu4_ppt(preds, refs):
    precisions = []
    for n in range(1, 5):
        p = clipped_precision(preds, refs, n)
        if p == 0:
            return 0.0
        precisions.append(p)

    # geometric mean
    score = math.exp(sum(math.log(p) for p in precisions) / 4)

    # brevity penalty (PPT version)
    pred_len = sum(len(p.split()) for p in preds)
    ref_len = sum(len(r.split()) for r in refs)
    bp = min(1.0, pred_len / ref_len) if ref_len > 0 else 1.0

    return 100 * bp * score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", default="/mnt/data/250010236/Project")
    ap.add_argument("--test_jsonl", required=True)
    ap.add_argument("--ckpt", default="/mnt/data/250010236/Project/runs/rnn/best.pt")
    ap.add_argument("--run_dir", default="/mnt/data/250010236/Project/runs/rnn")
    ap.add_argument("--model_type", choices=["rnn", "transformer"], default="rnn")
    ap.add_argument("--src_key", default=None)  
    ap.add_argument("--tgt_key", default=None)   
    ap.add_argument("--ref_key", default="en")   
    ap.add_argument("--out_pred", default="/mnt/data/250010236/Project/test_pred.jsonl")
    ap.add_argument("--decode", default="greedy")
        
    args = ap.parse_args()

    inference_py = f"{args.project_root}/inference.py"
    # inference_py = f"{args.project_root}/inference.py"
    src_spm = f"{args.run_dir}/spm_src.model"
    tgt_spm = f"{args.run_dir}/spm_tgt.model"

    # 1) inference -> write predictions
    cmd = [
        sys.executable, inference_py,
        "--model_type", args.model_type,
        "--ckpt", args.ckpt,
        "--src_spm", src_spm,
        "--tgt_spm", tgt_spm,
        "--input_jsonl", args.test_jsonl,
        "--output_jsonl", args.out_pred,
        "--decode", args.decode,
    ]
    if args.src_key is not None:
        cmd += ["--src_key", args.src_key]
    if args.tgt_key is not None:
        cmd += ["--tgt_key", args.tgt_key]

    print("Running inference:\n", " ".join(cmd))
    subprocess.check_call(cmd)

    
    preds, refs = [], []
    shown = 0
    bad = 0

    with open(args.out_pred, "rb") as f:  
        for lineno, raw in enumerate(f, start=1):
            # 1) per-line utf-8 decode
            try:
                s = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                bad += 1
                print(f"[WARN] Non-UTF8 bytes at line {lineno}, skipped.")
                continue

            if not s:
                continue  

            # 2) json parse
            try:
                ex = json.loads(s)
            except json.JSONDecodeError:
                bad += 1
                print(f"[WARN] Bad JSON at line {lineno}: {s[:120]!r}")
                continue

            if "prediction" not in ex or args.ref_key not in ex:
                bad += 1
                print(f"[WARN] Missing keys at line {lineno}: keys={list(ex.keys())[:10]}")
                continue

            pred = ex["prediction"]
            ref = ex[args.ref_key]
            preds.append(pred)
            refs.append(ref)

            # 3) print first 5 valid examples
            if shown < 5:
                shown += 1
                print("=" * 60)
                print(f"[Example {shown}] (line {lineno})")
                print("PRED:", pred)
                print("REF :", ref)
                print("pred_len(chars):", len(pred))
                print("ref_len(chars) :", len(ref))
                print("SRC_KEYS:", {k: ex[k] for k in ["zh","source","src","en","target","tgt"] if k in ex})
                print("=" * 60)

    print(f"[INFO] Loaded {len(preds)} examples, skipped {bad} bad lines.")

    bleu = BLEU(tokenize="intl")
    # bleu4_ppt_score = bleu4_ppt(preds, refs)
    # bleu = BLEU(tokenize="none")
    # bleu = BLEU(tokenize="13a")
    score = bleu.corpus_score(preds, [refs])
    corpus_score = corpus_bleu(preds, [refs])
    print(f"\nTest BLEU = {score.score:.4f}")
    print(f"Test Corpus_BLEU =", corpus_score)
    # print(f"Test Corpus_BLEU = {corpus_score:.4f}")
    print(f"(Pred file: {args.out_pred})")

if __name__ == "__main__":
    main()
