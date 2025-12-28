import argparse, json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sacrebleu.metrics import BLEU

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def detect_keys(ex, src_key=None, ref_key=None):
    # 优先用用户指定的
    if src_key is not None and ref_key is not None:
        return src_key, ref_key

    # 常见字段兜底（按你项目习惯）
    cand_src = [src_key, "zh", "source", "src", "de"]
    cand_ref = [ref_key, "en", "target", "tgt"]

    s = next((k for k in cand_src if k and k in ex), None)
    r = next((k for k in cand_ref if k and k in ex), None)
    if s is None or r is None:
        raise KeyError(f"Cannot detect keys. Available keys: {list(ex.keys())}")
    return s, r

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_jsonl", required=True)
    ap.add_argument("--model_dir", required=True)  # 例如 runs/t5_base_mt 或 checkpoint-37500
    ap.add_argument("--src_key", default=None)
    ap.add_argument("--ref_key", default="en")
    ap.add_argument("--out_pred", required=True)
    ap.add_argument("--decode", choices=["greedy", "beam"], default="greedy")
    ap.add_argument("--beam_size", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--local_only", action="store_true")  # 离线环境建议加这个
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=args.local_only)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir, local_files_only=args.local_only)
    model.to(args.device).eval()

    items = list(read_jsonl(args.test_jsonl))
    if not items:
        raise ValueError("Empty test_jsonl")

    s_key, r_key = detect_keys(items[0], args.src_key, args.ref_key)

    preds, refs = [], []
    with open(args.out_pred, "w", encoding="utf-8") as f:
        for i in range(0, len(items), args.batch_size):
            batch = items[i:i+args.batch_size]
            src_texts = [ex[s_key] for ex in batch]
            # src_texts = ["translate Chinese to English: " + ex[s_key] for ex in batch]
            ref_texts = [ex[r_key] for ex in batch]

            enc = tok(src_texts, return_tensors="pt", padding=True, truncation=True).to(args.device)

            gen_kwargs = dict(
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
            if args.decode == "beam":
                gen_kwargs.update(num_beams=args.beam_size, early_stopping=True)
            else:
                gen_kwargs.update(num_beams=1)

            out_ids = model.generate(**enc, **gen_kwargs)

            # print("eos_id:", tok.eos_token_id, "pad_id:", tok.pad_token_id)
            # print("gen ids[0][:10]:", out_ids[0][:10].tolist())
            # print("decoded (keep special):", tok.decode(out_ids[0], skip_special_tokens=False))
            # print("decoded (skip special):", tok.decode(out_ids[0], skip_special_tokens=True))

            out_texts = tok.batch_decode(out_ids, skip_special_tokens=True)

            for ex, pred, ref in zip(batch, out_texts, ref_texts):
                row = dict(ex)
                row["prediction"] = pred
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                preds.append(pred)
                refs.append(ref)

    bleu = BLEU(tokenize="intl")
    score = bleu.corpus_score(preds, [refs]).score
    print(f"Loaded {len(preds)} examples")
    print(f"Test BLEU (intl) = {score:.4f}")
    print(f"Pred file: {args.out_pred}")

if __name__ == "__main__":
    main()
