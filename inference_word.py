import argparse
import json
from pathlib import Path

import torch

from src.tokenizer import SpmTokenizer
from src.rnn_nmt import Seq2SeqRNN
from src.transformer_nmt import TransformerNMT
from src.utils import read_jsonl, detect_keys

from src.tokenizer_word import WordTokenizer  

def load_word_vocab(path: str) -> WordTokenizer:
    return WordTokenizer.load(path)
@torch.no_grad()
def translate_one(model, model_type, src_tok, tgt_tok, text, decode, beam_size, device):
    model.eval()
    ids = src_tok.encode(text, add_bos_eos=True)
    src_ids = torch.tensor([ids], dtype=torch.long, device=device)
    src_lens = torch.tensor([len(ids)], dtype=torch.long, device=device)
    src_mask = (src_ids != src_tok.pad_id).long()
    if decode == "beam":
        out = model.translate_beam(src_ids, src_lens, src_mask, tgt_tok.bos_id, tgt_tok.eos_id, beam_size=beam_size)
    else:
        out = model.translate_greedy(src_ids, src_lens, src_mask, tgt_tok.bos_id, tgt_tok.eos_id)
    return tgt_tok.decode(out[0].tolist())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=["rnn","transformer"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--src_spm", default=None)
    ap.add_argument("--tgt_spm", default=None)
    ap.add_argument("--decode", choices=["greedy","beam"], default="greedy")
    ap.add_argument("--beam_size", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--text", type=str, default=None)
    ap.add_argument("--input_jsonl", type=str, default=None)
    ap.add_argument("--output_jsonl", type=str, default=None)
    ap.add_argument("--src_key", type=str, default=None)
    ap.add_argument("--tgt_key", type=str, default=None)
    ap.add_argument("--src_vocab", default=None)   # vocab_src.json
    ap.add_argument("--tgt_vocab", default=None)   # vocab_tgt.json

    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    ckpt_dir = Path(args.ckpt).parent

    src_vocab = args.src_vocab or str(ckpt_dir / "vocab_src.json")
    tgt_vocab = args.tgt_vocab or str(ckpt_dir / "vocab_tgt.json")

    src_tok = load_word_vocab(src_vocab)
    tgt_tok = load_word_vocab(tgt_vocab)

    print("src vocab size:", src_tok.vocab_size)
    print("tgt vocab size:", tgt_tok.vocab_size)
    print("src pad/bos/eos:", src_tok.pad_id, src_tok.bos_id, src_tok.eos_id)
    print("tgt pad/bos/eos:", tgt_tok.pad_id, tgt_tok.bos_id, tgt_tok.eos_id)


    cfg = ckpt.get("cfg", {})
    device = torch.device(args.device)

    if args.model_type == "rnn":
        model = Seq2SeqRNN(
            src_vocab=src_tok.vocab_size,
            tgt_vocab=tgt_tok.vocab_size,
            emb=int(cfg.get("emb", 256)),
            hid=int(cfg.get("hid", 256)),
            num_layers=2,
            cell=str(cfg.get("cell", "gru")),
            alignment=str(cfg.get("alignment", "additive")),
            pad_id=src_tok.pad_id,
        )
    else:
        model = TransformerNMT(
            src_vocab=src_tok.vocab_size,
            tgt_vocab=tgt_tok.vocab_size,
            dim=int(cfg.get("dim", 256)),
            n_heads=int(cfg.get("n_heads", 8)),
            n_layers=int(cfg.get("n_layers", 4)),
            ff=int(cfg.get("ff", 1024)),
            dropout=float(cfg.get("dropout", 0.1)),
            pad_id=src_tok.pad_id,
            pos=str(cfg.get("pos", "sinusoidal")),
            norm=str(cfg.get("norm", "layernorm")),
        )

    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)

    if args.text is not None:
        print(translate_one(model, args.model_type, src_tok, tgt_tok, args.text, args.decode, args.beam_size, device))
        return

    if args.input_jsonl is not None:
        items = list(read_jsonl(args.input_jsonl))
        if not items:
            raise ValueError("Empty input_jsonl")
        s_key, t_key = detect_keys(items[0], args.src_key, args.tgt_key)
        out_path = args.output_jsonl or "pred.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for ex in items:
                src = ex[s_key]
                pred = translate_one(model, args.model_type, src_tok, tgt_tok, src, args.decode, args.beam_size, device)
                row = dict(ex)
                row["prediction"] = pred
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote: {out_path}")
        return

    import sys
    print("Enter Chinese text lines. Ctrl-D / Ctrl-Z to end.")
    for line in sys.stdin:
        line = line.strip()
        if line:
            print(translate_one(model, args.model_type, src_tok, tgt_tok, line, args.decode, args.beam_size, device))

if __name__ == "__main__":
    main()
