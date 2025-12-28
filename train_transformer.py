import argparse
from src.transformer_nmt import TransformerNMT
from src.trainer import TrainConfig, build_tokenizers, train_loop

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--pos", choices=["sinusoidal","learned","alibi"], default="sinusoidal")
    ap.add_argument("--norm", choices=["layernorm","rmsnorm"], default="layernorm")
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--ff", type=int, default=2048)
    # ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--decode", choices=["greedy","beam"], default="greedy")
    ap.add_argument("--beam_size", type=int, default=5)
    ap.add_argument("--vocab_size", type=int, default=16000)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--max_train_samples", type=int, default=None)
    ap.add_argument("--src_key", type=str, default=None)
    ap.add_argument("--tgt_key", type=str, default=None)
    args = ap.parse_args()

    src_tok, tgt_tok, src_model, tgt_model = build_tokenizers(args.train, args.save_dir, args.src_key, args.tgt_key, vocab_size=args.vocab_size)

    model = TransformerNMT(
        src_vocab=src_tok.vocab_size, tgt_vocab=tgt_tok.vocab_size,
        dim=args.dim, n_heads=args.n_heads, n_layers=args.n_layers,
        ff=args.ff, dropout=args.dropout, pad_id=src_tok.pad_id,
        pos=args.pos, norm=args.norm,
    )

    cfg = TrainConfig(
        train_path=args.train, valid_path=args.valid, save_dir=args.save_dir,
        src_spm=src_model, tgt_spm=tgt_model,
        src_key=args.src_key, tgt_key=args.tgt_key,
        max_len=args.max_len, max_train_samples=args.max_train_samples,
        batch_size=args.batch_size, lr=args.lr, epochs=args.epochs,
        decode=args.decode, beam_size=args.beam_size,
    )
    cfg.__dict__.update({"dim": args.dim, "n_heads": args.n_heads, "n_layers": args.n_layers, "ff": args.ff, "dropout": args.dropout, "pos": args.pos, "norm": args.norm})
    train_loop(model, cfg, src_tok, tgt_tok, model_type="transformer")

if __name__ == "__main__":
    main()
