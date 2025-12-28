import argparse
from src.rnn_nmt import Seq2SeqRNN
from src.trainer import TrainConfig, build_tokenizers, train_loop

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--cell", choices=["gru","lstm"], default="gru")
    ap.add_argument("--alignment", choices=["dot","general","additive"], default="additive")
    ap.add_argument("--teacher_forcing", type=float, default=1.0)
    ap.add_argument("--decode", choices=["greedy","beam"], default="greedy")
    ap.add_argument("--beam_size", type=int, default=5)
    ap.add_argument("--vocab_size", type=int, default=16000)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=64) 
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--max_train_samples", type=int, default=None)
    ap.add_argument("--src_key", type=str, default=None)
    ap.add_argument("--tgt_key", type=str, default=None)
    args = ap.parse_args()

    src_tok, tgt_tok, src_model, tgt_model = build_tokenizers(args.train, args.save_dir, args.src_key, args.tgt_key, vocab_size=args.vocab_size)

    model = Seq2SeqRNN(
        src_vocab=src_tok.vocab_size,
        tgt_vocab=tgt_tok.vocab_size,
        emb=args.emb,
        hid=args.hid,
        num_layers=2,
        cell=args.cell,
        alignment=args.alignment,
        pad_id=src_tok.pad_id,
    )

    cfg = TrainConfig(
        train_path=args.train, valid_path=args.valid, save_dir=args.save_dir,
        src_spm=src_model, tgt_spm=tgt_model,
        src_key=args.src_key, tgt_key=args.tgt_key,
        max_len=args.max_len, max_train_samples=args.max_train_samples,
        batch_size=args.batch_size, lr=args.lr, epochs=args.epochs,
        teacher_forcing=args.teacher_forcing, decode=args.decode, beam_size=args.beam_size,
    )
    # store some model hyperparams for inference convenience
    cfg.__dict__.update({"emb": args.emb, "hid": args.hid, "cell": args.cell, "alignment": args.alignment})
    train_loop(model, cfg, src_tok, tgt_tok, model_type="rnn")

if __name__ == "__main__":
    main()
