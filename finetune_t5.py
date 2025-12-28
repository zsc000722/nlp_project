import argparse
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, TrainingArguments, Trainer

from src.utils import read_jsonl, detect_keys, ensure_dir

class JsonlMTDataset(Dataset):
    def __init__(self, path: str, tok, src_key=None, tgt_key=None, max_len=256, max_samples=None):
        self.items = []
        it = read_jsonl(path)
        first = next(it)
        s_key, t_key = detect_keys(first, src_key, tgt_key)

        def add(ex):
            s, t = ex[s_key], ex[t_key]
            if isinstance(s, str) and isinstance(t, str):
                self.items.append((s, t))
        add(first)
        for ex in it:
            add(ex)
            if max_samples is not None and len(self.items) >= max_samples:
                break
        self.tok = tok
        self.max_len = max_len

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        s, t = self.items[i]
        inp = s
        # inp = "translate Chinese to English: " + s
        model_inputs = self.tok(inp, max_length=self.max_len, truncation=True)
        labels = self.tok(t, max_length=self.max_len, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--model_name", default="google-t5/t5-base")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--max_train_samples", type=int, default=None)
    ap.add_argument("--src_key", type=str, default=None)
    ap.add_argument("--tgt_key", type=str, default=None)
    args = ap.parse_args()

    ensure_dir(args.save_dir)
    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

    train_ds = JsonlMTDataset(args.train, tok, args.src_key, args.tgt_key, args.max_len, args.max_train_samples)
    valid_ds = JsonlMTDataset(args.valid, tok, args.src_key, args.tgt_key, args.max_len, max_samples=500)

    collator = DataCollatorForSeq2Seq(tok, model=model)

    targs = TrainingArguments(
        output_dir=args.save_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        max_grad_norm=1.0,
        # evaluation_strategy="epoch",
        save_strategy="epoch",
        # predict_with_generate=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )
    # try:
    #     targs = TrainingArguments(evaluation_strategy="epoch", **targs_kwargs)
    # except TypeError:
    #     targs = TrainingArguments(eval_strategy="epoch", **targs_kwargs)

    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=valid_ds, data_collator=collator, tokenizer=tok)
    trainer.train()
    trainer.save_model(args.save_dir)

if __name__ == "__main__":
    main()



# python - << 'EOF'
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# model_name = "google-t5/t5-base"
# cache_dir = "/mnt/data/250010236/Project/hf_cache"

# AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
# AutoModelForSeq2SeqLM.from_pretrained(model_name, cache_dir=cache_dir)
# print("Download finished.")
# EOF
