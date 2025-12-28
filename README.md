# Chinese–English Machine Translation (RNN + Transformer + optional T5)

This project is a **course-style** Python codebase that matches the PPT requirements:
- RNN-based NMT (2-layer uni-directional GRU/LSTM encoder+decoder) with **attention** and
  different alignment functions (dot / general / additive).
- Training policies: **teacher forcing** vs **free running**.
- Decoding policies: **greedy** vs **beam search**.
- Transformer-based NMT trained **from scratch**, with ablations:
  - position embedding: absolute (sinusoidal or learned) vs relative (ALiBi)
  - normalization: LayerNorm vs RMSNorm
  - hyperparameter sensitivity via CLI flags
- Optional: Fine-tune **T5** for zh→en translation.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

## Data format

Put JSONL files in `data/` (or pass paths via CLI). Each line must contain two strings, e.g.
`{"zh": "...", "en": "..."}`. The loader can auto-detect keys if not provided.

Expected splits:
- train_small.jsonl / train_large.jsonl / valid.jsonl / test.jsonl

## Train

### RNN NMT
```bash
python train_rnn.py --train data/train_small.jsonl --valid data/valid.jsonl --save_dir runs/rnn
```

### Transformer from scratch
```bash
python train_transformer.py --train data/train_small.jsonl --valid data/valid.jsonl --save_dir runs/xfmr
```

### Optional: T5 fine-tuning
```bash
python finetune_t5.py --train data/train_small.jsonl --valid data/valid.jsonl --save_dir runs/t5
```

## One-click inference (required)
```bash
python inference.py --model_type transformer --ckpt runs/xfmr/best.pt --text "你好，世界！"
```
