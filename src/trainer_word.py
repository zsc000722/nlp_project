import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .train_utils import xent_loss, compute_bleu
from .utils import ensure_dir, read_jsonl, detect_keys
from .tokenizer import SpmTokenizer
from .data import collate_fn, JsonlParallelDataset

import math
import torch.nn.functional as F

from collections import Counter
from pathlib import Path
from typing import Optional

from .utils import ensure_dir, read_jsonl, detect_keys
from .tokenizer_word import WordTokenizer, SPECIALS

@dataclass
class TrainConfig:
    train_path: str
    valid_path: str
    save_dir: str
    src_spm: str
    tgt_spm: str
    src_key: Optional[str] = None
    tgt_key: Optional[str] = None
    max_len: int = 256
    max_train_samples: Optional[int] = None
    max_valid_samples: Optional[int] = 500
    batch_size: int = 64

    # ===== 训练超参 =====
    lr: float = 5e-4                 # ✅ transformer 更推荐 5e-4 起步
    epochs: int = 30                 # ✅ 先拉长一点
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    grad_clip: float = 1.0
    teacher_forcing: float = 1.0
    decode: str = "beam"             # ✅ 验证用 beam 更合理
    beam_size: int = 5

    # ===== 新增：scheduler + label smoothing =====
    warmup_ratio: float = 0.1        # ✅ warmup 占总步数 10%
    warmup_steps: int = 0            # 0 表示自动按 ratio 计算；你也可手动指定
    label_smoothing: float = 0.1     # ✅ 0.1 是常用值
    weight_decay: float = 0.01       # ✅ AdamW 默认就该有
    scheduler: str = "linear"        # "linear" 或 "cosine"

# def build_tokenizers(
#     train_path: str,
#     save_dir: str,
#     src_key: Optional[str],
#     tgt_key: Optional[str],
#     vocab_size: int = 16000,
# ):
#     ensure_dir(save_dir)
#     save_dir = Path(save_dir)

#     # ====== ✅ 1) 若已存在 spm 模型，则直接复用 ======
#     src_model_path = save_dir / "spm_src.model"
#     tgt_model_path = save_dir / "spm_tgt.model"
#     if src_model_path.exists() and tgt_model_path.exists():
#         import sentencepiece as spm
#         src_sp = spm.SentencePieceProcessor(model_file=str(src_model_path))
#         tgt_sp = spm.SentencePieceProcessor(model_file=str(tgt_model_path))
#         src_tok = SpmTokenizer(model_path=str(src_model_path), sp=src_sp)
#         tgt_tok = SpmTokenizer(model_path=str(tgt_model_path), sp=tgt_sp)
#         return src_tok, tgt_tok, str(src_model_path), str(tgt_model_path)

#     # ====== 2) 否则：生成训练语料并训练 SentencePiece ======
#     tmp_src = save_dir / "spm_src.txt"
#     tmp_tgt = save_dir / "spm_tgt.txt"

#     it = read_jsonl(train_path)
#     first = next(it)
#     s_key, t_key = detect_keys(first, src_key, tgt_key)

#     with open(tmp_src, "w", encoding="utf-8") as fs, open(tmp_tgt, "w", encoding="utf-8") as ft:
#         def write(ex):
#             s = ex[s_key]
#             t = ex[t_key]
#             if isinstance(s, str) and isinstance(t, str):
#                 fs.write(s.replace("\n", " ") + "\n")
#                 ft.write(t.replace("\n", " ") + "\n")

#         write(first)
#         for ex in it:
#             write(ex)

#     src_tok, src_model = SpmTokenizer.train(
#         [str(tmp_src)], str(save_dir / "spm_src"), vocab_size=vocab_size
#     )
#     tgt_tok, tgt_model = SpmTokenizer.train(
#         [str(tmp_tgt)], str(save_dir / "spm_tgt"), vocab_size=vocab_size
#     )
#     return src_tok, tgt_tok, src_model, tgt_model

def build_tokenizers(
    train_path: str,
    save_dir: str,
    src_key: Optional[str],
    tgt_key: Optional[str],
    vocab_size: int = 30000,  # 词级建议更大一些
):
    ensure_dir(save_dir)
    save_dir = Path(save_dir)

    # ====== ✅ 1) 若已存在词表则复用 ======
    src_vocab_path = save_dir / "vocab_src.json"
    tgt_vocab_path = save_dir / "vocab_tgt.json"
    if src_vocab_path.exists() and tgt_vocab_path.exists():
        src_tok = WordTokenizer.load(str(src_vocab_path))
        tgt_tok = WordTokenizer.load(str(tgt_vocab_path))
        return src_tok, tgt_tok, str(src_vocab_path), str(tgt_vocab_path)

    # ====== 2) 扫描训练集统计词频 ======
    it = read_jsonl(train_path)
    first = next(it)
    s_key, t_key = detect_keys(first, src_key, tgt_key)

    # 这里按你的任务设置：src=中文，tgt=英文
    src_tok_tmp = WordTokenizer(vocab={}, ivocab=[], lang="zh")
    tgt_tok_tmp = WordTokenizer(vocab={}, ivocab=[], lang="en")

    src_cnt = Counter()
    tgt_cnt = Counter()

    def update(ex):
        s, t = ex[s_key], ex[t_key]
        if isinstance(s, str) and isinstance(t, str):
            src_cnt.update(src_tok_tmp.tokenize(s))
            tgt_cnt.update(tgt_tok_tmp.tokenize(t))

    update(first)
    for ex in it:
        update(ex)

    # ====== 3) 构建 vocab（留出 special tokens）======
    def build_vocab(cnt: Counter):
        vocab = {sp: i for i, sp in enumerate(SPECIALS)}  # pad,bos,eos,unk
        for tok, _ in cnt.most_common(max(0, vocab_size - len(SPECIALS))):
            if tok not in vocab:
                vocab[tok] = len(vocab)
        ivocab = [""] * len(vocab)
        for tok, idx in vocab.items():
            ivocab[idx] = tok
        return vocab, ivocab

    src_vocab, src_ivocab = build_vocab(src_cnt)
    tgt_vocab, tgt_ivocab = build_vocab(tgt_cnt)

    src_tok = WordTokenizer(vocab=src_vocab, ivocab=src_ivocab, lang="zh")
    tgt_tok = WordTokenizer(vocab=tgt_vocab, ivocab=tgt_ivocab, lang="en")

    src_tok.save(str(src_vocab_path))   
    tgt_tok.save(str(tgt_vocab_path))

    return src_tok, tgt_tok, str(src_vocab_path), str(tgt_vocab_path)


def xent_loss_label_smooth(logits: torch.Tensor, targets: torch.Tensor, pad_id: int, eps: float) -> torch.Tensor:
    """
    logits: [B,T,V], targets: [B,T]
    label smoothing cross-entropy, ignore pad tokens.
    """
    if eps <= 0:
        return xent_loss(logits, targets, pad_id)

    B, T, V = logits.shape
    lprobs = F.log_softmax(logits, dim=-1)                         # [B,T,V]
    nll = -lprobs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # [B,T]
    smooth = -lprobs.mean(dim=-1)                                  # [B,T]

    mask = (targets != pad_id).float()
    loss = ((1.0 - eps) * nll + eps * smooth) * mask
    return loss.sum() / mask.sum().clamp_min(1.0)

@torch.no_grad()
# def evaluate(model, valid_loader, tgt_tok: SpmTokenizer, model_type: str, decode: str, beam_size: int):
def evaluate(model, valid_loader, tgt_tok: WordTokenizer, model_type: str, decode: str, beam_size: int):
    model.eval()
    losses = []
    preds, refs = [], []
    for batch in valid_loader:
        for k in batch:
            batch[k] = batch[k].to(next(model.parameters()).device)
        logits = model(batch) if model_type != "rnn" else model(batch, teacher_forcing=1.0)
        targets = batch["tgt_ids"][:, 1:]
        losses.append(float(xent_loss(logits, targets, tgt_tok.pad_id).item()))

        src_ids, src_lens, src_mask = batch["src_ids"], batch["src_lens"], batch["src_mask"]
        if decode == "beam":
            out = model.translate_beam(src_ids, src_lens, src_mask, tgt_tok.bos_id, tgt_tok.eos_id, beam_size=beam_size)
        else:
            out = model.translate_greedy(src_ids, src_lens, src_mask, tgt_tok.bos_id, tgt_tok.eos_id)

        for i in range(out.size(0)):
            preds.append(tgt_tok.decode(out[i].tolist()))
            refs.append(tgt_tok.decode(batch["tgt_ids"][i].tolist()))

    bleu = compute_bleu(preds, refs)
    return (sum(losses) / max(1, len(losses))), bleu

def make_lr_scheduler(optimizer, total_steps: int, warmup_steps: int, mode: str = "linear"):
    """
    mode: "linear" or "cosine"
    """
    def lr_lambda(step: int):
        step = max(1, step)
        if step <= warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        if mode == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        # linear
        return 1.0 - progress

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# def train_loop(model, cfg: TrainConfig, src_tok: SpmTokenizer, tgt_tok: SpmTokenizer, model_type: str):
def train_loop(model, cfg: TrainConfig, src_tok: WordTokenizer, tgt_tok: WordTokenizer, model_type: str):
    ensure_dir(cfg.save_dir)
    device = torch.device(cfg.device)
    model.to(device)

    train_ds = JsonlParallelDataset(cfg.train_path, src_tok, tgt_tok, cfg.src_key, cfg.tgt_key,
                                    cfg.max_len, cfg.max_train_samples)
    valid_ds = JsonlParallelDataset(cfg.valid_path, src_tok, tgt_tok, cfg.src_key, cfg.tgt_key,
                                    cfg.max_len, cfg.max_valid_samples)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        collate_fn=lambda b: collate_fn(b, src_tok.pad_id, tgt_tok.pad_id)
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=cfg.batch_size, shuffle=False,
        collate_fn=lambda b: collate_fn(b, src_tok.pad_id, tgt_tok.pad_id)
    )

    # ✅ AdamW + weight decay
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # ✅ total steps + warmup
    total_steps = cfg.epochs * max(1, len(train_loader))
    warmup_steps = cfg.warmup_steps if cfg.warmup_steps > 0 else int(cfg.warmup_ratio * total_steps)
    warmup_steps = max(1, min(warmup_steps, total_steps // 2))  # 防止过大

    scheduler = make_lr_scheduler(opt, total_steps=total_steps, warmup_steps=warmup_steps, mode=cfg.scheduler)

    best_bleu = -1.0
    log = {
        "best_bleu": None,
        "best_path": None,
        "epochs": [],
        "cfg": cfg.__dict__,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
    }

    global_step = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}")

        for batch in pbar:
            global_step += 1
            for k in batch:
                batch[k] = batch[k].to(device)

            opt.zero_grad(set_to_none=True)

            logits = model(batch, teacher_forcing=cfg.teacher_forcing) if model_type == "rnn" else model(batch)
            targets = batch["tgt_ids"][:, 1:]

            # ✅ label smoothing（eps=0 时退化为原 CE）
            loss = xent_loss_label_smooth(logits, targets, tgt_tok.pad_id, eps=cfg.label_smoothing)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            scheduler.step()

            losses.append(float(loss.item()))
            cur_lr = opt.param_groups[0]["lr"]
            pbar.set_postfix(loss=sum(losses) / len(losses), lr=f"{cur_lr:.2e}")

        # ====== validation ======
        val_loss, val_bleu = evaluate(model, valid_loader, tgt_tok, model_type, cfg.decode, cfg.beam_size)
        rec = {
            "epoch": epoch,
            "train_loss": sum(losses) / max(1, len(losses)),
            "val_loss": val_loss,
            "val_bleu": val_bleu,
            "lr": opt.param_groups[0]["lr"],
        }
        log["epochs"].append(rec)

        ckpt = Path(cfg.save_dir) / f"epoch{epoch}.pt"
        torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, ckpt)

        if val_bleu > best_bleu:
            best_bleu = val_bleu
            best_path = Path(cfg.save_dir) / "best.pt"
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, best_path)
            log["best_bleu"] = best_bleu
            log["best_path"] = str(best_path)

        with open(Path(cfg.save_dir) / "train_log.json", "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)

    return log

