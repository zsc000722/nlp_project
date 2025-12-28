from typing import List
import torch
import torch.nn.functional as F
from sacrebleu.metrics import BLEU

_bleu = BLEU(tokenize="13a")

def xent_loss(logits: torch.Tensor, targets: torch.Tensor, pad_id: int) -> torch.Tensor:
    B, T, V = logits.shape
    return F.cross_entropy(logits.reshape(B*T, V), targets.reshape(B*T), ignore_index=pad_id)

def compute_bleu(pred_texts: List[str], ref_texts: List[str]) -> float:
    return float(_bleu.corpus_score(pred_texts, [ref_texts]).score)
