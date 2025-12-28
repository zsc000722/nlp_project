from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from .utils import read_jsonl, detect_keys
from .tokenizer import SpmTokenizer

@dataclass
class Example:
    src_ids: List[int]
    tgt_ids: List[int]

class JsonlParallelDataset(Dataset):
    def __init__(
        self,
        path: str,
        src_tok: SpmTokenizer,
        tgt_tok: SpmTokenizer,
        src_key: Optional[str] = None,
        tgt_key: Optional[str] = None,
        max_len: int = 256,
        max_samples: Optional[int] = None,
    ):
        self.examples: List[Example] = []
        it = read_jsonl(path)
        first = next(it)
        s_key, t_key = detect_keys(first, src_key, tgt_key)

        def add(ex):
            src = ex[s_key]; tgt = ex[t_key]
            if not isinstance(src, str) or not isinstance(tgt, str):
                return
            src_ids = src_tok.encode(src, add_bos_eos=True)
            tgt_ids = tgt_tok.encode(tgt, add_bos_eos=True)
            if len(src_ids) > max_len or len(tgt_ids) > max_len:
                return
            self.examples.append(Example(src_ids, tgt_ids))

        add(first)
        for ex in it:
            add(ex)
            if max_samples is not None and len(self.examples) >= max_samples:
                break

    def __len__(self): return len(self.examples)
    def __getitem__(self, i: int) -> Example: return self.examples[i]

def pad_1d(seqs: List[List[int]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    lens = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    max_len = int(lens.max().item()) if len(seqs) else 0
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out, lens

def collate_fn(batch: List[Example], src_pad: int, tgt_pad: int):
    src = [b.src_ids for b in batch]
    tgt = [b.tgt_ids for b in batch]
    src_ids, src_lens = pad_1d(src, src_pad)
    tgt_ids, tgt_lens = pad_1d(tgt, tgt_pad)
    src_mask = (src_ids != src_pad).long()
    tgt_mask = (tgt_ids != tgt_pad).long()
    return {
        "src_ids": src_ids,
        "src_lens": src_lens,
        "src_mask": src_mask,
        "tgt_ids": tgt_ids,
        "tgt_lens": tgt_lens,
        "tgt_mask": tgt_mask,
    }
# def collate_fn(batch: List[Example], src_pad: int, tgt_pad: int):
#     src = [b.src_ids for b in batch]
#     tgt = [b.tgt_ids for b in batch]
#     src_ids, src_lens = pad_1d(src, src_pad)
#     tgt_ids, tgt_lens = pad_1d(tgt, tgt_pad)

#     # ✅ key_mask: 1 表示 padding（需要被 mask 掉）
#     src_mask = (src_ids == src_pad).long()
#     tgt_mask = (tgt_ids == tgt_pad).long()

#     return {
#         "src_ids": src_ids,
#         "src_lens": src_lens,
#         "src_mask": src_mask,
#         "tgt_ids": tgt_ids,
#         "tgt_lens": tgt_lens,
#         "tgt_mask": tgt_mask,
#     }

