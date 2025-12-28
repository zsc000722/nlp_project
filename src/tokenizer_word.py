import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import jieba

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

_EN_REGEX = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\w\s]", re.UNICODE)

@dataclass
class WordTokenizer:
    vocab: Dict[str, int]
    ivocab: List[str]
    lang: str = "zh"  # "zh" or "en"

    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    @property
    def vocab_size(self) -> int:
        return len(self.ivocab)

    def __len__(self) -> int:
        return len(self.ivocab)

    def tokenize(self, text: str) -> List[str]:
        text = text.replace("\n", " ").strip()
        if self.lang == "zh":
            # jieba: 返回词级切分
            return [t for t in jieba.lcut(text) if t.strip()]
        else:
            # regex: 英文单词/缩写、数字、小数、以及单独的标点符号
            return _EN_REGEX.findall(text)

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        add_bos_eos: bool = False,
        max_len: Optional[int] = None,
    ) -> List[int]:
        """
        兼容两种调用方式：
        1) encode(text, add_bos_eos=True)        # 原工程
        2) encode(text, add_bos=True, add_eos=True)
        """
        if add_bos_eos:
            add_bos = True
            add_eos = True

        toks = self.tokenize(text)
        ids = [self.vocab.get(t, self.unk_id) for t in toks]

        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]

        if max_len is not None:
            ids = ids[:max_len]
            if add_eos and ids and ids[-1] != self.eos_id:
                ids[-1] = self.eos_id

        return ids

    def decode(self, ids: List[int]) -> str:
        toks = []
        for i in ids:
            if i in (self.pad_id, self.bos_id):
                continue
            if i == self.eos_id:
                break
            if 0 <= i < len(self.ivocab):
                toks.append(self.ivocab[i])
            else:
                toks.append("<unk>")

        if self.lang == "zh":
            # 中文不加空格
            return "".join(toks)

        # 英文：空格拼接 + 简单去标点前空格
        s = " ".join(toks)
        s = re.sub(r"\s+([.,!?;:])", r"\1", s)      # 标点前去空格
        s = re.sub(r"\(\s+", "(", s)               # 左括号后去空格
        s = re.sub(r"\s+\)", ")", s)               # 右括号前去空格
        s = re.sub(r"\s+'", "'", s)                # 缩写 ' 前去空格
        return s

    def save(self, path: str):
        obj = {"vocab": self.vocab, "lang": self.lang}
        Path(path).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def load(path: str):
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = obj["vocab"]
        size = max(vocab.values()) + 1 if vocab else 0
        ivocab = [""] * size
        for tok, idx in vocab.items():
            ivocab[idx] = tok
        return WordTokenizer(vocab=vocab, ivocab=ivocab, lang=obj.get("lang", "zh"))
