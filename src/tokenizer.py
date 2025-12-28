from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import sentencepiece as spm

SPECIALS = {
    "pad": "<pad>",
    "bos": "<bos>",
    "eos": "<eos>",
    "unk": "<unk>",
}

@dataclass
class SpmTokenizer:
    model_path: str
    sp: spm.SentencePieceProcessor

    @classmethod
    def train(
        cls,
        input_text_paths: List[str],
        model_prefix: str,
        vocab_size: int = 16000,
        character_coverage: float = 0.9995,
        model_type: str = "bpe",
    ) -> Tuple["SpmTokenizer", str]:
        # Train SentencePiece on concatenated raw text files.
        prefix = str(Path(model_prefix))
        args = " ".join([
            f"--input={','.join(map(str, input_text_paths))}",
            f"--model_prefix={prefix}",
            f"--vocab_size={vocab_size}",
            f"--character_coverage={character_coverage}",
            f"--model_type={model_type}",
            "--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3",
            f"--pad_piece={SPECIALS['pad']}",
            f"--unk_piece={SPECIALS['unk']}",
            f"--bos_piece={SPECIALS['bos']}",
            f"--eos_piece={SPECIALS['eos']}",
            "--byte_fallback=1",
        ])
        spm.SentencePieceTrainer.Train(args)
        model_path = prefix + ".model"
        sp = spm.SentencePieceProcessor(model_file=model_path)
        return cls(model_path=model_path, sp=sp), model_path

    def encode(self, text: str, add_bos_eos: bool = True) -> List[int]:
        ids = self.sp.encode(text, out_type=int)
        if add_bos_eos:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    # def decode(self, ids: List[int]) -> str:
    #     ids = [i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
    #     return self.sp.decode(ids)
    def decode(self, ids: List[int]) -> str:
        # ✅ truncate at first <eos>
        if self.eos_id in ids:
            ids = ids[:ids.index(self.eos_id)]
        # remove specials
        ids = [i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
        return self.sp.decode(ids)


    @property
    def pad_id(self) -> int: return 0
    @property
    def unk_id(self) -> int: return 1
    @property
    def bos_id(self) -> int: return 2
    @property
    def eos_id(self) -> int: return 3
    @property
    def vocab_size(self) -> int: return self.sp.get_piece_size()
