from __future__ import annotations

from typing import Optional, Literal, List, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------
# Public type aliases
# ----------------------------
NormType = Literal["layernorm", "rmsnorm"]
PosType = Literal["sinusoidal", "learned", "alibi", "relative"]


# ----------------------------
# Normalization
# ----------------------------
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return x * self.weight


def make_norm(norm: NormType, d_model: int) -> nn.Module:
    return nn.LayerNorm(d_model) if norm == "layernorm" else RMSNorm(d_model)


# ----------------------------
# Positional encodings / biases
# ----------------------------
class SinusoidalPositionalEncoding(nn.Module):
    """Add sinusoidal positional encoding in-place: x + pe(pos)."""

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, L, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        return x + self.pe[:, : x.size(1)]


class LearnedPositionalEncoding(nn.Module):
    """Learned absolute position embedding."""

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        self.table = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        return x + self.table(pos)


class AlibiBias(nn.Module):
    """ALiBi attention bias for decoder/encoder self-attn.

    Produces a bias of shape (H, Tq, Tk) that is added to attention logits.
    """

    def __init__(self, n_heads: int):
        super().__init__()
        self.register_buffer("slopes", self._get_slopes(n_heads), persistent=False)  # (H,)

    @staticmethod
    def _get_slopes(n: int) -> torch.Tensor:
        # From the ALiBi paper implementation notes.
        def get_pow2_slopes(n_: int) -> torch.Tensor:
            start = 2 ** (-2 ** -(math.log2(n_) - 3))
            ratio = start
            return torch.tensor([start * ratio ** i for i in range(n_)])

        if math.log2(n).is_integer():
            return get_pow2_slopes(n)
        closest = 2 ** math.floor(math.log2(n))
        return torch.cat([get_pow2_slopes(closest), get_pow2_slopes(2 * closest)[0::2][: n - closest]])

    def forward(self, Tq: int, Tk: int, device: torch.device) -> torch.Tensor:
        # bias_{i,j} = -|i-j| * slope_h
        i = torch.arange(Tq, device=device).unsqueeze(-1)
        j = torch.arange(Tk, device=device).unsqueeze(0)
        dist = (j - i).abs().float()  # (Tq, Tk)
        return -dist.unsqueeze(0) * self.slopes.to(device).unsqueeze(-1).unsqueeze(-1)  # (H,Tq,Tk)


class RelativePositionBias(nn.Module):
    """T5-style relative position bias (bucketed)."""

    def __init__(self, n_heads: int, num_buckets: int = 32, max_distance: int = 128):
        super().__init__()
        self.n_heads = n_heads
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.emb = nn.Embedding(num_buckets, n_heads)

    def _relative_position_bucket(self, rel_pos: torch.Tensor) -> torch.Tensor:
        # rel_pos: (Tq,Tk), positive means key is to the right of query.
        num_buckets = self.num_buckets
        max_distance = self.max_distance

        ret = 0
        n = -rel_pos
        # n < 0 => key is ahead (to the right). We bucket separately by sign.
        half = num_buckets // 2
        ret += (n < 0).long() * half
        n = n.abs()

        # now n >= 0
        max_exact = half // 2
        is_small = n < max_exact
        val_if_large = max_exact + (
            (torch.log(n.float() / max_exact + 1e-6) / math.log(max_distance / max_exact))
            * (half - max_exact)
        ).long()
        val_if_large = torch.clamp(val_if_large, max=half - 1)
        ret += torch.where(is_small, n, val_if_large)
        return ret

    def forward(self, Tq: int, Tk: int, device: torch.device) -> torch.Tensor:
        i = torch.arange(Tq, device=device).unsqueeze(-1)
        j = torch.arange(Tk, device=device).unsqueeze(0)
        rel = j - i  # (Tq,Tk)
        buckets = self._relative_position_bucket(rel)
        bias = self.emb(buckets)  # (Tq,Tk,H)
        return bias.permute(2, 0, 1).contiguous()  # (H,Tq,Tk)


# ----------------------------
# Core layers
# ----------------------------
class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        rel_bias: Optional[RelativePositionBias] = None,
        alibi: Optional[AlibiBias] = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.rel_bias = rel_bias
        self.alibi = alibi

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Scaled dot-product attention.

        q: (B, Tq, D), k/v: (B, Tk, D)
        attn_mask:
          - padding mask for keys: (B, 1, 1, Tk) with True for keep
          - plus optional causal mask: (1, 1, Tq, Tk)
        """
        B, Tq, _ = q.shape
        Tk = k.size(1)

        qh = self.Wq(q).view(B, Tq, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,Tq,Dh)
        kh = self.Wk(k).view(B, Tk, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,Tk,Dh)
        vh = self.Wv(v).view(B, Tk, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,Tk,Dh)

        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B,H,Tq,Tk)

        if self.rel_bias is not None:
            scores = scores + self.rel_bias(Tq, Tk, device=q.device).unsqueeze(0)  # (1,H,Tq,Tk)

        if self.alibi is not None:
            scores = scores + self.alibi(Tq, Tk, device=q.device).unsqueeze(0)  # (1,H,Tq,Tk)

        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, vh)  # (B,H,Tq,Dh)
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.d_model)
        return self.Wo(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        norm: NormType,
        rel_bias: Optional[RelativePositionBias],
        alibi: Optional[AlibiBias],
    ):
        super().__init__()
        self.norm1 = make_norm(norm, d_model)
        self.norm2 = make_norm(norm, d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, rel_bias=rel_bias, alibi=alibi)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, src_keep: torch.Tensor) -> torch.Tensor:
        # src_keep: (B, S) True=keep
        attn_mask = src_keep[:, None, None, :]  # (B,1,1,S)
        x = x + self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), attn_mask=attn_mask)
        x = x + self.ff(self.norm2(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        norm: NormType,
        rel_bias_self: Optional[RelativePositionBias],
        rel_bias_cross: Optional[RelativePositionBias],
        alibi_self: Optional[AlibiBias],
    ):
        super().__init__()
        self.norm1 = make_norm(norm, d_model)
        self.norm2 = make_norm(norm, d_model)
        self.norm3 = make_norm(norm, d_model)

        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, rel_bias=rel_bias_self, alibi=alibi_self)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, rel_bias=rel_bias_cross, alibi=None)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, tgt_keep: torch.Tensor, memory: torch.Tensor, src_keep: torch.Tensor) -> torch.Tensor:
        # masks
        B, T = tgt_keep.shape
        S = src_keep.size(1)
        pad_mask = tgt_keep[:, None, None, :]  # (B,1,1,T) keys keep
        causal = torch.ones(T, T, device=x.device, dtype=torch.bool).tril().view(1, 1, T, T)  # (1,1,T,T)
        self_mask = pad_mask & causal  # (B,1,T,T)

        x = x + self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), attn_mask=self_mask)

        cross_mask = src_keep[:, None, None, :]  # (B,1,1,S)
        x = x + self.cross_attn(self.norm2(x), memory, memory, attn_mask=cross_mask)

        x = x + self.ff(self.norm3(x))
        return x


# ----------------------------
# Full NMT model (batch API)
# ----------------------------
class TransformerNMT(nn.Module):
    """A standard Transformer NMT model.

    This file is intentionally self-contained and aims to be *training-safe*:
    - padding masks are boolean keep-masks (True=valid token)
    - decoder self-attention uses a causal mask
    - supports absolute sinusoidal / learned position, ALiBi bias, and T5-style relative bias
    - keeps the original 'models_me' public API:
        * forward(batch_dict) -> logits (B,T-1,V)
        * translate_greedy(...)
        * translate_beam(...)
    """

    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        dim: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        ff: int = 1024,
        dropout: float = 0.1,
        pad_id: int = 0,
        pos: PosType = "sinusoidal",
        norm: NormType = "layernorm",
        max_len: int = 2048,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.dim = dim
        self.pos = pos
        self.norm_type = norm

        self.src_emb = nn.Embedding(src_vocab, dim, padding_idx=pad_id)
        self.tgt_emb = nn.Embedding(tgt_vocab, dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)

        # Positional strategy
        self.pos_enc: Optional[nn.Module] = None
        self.rel_bias_enc: Optional[RelativePositionBias] = None
        self.rel_bias_dec: Optional[RelativePositionBias] = None
        self.rel_bias_cross: Optional[RelativePositionBias] = None
        self.alibi: Optional[AlibiBias] = None

        if pos == "sinusoidal":
            self.pos_enc = SinusoidalPositionalEncoding(dim, max_len=max_len)
        elif pos == "learned":
            self.pos_enc = LearnedPositionalEncoding(dim, max_len=max_len)
        elif pos == "alibi":
            self.pos_enc = None
            self.alibi = AlibiBias(n_heads)
        elif pos == "relative":
            self.pos_enc = None
            self.rel_bias_enc = RelativePositionBias(n_heads)
            self.rel_bias_dec = RelativePositionBias(n_heads)
            self.rel_bias_cross = RelativePositionBias(n_heads)
        else:
            raise ValueError(f"Unknown pos type: {pos}")

        self.enc_layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=dim,
                    n_heads=n_heads,
                    d_ff=ff,
                    dropout=dropout,
                    norm=norm,
                    rel_bias=self.rel_bias_enc,
                    alibi=self.alibi,
                )
                for _ in range(n_layers)
            ]
        )
        self.dec_layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model=dim,
                    n_heads=n_heads,
                    d_ff=ff,
                    dropout=dropout,
                    norm=norm,
                    rel_bias_self=self.rel_bias_dec,
                    rel_bias_cross=self.rel_bias_cross,
                    alibi_self=self.alibi,
                )
                for _ in range(n_layers)
            ]
        )

        self.norm_enc = make_norm(norm, dim)
        self.norm_dec = make_norm(norm, dim)
        self.out = nn.Linear(dim, tgt_vocab, bias=False)

    # ----- core encode/decode -----
    def encode(self, src_ids: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        # src_mask: (B,S) 1=valid,0=pad
        src_keep = src_mask.bool()
        x = self.dropout(self.src_emb(src_ids) * math.sqrt(self.dim))
        if self.pos_enc is not None:
            x = self.pos_enc(x)
        for layer in self.enc_layers:
            x = layer(x, src_keep)
        return self.norm_enc(x)

    def decode(self, tgt_ids: torch.Tensor, tgt_mask: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        # tgt_mask: (B,T) 1=valid,0=pad
        tgt_keep = tgt_mask.bool()
        src_keep = src_mask.bool()
        x = self.dropout(self.tgt_emb(tgt_ids) * math.sqrt(self.dim))
        if self.pos_enc is not None and self.pos != "relative":
            # absolute encodings only; for relative/alibi, bias handles positions
            x = self.pos_enc(x)
        for layer in self.dec_layers:
            x = layer(x, tgt_keep, memory, src_keep)
        return self.norm_dec(x)

    # ----- training forward (expects batch dict) -----
    def forward(self, batch: dict) -> torch.Tensor:
        src_ids, src_mask = batch["src_ids"], batch["src_mask"]
        tgt_ids, tgt_mask = batch["tgt_ids"], batch["tgt_mask"]
        mem = self.encode(src_ids, src_mask)
        dec_in = tgt_ids[:, :-1]
        dec_mask = tgt_mask[:, :-1]
        h = self.decode(dec_in, dec_mask, mem, src_mask)
        return self.out(h)

    # ----- decoding helpers -----
    @torch.no_grad()
    def translate_greedy(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        src_mask: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 128,
    ) -> torch.Tensor:
        mem = self.encode(src_ids, src_mask)
        B = src_ids.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src_ids.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src_ids.device)

        for _ in range(max_len):
            tgt_mask = (ys != self.pad_id).long()
            h = self.decode(ys, tgt_mask, mem, src_mask)
            logits = self.out(h[:, -1])
            next_tok = logits.argmax(dim=-1)

            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished |= next_tok.eq(eos_id)
            if bool(finished.all()):
                break
        return ys[:, 1:]  # strip bos

    @torch.no_grad()
    def translate_beam(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        src_mask: torch.Tensor,
        bos_id: int,
        eos_id: int,
        beam_size: int = 5,
        max_len: int = 128,
        len_penalty: float = 0.6,
    ) -> torch.Tensor:
        """Batch beam search.

        Returns:
            Tensor of shape (B, T_out) where sequences are padded with pad_id.
            (BOS is stripped; EOS is kept if generated).
        """
        device = src_ids.device
        mem_all = self.encode(src_ids, src_mask)
        B = src_ids.size(0)

        def gnmt_lp(L: int, alpha: float) -> float:
            return ((5.0 + L) / 6.0) ** alpha

        hyps: List[torch.Tensor] = []
        max_out = 0

        for b in range(B):
            mem = mem_all[b : b + 1]
            sm = src_mask[b : b + 1]

            beams: List[Tuple[List[int], float]] = [([bos_id], 0.0)]
            finished: List[Tuple[List[int], float]] = []

            for _ in range(max_len):
                new_beams: List[Tuple[List[int], float]] = []
                for seq, score in beams:
                    if seq[-1] == eos_id:
                        finished.append((seq, score))
                        continue

                    ys = torch.tensor(seq, device=device).unsqueeze(0)  # (1, t)
                    tm = ys.ne(self.pad_id).long()
                    h = self.decode(ys, tm, mem, sm)
                    logits = self.out(h[:, -1])  # (1,V)
                    logp = F.log_softmax(logits, dim=-1).squeeze(0)

                    topk = torch.topk(logp, beam_size)
                    for tok, lp in zip(topk.indices.tolist(), topk.values.tolist()):
                        new_beams.append((seq + [tok], score + lp))

                if not new_beams:
                    break

                new_beams.sort(key=lambda x: x[1] / gnmt_lp(len(x[0]), len_penalty), reverse=True)
                beams = new_beams[:beam_size]
                if len(finished) >= beam_size:
                    break

            cand = finished if finished else beams
            cand.sort(key=lambda x: x[1] / gnmt_lp(len(x[0]), len_penalty), reverse=True)
            best = cand[0][0]  # includes BOS

            out = torch.tensor(best[1:], device=device, dtype=torch.long)  # strip BOS
            hyps.append(out)
            max_out = max(max_out, int(out.numel()))

        out_batch = torch.full((B, max_out), self.pad_id, dtype=torch.long, device=device)
        for b, hyp in enumerate(hyps):
            out_batch[b, : hyp.numel()] = hyp
        return out_batch
