import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal

Alignment = Literal["dot", "general", "additive"]

class BahdanauAttention(nn.Module):
    def __init__(self, query_dim: int, key_dim: int, attn_dim: int):
        super().__init__()
        self.Wq = nn.Linear(query_dim, attn_dim, bias=False)
        self.Wk = nn.Linear(key_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, query, keys, key_mask):
        q = self.Wq(query).unsqueeze(1)
        k = self.Wk(keys)
        e = self.v(torch.tanh(q + k)).squeeze(-1)
        e = e.masked_fill(key_mask == 0, -1e9)
        a = F.softmax(e, dim=-1)
        ctx = torch.bmm(a.unsqueeze(1), keys).squeeze(1)
        return ctx, a

class LuongAttention(nn.Module):
    def __init__(self, hidden_dim: int, alignment: Literal["dot","general"]):
        super().__init__()
        self.alignment = alignment
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False) if alignment == "general" else None

    def forward(self, query, keys, key_mask):
        keys_ = self.W(keys) if self.W is not None else keys
        e = torch.bmm(keys_, query.unsqueeze(-1)).squeeze(-1)
        e = e.masked_fill(key_mask == 0, -1e9)
        a = F.softmax(e, dim=-1)
        ctx = torch.bmm(a.unsqueeze(1), keys).squeeze(1)
        return ctx, a

class EncoderRNN(nn.Module):
    def __init__(self, vocab: int, emb: int, hid: int, num_layers: int = 2, cell: Literal["gru","lstm"]="gru", dropout: float = 0.1, pad_id: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=pad_id)
        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn_cls(emb, hid, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers>1 else 0.0, bidirectional=False)

    def forward(self, src_ids, src_lens):
        x = self.emb(src_ids)
        packed = nn.utils.rnn.pack_padded_sequence(x, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        return out, h

class DecoderRNN(nn.Module):
    def __init__(self, vocab: int, emb: int, hid: int, num_layers: int = 2, cell: Literal["gru","lstm"]="gru", dropout: float = 0.1, pad_id: int = 0, alignment: Alignment="additive"):
        super().__init__()
        self.vocab = vocab
        self.emb = nn.Embedding(vocab, emb, padding_idx=pad_id)
        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn_cls(emb + hid, hid, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers>1 else 0.0, bidirectional=False)
        if alignment == "additive":
            self.attn = BahdanauAttention(hid, hid, hid)
        elif alignment in ("dot","general"):
            self.attn = LuongAttention(hid, alignment)
        else:
            raise ValueError(alignment)
        self.proj = nn.Linear(hid + hid, vocab)

    def forward_step(self, y_prev, state, enc_out, src_mask):
        y = self.emb(y_prev).unsqueeze(1)
        h_top = state[0][-1] if isinstance(state, tuple) else state[-1]
        ctx, _ = self.attn(h_top, enc_out, src_mask)
        rnn_in = torch.cat([y, ctx.unsqueeze(1)], dim=-1)
        out, new_state = self.rnn(rnn_in, state)
        out = out.squeeze(1)
        logits = self.proj(torch.cat([out, ctx], dim=-1))
        return logits, new_state

class Seq2SeqRNN(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, emb: int=256, hid: int=256, num_layers: int=2, cell: Literal["gru","lstm"]="gru", dropout: float=0.1, pad_id: int=0, alignment: Alignment="additive"):
        super().__init__()
        self.encoder = EncoderRNN(src_vocab, emb, hid, num_layers, cell, dropout, pad_id)
        self.decoder = DecoderRNN(tgt_vocab, emb, hid, num_layers, cell, dropout, pad_id, alignment)
        self.pad_id = pad_id

    def forward(self, batch, teacher_forcing: float = 1.0):
        src_ids, src_lens, src_mask = batch["src_ids"], batch["src_lens"], batch["src_mask"]
        tgt_ids = batch["tgt_ids"]
        B, Tt = tgt_ids.shape
        enc_out, state = self.encoder(src_ids, src_lens)

        logits_all = []
        y_prev = tgt_ids[:, 0]
        for t in range(1, Tt):
            logits, state = self.decoder.forward_step(y_prev, state, enc_out, src_mask)
            logits_all.append(logits.unsqueeze(1))
            use_tf = (torch.rand(B, device=logits.device) < teacher_forcing).long()
            y_prev = use_tf * tgt_ids[:, t] + (1 - use_tf) * torch.argmax(logits, dim=-1)

        return torch.cat(logits_all, dim=1)

    @torch.no_grad()
    def translate_greedy(self, src_ids, src_lens, src_mask, bos_id, eos_id, max_len: int = 128):
        enc_out, state = self.encoder(src_ids, src_lens)
        B = src_ids.size(0)
        y_prev = torch.full((B,), bos_id, dtype=torch.long, device=src_ids.device)
        outs = []
        for _ in range(max_len):
            logits, state = self.decoder.forward_step(y_prev, state, enc_out, src_mask)
            y_prev = torch.argmax(logits, dim=-1)
            outs.append(y_prev)
        return torch.stack(outs, dim=1)

    @torch.no_grad()
    def translate_beam(self, src_ids, src_lens, src_mask, bos_id, eos_id, beam_size: int = 5, max_len: int = 128, len_penalty: float = 0.6):
        device = src_ids.device
        enc_out, enc_state = self.encoder(src_ids, src_lens)
        B = src_ids.size(0)
        results = []
        for b in range(B):
            eo = enc_out[b:b+1]
            sm = src_mask[b:b+1]
            st0 = (enc_state[0][:, b:b+1].contiguous(), enc_state[1][:, b:b+1].contiguous()) if isinstance(enc_state, tuple) else enc_state[:, b:b+1].contiguous()
            beams = [([bos_id], 0.0, st0)]
            finished = []
            for _ in range(max_len):
                new_beams = []
                for seq, score, st in beams:
                    if seq[-1] == eos_id:
                        finished.append((seq, score))
                        continue
                    y_prev = torch.tensor([seq[-1]], device=device)
                    logits, st2 = self.decoder.forward_step(y_prev, st, eo, sm)
                    logp = F.log_softmax(logits, dim=-1).squeeze(0)
                    topk = torch.topk(logp, beam_size)
                    for tok, lp in zip(topk.indices.tolist(), topk.values.tolist()):
                        new_beams.append((seq + [tok], score + lp, st2))
                new_beams.sort(key=lambda x: x[1], reverse=True)
                beams = new_beams[:beam_size]
                if len(finished) >= beam_size:
                    break
            if not finished:
                finished = [(s, sc) for s, sc, _ in beams]
            def ns(seq, sc): return sc / (max(1, len(seq)) ** len_penalty)
            finished.sort(key=lambda x: ns(x[0], x[1]), reverse=True)
            results.append(finished[0][0][1:])
        maxL = max(len(r) for r in results) if results else 0
        out = torch.full((B, maxL), eos_id, dtype=torch.long, device=device)
        for i, r in enumerate(results):
            out[i, :len(r)] = torch.tensor(r, device=device)
        return out
