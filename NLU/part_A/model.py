"""Part 1.A decoder with two heads for joint intent and slot prediction.

Internal dropout of 1.A removed; one dropout layer before both heads
(Step 2, final p = 0 because 0.1 hurt).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention. Same as Part 1.A, without dropout."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.h_dim = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask):
        """Map (B, L, d_model) to (B, L, d_model) under the (1, 1, L, L) causal mask."""
        B, L, d_model = x.size()

        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        q = q.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)

        similarity = q @ k.transpose(-2, -1)
        similarity = similarity * (1 / torch.sqrt(torch.tensor(self.h_dim, dtype=torch.float)))
        similarity = similarity.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(similarity, dim=-1)
        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(B, L, d_model)
        y = self.out_proj(y)
        return y


class FeedForward(nn.Module):
    """Position-wise MLP with GELU. Same as Part 1.A, without dropout."""

    def __init__(self, d_model, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x):
        """Apply the MLP independently to every position: (B, L, d_model)."""
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm block, same as Part 1.A without dropout."""

    def __init__(self, d_model, n_heads, ff_dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, ff_dim)

    def forward(self, x, mask):
        """Run one block on (B, L, d_model) with the given causal mask."""
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class GPT2(nn.Module):
    """Decoder-only backbone of Part 1.A, with the LM head replaced by two heads:
    slot_out labels every position, intent_out reads only the cls token appended
    at the end of the utterance (under the causal mask it is the only position
    that has attended to the whole sentence).
    """

    def __init__(
        self,
        vocab_size,
        slots_size,
        n_intents,
        pos_emb_size=1024,
        d_model=768,
        n_heads=12,
        num_layers=12,
        ff_dim=3072,
        dropout=0.0,  # Step 2 knob, applied before both heads; 0.0 = disabled
    ):
        super().__init__()
        self.pos_emb_size = pos_emb_size

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(pos_emb_size, d_model)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_dim)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.slot_out = nn.Linear(d_model, slots_size)
        self.intent_out = nn.Linear(d_model, n_intents)

        mask = torch.tril(torch.ones(pos_emb_size, pos_emb_size)).unsqueeze(0).unsqueeze(0)
        self.register_buffer("mask", mask)

    def forward(self, idx, seq_lens):
        """Predict slots for every position and the intent from cls.

        Args:
            idx: (B, L) word ids, cls last, right-padded.
            seq_lens: (B,) real lengths, cls included.

        Returns:
            slot logits (B, L, slots_size), intent logits (B, n_intents).
        """
        B, L = idx.shape
        assert L <= self.pos_emb_size

        pos = torch.arange(L, device=idx.device)
        x = self.token_embed(idx) + self.pos_embed(pos)

        mask = self.mask[:, :, :L, :L]
        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        # a slot is predicted for cls/pad positions too, but their ground truth
        # is PAD_TOKEN so the loss ignores them
        slots = self.slot_out(self.dropout(x))

        # cls hidden state = last real token of each sequence, before the padding
        cls_tokens = torch.stack([x[i, seq_lens[i] - 1] for i in range(B)])
        intent = self.intent_out(self.dropout(cls_tokens))

        return slots, intent  # (B, L, slots_size), (B, n_intents)
