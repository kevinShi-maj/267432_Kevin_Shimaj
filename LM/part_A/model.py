"""GPT2-style decoder-only Transformer, trained from scratch (Part 1.A).

Lab 04 architecture. Own change: dropout wired at four points (embeddings,
attention weights, attention output, feed-forward), and weight tying between
the token embedding and the output layer (report, runs #19-24).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Causal multi-head scaled dot-product self-attention.

    Own addition: dropout on the attention weights and on the output projection.
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.h_dim = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        """Apply masked self-attention.

        Args:
            x: (B, L, d_model) input sequence.
            mask: (1, 1, L, L) causal mask, 1 = may attend.

        Returns:
            (B, L, d_model) attention output.
        """
        B, L, d_model = x.size()

        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        q = q.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)

        similarity = q @ k.transpose(-2, -1)
        similarity = similarity * (1 / torch.sqrt(torch.tensor(self.h_dim, dtype=torch.float)))
        # causal mask: position i attends only to positions j <= i
        similarity = similarity.masked_fill(mask == 0, float('-inf'))

        attn = self.attn_dropout(F.softmax(similarity, dim=-1))
        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(B, L, d_model)
        y = self.proj_dropout(self.out_proj(y))
        return y


class FeedForward(nn.Module):
    """Position-wise MLP d_model -> hidden_dim -> d_model with GELU.

    Own addition: dropout after GELU and after the output layer.
    """

    def __init__(self, d_model, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """Apply the MLP independently to every position: (B, L, d_model)."""
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm block: x + Attn(LN(x)), then x + FF(LN(x))."""

    def __init__(self, d_model, n_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, ff_dim, dropout)

    def forward(self, x, mask):
        """Run one block on (B, L, d_model) with the given causal mask."""
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class GPT2(nn.Module):
    """Token + learned positional embeddings, N blocks, final LayerNorm, LM head.

    Own additions: dropout on the summed embeddings, and weight tying.
    """

    def __init__(
        self,
        vocab_size,
        pos_emb_size=1024,
        d_model=768,
        n_heads=12,
        num_layers=12,
        ff_dim=3072,
        dropout=0.1,
    ):
        super().__init__()
        self.pos_emb_size = pos_emb_size

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(pos_emb_size, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        # weight tying (Press & Wolf, 2017): the output layer reuses the token
        # embedding matrix, i.e. the same Parameter object (12.9M fewer weights)
        self.lm_head.weight = self.token_embed.weight

        # lower-triangular causal mask, built once and sliced to L in forward
        mask = torch.tril(torch.ones(pos_emb_size, pos_emb_size)).unsqueeze(0).unsqueeze(0)
        self.register_buffer("mask", mask)

    def forward(self, idx):
        """Compute next-token logits.

        Args:
            idx: (B, L) token ids.

        Returns:
            (B, L, vocab_size) logits; position t scores token t+1.
        """
        B, L = idx.shape
        # learned positions: sequences longer than pos_emb_size cannot be encoded
        assert L <= self.pos_emb_size

        pos = torch.arange(L, device=idx.device)
        x = self.emb_dropout(self.token_embed(idx) + self.pos_embed(pos))

        mask = self.mask[:, :, :L, :L]
        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits
