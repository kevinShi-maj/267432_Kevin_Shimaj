"""Part 1.A decoder with two heads for joint intent and slot prediction.

The dropout layers inside the 1.A blocks are removed. The only one left is before
the two heads, and the final model turns it off (p = 0) because p = 0.1 lowered dev
Slot F1 (see main.py).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Masked multi-head self-attention. Same as Part 1.A, without dropout."""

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
        """Map (B, L, d_model) to (B, L, d_model); mask broadcasts to (B, 1, L, L)."""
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
        """Run one block on (B, L, d_model) with the given attention mask."""
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class GPT2(nn.Module):
    """Decoder-only backbone of Part 1.A, with the LM head replaced by two heads.

    slot_out labels every position. intent_out reads only the cls token, which is
    appended at the end of the utterance as in the lab. Under the causal mask a
    position sees only itself and what comes before it, so the last one is the only
    one that has seen the whole sentence. At the start, where BERT puts it, cls would
    see only itself.

    Own addition: causal=False lets every word attend to the whole sentence, to
    measure how much the missing right context costs on slot filling. It did not
    help: mean dev Slot F1 fell by 0.017 (see main.py).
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
        causal=True,
    ):
        super().__init__()
        self.pos_emb_size = pos_emb_size
        self.causal = causal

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

        if self.causal:
            mask = self.mask[:, :, :L, :L]
        else:
            # (B, 1, 1, L), 1 = real token. The padding must be masked here: the
            # causal mask already hides it, since it is always on the right
            mask = (pos < seq_lens.unsqueeze(1)).unsqueeze(1).unsqueeze(1)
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


class UncertaintyWeighting(nn.Module):
    """Learned task weights for the joint loss (Kendall et al., CVPR 2018).

    For each task k a log-variance s_k = log(sigma_k^2) is learned and
        loss = sum_k exp(-s_k) * L_k + 0.5 * s_k
    (classification form: L_k / sigma_k^2 + log sigma_k). The 0.5 * s_k term
    stops the trivial solution s_k -> inf. With s_k = 0 at init the loss is
    exactly L_intent + L_slot, so training starts from the plain-sum baseline.

    Not used in the final model. For a fixed L_k the best weight exp(-s_k) is
    1 / (2 * L_k). Both training losses fell below 0.1, so both weights grew and
    their ratio stayed near 1: the method scaled the loss and did not balance the
    tasks.
    """

    def __init__(self, n_tasks=2):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses):
        """Combine a list of n_tasks scalar losses into one weighted scalar."""
        losses = torch.stack(losses)
        return (torch.exp(-self.log_vars) * losses + 0.5 * self.log_vars).sum()

    def task_weights(self):
        """Current weights exp(-s_k), in the order the losses are passed."""
        return torch.exp(-self.log_vars).tolist()
