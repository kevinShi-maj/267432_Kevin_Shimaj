"""Hand-written LoRA (Hu et al., 2022) on Q, K, V of pre-trained GPT2; no PEFT.

LoRALinear, the attention subclass and GPT2_LoRA are own code;
CustomGPT2Attention.forward is copied from transformers v4.38.0.
"""

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import GPT2LMHeadModel
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention


class LoRALinear(nn.Module):
    """Low-rank adapter for one projection: h = W0 x + (alpha / rank) * B(A(x)).

    LoRA assumes that the update needed to adapt a large model has a low intrinsic
    rank. A maps d_model to rank and B maps it back, so each adapter trains
    2 * rank * d_model weights instead of d_model * d_model.

    alpha / rank sets the size of the update. B(A(x)) sums one term per rank
    dimension, so if alpha / rank stays fixed the update grows with the rank. Moving
    from rank 8, alpha 8 to rank 16, alpha 16 acted like a larger learning rate:
    training became unstable and dev PPL rose from 22.75 to 33.50 (report, Table 2,
    run 4). Following Hu et al., alpha is therefore kept at 8, the first rank tried,
    and only the rank changes: 8, 16 and 32 reach 22.75, 21.67 and 20.79 dev PPL.
    The scaling shrinks as the rank grows, so this sweep changes both together.

    forward returns only the update; CustomGPT2Attention adds the frozen W0 x.

    Own implementation.
    """

    def __init__(self, d_model: int, rank: int, alpha: int):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.lora_A = nn.Linear(d_model, rank, bias=False)
        self.lora_B = nn.Linear(rank, d_model, bias=False)
        self.reset_lora_parameters()

    def reset_lora_parameters(self):
        """A ~ N(0, 1), B = 0: the update is zero at step 0 (paper sec. 4.1).

        Training therefore starts exactly at pre-trained GPT2, which scores 247.26 dev
        PPL on PTB (report, Table 2, row 0). A must be non-zero: the gradient of each
        matrix is multiplied by the other one, so with both at zero neither would
        ever move.
        """
        nn.init.normal_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the low-rank update (alpha / rank) * B(A(x)), shape of x."""
        return self.lora_B(self.lora_A(x)) * self.scaling


class CustomGPT2Attention(GPT2Attention):
    """GPT2 self-attention with a separate LoRA adapter on each of Q, K and V.

    GPT2 computes the three projections with a single Conv1D (`c_attn`, d_model to
    3 * d_model), so the adapters cannot wrap them individually. They are instead
    applied to the same input and added to the three slices after the split, which
    is equivalent to adapting Wq, Wk and Wv separately.

    Own code, except forward (see its docstring).
    """

    def __init__(self, config, rank, alpha):
        super().__init__(config)
        d_model = config.hidden_size
        self.lora_q = LoRALinear(d_model, rank, alpha)
        self.lora_k = LoRALinear(d_model, rank, alpha)
        self.lora_v = LoRALinear(d_model, rank, alpha)

    def forward(
        self,
        hidden_states: Optional[Tuple[torch.FloatTensor]],
        layer_past: Optional[Tuple[torch.Tensor]] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor]], ...]:
        """Copied from GPT2Attention.forward, transformers v4.38.0.

        Only change: the three LoRA deltas added to Q, K, V after the c_attn split
        (marked below). The cross-attention branch is untouched (unused by GPT2).
        """
        if encoder_hidden_states is not None:
            if not hasattr(self, "q_attn"):
                raise ValueError(
                    "If class is used as cross attention, the weights `q_attn` have to be defined. "
                    "Please make sure to instantiate class with `GPT2Attention(..., is_cross_attention=True)`."
                )

            query = self.q_attn(hidden_states)
            key, value = self.c_attn(encoder_hidden_states).split(self.split_size, dim=2)
            attention_mask = encoder_attention_mask
        else:
            query, key, value = self.c_attn(hidden_states).split(self.split_size, dim=2)
            # --- LoRA (own addition): add the low-rank deltas to Q, K, V ---
            query = query + self.lora_q(hidden_states)
            key = key + self.lora_k(hidden_states)
            value = value + self.lora_v(hidden_states)

        query = self._split_heads(query, self.num_heads, self.head_dim)
        key = self._split_heads(key, self.num_heads, self.head_dim)
        value = self._split_heads(value, self.num_heads, self.head_dim)

        if layer_past is not None:
            past_key, past_value = layer_past
            key = torch.cat((past_key, key), dim=-2)
            value = torch.cat((past_value, value), dim=-2)

        if use_cache is True:
            present = (key, value)
        else:
            present = None

        if self.reorder_and_upcast_attn:
            attn_output, attn_weights = self._upcast_and_reordered_attn(query, key, value, attention_mask, head_mask)
        else:
            attn_output, attn_weights = self._attn(query, key, value, attention_mask, head_mask)

        attn_output = self._merge_heads(attn_output, self.num_heads, self.head_dim)
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        outputs = (attn_output, present)
        if output_attentions:
            outputs += (attn_weights,)

        return outputs  # a, present, (attentions)


class GPT2_LoRA(GPT2LMHeadModel):
    """Pre-trained GPT2 whose attention blocks are replaced by LoRA-adapted ones.

    Build with `GPT2_LoRA.from_pretrained("openai-community/gpt2", rank=r, alpha=a)`.
    Own code.
    """

    def __init__(self, *model_args, rank, alpha, **model_kwargs):
        super().__init__(*model_args, **model_kwargs)
        self.lora_rank = rank
        self.lora_alpha = alpha
        for block in self.transformer.h:
            new_attn = CustomGPT2Attention(self.config, rank=rank, alpha=alpha)
            # strict=False: the adapters are new, so they have no entry in the old
            # attention state_dict and would otherwise be reported as missing keys.
            new_attn.load_state_dict(block.attn.state_dict(), strict=False)
            block.attn = new_attn

    def _init_weights(self, module):
        """Run the GPT2 init, then restore the LoRA init (A ~ N(0, 1), B = 0).

        Fixes a bug found while setting up this part. The GPT2 checkpoint has no
        adapter weights, so from_pretrained() treats them as missing and calls this
        method on them after __init__. The default GPT2 rule fills every linear layer
        from N(0, 0.02), which made lora_B non-zero: training would have started from
        a randomly perturbed GPT2, with no error raised. main.py asserts that every
        lora_B is zero before training.
        """
        super()._init_weights(module)
        if isinstance(module, LoRALinear):
            module.reset_lora_parameters()
