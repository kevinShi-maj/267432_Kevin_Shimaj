"""Part 1.B: fine-tune pre-trained GPT2 on Penn TreeBank with hand-written LoRA.

LoRA on Q, K, V of every attention block, everything else frozen.
Final config: rank 32, alpha 8 (scaling 0.25), AdamW lr 2e-3, single seed 42.
"""

from functions import param_stats, freeze_non_lora, train_loop, eval_loop
from model import GPT2_LoRA
from utils import read_file, get_dataloaders

import math
import copy
import os
import random

import numpy as np
import torch
import torch.optim as optim
from transformers import AutoTokenizer
from tqdm import tqdm


if __name__ == "__main__":
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Search on dev PPL, seed 42 (report, Table 2). The learning rate came first, at
    # rank 8 and alpha 8: 5e-4, 1e-3 and 2e-3 reached 23.36, 22.83 and 22.75. At that
    # rank only 0.35% of the weights are trained, which leaves room for a larger step.
    # The last gain (0.08, one seed) is practically a tie between 1e-3 and 2e-3.
    # The rank came next, with alpha fixed at 8 (see LoRALinear for the reason): 8, 16
    # and 32 reached 22.75, 21.67 and 20.79, so each doubling helped a bit less.
    RANK = 32
    ALPHA = 8
    lr = 2e-3
    train_batch, eval_batch = 16, 16

    train_raw = read_file("dataset/PennTreeBank/ptb.train.txt")
    dev_raw   = read_file("dataset/PennTreeBank/ptb.valid.txt")
    test_raw  = read_file("dataset/PennTreeBank/ptb.test.txt")

    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    # GPT2 ships no pad token; aliasing it to eos lets the batch be padded, and the
    # same id is then masked out with -100 in the collate function.
    tokenizer.pad_token = tokenizer.eos_token

    train_loader, dev_loader, test_loader = get_dataloaders(
        train_raw, dev_raw, test_raw, tokenizer, DEVICE, train_batch, eval_batch
    )

    model = GPT2_LoRA.from_pretrained("openai-community/gpt2", rank=RANK, alpha=ALPHA).to(DEVICE)
    freeze_non_lora(model)

    print(f"\n=== LoRA config: rank={RANK}, alpha={ALPHA}, scaling={ALPHA / RANK:g}, lr={lr} ===")
    param_stats(model)

    # The two invariants that make LoRA fail silently rather than crash: a wrong
    # number of trainable adapters (freezing or optimizer misconfigured), and a
    # non-zero B, which would mean training does not start at the pre-trained weights.
    expected = model.config.n_layer * 6 * RANK * model.config.n_embd
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == expected, f"trainable {trainable} != expected {expected} (n_layer*6*rank*d_model)"
    for name, p in model.named_parameters():
        if "lora_B" in name:
            assert torch.count_nonzero(p).item() == 0, f"{name} is not zero-initialised — ΔW != 0 at start!"
    print("check OK: all lora_B zero-initialised (ΔW = 0 at step 0)\n")

    # Epoch 0 (report row B0): with B = 0 this is the zero-shot PPL of pre-trained
    # GPT2 on PTB. Printed only; it uses no random numbers, so training is unchanged.
    ppl_dev_0, _ = eval_loop(dev_loader, model)
    ppl_test_0, _ = eval_loop(test_loader, model)
    print(f"epoch 0 (pre-trained GPT2, no LoRA update): dev PPL {ppl_dev_0:.2f} | test PPL {ppl_test_0:.2f}\n")

    # only the trainable LoRA parameters are passed to the optimizer
    optimizer = optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)

    # Early stopping on dev PPL with patience 3, as in the lab. The cap is 20 epochs
    # instead of the lab's 100 because of limited GPU resources. The final run reached
    # it with its best score at epoch 20, so it had not fully converged and more epochs
    # might lower the PPL further.
    n_epochs = 20
    patience = 3
    best_ppl = math.inf
    best_model = None
    best_epoch = 0
    pbar = tqdm(range(n_epochs))

    for epoch in pbar:
        train_loop(train_loader, optimizer, model)
        ppl_dev, _ = eval_loop(dev_loader, model)
        pbar.set_description("Dev PPL: %f" % ppl_dev)
        # keep the full dev curve in the log
        tqdm.write(f"epoch {epoch + 1}: dev PPL {ppl_dev:.2f}")

        if ppl_dev < best_ppl:
            best_ppl = ppl_dev
            best_model = copy.deepcopy(model).to("cpu")
            best_epoch = epoch + 1
            patience = 3
        else:
            patience -= 1
        if patience <= 0:
            break

    os.makedirs("bin", exist_ok=True)
    torch.save(best_model.state_dict(), "bin/best_model.pt")
    print(f"Epochs run: {epoch + 1} (best at epoch {best_epoch})")
    print("Best dev PPL:", best_ppl)

    best_model.to(DEVICE)
    final_ppl, _ = eval_loop(test_loader, best_model)
    print("Test PPL:", final_ppl)
    # 29.87 = test PPL of the final 1.A model (run #23)
    print("Target check: PPL < 250 ->", final_ppl < 250, "| PPL < 1.A (29.87) ->", final_ppl < 29.87)
