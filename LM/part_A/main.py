"""Part 1.A: train a GPT2-style LM from scratch on Penn TreeBank, report test PPL.

Final config (report, run #23): d_model 256, 8 heads, 6 layers, ff 1024,
dropout 0.2, weight tying, AdamW lr 2e-3, single seed 42.
"""

from functions import train_loop, eval_loop, init_weights
from model import GPT2
from utils import read_file, get_dataloaders

import math
import copy
import os
import random

import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from transformers import AutoTokenizer
from tqdm import tqdm


if __name__ == "__main__":
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

    train_raw = read_file("dataset/PennTreeBank/ptb.train.txt")
    dev_raw   = read_file("dataset/PennTreeBank/ptb.valid.txt")
    test_raw  = read_file("dataset/PennTreeBank/ptb.test.txt")

    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    # GPT2 ships no pad token; aliasing it to eos lets the batch be padded, and the
    # same id is then given to CrossEntropyLoss as ignore_index.
    tokenizer.pad_token = tokenizer.eos_token

    train_loader, dev_loader, test_loader = get_dataloaders(
        train_raw, dev_raw, test_raw, tokenizer, DEVICE
    )

    vocab_len = len(tokenizer)
    # Search on dev PPL, one change per run, kept only if it helped (report, Table 1).
    # Sizes: d_model stops at 256 because 384 was slightly worse (45.73 against 45.53).
    # Going from 1 to 8 heads and from 1 to 6 layers kept helping, each layer less than
    # the one before. ff_dim is 4 * d_model as in Vaswani et al. (2017): with the lab
    # value of 20 every block squeezed 256 dimensions into 20, and widening it gained
    # 3.43 PPL.
    # Learning rate: 1e-3 was best on the tiny model, so it was swept again at the final
    # size, where 5e-4, 1e-3 and 2e-3 reached 39.12, 37.39 and 37.09. This model
    # overfits PTB quickly, and the noisier updates of a larger rate slow that down.
    lr = 2e-3
    model = GPT2(
        vocab_len,
        pos_emb_size=1024,
        d_model=256,
        n_heads=8,
        num_layers=6,
        ff_dim=1024,
        dropout=0.2,
    ).to(DEVICE)
    model.apply(init_weights)
    # With tying, init_weights also sets the shared matrix to U(-0.01, 0.01), and
    # near-zero embeddings stall training (run #19). Re-init it, and the positional
    # embeddings with it, at the GPT-2 scale N(0, 0.02): a pos_embed left at the
    # N(0, 1) default would drown the token signal in the sum (run #20).
    # Tying is slow to train: 55 epochs, against 22 for the untied run #18. It is kept
    # because with the same seed it reaches 33.25 dev PPL against 34.21 without tying
    # (runs #23 and #24). That gain of 0.96 is larger than the 0.42 between two seeds of
    # the untied model, but each side of the comparison is a single seed.
    nn.init.normal_(model.token_embed.weight, 0.0, 0.02)
    nn.init.normal_(model.pos_embed.weight, 0.0, 0.02)
    # the re-inits are in place, so the tie must survive them
    assert model.lm_head.weight is model.token_embed.weight, "weight tying broken"

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion_train = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    criterion_eval  = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    # early stopping on dev PPL, patience 3 (lab scheme); the reported number is
    # the test PPL of the best-dev model
    n_epochs = 100
    patience = 3
    best_ppl = math.inf
    best_model = None
    pbar = tqdm(range(n_epochs))

    for epoch in pbar:
        loss = train_loop(train_loader, optimizer, criterion_train, model)
        ppl_dev, _ = eval_loop(dev_loader, criterion_eval, model)
        pbar.set_description("PPL: %f" % ppl_dev)

        if ppl_dev < best_ppl:
            best_ppl = ppl_dev
            best_model = copy.deepcopy(model).to("cpu")
            patience = 3
        else:
            patience -= 1

        if patience <= 0:
            break

    os.makedirs("bin", exist_ok=True)
    torch.save(best_model.state_dict(), "bin/best_model.pt")
    print("Best dev PPL:", best_ppl)

    best_model.to(DEVICE)
    final_ppl, _ = eval_loop(test_loader, criterion_eval, best_model)
    print("Test PPL:", final_ppl)
