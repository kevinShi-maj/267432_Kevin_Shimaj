"""Penn TreeBank pipeline for Part 1.B.

Same as 1.A except collate_fn, adapted to GPT2LMHeadModel.
"""

import torch.utils.data as data
from torch.utils.data import DataLoader
from functools import partial


def read_file(path, eos_token="<eos>"):
    """Read one sentence per line and append the "<eos>" marker."""
    output = []
    with open(path, "r") as f:
        for line in f.readlines():
            output.append(line.strip() + " " + eos_token)
    return output


class PennTreeBank(data.Dataset):
    """Dataset of raw sentence strings; tokenization happens in collate_fn."""

    def __init__(self, corpus):
        self.sents = [sent for sent in corpus]

    def __len__(self):
        return len(self.sents)

    def __getitem__(self, idx):
        """Return the raw sentence string."""
        return self.sents[idx]


def collate_fn(batch, tokenizer, device):
    """Tokenize a batch for GPT2LMHeadModel.

    Returns input_ids, attention_mask (1 = real token, 0 = pad), labels =
    input_ids with pad set to -100 (HF ignore index) and n_tokens.
    Own change vs 1.A.
    """
    tokenized = tokenizer(batch, padding=True, return_tensors="pt")
    input_ids = tokenized.input_ids.to(device)
    attention_mask = tokenized.attention_mask.to(device)

    # no manual shift: GPT2LMHeadModel compares logits[:, :-1] with labels[:, 1:]
    # itself, so labels are an unshifted copy of the input
    labels = input_ids.clone()
    labels[labels == tokenizer.pad_token_id] = -100

    # positions the HF loss is averaged over, used to token-weight PPL as in 1.A
    n_tokens = (labels[:, 1:] != -100).sum()
    return input_ids, attention_mask, labels, n_tokens


def get_dataloaders(train_raw, dev_raw, test_raw, tokenizer, device, train_batch=16, eval_batch=16):
    """Build train/dev/test DataLoaders; only train is shuffled."""
    train_dataset = PennTreeBank(train_raw)
    dev_dataset = PennTreeBank(dev_raw)
    test_dataset = PennTreeBank(test_raw)

    cf = partial(collate_fn, tokenizer=tokenizer, device=device)
    train_loader = DataLoader(train_dataset, batch_size=train_batch, collate_fn=cf, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=eval_batch, collate_fn=cf)
    test_loader = DataLoader(test_dataset, batch_size=eval_batch, collate_fn=cf)
    return train_loader, dev_loader, test_loader
