# NLU 2026 course project

Kevin Shimaj, 267432. To run a part, go into its folder and run `python main.py`. The code needs `transformers==4.38.0`, the version used in the labs: part 1.B copies the attention code of that release, so newer versions can break it. The results, and why I made each choice, are in `LM/report/report_LM.pdf` and `NLU/report/report_NLU.pdf`. Everything starts from the code of labs 4 and 5, so below I only list what I changed or added.

## Code from others

From lab 4 I kept the PTB loading, the 1.A model with its collate function and loops, `init_weights`, `param_stats`, and the empty shells of `CustomGPT2Attention` and `GPT2_LoRA`. The lab also gives `CustomGPT2Attention.forward`, which is `GPT2Attention.forward` copied from transformers v4.38.0. The only thing I changed in it is the three LoRA terms added to Q, K and V after the `c_attn` split.

From lab 5 I kept `create_dev_set`, `Lang`, `IntentsAndSlots`, the 2.A collate function, the evaluation code and `conll.py`.

## Part 1.A: GPT-2 from scratch

I added dropout in the four places the lab lists, and one more after the GELU. The lab learning rate of 0.1 does not work with AdamW: the model stalls at 95 validation PPL. I swept the rate on the tiny model, then again on the final one, where 2e-3 was best.

Weight tying is in the final model. The lab init puts the shared matrix close to zero, so I re-initialise the token and positional embeddings from N(0, 0.02) in `main.py`. Training is much slower at equal epochs, and my first tying runs were stopped by hand before convergence. Run to early stopping, it needs 55 epochs and reaches 33.25 validation PPL (29.87 test). To compare fairly I re-ran the untied model with the same seed: 34.21 validation PPL. Tying wins by 0.96, more than the 0.42 gap between two seeds of the untied model, so I kept it. Each side is one seed.

## Part 1.B: LoRA

I wrote `LoRALinear`, the adapters inside `CustomGPT2Attention`, the loop in `GPT2_LoRA` that swaps each attention block, and `freeze_non_lora`.

I also found a bug in the setup. `from_pretrained` re-initialises every weight that is missing from the checkpoint, and that includes all the adapters, so B was no longer zero at the start. I override `_init_weights` to set B back to zero, and `main.py` checks two things before training: B is zero, and the number of trainable weights is `n_layer * 6 * rank * d_model`.

The collate function passes the attention mask and counts exactly the tokens the HF loss averages over, so PPL is weighted by tokens the same way as in 1.A.

Rank 16 with α = 16 was unstable. Hu et al. (2022) keep α fixed and change only the rank, so I did the same with α = 8: rank 8, 16 and 32 reached 22.75, 21.67 and 20.79 validation PPL. The final model uses rank 32 and α = 8 (18.96 test PPL).

## Part 2.A: intent and slots from scratch

As in the lab, the cls token goes at the end of the utterance. Under the causal mask, that is the only position that has seen the whole sentence.

Early stopping needed a fix. With the lab patience of 3, every run stopped in the first epochs, while the model was still tagging every word as O and slot F1 was 0. Now epochs with F1 = 0 don't count, and the patience is 10, because an ATIS epoch is only 35 updates.

Dropout before the two heads lowered dev slot F1 from 0.949 to 0.938, so the final model has none.

Lab 5 asks if the model should be autoregressive. To check, I removed the causal mask, so that every word sees the whole sentence and only the padding is hidden. It got worse: on the same 5 seeds, dev slot F1 went from 0.939 to 0.922 and test slot F1 from 0.880 to 0.863. I kept the mask. The hyperparameters are the ones I had picked for the causal model, and I did not tune them again. To run this version, set `causal` to False in `NLU/part_A/main.py`.

## Joint loss (2.A)

The final model uses the lab loss, `L_intent + L_slot`. I also tried learning the task weights, following Kendall et al. (CVPR 2018):

`L = sum_k exp(-s_k) * L_k + 0.5 * s_k`

Each task gets a trainable `s_k`. It starts at 0, so the first step is the plain sum, and it has no weight decay. On the same 5 seeds, dev slot F1 went up by 0.002 and test slot F1 by 0.010 (0.880 to 0.890, paired t-test p = 0.06). That is within seed noise, so I kept the sum. The two weights also grew together, with a ratio close to 1, so in practice the method scaled the whole loss and did not consistently favour one task.

The code is still in the repo: `UncertaintyWeighting` in `NLU/part_A/model.py`, turned on by `use_uncertainty_weighting` in `NLU/part_A/main.py`. In this version it is set to False.

## Part 2.B: BERT and GPT-2 fine-tuning

A word has one slot label but can become several subtokens. In `collate_fn` I use the tokenizer's `word_ids()` to map subtokens to words, put the label on the first subtoken of each word, and give every other position -100 (Chen et al., 2019). At evaluation the predictions go back to words for conll.

BERT reads the intent from [CLS] at position 0. GPT-2 reads it from the last real token, which I find with the attention mask; it also pads with eos and needs `add_prefix_space=True` to accept words that are already split.

Label ids depend on the order of a Python `set()`, which changes from one process to the next. That's why 2.A and 2.B save the vocabularies together with the weights in `bin/`, with the following checkpoint formats:
- `LM/part_A/bin/best_model.pt` and `LM/part_B/bin/best_model.pt`: plain PyTorch `state_dict()`.
- `NLU/part_A/bin/best_model.pt`: dict `{"model", "w2id", "slot2id", "intent2id"}` (`"model"` holds the `state_dict()`).
- `NLU/part_B/bin/best_model_{bert,gpt2}.pt`: dict `{"model", "slot2id", "intent2id", "model_name"}`.
