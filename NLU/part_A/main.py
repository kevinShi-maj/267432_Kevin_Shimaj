"""Part 2.A: train the decoder from scratch on ATIS for joint intent and slots.

Reports test Slot F1 (conll) and Intent Accuracy as mean +- std over 5 seeds.
Final config: d_model 128, 1 head, 1 layer, ff 512, no dropout, AdamW lr 2e-3.
"""

from functions import train_loop, eval_loop, init_weights
from model import GPT2, UncertaintyWeighting
from utils import PAD_TOKEN, load_data, create_dev_set, Lang, get_dataloaders

import os
import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


if __name__ == "__main__":
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Search on dev Slot F1, one change per run (report, Table 1). On this small corpus
    # almost every larger model was rejected: d_model 256, 4 heads and 2 layers all
    # scored below 128/1/1. lr 5e-3 was best on the tiny model but can be too large for
    # bigger ones, so a step that got worse with an unstable curve had one more run at
    # 2e-3. This changed the decision only for ff_dim 512: 0.941 at 5e-3, 0.949 at 2e-3,
    # against 0.945 with ff_dim 20. The margins are about as large as seed variation.
    lr = 2e-3
    d_model = 128
    n_heads = 1
    num_layers = 1
    ff_dim = 512
    # p = 0.1 before the two heads lowered dev Slot F1 from 0.949 to 0.938. Without it
    # dev F1 grew and then stayed flat, with no sign of overfitting to correct.
    dropout = 0.0
    # Joint loss. False = plain sum L_intent + L_slot, as in the lab (final config).
    # True = learned task weights of Kendall et al. (CVPR 2018), tried and reverted:
    # +0.002 mean dev Slot F1 over 5 seeds, inside seed noise. The two weights grew
    # together with a ratio near 1, so they scaled the whole loss without balancing
    # the tasks.
    use_uncertainty_weighting = False
    # Extra experiment (lab 05: "Should our model be autoregressive?").
    # True = GPT2 causal mask (final config); False = each word sees the whole sentence.
    # Removing the mask lowered mean dev Slot F1 from 0.939 to 0.922, and it was worse
    # on all 5 seeds. The hyperparameters were not tuned again for that version.
    causal = True

    # final 5-run protocol on the best config
    seeds = [0, 1, 2, 3, 4]

    n_epochs = 200
    # The lab patience of 3 stopped every run after 4 to 6 epochs, while the model still
    # tagged almost every word as O and Slot F1 was at or near 0. An ATIS epoch is only
    # about 35 updates, against over 5,000 in 1.A. A run without early stopping went up
    # to 10 epochs without improving and then kept climbing, so patience is 10. Epochs
    # with F1 = 0 do not count (see the loop below).
    patience_max = 10

    tmp_train_raw = load_data(os.path.join("dataset", "ATIS", "train.json"))
    test_raw = load_data(os.path.join("dataset", "ATIS", "test.json"))
    train_raw, dev_raw = create_dev_set(tmp_train_raw)

    # words from train only (test unknowns become 'unk');
    # slot/intent labels from the whole corpus (no unk wanted on labels)
    words = sum([x['utterance'].split() for x in train_raw], [])
    corpus = train_raw + dev_raw + test_raw
    slots = set(sum([line['slots'].split() for line in corpus], []))
    intents = set([line['intent'] for line in corpus])
    lang = Lang(words, intents, slots, cutoff=0)

    train_loader, dev_loader, test_loader = get_dataloaders(
        train_raw, dev_raw, test_raw, lang, DEVICE
    )

    vocab_len = len(lang.word2id)
    slots_len = len(lang.id2slot)  # pad and cls share the same id
    n_intents = len(lang.intent2id)

    slot_f1s, intent_accs = [], []
    best_task_weights = []  # (w_intent, w_slot) at the best dev epoch of each seed
    best_dev_f1_overall = 0
    for seed in seeds:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

        model = GPT2(
            vocab_len,
            slots_len,
            n_intents,
            pos_emb_size=1024,
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_layers,
            ff_dim=ff_dim,
            dropout=dropout,
            causal=causal,
        ).to(DEVICE)
        model.apply(init_weights)

        if use_uncertainty_weighting:
            # created after the model: zero init, so it does not consume RNG and
            # every seed starts from the same weights as the baseline
            loss_weighting = UncertaintyWeighting(n_tasks=2).to(DEVICE)
            # no weight decay on s_k: decay would pull the weights back to the plain sum
            optimizer = optim.AdamW([
                {"params": model.parameters()},
                {"params": loss_weighting.parameters(), "weight_decay": 0.0},
            ], lr=lr)
        else:
            loss_weighting = None
            optimizer = optim.AdamW(model.parameters(), lr=lr)
        criterion_slots = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)  # skips pad AND cls positions
        criterion_intents = nn.CrossEntropyLoss()

        patience = patience_max
        best_f1 = 0
        best_model = None
        epochs_run = 0
        f1_history = []
        weight_history = []  # exp(-s_k) after each epoch, [w_intent, w_slot]
        best_weights = None
        pbar = tqdm(range(n_epochs))

        for epoch in pbar:
            epochs_run = epoch + 1
            train_loop(train_loader, optimizer, criterion_slots, criterion_intents, model,
                       loss_weighting=loss_weighting)
            if loss_weighting is not None:
                weight_history.append([round(w, 4) for w in loss_weighting.task_weights()])
            results_dev, intent_dev, _ = eval_loop(
                dev_loader, criterion_slots, criterion_intents, model, lang
            )
            f1_dev = results_dev['total']['f']
            f1_history.append(round(f1_dev, 4))
            pbar.set_description(
                "Seed %d | Dev Slot F1: %.4f | Dev Intent Acc: %.4f"
                % (seed, f1_dev, intent_dev['accuracy'])
            )

            # early stopping on dev slot F1 (higher = better)
            if f1_dev > best_f1:
                best_f1 = f1_dev
                best_model = copy.deepcopy(model).to("cpu")
                if loss_weighting is not None:
                    best_weights = weight_history[-1]
                patience = patience_max
            elif f1_dev > 0:
                # F1 = 0 = collapsed all-O phase, the model cannot be judged yet:
                # those epochs do not consume patience
                patience -= 1
            if patience <= 0:
                break

        print("Seed %d — dev Slot F1 per epoch: %s" % (seed, f1_history))
        if loss_weighting is not None:
            print("Seed %d — task weights [intent, slot] per epoch: %s" % (seed, weight_history))
            print("Seed %d — task weights at best dev epoch: intent %.4f | slot %.4f"
                  % (seed, best_weights[0], best_weights[1]))
            best_task_weights.append(best_weights)

        best_model.to(DEVICE)
        results_test, intent_test, _ = eval_loop(
            test_loader, criterion_slots, criterion_intents, best_model, lang
        )
        slot_f1s.append(results_test['total']['f'])
        intent_accs.append(intent_test['accuracy'])
        print(
            "Seed %d — epochs: %d | best dev Slot F1: %.4f | test Slot F1: %.4f | test Intent Acc: %.4f"
            % (seed, epochs_run, best_f1, slot_f1s[-1], intent_accs[-1])
        )

        # keep the weights of the run with the best dev F1
        if best_f1 > best_dev_f1_overall:
            best_dev_f1_overall = best_f1
            os.makedirs("bin", exist_ok=True)
            # label ids come from set() iteration order, which changes between Python
            # processes: the vocabularies are saved with the weights (lab-05, "Saving the model")
            saving_object = {
                "model": best_model.state_dict(),
                "w2id": lang.word2id,
                "slot2id": lang.slot2id,
                "intent2id": lang.intent2id,
            }
            # the extra experiment must not overwrite the weights of the final model
            weights_name = "best_model.pt" if causal else "best_model_noncausal.pt"
            torch.save(saving_object, os.path.join("bin", weights_name))

    slot_f1s = np.asarray(slot_f1s)
    intent_accs = np.asarray(intent_accs)
    print("Test Slot F1:     %.4f +- %.4f" % (slot_f1s.mean(), slot_f1s.std()))
    print("Test Intent Acc:  %.4f +- %.4f" % (intent_accs.mean(), intent_accs.std()))
    if use_uncertainty_weighting:
        best_task_weights = np.asarray(best_task_weights)
        print("Task weight intent exp(-s_int):  %.4f +- %.4f"
              % (best_task_weights[:, 0].mean(), best_task_weights[:, 0].std()))
        print("Task weight slot   exp(-s_slot): %.4f +- %.4f"
              % (best_task_weights[:, 1].mean(), best_task_weights[:, 1].std()))
