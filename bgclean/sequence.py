"""S7: the causal sequence baseline Direct-LSTM (method sections 3.5 and 4.6, decision CT10-1).

Network: q(t) (68) -> Linear 68 -> 64 -> unidirectional LSTM (3 layers, hidden size 64, dropout 0.1 between layers,
zero initial state) -> LayerNorm -> Linear 64 -> 1. No positional encoding and no clock; every output depends on the
current and earlier frames only. 104 449 parameters.
Training (all inputs and targets standardised with the pretraining-set mean and SD):
    pretrain   AdamW (lr 1e-3, weight decay 1e-2), batches of 32 trials (zero padded, loss on real frames only),
               MSE, gradient clipping 1.0; after every epoch the MSE on all validation trials; the best weights are
               kept; stop after 25 epochs without an improvement of at least 1e-4, at most 300 epochs
    finetune   from the pretrained weights on the unit's training trials, full batch, AdamW (lr 3e-4, weight decay
               1e-2), gradient clipping 1.0; predictions after 0, 25, 50, 100 and 200 steps
Copied in function from the old repository (a7bbdc8 / eb038bd: analysis/sequence_models.py build_lstm, pad, predict,
masked_mse, pretrain, finetune).
"""

from __future__ import annotations

import numpy as np

FT_CHECKS = (0, 25, 50, 100, 200)
VAL_TRIALS = 8
TRAIN = {'bs': 32, 'max_epochs': 300, 'patience': 25, 'min_delta': 1e-4, 'lr': 1e-3, 'ft_lr': 3e-4,
         'weight_decay': 1e-2, 'clip': 1.0}
N_PARAMS = 104449


def build_lstm(d_in: int = 68, d: int = 64, layers: int = 3, drop: float = 0.1):
    import torch.nn as nn

    class CausalLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(d_in, d)
            self.lstm = nn.LSTM(d, d, num_layers=layers, batch_first=True, dropout=drop)
            self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, 1)

        def stream(self, x, state=None):
            """Run frames on from an (h, c) state (None = zero state); returns the outputs and the new state."""
            h, state = self.lstm(self.inp(x), state)
            return self.out(self.norm(h)).squeeze(-1), state

        def forward(self, x):
            return self.stream(x)[0]

    return CausalLSTM()


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def pad(items: list[tuple], dev):
    """Zero-padded batch X (B, T, d), Y (B, T) and mask M (B, T) of (x, y) pairs (y may be None)."""
    import torch
    T = max(len(x) for x, _ in items)
    X = np.zeros((len(items), T, items[0][0].shape[1]), np.float32)
    Y = np.zeros((len(items), T), np.float32)
    M = np.zeros((len(items), T), np.float32)
    for k, (x, y) in enumerate(items):
        X[k, :len(x)], M[k, :len(x)] = x, 1
        if y is not None:
            Y[k, :len(x)] = y
    return [torch.from_numpy(a).to(dev) for a in (X, Y, M)]


def predict(model, xs: list[np.ndarray], dev, bs: int = 64) -> list[np.ndarray]:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(xs), bs):
            chunk = xs[s:s + bs]
            X, _, _ = pad([(x, None) for x in chunk], dev)
            P = model(X).cpu().numpy()
            out += [P[k, :len(x)] for k, x in enumerate(chunk)]
    return out


def masked_mse(model, X, Y, M):
    return (((model(X) - Y) ** 2) * M).sum() / M.sum()


def pretrain(model, tr: list[tuple], va: list[tuple], rng: np.random.Generator, dev):
    """Best weights on the validation trials and the validation MSE after every epoch."""
    import torch
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN['lr'], weight_decay=TRAIN['weight_decay'])
    yv = np.concatenate([y for _, y in va])
    best, best_state, bad, log = np.inf, None, 0, []
    for _ in range(TRAIN['max_epochs']):
        model.train()
        order = rng.permutation(len(tr))
        for s in range(0, len(order), TRAIN['bs']):
            loss = masked_mse(model, *pad([tr[k] for k in order[s:s + TRAIN['bs']]], dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN['clip'])
            opt.step()
        v = float(((np.concatenate(predict(model, [x for x, _ in va], dev)) - yv) ** 2).mean())
        log.append(v)
        if v < best - TRAIN['min_delta']:
            best, bad = v, 0
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= TRAIN['patience']:
                break
    return best_state, log


def finetune(model, state: dict, own: list[tuple], xs_test: list[np.ndarray], dev) -> dict:
    """Fine-tune from `state` on `own` (full batch); predictions of xs_test after every step count in FT_CHECKS."""
    import torch
    model.load_state_dict(state)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN['ft_lr'], weight_decay=TRAIN['weight_decay'])
    X, Y, M = pad(own, dev)
    out = {}
    for step in range(max(FT_CHECKS) + 1):
        if step in FT_CHECKS:
            out[step] = predict(model, xs_test, dev)
        if step == max(FT_CHECKS):
            break
        model.train()
        loss = masked_mse(model, X, Y, M)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN['clip'])
        opt.step()
    return out
