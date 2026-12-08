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


def state_numpy(model) -> dict:
    """The model's weights as numpy arrays (CPU copies)."""
    return {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}


def state_torch(state: dict) -> dict:
    import torch
    return {k: torch.from_numpy(np.asarray(v)) for k, v in state.items()}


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


def finetune(model, state: dict, own: list[tuple], xs_test: list[np.ndarray], dev, keep: dict | None = None,
             checks=FT_CHECKS) -> dict:
    """Fine-tune from `state` on `own` (full batch); predictions of xs_test after every step count in `checks`.
    keep: {step: None} to also get the weights after those steps (filled in place, numpy float32 on the CPU); copying
    them changes nothing in the run."""
    import torch
    model.load_state_dict(state)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN['ft_lr'], weight_decay=TRAIN['weight_decay'])
    X, Y, M = pad(own, dev)
    out = {}
    for step in range(max(checks) + 1):
        if step in checks:
            out[step] = predict(model, xs_test, dev)
        if keep is not None and step in keep:
            keep[step] = state_numpy(model)
        if step == max(checks):
            break
        model.train()
        loss = masked_mse(model, X, Y, M)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN['clip'])
        opt.step()
    return out


# ---------------------------------------------------------------------------
# deployment (online console, O1.a, decision CO9-1c): T10's pretrained weights of a participant, fine-tuned on the
# trials of a unit as T10 fine-tunes a test fold; predicted frame by frame online
# ---------------------------------------------------------------------------

SEEDS = (0, 1, 2)


def device() -> str:
    """Where fine-tuning runs: the GPU when there is one (as T10), else the CPU. Prediction is on the CPU."""
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def pretrained(q: str, root=None) -> list[dict]:
    """T10's three runs with q as the test participant (scripts/s7_lstm.py --states writes them to
    <BG_OUT>/s7/lstm_states/<q>_s<r>.npz): pretrained weights, the pretraining set's standardisation (xm, xs of q,
    ym, ys of y) and the run's number of fine-tuning steps n*."""
    from . import config as C
    root = root or C.out_root() / 's7' / 'lstm_states'
    out = []
    for r in SEEDS:
        with np.load(root / f'{q}_s{r}.npz') as z:
            out.append({'participant': q, 'seed': r, 'n_star': int(z['n_star']), 'xm': z['xm'], 'xs': z['xs'],
                        'ym': float(z['ym']), 'ys': float(z['ys']),
                        'state': {k[4:]: z[k] for k in z.files if k.startswith('pre|')}})
    return out


def run_seed(run: dict) -> int:
    """torch seed of a fine-tuning: T10's formula 100 r + index of the participant in p1..p10."""
    from . import config as C
    return 100 * run['seed'] + C.PARTICIPANTS.index(run['participant'])


def inputs(run: dict, seq_raw: np.ndarray, s: float, y: np.ndarray | None = None):
    """T10's standardised input (and target): q = seq_raw / s in float32, then (q - xm) / xs."""
    x = np.asarray(seq_raw).astype(np.float32) / s
    xn = ((x - run['xm']) / run['xs']).astype(np.float32)
    return xn, None if y is None else ((y - run['ym']) / run['ys']).astype(np.float32)


def fit_unit(pre: list[dict], seqs: list[np.ndarray], ys: list[np.ndarray], s: float, dev: str | None = None) -> dict:
    """Fine-tune each pretrained run on the trials (full batch, n* steps, AdamW 3e-4: `finetune`), torch seeded per
    run (run_seed); s: the scale from the same trials. Returns {'runs': [the runs, fine-tuned], 's', 'dev'}."""
    import torch
    dev = dev or device()
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    runs = []
    for run in pre:
        torch.manual_seed(run_seed(run))
        model = build_lstm(len(run['xm'])).to(dev)
        own = [inputs(run, q, s, y) for q, y in zip(seqs, ys)]
        keep = {run['n_star']: None}
        finetune(model, {k: v.to(dev) for k, v in state_torch(run['state']).items()}, own, [], dev, keep,
                 checks=(run['n_star'],))
        runs.append({**run, 'state': keep[run['n_star']]})
    return {'runs': runs, 's': float(s), 'dev': dev}


def models(lstm: dict) -> list:
    """The fine-tuned runs as CPU models in eval mode."""
    out = []
    for run in lstm['runs']:
        m = build_lstm(len(run['xm']))
        m.load_state_dict(state_torch(run['state']))
        out.append(m.eval())
    return out


def predict_unit(lstm: dict, seqs: list[np.ndarray], mods=None) -> list[np.ndarray]:
    """Whole trials at once on the CPU: each run's prediction (ph * ys + ym, float32), averaged over the runs as T10."""
    mods = mods or models(lstm)
    per = [[(ph * run['ys'] + run['ym']).astype(np.float32)
            for ph in predict(m, [inputs(run, q, lstm['s'])[0] for q in seqs], 'cpu')]
           for m, run in zip(mods, lstm['runs'])]
    return [np.mean([p[i] for p in per], axis=0) for i in range(len(seqs))]


class Stream:
    """Direct-LSTM one frame at a time on the CPU: every run's (h, c) starts at zero (a new trial), step(q_raw) takes
    the newest frame's seq_raw (68) and returns y-hat averaged over the runs (= predict_unit on the whole trial)."""

    def __init__(self, lstm: dict, mods=None):
        self.lstm, self.mods = lstm, mods or models(lstm)
        self.state = [None] * len(self.mods)

    def step(self, seq_raw: np.ndarray) -> float:
        import torch
        outs = []
        with torch.no_grad():
            for i, (m, run) in enumerate(zip(self.mods, self.lstm['runs'])):
                x = torch.from_numpy(inputs(run, np.reshape(seq_raw, (1, -1)), self.lstm['s'])[0][None])
                o, self.state[i] = m.stream(x, self.state[i])
                outs.append((o[0].numpy() * run['ys'] + run['ym']).astype(np.float32))
        return float(np.mean(outs, axis=0)[0])
