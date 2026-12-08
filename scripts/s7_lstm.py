"""S7: Direct-LSTM, the causal sequence baseline (method sections 3.5, 4.6, decision CT10-1).

Input q(t) = seq_raw / s (68; mirrored for units whose c hand is the left hand, S5); target y; network and training
in bgclean/sequence.py. For test participant q (index qi in p1..p10) and seed r in {0, 1, 2}:
    1. validation participant = the ((qi + r) mod 9)-th of the other 9; the other 8 form the pretraining set (all
       their units, original tempo; s per unit from all its trials)
    2. inputs and target standardised with the pretraining-set mean and SD (+ 1e-6)
    3. pretraining with early stopping on all trials of the validation participant (original tempo)
    4. number of fine-tuning steps n* in {0, 25, 50, 100, 200}: for each validation unit, 8 random trials are held
       out one at a time, the model is fine-tuned on the unit's other trials (s from them), pooled squared error
    5. every held-out trial of every unit of q: fine-tuned from the pretrained weights on the fold's training trials
       (s from them), the four tempo versions predicted
torch.manual_seed and numpy default_rng(100 r + qi). Predictions are averaged over the 3 seeds (each run at its own
n*) and scored as S7 (assisted hand detected, pooled per unit and tempo).
Checks: 104 449 parameters; neither the pretraining nor the validation set contains q; causality (the output on
the first half of a trial does not change when the second half is removed, and frame-by-frame streaming with the
(h, c) state equals the whole-sequence output).

Input:  <BG_OUT>/s2/units.csv, <BG_OUT>/s8/<unit>.npz, <BG_OUT>/s7/units.csv and pred/ (from s7_models.py)
Output: <BG_OUT>/s7/lstm/<q>_s<r>.npz / .json    predictions at every n of every run, run log
        <BG_OUT>/s7/lstm_runs.csv                 per run: validation participant, epochs, best epoch, validation
                                                  MSE, pooled error per n, n*, parameters, checks, seconds
        <BG_OUT>/s7/lstm_units.csv                Direct-LSTM per unit and tempo (R2, RMSE, scored frames)
        <BG_OUT>/s7/lstm_steps.csv                the same with every fixed n (all runs at n), for reference
        <BG_OUT>/s7/units.csv                     Direct-LSTM rows merged in
        <BG_OUT>/s7/pred/<unit>.npz               key <trial>_<tempo>_pred_Direct-LSTM added
        <BG_OUT>/s7/lstm_params.json
--states (O1.a, decision CO9-1c): every run again, in the same order on the same device, keeping the weights the
console needs, which the runs above do not store. torch.manual_seed resets the generator and with it the cuDNN dropout
state, so a run is replayed exactly; its predictions are compared with the stored ones bit for bit.
        <BG_OUT>/s7/lstm_states/<q>_s<r>.npz      pretrained weights ('pre|<name>'), standardisation (xm, xs, ym,
                                                  ys), n*, and the weights of every held-out trial's fine-tuned model
                                                  at n* ('fold|<unit>|<trial>|<name>')
        <BG_OUT>/s7/lstm_states/<q>_s<r>.json     replay check: predictions identical, max difference, seconds

Run:  python scripts/s7_lstm.py              (train missing runs on the GPU, then summarise)
      python scripts/s7_lstm.py --summary    (summarise existing runs only)
      python scripts/s7_lstm.py --states     (replay the runs, keep the weights; T10's outputs are not changed)
"""

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bgclean import config as C  # noqa: E402
from bgclean import data as DA  # noqa: E402
from bgclean import evaluation as EV  # noqa: E402
from bgclean import sequence as SQ  # noqa: E402

NAME = 'Direct-LSTM'
SEEDS = (0, 1, 2)
PEOPLE = C.PARTICIPANTS


def load_units() -> list[dict]:
    """Per unit: participant and trials, each {'trial_id', 'hand_len', tempo: {'seq', 'y', 'mask'}}."""
    out = []
    for row in DA.units().to_dict('records'):
        with np.load(C.out_root() / 's8' / f'{row["unit"]}.npz') as z:
            ids = [str(t) for t in z['trial_ids']]
            trials = [{'trial_id': tid, 'hand_len': z[f't{i}_none_hand_len'],
                       **{w: {'seq': z[f't{i}_{w}_seq_raw'].astype(np.float32), 'y': z[f't{i}_{w}_y'],
                              'mask': z[f't{i}_{w}_mask']} for w in EV.TEMPOS}} for i, tid in enumerate(ids)]
        out.append({**row, 'trials': trials})
    return out


def scale(trials: list[dict]) -> float:
    return float(np.median(np.concatenate([t['hand_len'] for t in trials])))


def causality_check(model, x: np.ndarray) -> tuple[float, float]:
    """max |output on x[:T/2] - first half of the output on x| and max |frame-by-frame streaming - whole sequence|,
    on a CPU copy of the model (on the GPU the cuDNN whole-sequence and single-step kernels differ by ~1e-4)."""
    import copy
    import torch
    model = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        X = torch.from_numpy(x[None])
        full = model(X)[0].cpu().numpy()
        half = model(X[:, :len(x) // 2])[0].cpu().numpy()
        state, frames = None, []
        for t in range(len(x)):
            o, state = model.stream(X[:, t:t + 1], state)
            frames.append(float(o[0, 0]))
    return float(np.abs(half - full[:len(half)]).max()), float(np.abs(np.array(frames) - full).max())


def train_job(job: tuple) -> str:
    warnings.filterwarnings('ignore')
    import torch
    q, seed = job[:2]
    replay = len(job) > 2 and bool(job[2])
    out = C.step_dir('s7') / 'lstm'
    part = out / f'{q}_s{seed}.npz'
    sdir = C.step_dir('s7') / 'lstm_states'
    if (sdir / f'{q}_s{seed}.npz' if replay else part).exists():
        return str(part)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    t0 = time.time()
    qi = PEOPLE.index(q)
    torch.manual_seed(seed * 100 + qi)
    rng = np.random.default_rng(seed * 100 + qi)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    units = load_units()
    rest = [p for p in PEOPLE if p != q]
    val_p = rest[(qi + seed) % len(rest)]

    def items(u, idx, s):
        return [(u['trials'][j]['none']['seq'] / s, u['trials'][j]['none']['y']) for j in idx]

    pre_units = [u for u in units if u['participant'] not in (q, val_p)]
    va_units = [u for u in units if u['participant'] == val_p]
    assert q not in {u['participant'] for u in pre_units + va_units}
    tr = [it for u in pre_units for it in items(u, range(len(u['trials'])), scale(u['trials']))]
    X = np.vstack([x for x, _ in tr])
    xm, xs = X.mean(0), X.std(0) + 1e-6
    yall = np.concatenate([y for _, y in tr])
    ym, ys = float(yall.mean()), float(yall.std() + 1e-6)

    def norm(x, y=None):
        return ((x - xm) / xs).astype(np.float32), None if y is None else ((y - ym) / ys).astype(np.float32)

    model = SQ.build_lstm(X.shape[1]).to(dev)
    va = [norm(x, y) for u in va_units for x, y in items(u, range(len(u['trials'])), scale(u['trials']))]
    state, log = SQ.pretrain(model, [norm(x, y) for x, y in tr], va, rng, dev)

    sse = {k: 0.0 for k in SQ.FT_CHECKS}
    for u in va_units:
        n = len(u['trials'])
        for i in rng.permutation(n)[:SQ.VAL_TRIALS]:
            others = [j for j in range(n) if j != i]
            s = scale([u['trials'][j] for j in others])
            own = [norm(x, y) for x, y in items(u, others, s)]
            t = u['trials'][i]['none']
            outs = SQ.finetune(model, state, own, [norm(t['seq'] / s)[0]], dev)
            for k in SQ.FT_CHECKS:
                sse[k] += float(((outs[k][0] * ys + ym - t['y']) ** 2).sum())
    step = min(sse, key=sse.get)

    pred, test_units, kept = {}, [u for u in units if u['participant'] == q], {}
    for u in test_units:
        n = len(u['trials'])
        for i in range(n):
            others = [j for j in range(n) if j != i]
            s = scale([u['trials'][j] for j in others])
            own = [norm(x, y) for x, y in items(u, others, s)]
            tests = [norm(u['trials'][i][w]['seq'] / s)[0] for w in EV.TEMPOS]
            keep = {step: None} if replay else None
            outs = SQ.finetune(model, state, own, tests, dev, keep)
            if replay:
                kept.update({f'fold|{u["unit"]}|{u["trials"][i]["trial_id"]}|{k}': v for k, v in keep[step].items()})
            for k, phs in outs.items():
                for w, ph in zip(EV.TEMPOS, phs):
                    pred[f'{u["unit"]}|{u["trials"][i]["trial_id"]}|{w}|{k}'] = (ph * ys + ym).astype(np.float32)
    if replay:
        return save_states(q, seed, state, (xm, xs, ym, ys), step, kept, pred, time.time() - t0)
    model.load_state_dict(state)
    u0 = test_units[0]
    trunc, stream = causality_check(model, norm(u0['trials'][0]['none']['seq'] / scale(u0['trials'][1:]))[0])
    meta = {'q': q, 'seed': seed, 'val_participant': val_p,
            'pretrain_participants': sorted({u['participant'] for u in pre_units}, key=PEOPLE.index),
            'n_pretrain_units': len(pre_units), 'n_pretrain_trials': len(tr), 'n_val_trials': len(va),
            'epochs': len(log), 'best_epoch': int(np.argmin(log)) + 1, 'best_val_mse': float(np.min(log)),
            'val_sse': {str(k): v for k, v in sse.items()}, 'n_star': int(step), 'n_params': SQ.n_params(model),
            'causal_truncation_maxdiff': trunc, 'causal_stream_maxdiff': stream, 'device': dev,
            'seconds': time.time() - t0, 'val_curve': log}
    out.mkdir(parents=True, exist_ok=True)
    json.dump(meta, open(out / f'{q}_s{seed}.json', 'w'), indent=1)
    np.savez_compressed(part, **pred)
    print(f'{q} seed {seed}: val {val_p}, {len(log)} epochs (best {meta["best_epoch"]}), n* {step}, '
          f'{meta["seconds"]:.0f} s', flush=True)
    return str(part)


def save_states(q, seed, state, stats, step, kept, pred, seconds) -> str:
    """--states: compare the replayed predictions with the stored run, save the weights."""
    sdir = C.step_dir('s7') / 'lstm_states'
    sdir.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(C.step_dir('s7') / 'lstm' / f'{q}_s{seed}.json'))
    with np.load(C.step_dir('s7') / 'lstm' / f'{q}_s{seed}.npz') as z:
        same = set(z.files) == set(pred)
        diff = max((float(np.abs(z[k].astype(np.float64) - pred[k]).max()) for k in z.files if k in pred),
                   default=np.inf)
        same = same and all(np.array_equal(z[k], pred[k]) for k in z.files)
    xm, xs, ym, ys = stats
    np.savez_compressed(sdir / f'{q}_s{seed}.npz', xm=xm, xs=xs, ym=np.float64(ym), ys=np.float64(ys),
                        n_star=np.int64(step), **{f'pre|{k}': v.detach().cpu().numpy() for k, v in state.items()},
                        **kept)
    rep = {'q': q, 'seed': seed, 'n_star': int(step), 'n_star_t10': meta['n_star'], 'identical': bool(same),
           'max_abs_diff': diff, 'n_pred': len(pred), 'n_folds': len({k.rsplit('|', 1)[0] for k in kept}),
           'seconds': seconds}
    json.dump(rep, open(sdir / f'{q}_s{seed}.json', 'w'), indent=1)
    print(f'{q} seed {seed}: replay identical {same} (max diff {diff:.2g}), n* {step}, {seconds:.0f} s', flush=True)
    return str(sdir / f'{q}_s{seed}.npz')


def unit_rows(units: list[dict], preds: dict, steps: dict, fixed=None) -> tuple[list[dict], dict]:
    """R2 / RMSE per unit and tempo of the seed-averaged predictions (each run at its own n*, or at `fixed`), and
    the seed-averaged prediction per unit, trial and tempo."""
    rows, avg = [], {}
    for u in units:
        q = u['participant']
        for w in EV.TEMPOS:
            ys, yh = [], []
            for t in u['trials']:
                ph = np.mean([preds[(q, r)][f'{u["unit"]}|{t["trial_id"]}|{w}|{steps[(q, r)] if fixed is None else fixed}']
                              for r in SEEDS], axis=0)
                avg[(u['unit'], t['trial_id'], w)] = ph
                ys.append(t[w]['y'][t[w]['mask']])
                yh.append(ph[t[w]['mask']])
            y, p = np.concatenate(ys), np.concatenate(yh)
            r2, rmse = EV.r2_rmse(y, p)
            rows.append({'unit': u['unit'], 'participant': q, 'task': u['task'], 'c_hand': u['c_hand'],
                         'model': NAME if fixed is None else f'{NAME}@{fixed}', 'tempo': w, 'n_frames': len(y),
                         'R2': r2, 'RMSE': rmse})
    return rows, avg


def summary():
    out = C.step_dir('s7')
    units = load_units()
    preds, metas = {}, []
    for q in PEOPLE:
        for r in SEEDS:
            with np.load(out / 'lstm' / f'{q}_s{r}.npz') as z:
                preds[(q, r)] = {k: z[k] for k in z.files}
            metas.append(json.load(open(out / 'lstm' / f'{q}_s{r}.json')))
    runs = pd.DataFrame([{k: v for k, v in m.items() if k not in ('val_curve', 'val_sse', 'pretrain_participants')}
                         | {f'val_sse_{k}': v for k, v in m['val_sse'].items()}
                         | {'pretrain_participants': ' '.join(m['pretrain_participants'])} for m in metas])
    runs.to_csv(out / 'lstm_runs.csv', index=False)
    steps = {(m['q'], m['seed']): m['n_star'] for m in metas}
    rows, avg = unit_rows(units, preds, steps)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'lstm_units.csv', index=False)
    fixed = pd.DataFrame([r for k in SQ.FT_CHECKS for r in unit_rows(units, preds, steps, k)[0]])
    fixed.to_csv(out / 'lstm_steps.csv', index=False)
    allu = pd.read_csv(out / 'units.csv')
    pd.concat([allu[allu.model != NAME], df], ignore_index=True).to_csv(out / 'units.csv', index=False)
    for u in units:
        f = out / 'pred' / f'{u["unit"]}.npz'
        with np.load(f) as z:
            store = {k: z[k] for k in z.files}
        for t in u['trials']:
            for w in EV.TEMPOS:
                store[f'{t["trial_id"]}_{w}_pred_{NAME}'] = avg[(u['unit'], t['trial_id'], w)].astype(np.float32)
        np.savez_compressed(f, **store)
    json.dump({'seeds': list(SEEDS), 'ft_checks': list(SQ.FT_CHECKS), 'val_trials': SQ.VAL_TRIALS,
               'train': SQ.TRAIN, 'network': 'Linear 68->64, LSTM 3 layers hidden 64 dropout 0.1, LayerNorm, Linear '
               '64->1', 'n_params': SQ.N_PARAMS, 'seed_formula': 'torch.manual_seed / default_rng(100 * seed + qi)',
               'validation_participant': 'rest[(qi + seed) % 9]', 'cudnn_deterministic': True},
              open(out / 'lstm_params.json', 'w'), indent=2)
    print(df.pivot_table(index='model', columns='tempo', values=['R2', 'RMSE'], aggfunc='median').round(3))
    print(fixed[fixed.tempo == 'none'].groupby('model').R2.median().round(3).to_string())
    print('n*', runs.n_star.value_counts().sort_index().to_dict(), ' params', runs.n_params.unique().tolist(),
          ' causal', runs.causal_truncation_maxdiff.max(), runs.causal_stream_maxdiff.max())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--summary', action='store_true', help='only summarise existing runs')
    ap.add_argument('--states', action='store_true', help='replay the runs and keep the weights (O1.a)')
    ap.add_argument('--participants', nargs='*', default=PEOPLE)
    args = ap.parse_args()
    if args.states:
        jobs = [(q, s, True) for q in args.participants for s in SEEDS]
        with ProcessPoolExecutor(args.workers) as ex:
            list(ex.map(train_job, jobs))
        return
    if not args.summary:
        jobs = [(q, s) for s in SEEDS for q in PEOPLE]
        with ProcessPoolExecutor(args.workers) as ex:
            list(ex.map(train_job, jobs))
    summary()


if __name__ == '__main__':
    main()
