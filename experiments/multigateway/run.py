"""Run the fixed comparison, or replay the saved NumPy models. No network or GPU."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import platform
import numpy as np
from environment import (G, N, CAP, BUFFER, FRAME, BYTES, HORIZON, OUTAGE, TRAIN_STEPS,
                         METHODS, SCENARIOS, generate)
from guard import FOLLOW_UP, RESERVATION, VALIDATION
from learner import (train, BLOCKS, TRAIN_BASE, PARALLEL, BATCH, REPLAY, WIDTH, GAMMA, LR, TARGET_INTERVAL)
from metrics import (execute, summarize, DEADLINE, WINDOW, LEVEL, PRE)
ROOT = Path(__file__).resolve().parent
TEST_BASE = 731000
GUARD_TEST_BASE = 841000
RESERVE_TEST_BASE = 951000
MAIN = {m:(m, False, False) for m in METHODS}
N_SEEDS = 10
STUDIES = {
    'main': (MAIN, TEST_BASE, 'event', 32),
    'guard': (FOLLOW_UP, GUARD_TEST_BASE, 'event_guard', 32),
    'reserve': (RESERVATION, RESERVE_TEST_BASE, 'event_reserve', 32),
    'validation': (VALIDATION, 1061000, 'event_soft', 64),
}
MEASURES = ('capped_slots', 'by16_pct', 'recovered_pct', 'on_time_pct', 'affected_pct', 'others_pct',
          'loss_pct', 'first12_pct', 'pre_pct', 'mean_delay_slots', 'bytes_per_slot',
          'relayed_pct', 'capped_85', 'capped_95', 'joint90_pct', 'to_failed_packets')
SOURCES = ('environment.py', 'learner.py', 'metrics.py', 'guard.py', 'run.py')


def dump(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def mean(rows, field):
    return float(np.mean([r[field] for r in rows]))


def one(args):
    index, out, models, plan, base, episodes = args
    seed = TRAIN_BASE + index
    weights = {}
    logs = []
    for mode in ('mixed', 'silent_fit'):
        name = f'{mode}_{seed}.npz'
        if models is None:
            p, log = train(seed, local_only=(mode == 'silent_fit'))
            np.savez_compressed(out / 'models'/name, **p)
            logs += [dict(policy=mode, **r) for r in log]
            weights[mode] = p
        else:
            with np.load(models / name, allow_pickle=False) as f:
                weights[mode] = dict(f)
    runs = []
    by_seed = []
    timeline = {}
    sample = []
    for sid, scene in enumerate(SCENARIOS):
        test_seed = base + sid * 1000 + index
        tr = generate(np.random.default_rng(test_seed), episodes, scene)
        # Paired comparisons: every method sees the exact same traffic and failure realization.
        for method, (base_method, *options) in plan.items():
            policy = weights['silent_fit' if base_method == 'silent_fit' else 'mixed']
            flows = execute(tr, base_method, policy, *options)
            group = []
            records = []
            for e in range(episodes):
                scores, series = summarize(tr, flows, e)
                run = dict(scenario=scene, method=method, train_seed=seed, test_seed=test_seed,
                         episode=e, **scores)
                group.append(run)
                records.append(series)
            runs += group
            by_seed.append(dict(scenario=scene, method=method, train_seed=seed,
                                **{k:mean(group, k) for k in MEASURES}))
            timeline[scene, method] = np.sum(records, axis=0)
            # One fixed episode for debugging, never used for a statistical claim.
            if index == 0 and scene == 'stress' and method in ('periodic', 'event', 'silent', 'event_guard', 'periodic_guard', 'event_reserve', 'periodic_reserve', 'event_soft', 'periodic_soft'):
                for t in range(HORIZON):
                    for i in range(G):
                        sample.append(dict(method=method, slot=t, relative=t - int(tr.start[0]), gw=i,
                                           arrivals=int(tr.arrivals[t, 0, i]), capacity=int(tr.service[t, 0, i]),
                                           action=int(flows['action'][t, 0, i]),
                                           **{k:int(flows[k][t, 0, i]) for k in
                                              ('left', 'right', 'sent', 'waiting', 'served', 'drop')},
                                           **{k:int(flows[k][t, 0, i]) if k in flows else '' for k in
                                              ('ask_left', 'ask_right', 'help_left', 'help_right', 'help_sent')}))
    print(f'Seed {seed}: {len(runs)} evaluations, packet reconciliation passed', flush=True)
    return runs, by_seed, logs, timeline, sample


def aggregate(out, all_results, plan, focus):
    runs = [r for a in all_results for r in a[0]]
    means = [r for a in all_results for r in a[1]]
    logs = [r for a in all_results for r in a[2]]
    dump(out / 'episodes.csv', runs)
    dump(out / 'seed_means.csv', means)
    dump(out / 'training.csv', logs)
    dump(out / 'example.csv', all_results[0][4])
    summary, paired, curve = [], [], []
    for scene in SCENARIOS:
        cells = {}
        for method in plan:
            sel = [r for r in means if r['scenario'] == scene and r['method'] == method]
            trials = [r for r in runs if r['scenario'] == scene and r['method'] == method]
            delays = {}
            for key in ('notice_slots', 'first_help_slots', 'both_help_slots'):
                measured = [r[key] for r in trials if r[key] != '']
                if measured and len(measured) != len(trials):
                    raise RuntimeError(f'Missing protocol event for {method}: {key}')
                delays[key] = float(np.mean(measured)) if measured else ''
            cells[method] = np.array([[r[m] for m in MEASURES] for r in sel])
            summary.append(dict(scenario=scene, method=method, episodes=len(trials),
                unrecovered=sum(r['confirm_slot'] == '' for r in trials),
                **delays,
                **{m:mean(sel, m) for m in MEASURES},
                **{m + '_sd':float(np.std(cells[method][:, j], ddof=1)) for j, m in enumerate(MEASURES)}))
            trace = sum(a[3][scene, method] for a in all_results)
            for j, (n, k, Nall, Kall, q) in enumerate(trace):
                curve.append(dict(scenario=scene, method=method, relative_slot=j - PRE,
                    affected_packets=n, affected_timely=k, all_packets=Nall, all_timely=Kall,
                    mean_backlog_packets=q / len(trials)))
        for ref in plan:
            if ref == focus:
                continue
            diff = cells[focus] - cells[ref]
            for j, m in enumerate(MEASURES):
                x = diff[:, j]
                assert len(x) == 10
                # Paired Student interval over ten independent training/test blocks, not individual runs.
                d = x.mean()
                half = 2.2621571628540993 * x.std(ddof=1) / np.sqrt(len(x))
                paired.append(dict(scenario=scene, method=focus, reference=ref, metric=m,
                                   delta=d, lo=d - half, hi=d + half, n_seeds=len(x)))
    dump(out / 'summary.csv', summary)
    dump(out / 'paired.csv', paired)
    dump(out / 'timeline.csv', curve)
    print('scenario method    recovery time    <=16%    on-time%   loss%    B/slot')
    for r in summary:
        print(f"{r['scenario']:9} {r['method']:11} {r['capped_slots']:6.2f} {r['by16_pct']:9.2f} "
              f"{r['on_time_pct']:10.2f} {r['loss_pct']:8.3f} {r['bytes_per_slot']:7.1f}")


def run():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'replication')
    ap.add_argument('--replay', type=Path, help='directory containing the saved .npz files')
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--study', choices=['all', *STUDIES], default='all',
                    help='By default run the full series, training once unless --replay is provided.')
    args = ap.parse_args()
    if args.study not in ('all', 'main') and args.replay is None:
        ap.error('a follow-up requires --replay with frozen model files')
    if args.replay is not None:
        for i in range(N_SEEDS):
            for m in ('mixed', 'silent_fit'):
                if not (args.replay / f'{m}_{TRAIN_BASE + i}.npz').is_file():
                    ap.error('Missing model, please check --replay path.')
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        ap.error('Use a new --out folder to preserve earlier runs.')
    out.mkdir(exist_ok=True, parents=True)
    models = args.replay
    for study in STUDIES if args.study == 'all' else [args.study]:
        target = out / study
        target.mkdir()
        print('Study', study, flush=True)
        experiment(target, models, study, args.jobs)
        if models is None:
            models = target / 'models'


def experiment(out, models, study, jobs):
    plan, base, focus, episodes = STUDIES[study]
    if models is None:
        (out / 'models').mkdir()
    meta = dict(python=platform.python_version(), numpy=np.__version__, mode='train' if models is None else 'replay',
              regions=G, terminals_per_region=N, service=CAP, buffer=BUFFER, frame=FRAME, bytes=BYTES,
              slots=HORIZON, outage=OUTAGE, deadline=DEADLINE, window=WINDOW, threshold=LEVEL, methods=list(plan),
              study=study, policies=plan, reference_method=focus,
              scenes=SCENARIOS, train_seeds=[TRAIN_BASE + i for i in range(N_SEEDS)], test_base=base,
              episodes_per_seed=episodes, blocks=BLOCKS, train_slots=TRAIN_STEPS, parallel=PARALLEL,
              batch=BATCH, replay=REPLAY, width=WIDTH, gamma=GAMMA, lr=LR, target_interval=TARGET_INTERVAL,
              sha256={f:hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in SOURCES})
    task = [(i, out, models, plan, base, episodes) for i in range(N_SEEDS)]
    if jobs <= 1:
        results = list(map(one, task))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(one, task))
    aggregate(out, results, plan, focus)
    weights = out / 'models' if models is None else models
    meta['weights_sha256'] = {name:hashlib.sha256((weights / name).read_bytes()).hexdigest()
                            for i in range(N_SEEDS) for m in ('mixed', 'silent_fit')
                            for name in [f'{m}_{TRAIN_BASE + i}.npz']}
    (out / 'config.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    run()
