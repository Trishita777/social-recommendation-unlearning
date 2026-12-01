"""Measure user deletion sensitivity for owner-shard ridge recovery and Retrain."""

import argparse
import json
import os
import time
from collections import defaultdict
from statistics import mean, stdev
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD

import run_partition_social as benchmark


def report(output):
    conditions = defaultdict(list)
    for path in sorted(output.glob('*.json')):
        row = json.loads(path.read_text())
        if row.get('completion') == 'complete':
            conditions[row['backbone'], row['dataset'], row['fraction']].append(row)

    def summarize(values, digits=5):
        center = f'{mean(values):.{digits}f}'
        return f'{center} ± {stdev(values):.{digits}f}' if len(values) > 1 else center

    lines = [
        '# Owner-shard ridge recovery across user deletion rates',
        '',
        'Each row compares paired fits on the same retained graph. Retrain includes the retained '
        'scorer for DiffNet++. Ranking metrics show means and sample standard deviations where available. '
        'Update times show means. '
        'Rows with fewer than three seeds are preliminary. Runtime comparisons are paired within each host.',
        '',
        '| Backbone | Dataset | User deletion | Seeds | Ridge Recall@20 | Retrain Recall@20 | '
        'Paired Recall@20 gap | Ridge NDCG@20 | Retrain NDCG@20 | Ridge update (s) | '
        'Retrain update (s) | Shard model refits |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for (backbone, dataset, rate), runs in sorted(conditions.items()):
        fields = [backbone, dataset, f'{rate:.1%}', str(len(runs))]
        for metric in ('recall@20', 'ndcg@20'):
            fields.extend(summarize([r[method][metric] for r in runs]) for method in ('ridge', 'retrain'))
            if metric == 'recall@20':
                fields.append(summarize([r['ridge'][metric] - r['retrain'][metric] for r in runs]))
        fields.extend(f"{mean(r[f'{method}_seconds'] for r in runs):.1f}"
                      for method in ('ridge', 'retrain'))
        fields.append(summarize([r['refitted_shards'] for r in runs], 1))
        lines.append('| ' + ' | '.join(fields) + ' |')
    partial = output / 'summary.tmp'
    partial.write_text('\n'.join(lines) + '\n')
    partial.replace(output / 'summary.md')
    if len(conditions) == 20 and all(len(runs) == 3 for runs in conditions.values()):
        tex = [
            r'\begin{table*}[t]',
            r'\centering\small',
            r'\caption{Sensitivity to user deletion rate. Entries are means over three matched runs. '
            r'DiffNet++ Retrain includes the retained scorer.}',
            r'\label{tab:owner-ridge-deletion-rate}',
            r'\begin{tabular}{lllrrrrrrr}\toprule',
            r' & & & \multicolumn{2}{c}{Recall@20} & \multicolumn{2}{c}{NDCG@20}'
            r' & \multicolumn{2}{c}{Update (s)} & \\',
            r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
            r'Backbone & Dataset & Deleted & Ridge & Retrain & Ridge & Retrain & Ridge & Retrain'
            r' & Shard model refits \\',
        ]
        for (backbone, dataset, rate), runs in sorted(conditions.items()):
            fields = [
                backbone, {'epinions': 'Epinions', 'yelp2018': 'Yelp2018'}[dataset],
                f'{100 * rate:g}' + r'\%',
            ]
            fields.extend(f'{mean(r[method][metric] for r in runs):.5f}'
                          for metric in ('recall@20', 'ndcg@20') for method in ('ridge', 'retrain'))
            fields.extend(f'{mean(r[f"{method}_seconds"] for r in runs):.1f}'
                          for method in ('ridge', 'retrain'))
            fields.append(f'{mean(r["refitted_shards"] for r in runs):.1f}')
            tex.append(' & '.join(fields) + r' \\')
        tex.extend([r'\bottomrule\end{tabular}', r'\end{table*}'])
        partial = output / 'deletion-rate-table.tmp'
        partial.write_text('\n'.join(tex) + '\n')
        partial.replace(output / 'deletion-rate-table.tex')


def sweep(args):
    pending = {
        rate: args.output / f'{args.backbone}-{args.dataset}-{args.seed}-{rate:g}.json'
        for rate in args.rates
    }
    pending = {rate: path for rate, path in pending.items() if not path.exists()}
    if not pending:
        report(args.output)
        return
    torch.set_num_threads(4)
    device = torch.device(args.device)
    raw = benchmark.load_data(args.dataset, args.seed)
    users = np.arange(raw.U)
    order = np.random.default_rng(args.seed + 10000).permutation(raw.U)
    base = vars(args) | {'epochs': 30, 'validation_every': 2, 'fast_shard_fit': True}
    fit_args = SimpleNamespace(**base)
    eps, ssl_reg, dropout = {'epinions': (.46, .18, .14), 'yelp2018': (.54, .43, .17)}[args.dataset]
    cfg = dict(seed=args.seed, lr=.001, emb_size=64, n_layer=3, tau=.2, reg=0.,
               batch_size=2048, eps=eps, ssl_reg=ssl_reg, dropout=dropout)
    method = benchmark.PARTITION_RIDGE_METHOD
    matrix = sp.csr_matrix((np.ones(len(raw.train)), raw.train.T), shape=(raw.U, raw.I))
    features = TruncatedSVD(n_components=min(32, raw.I - 1), random_state=args.seed).fit_transform(matrix)
    owner = benchmark.partition(raw, method, args.shards, args.seed, features)
    members = [np.flatnonzero(owner == k) for k in range(args.shards)]
    retrain_args = SimpleNamespace(**(base | {'fast_shard_fit': args.backbone == 'DiffNet++', 'diffnet_learning_rate': .002}))

    original = {}
    for rate, path in pending.items():
        deleted = np.sort(order[:max(1, round(raw.U * rate))])
        keep = np.setdiff1d(users, deleted)
        affected = set(owner[deleted])
        for k, local in enumerate(members):
            if k not in affected and k not in original:
                original[k] = benchmark.fit_shard(raw, local, cfg, fit_args, device)
        benchmark.synchronize(device)
        start = time.perf_counter()
        retrained = benchmark.fit_shard(raw, keep, cfg, retrain_args, device)
        if args.backbone == 'DiffNet++':
            data = benchmark.backbone_graph(raw, keep, args.backbone, device)
            reference = benchmark.combine([retrained], data, method, fit_args, device)
        else:
            reference = benchmark.Embeddings(retrained[1], retrained[2])
        benchmark.synchronize(device)
        retrain_seconds = time.perf_counter() - start
        if args.backbone == 'ODSR':
            data = benchmark.backbone_graph(raw, keep, args.backbone, device)
        retrain_utility = benchmark.evaluate_deployment(reference, data, device)
        del reference, retrained, data

        benchmark.synchronize(device)
        start = time.perf_counter()
        experts = []
        refitted = 0
        for k, local in enumerate(members):
            if k not in affected:
                experts.append(original[k])
                continue
            retained = np.setdiff1d(local, deleted)
            if len(retained):
                experts.append(benchmark.fit_shard(raw, retained, cfg, fit_args, device))
                refitted += 1
        data = benchmark.backbone_graph(raw, keep, args.backbone, device)
        scorer = benchmark.combine(experts, data, method, fit_args, device)
        benchmark.synchronize(device)
        ridge_seconds = time.perf_counter() - start
        ridge_utility = benchmark.evaluate_deployment(scorer, data, device)
        benchmark.atomic_json(path, dict(
            completion='complete', backbone=args.backbone, dataset=args.dataset,
            seed=args.seed, fraction=rate, shards=args.shards, deleted_users=len(deleted),
            host=os.environ.get('RUN_HOST_LABEL'), torch_version=torch.__version__,
            gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            deletion_hash=benchmark.digest(deleted), split_hash=raw.meta['split_hash'],
            social_hash=raw.meta['social_hash'], affected_shards=len(affected),
            refitted_shards=refitted, retrain=retrain_utility, ridge=ridge_utility,
            retrain_seconds=retrain_seconds, ridge_seconds=ridge_seconds,
        ))
        report(args.output)
        print(f'{path.name}: affected={len(affected)}, Recall@20 '
              f'{ridge_utility["recall@20"]:.5f} vs {retrain_utility["recall@20"]:.5f}', flush=True)
        del experts, data, scorer


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbone', required=True, choices=('ODSR', 'DiffNet++'))
    parser.add_argument('--dataset', required=True, choices=('epinions', 'yelp2018'))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shards', default=10, type=int)
    parser.add_argument('--rates', default=(.001, .005, .01, .05, .10), nargs='+', type=float)
    parser.add_argument('--output', required=True, type=Path)
    cli = parser.parse_args()
    if any(not 0 < rate < 1 for rate in cli.rates):
        parser.error('Deletion rates must be between 0 and 1')
    cli.output.mkdir(parents=True, exist_ok=True)
    sweep(cli)
