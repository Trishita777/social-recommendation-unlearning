"""Run the PoPETs partition baselines across the owner-shard account deletion sweep."""

import argparse
import os
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

BACKBONE_DATASETS = (('DiffNet++', 'epinions'),)
SEEDS = (42, 43, 44)
CASES = [(bb, ds, seed) for bb, ds in BACKBONE_DATASETS for seed in SEEDS]
EPOCHS = 30
VALIDATION_EVERY = 2

METHOD_NAMES = {
    'receraser_social': 'RecEraser',
    'ultrare_social': 'UltraRE',
}
RATES = (.001, .005, .01, .02, .05, .10)
RUN_ORDER = (.005, .02, .001, .05, .10, .01)
HASH_FIELDS = ('split_hash', 'social_hash', 'deletion_hash')
SHARDS = 10
AGGREGATION_EPOCHS = 10


def result_path(output, case, rate, method):
    backbone, dataset, seed = case
    return output / f'{backbone}-{dataset}-{seed}-{rate:g}-{method}.json'


def load_complete(path):
    if path.is_file():
        result = json.loads(path.read_text())
        if result.get('completion') == 'complete':
            return result
    return None


def verify(result, case, rate, method):
    protocol = ('backbone', 'dataset', 'seed', 'fraction', 'shards', 'epochs',
                'validation_every', 'aggregation_epochs')
    expected = (*case, rate, SHARDS, EPOCHS, VALIDATION_EVERY, AGGREGATION_EPOCHS)
    actual = tuple(result[key] for key in protocol)
    if actual != expected or set(result['methods']) != {method}:
        raise ValueError(f'Unexpected protocol for {case}, {rate:g}, {method}: {actual}')


def run_case(args):
    import fcntl

    import torch

    import run_partition_social as benchmark
    from run_owner_ridge_deletion_sweep import sweep

    backbone, dataset, seed = args.case
    common = dict(backbone=backbone, dataset=dataset, seed=seed, device=args.device, shards=SHARDS)
    lock_path = args.output / f'{backbone}-{dataset}-{seed}.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if .02 in args.rates:
            args.ridge_reference.mkdir(parents=True, exist_ok=True)
            sweep(SimpleNamespace(**common, rates=(.02,), output=args.ridge_reference))
        raw = benchmark.load_data(dataset, seed)
        for method in args.methods:
            original_partitions = {}
            for rate in args.rates:
                path = result_path(args.output, args.case, rate, method)
                old = load_complete(path)
                if old and 'execution' in old:
                    verify(old, args.case, rate, method)
                    continue
                print(f'{backbone}/{dataset}/{seed}: {method} at {rate:.1%}', flush=True)
                cli = SimpleNamespace(**common, fraction=rate, epochs=EPOCHS,
                                      validation_every=VALIDATION_EVERY,
                                      aggregation_epochs=AGGREGATION_EPOCHS,
                                      methods=[method], output=path)
                benchmark.run_benchmark(cli, [], raw=raw, original_partitions=original_partitions)
                result = load_complete(path)
                if result is None:
                    raise RuntimeError(f'Benchmark did not finish {path}')
                verify(result, args.case, rate, method)
                result['execution'] = dict(host=os.environ.get('RUN_HOST_LABEL'), torch_version=torch.__version__)
                benchmark.atomic_json(path, result)
                print(f'COMPLETE {path.name}', flush=True)


def pair(output, reference, archived, case, rate, method):
    backbone, dataset, seed = case
    ridge = load_complete(reference / f'{backbone}-{dataset}-{seed}-{rate:g}.json')
    result = load_complete(result_path(output, case, rate, method))
    if result and 'execution' not in result:
        result = None
    if result is None and rate == .01:
        result = archived.get(f'{backbone}/{dataset}/{seed}/{method}')
    if ridge is None or result is None:
        return None
    verify(result, case, rate, method)
    keys = ('backbone', 'dataset', 'seed', 'fraction', 'shards', 'deleted_users', *HASH_FIELDS)
    if any(result[key] != ridge[key] for key in keys):
        raise ValueError(f'Deletion pairing mismatch for {case}, {rate:g}, {method}')
    row = result['methods'][method]
    execution = result.get('execution', {})
    baseline_environment = (execution.get('host'), execution.get('torch_version'), result.get('gpu'))
    reference_environment = (ridge.get('host'), ridge.get('torch_version'), ridge.get('gpu'))
    same_environment = all(reference_environment) and baseline_environment == reference_environment
    return dict(
        baseline_recall20=row['utility']['recall@20'], ridge_recall20=ridge['ridge']['recall@20'],
        baseline_ndcg20=row['utility']['ndcg@20'], ridge_ndcg20=ridge['ridge']['ndcg@20'],
        baseline_update_seconds=row['update_seconds'], ridge_update_seconds=ridge['ridge_seconds'],
        same_environment=same_environment,
    )


def summarize(pairs):
    metrics = ('recall20', 'ndcg20', 'update_seconds')
    summary = {'paired_seeds': len(pairs)}
    for metric in metrics:
        eligible = [p for p in pairs if metric != 'update_seconds' or p['same_environment']]
        baseline = [p[f'baseline_{metric}'] for p in eligible]
        ridge = [p[f'ridge_{metric}'] for p in eligible]
        deltas = [r - b for r, b in zip(ridge, baseline)]
        summary.update({
            f'baseline_{metric}': mean(baseline) if baseline else None,
            f'ridge_{metric}': mean(ridge) if ridge else None,
            f'ridge_minus_baseline_{metric}': mean(deltas) if deltas else None,
            f'delta_{metric}_sample_sd': stdev(deltas) if len(deltas) > 1 else None,
        })
        if metric == 'update_seconds':
            summary['same_environment_timing_seeds'] = len(eligible)
    return summary


def comparison_rows(result_dir, reference, archive_root, rates=RATES, methods=METHOD_NAMES):
    archive = archive_root / 'benchmark_runs.json'
    archived = json.loads(archive.read_text())
    rows = []
    for backbone, dataset in BACKBONE_DATASETS:
        for rate in sorted(rates):
            for method in methods:
                pairs = [record for case in CASES if case[:2] == (backbone, dataset)
                         if (record := pair(result_dir, reference, archived, case, rate, method))]
                rows.append(dict(backbone=backbone, dataset=dataset, fraction=rate,
                                 method=METHOD_NAMES[method], **summarize(pairs)))
    return rows


def collect(args):
    rows = comparison_rows(args.output, args.ridge_reference, args.archive_root, args.rates, args.methods)
    path = args.output / 'paired-comparison.csv'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    complete = sum(row['paired_seeds'] for row in rows)
    print(f'{complete}/{len(rows) * 3} paired baseline records verified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ridge-reference', type=Path, required=True)
    parser.add_argument('--rates', nargs='+', type=float, choices=RATES)
    parser.add_argument('--methods', nargs='+', choices=METHOD_NAMES, default=list(METHOD_NAMES))
    parser.add_argument('--device', default='cuda:0')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--case', choices=[':'.join(map(str, case)) for case in CASES])
    mode.add_argument('--archive-root', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.case:
        backbone, dataset, seed = args.case.split(':')
        args.case = (backbone, dataset, int(seed))
        args.rates = args.rates or [rate for rate in RUN_ORDER if rate != .01]
        run_case(args)
    else:
        args.rates = args.rates or RATES
        collect(args)


if __name__ == '__main__':
    main()
