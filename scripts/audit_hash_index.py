"""Audit hash shard membership when the loader reindexes retained training records.

The upstream-ID comparison keeps the strings supplied by the dataset fixed across
the request. Its stability is conditional on those identifiers remaining unchanged.
The audit measures shard membership only and does not train models.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from partition_odsr import ROOT, atomic_json, digest, load_data
from common import _safe_read_pairs
from run_popets_revision import hash_partition
from verify_popets_artifact import verify_record


def audit_dataset(dataset):
    directory = ROOT / 'external/ODSR/dataset' / dataset
    test_pairs = set(_safe_read_pairs(str(directory / 'test.txt')))
    # Like load_data, omit train/test overlap before numbering users in file order.
    # Repeated pairs cannot affect a user's first appearance.
    source_users = [user for user, item in _safe_read_pairs(str(directory / 'train.txt'))
                    if (user, item) not in test_pairs]
    original_order = list(dict.fromkeys(source_users))
    runs = []
    for seed in (42, 43, 44):
        options = SimpleNamespace(seed=seed, shards=10)
        raw = load_data(dataset, seed)
        if raw.um != {user: i for i, user in enumerate(original_order)}:
            raise ValueError(f'{dataset}: original user ordering differs from the benchmark loader')
        order = np.random.default_rng(seed + 10000).permutation(raw.U)
        deleted = np.sort(order[:round(0.01 * raw.U)])
        manifest = ROOT / 'results/partition_social/popets_revision' / (
            f'assignment-payoff-DiffNet++-{dataset}-{seed}.json')
        verify_record(manifest, raw, digest(deleted))
        removed_users = {original_order[i] for i in deleted}
        # Build a fresh index by scanning the remaining raw training records.
        rebuilt_order = list(dict.fromkeys(user for user in source_users if user not in removed_users))
        original_positions = np.array([raw.um[user] for user in rebuilt_order])
        if len(original_positions) != raw.U - len(deleted):
            raise ValueError(f'{dataset}: unexpected number of retained users')
        indexed_before = hash_partition(np.arange(raw.U), options)[original_positions]
        indexed_after = hash_partition(np.arange(len(rebuilt_order)), options)
        upstream_before = hash_partition(original_order, options)[original_positions]
        upstream_after = hash_partition(rebuilt_order, options)
        runs.append({
            'dataset': dataset, 'seed': seed, 'deleted_users': len(deleted),
            'retained_users': len(rebuilt_order),
            'changed_with_rebuilt_index': int(np.count_nonzero(indexed_before != indexed_after)),
            'changed_with_upstream_id': int(np.count_nonzero(upstream_before != upstream_after)),
        })
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/partition_social/hash_index_audit/aggregate.json')
    args = parser.parse_args()
    runs = [row for dataset in ('epinions', 'yelp2018') for row in audit_dataset(dataset)]
    atomic_json(args.output, {'deletion_ratio': 0.01, 'shards': 10, 'runs': runs})


if __name__ == '__main__':
    main()
