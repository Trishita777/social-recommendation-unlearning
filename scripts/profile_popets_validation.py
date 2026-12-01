"""Profile the validation cohort and benchmark test cohort under account deletion."""

import argparse
from pathlib import Path

import numpy as np

from partition_odsr import atomic_json, digest, load_data


def profile(dataset, seed, output):
    raw = load_data(dataset, seed)
    order = np.random.default_rng(seed + 10000).permutation(raw.U)
    deleted = order[:round(.01 * raw.U)]
    counts = np.bincount(raw.train[:, 1], minlength=raw.I)
    metrics = {}
    for label, pairs in (("validation", raw.val), ("test", raw.test)):
        kept = pairs[~np.isin(pairs[:, 0], deleted)]
        users = np.unique(kept[:, 0])
        if label == "validation":
            users = np.random.default_rng(seed + 41000).permutation(users)[:2048]
            kept = kept[np.isin(kept[:, 0], users)]
        metrics[label] = dict(
            users=len(users), positives_per_user=len(kept) / len(users),
            mean_log_training_item_popularity=float(np.log1p(counts[kept[:, 1]]).mean()),
        )
    atomic_json(output / f"cohort-{dataset}-{seed}.json", dict(
        dataset=dataset, seed=seed, split_hash=raw.meta["split_hash"],
        deletion_hash=digest(np.sort(deleted)), cohorts=metrics,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("epinions", "yelp2018"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile(args.dataset, args.seed, args.output)
