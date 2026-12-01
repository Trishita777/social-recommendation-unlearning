"""Verify reconstructed dataset splits and 1% requests against bundled run records."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmark_results import write_csv
from partition_odsr import ROOT, digest, load_data
from run_popets_revision import indexed_matrix, reuse_targets, social_partition


def verify_record(path, raw, deletion_hash):
    record = json.loads(path.read_text())
    expected = (raw.meta["split_hash"], raw.meta["social_hash"], deletion_hash)
    actual = tuple(record[key] for key in ("split_hash", "social_hash", "deletion_hash"))
    if actual != expected:
        raise ValueError(f"Split, social graph, or deletion request differs from {path.name}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write exact seed-level dataset and deletion counts here.")
    args = parser.parse_args()
    counts = []
    reference = Path(ROOT) / "results/partition_social/sorecremover_component_ablation"
    revision = reference.parent / "popets_revision"
    checked = 0
    paired_checked = 0
    audit_checked = 0
    reuse_checked = 0
    for dataset in ("epinions", "yelp2018"):
        for seed in (42, 43, 44):
            raw = load_data(dataset, seed)
            order = np.random.default_rng(seed + 10000).permutation(raw.U)
            deleted = np.sort(order[:round(.01 * raw.U)])
            deletion_hash = digest(deleted)
            counts.append({
                "dataset": dataset, "seed": seed, "users": raw.U, "items": raw.I,
                "train": len(raw.train), "validation": len(raw.val), "test": len(raw.test),
                "directed_social_links": len(raw.social), "deleted_users": len(deleted),
                "removed_training_interactions": int(np.isin(raw.train[:, 0], deleted).sum()),
                "removed_directed_social_links": int(np.isin(raw.social, deleted).any(axis=1).sum()),
            })
            for backbone in ("DiffNet++", "ODSR"):
                name = f"{backbone}-{dataset}-{seed}.json"
                verify_record(reference / name, raw, deletion_hash)
                checked += 1
                paired = revision / f"paired-{name}"
                if paired.is_file():
                    verify_record(paired, raw, deletion_hash)
                    paired_checked += 1
            for mode in ("partition-variation", "neighbor-ranking", "assignment-payoff"):
                path = revision / f"{mode}-DiffNet++-{dataset}-{seed}.json"
                if path.is_file():
                    verify_record(path, raw, deletion_hash)
                    audit_checked += 1
            if dataset == "epinions":
                reuse = [revision / f"reuse-{backbone}-epinions-{seed}.json" for backbone in ("DiffNet++", "ODSR")]
                reuse = [path for path in reuse if path.is_file()]
                if reuse:
                    owner = social_partition(raw, SimpleNamespace(shards=10, seed=seed), indexed_matrix(raw))
                    request_hash = digest(reuse_targets(owner, seed))
                    assignment_hash = digest(owner)
                    for path in reuse:
                        record = verify_record(path, raw, request_hash)
                        if record["assignment_hash"] != assignment_hash:
                            raise ValueError(f"Shard assignment differs from {path.name}")
                        reuse_checked += 1
    for seed in (42, 43, 44):
        path = revision / f"paired-DiffNet++-douban-book-{seed}.json"
        raw = load_data("douban-book", seed)
        order = np.random.default_rng(seed + 10000).permutation(raw.U)
        verify_record(path, raw, digest(np.sort(order[:round(.01 * raw.U)])))
        paired_checked += 1
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, "dataset-and-deletion-counts.csv", counts)
    print(f"Verified split, social graph, and deletion hashes for {checked} main benchmark records, "
          f"{paired_checked} scorer-matched records, {audit_checked} assignment or ranking audit records, "
          f"and {reuse_checked} shard-reuse records.")


if __name__ == "__main__":
    main()
