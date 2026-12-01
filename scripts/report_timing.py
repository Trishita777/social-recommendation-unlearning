"""Recompute the paper's Epinions timing comparisons from archived JSON records."""

import argparse
import json
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parents[1] / "results" / "partition_social"
SEEDS = (42, 43, 44)
PAIR_FIELDS = ("dataset", "seed", "split_hash", "social_hash", "deletion_hash")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_match(first, second, fields, label):
    for key in fields:
        if not first.get(key) or first[key] != second.get(key):
            raise ValueError(f"{label}: unequal or missing {key}")


def check_run(run, backbone, seed):
    if (run["dataset"], run["backbone"], run["seed"]) != ("epinions", backbone, seed):
        raise ValueError(f"Unexpected identity for {backbone}/epinions/{seed}")


def report_pairs(name, rows):
    print(f"\n{name}")
    print("seed    SoRecremover s    Retrain s    time ratio")
    for seed, ours, retrain in rows:
        print(f"{seed:4d}    {ours:14.1f}    {retrain:9.1f}    {ours / retrain:10.2f}")
    print(f"mean    {mean(s for _, s, _ in rows):14.1f}    "
          f"{mean(r for _, _, r in rows):9.1f}    "
          f"{mean(s / r for _, s, r in rows):10.2f}")


def backbone_timings(root, backbone, manifest):
    sweep_pairs = []
    shared_pairs = []
    earlier_pairs = []
    reuse_pairs = []
    refit_seconds = []
    scorer_seconds = []
    for seed in SEEDS:
        label = f"{backbone}/epinions/{seed}"
        sweep = read(root / "owner_ridge_deletion_sweep" / f"{backbone}-epinions-{seed}-0.01.json")
        check_run(sweep, backbone, seed)
        if sweep["completion"] != "complete" or sweep["fraction"] != 0.01 or sweep["refitted_shards"] != 10:
            raise ValueError(f"{label}: expected a complete 1% sweep update with ten shard refits")
        sweep_pairs.append((seed, sweep["ridge_seconds"], sweep["retrain_seconds"]))

        shared_path = root / "popets_revision" / f"paired-{backbone}-epinions-{seed}.json"
        # The published DiffNet++ pilot has one completed pair. Other seeds have no result.
        if shared_path.is_file() or backbone == "ODSR" or seed == SEEDS[0]:
            shared = read(shared_path)
            check_match(sweep, shared, PAIR_FIELDS + ("backbone",), label + " shared scoring")
            shared_pairs.append((seed, shared["sorecremover"]["seconds"], shared["retrain"]["seconds"]))
            refit_seconds.append(shared["sorecremover"]["refit_seconds"])
            scorer_seconds.append(shared["retrain"]["scorer_seconds"])

        reuse = read(root / "popets_revision" / f"reuse-{backbone}-epinions-{seed}.json")
        check_match(sweep, reuse, ("backbone", "dataset", "seed", "split_hash", "social_hash"), label + " reuse")
        if (reuse["refits"] != 1 or reuse["deleted"] != sweep["deleted_users"]
                or not reuse["deletion_hash"] or reuse["deletion_hash"] == sweep["deletion_hash"]):
            raise ValueError(f"{label}: expected a distinct single-shard request of the same size")
        reuse_pairs.append((seed, reuse["selective_seconds"], reuse["fresh_seconds"]))

        if backbone == "ODSR":
            # The benchmark manifest maps run IDs directly to records.
            earlier = manifest[f"{label}/retrain"]
            check_match(sweep, earlier, PAIR_FIELDS + ("backbone",), label + " earlier native replay")
            earlier_pairs.append(earlier["methods"]["retrain"]["update_seconds"])
        else:
            earlier = read(root / "owner_shard_ridge" / f"diffnet_epinions_{seed}.json")
            check_match(sweep, earlier, PAIR_FIELDS + ("backbone",), label + " earlier shard replay")
            earlier_pairs.append(earlier["update_seconds"])

    report_pairs(f"{backbone} uniform 1% sweep, Retrain first", sweep_pairs)
    report_pairs(f"{backbone} separate shared-scoring fits, order alternates by seed", shared_pairs)
    print(f"Shared-scoring mean shard fit: {mean(refit_seconds):.1f} s; "
          f"mean Retrain scorer fit: {mean(scorer_seconds):.1f} s")
    earlier_name = "native Retrain" if backbone == "ODSR" else "SoRecremover"
    print(f"Earlier {earlier_name} replay (independently scheduled), seconds by seed: "
          f"{', '.join(f'{s:.1f}' for s in earlier_pairs)}; mean {mean(earlier_pairs):.1f}")
    print(f"\n{backbone} single-shard requests; both updates rebuild the scorer")
    print("seed  refit one shard (s)  refit ten shards (s)")
    for seed, selective, fresh in reuse_pairs:
        print(f"{seed:4d}  {selective:19.1f}  {fresh:20.1f}")


def ridge_timings(root):
    rows = []
    print("\nStandalone EASE on Epinions, 16,384-item cap, seconds")
    print("seed   retained catalog   fixed catalog   downdate   catalog symmetric difference")
    for seed in SEEDS:
        ridge = read(root / "popets_revision" / f"ridge-audit-epinions-{seed}.json")
        sweep = read(root / "owner_ridge_deletion_sweep" / f"ODSR-epinions-{seed}-0.01.json")
        check_match(sweep, ridge, ("dataset", "seed", "split_hash", "deletion_hash"), f"ridge/{seed}")
        cap = ridge["caps"]["16384"]
        fixed = ridge["fixed_catalog"]
        if cap["count"] != 16384 or fixed["count"] != 16384 or ridge["device"] != "cpu" or ridge["threads"] != 6:
            raise ValueError(f"ridge/{seed}: unexpected catalog size or compute setting")
        row = (cap["seconds"], fixed["refit_seconds"], fixed["downdate_seconds"], fixed["changed_items"])
        rows.append(row)
        print(f"{seed:4d}   {row[0]:16.1f}   {row[1]:13.1f}   {row[2]:8.1f}   {row[3]:28d}")
    retained, fixed, downdate, changed = map(mean, zip(*rows))
    print(f"mean   {retained:16.1f}   {fixed:13.1f}   {downdate:8.1f}   {changed:28.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="partition_social results directory")
    args = parser.parse_args()
    manifest = read(args.results / "benchmark_runs.json")
    for backbone in ("ODSR", "DiffNet++"):
        backbone_timings(args.results, backbone, manifest)
    ridge_timings(args.results)


if __name__ == "__main__":
    main()
