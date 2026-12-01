"""Read the frozen, seed-matched evidence behind the primary benchmark and ablations."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev


SEEDS = (42, 43, 44)
BACKBONES = ("DiffNet++", "ODSR")
DATASETS = {"epinions": "Epinions", "yelp2018": "Yelp2018"}
METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")
METHODS = {
    "Retrain": "retrain",
    "RecEraser": "receraser_social",
    "GraphEraser": "grapheraser_social",
    "GUIDE-Fast": "guide_social",
    "UltraRE": "ultrare_social",
    "EEMU adaptation": "eemu_partition",
    "SoRecremover": "sorecremover_partition_ridge",
}
ABLATION_VARIANTS = {
    "full": "Full (10 shards)",
    "without_catalog_pooling": "Without pooling",
    "without_low_rank": "Without low-rank",
    "without_diffusion": "Without diffusion",
    "without_ridge": "Without ridge",
    "without_social_partition": "Interaction only",
    "shards20": "20 shards",
    "shards50": "50 shards",
}
PAIR_FIELDS = ("dataset", "backbone", "seed", "fraction", "split_hash", "social_hash", "deletion_hash")


def read(path):
    return json.loads(path.read_text())


def check_pair(reference, other):
    for field in PAIR_FIELDS:
        if reference[field] != other[field]:
            raise ValueError(f"Unmatched benchmark field {field}: {reference[field]} and {other[field]}")


def ridge_run(root, backbone, dataset, seed):
    if (backbone, dataset) == ("ODSR", "epinions"):
        return read(root / "odsr_epinions_ridge" / f"odsr_epinions_ridge_{seed}.json")
    prefix = "diffnet" if backbone == "DiffNet++" else "odsr"
    return read(root / "owner_shard_ridge" / f"{prefix}_{dataset}_{seed}.json")


def write_csv(output, name, rows):
    with (output / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def primary_results(root, output):
    """Rebuild primary means, standard deviations and source-level values for every seed."""
    archived = read(root / "benchmark_runs.json")
    groups, rows = {}, []
    for ds, dataset in DATASETS.items():
        groups[dataset] = {label: [] for label in METHODS}
        for backbone in BACKBONES:
            runs = {label: [] for label in METHODS}
            for seed in SEEDS:
                ridge = ridge_run(root, backbone, ds, seed)
                for label, method in METHODS.items():
                    if label == "SoRecremover":
                        record, scores = ridge, ridge["utility"]
                    elif label == "Retrain" and backbone == "DiffNet++":
                        record = read(root / "diffnet_scorer_audit" / f"{ds}_{seed}.json")
                        scores = record["results"]["30"]["full_with_retained_scorer"]
                    else:
                        record = archived[f"{backbone}/{ds}/{seed}/{method}"]
                        scores = record["methods"][method]["utility"]
                    check_pair(ridge, record)
                    runs[label].append(scores)
                    rows.append({"dataset": ds, "backbone": backbone, "seed": seed, "method": label,
                                 **{metric: scores[metric] for metric in METRICS}})
            for label, records in runs.items():
                groups[dataset][label].extend(mean(r[m] for r in records) for m in METRICS)
    write_csv(output, "primary-benchmark-runs.csv", rows)
    summary = []
    for ds in DATASETS:
        for backbone in BACKBONES:
            for label in METHODS:
                records = [r for r in rows if (r["dataset"], r["backbone"], r["method"]) == (ds, backbone, label)]
                for metric in METRICS:
                    scores = [r[metric] for r in records]
                    summary.append({"dataset": ds, "backbone": backbone, "method": label, "metric": metric,
                                    "runs": len(scores), "mean": mean(scores), "sample_sd": stdev(scores)})
    write_csv(output, "primary-benchmark.csv", summary)
    return groups


def ablation_results(root, output):
    rows, edges = [], []
    for ds in DATASETS:
        for backbone in BACKBONES:
            tag = "diffnet" if backbone == "DiffNet++" else "odsr"
            for seed in SEEDS:
                key = {"dataset": ds, "backbone": backbone, "seed": seed}
                name = f"{backbone}-{ds}-{seed}.json"
                source = read(root / "sorecremover_component_ablation" / name)
                local = read(root / "sorecremover_component_ablation_local" / name) if ds == "epinions" else source
                check_pair(source, local)
                if (source["dataset"], source["backbone"], source["seed"], source["fraction"]) != (ds, backbone, seed, .01):
                    raise ValueError(f"Unexpected ablation setting in {name}")
                for variant in ABLATION_VARIANTS:
                    # Separate Epinions runs provide the partition and shard-count ablations.
                    changes_partition = variant in ("without_social_partition", "shards20", "shards50")
                    experiment = local if changes_partition else source
                    trial = experiment["variants"][variant]
                    reference = experiment["variants"]["full"]
                    if not changes_partition and any(trial[k] != reference[k] for k in ("assignment_hash", "training")):
                        raise ValueError(f"Shard mapping or training differs for {variant} in {name}")
                    base = reference["utility"]
                    rows.append({**key, "variant": variant, "shards": trial["shards"],
                                 "refitted_shards": trial["refitted_shards"],
                                 **{m: trial["utility"][m] for m in METRICS},
                                 **{f"delta_{m}": trial["utility"][m] - base[m] for m in METRICS}})
                run = read(root / "joint_edges" / f"{tag}_{ds}_{seed}.json")
                check_pair(source, run)
                result = run["methods"]["sorecremover_joint_edges"]
                variants = {"combined": result["utility"]}
                variants.update({k: v["utility"] for k, v in result["aggregation_controls"].items()})
                for variant, scores in variants.items():
                    edges.append({**key, "variant": variant, **{m: scores[m] for m in METRICS}})
    write_csv(output, "component-and-partition-ablation-runs.csv", rows)
    write_csv(output, "cross-shard-edge-runs.csv", edges)
    fields = ("dataset", "backbone", "variant")
    summary = summarize_paired(rows, fields, ("refitted_shards", *METRICS, *(f"delta_{m}" for m in METRICS)))
    write_csv(output, "component-and-partition-ablation.csv", summary)
    write_csv(output, "cross-shard-edge.csv", summarize_paired(edges, fields, METRICS))
    return summary


def summarize_paired(rows, fields, measurements):
    """Group independent seeds, retaining sample variability for each quantity."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in fields), []).append(row)
    summary = []
    for key, runs in groups.items():
        if sorted(r["seed"] for r in runs) != list(SEEDS):
            raise ValueError(f"Expected seeds {SEEDS} for {key}")
        for measurement in measurements:
            values = [r[measurement] for r in runs]
            summary.append({**dict(zip(fields, key)), "metric": measurement, "runs": len(runs),
                            "mean": mean(values), "sample_sd": stdev(values)})
    return summary


def scorer_results(root, output):
    calibration, ridge, scorers, rates = [], [], [], []
    for ds in DATASETS:
        for seed in SEEDS:
            key = {"dataset": ds, "seed": seed}
            for backbone in BACKBONES:
                fit = ridge_run(root, backbone, ds, seed)
                cfg = fit["calibration"]
                calibration.append({**key, "backbone": backbone,
                                    "pooled_recall@20": cfg["calibration_recall_at_20"]["0.0"],
                                    "low_rank_recall@20": cfg["calibration_recall_at_20"][str(cfg["svd_weight"])],
                                    "diffusion_recall@20": cfg["diffusion_calibration_recall_at_20"][str(cfg["diffusion_weight"])],
                                    "ridge_recall@20": cfg["ridge_validation_recall_at_20"][str(cfg["ridge_weight"])]})
                if backbone == "ODSR":
                    baseline = read(root / "joint_edge_efficiency" / f"odsr_{ds}_diffusion_{seed}.json")
                    check_pair(fit, baseline)
                    for metric in METRICS:
                        without, with_ridge = baseline["utility"][metric], fit["utility"][metric]
                        ridge.append({**key, "ranking_metric": metric, "without_ridge": without,
                                      "with_ridge": with_ridge, "paired_difference": with_ridge - without})
            audit = read(root / "diffnet_scorer_audit" / f"{ds}_{seed}.json")
            fit = ridge_run(root, "DiffNet++", ds, seed)
            check_pair(fit, audit)
            for variant, scores in [
                ("backbone", audit["results"]["30"]["full_retraining"]),
                ("low_rank_diffusion", audit["results"]["30"]["full_with_svd_diffusion"]),
                ("retrain_full_scorer", audit["results"]["30"]["full_with_retained_scorer"]),
                ("ease", audit["ridge_only"]),
                ("sorecremover", fit["utility"]),
            ]:
                scorers.append({**key, "variant": variant, **{m: scores[m] for m in METRICS}})
            for rate in (".0001", ".0005", ".001", ".002"):
                if rate == ".002":
                    trial = read(root / "diffnet_retraining_extension" / f"{ds}_lr0.002_{seed}.json")
                    training = trial["budgets"]["30"]
                    score = training["validation_recall_at_20"]
                else:
                    trial = read(root / f"diffnet_{ds}_retrain_audit" / f"lr{rate}_seed{seed}.json")
                    training = trial["methods"]["retrain"]["update_training"][0]
                    score = training["best_validation_recall_at_20"]
                check_pair(audit, trial)
                rates.append({**key, "learning_rate": float(rate), "validation_recall@20": score})
    write_csv(output, "stagewise-calibration.csv", summarize_paired(calibration, ("dataset", "backbone"),
              ("pooled_recall@20", "low_rank_recall@20", "diffusion_recall@20", "ridge_recall@20")))
    write_csv(output, "ridge-replay.csv", summarize_paired(ridge, ("dataset", "ranking_metric"),
              ("without_ridge", "with_ridge", "paired_difference")))
    write_csv(output, "retrain-scorer.csv", summarize_paired(scorers, ("dataset", "variant"), METRICS))
    write_csv(output, "original-retrain-grid.csv", summarize_paired(rates, ("dataset", "learning_rate"), ("validation_recall@20",)))


def deletion_results(root, output):
    rows = []
    for ds in DATASETS:
        for backbone in BACKBONES:
            rates = [.001, .005, .01, .05, .1]
            if (ds, backbone) == ("epinions", "DiffNet++"):
                rates.insert(3, .02)
            for rate in rates:
                for seed in SEEDS:
                    trial = read(root / "owner_ridge_deletion_sweep" / f"{backbone}-{ds}-{seed}-{rate:g}.json")
                    if (trial["seed"], trial["fraction"], trial["dataset"], trial["backbone"]) != (seed, rate, ds, backbone):
                        raise ValueError("Deletion sweep record differs from the requested configuration")
                    if trial["completion"] != "complete" or min(trial["retrain_seconds"], trial["ridge_seconds"]) <= 0:
                        raise ValueError(f"Incomplete or invalid timing pair for {backbone}/{ds}/{seed} at {rate}")
                    row = {"dataset": ds, "backbone": backbone, "seed": seed, "fraction": rate,
                           "refitted_shards": trial["refitted_shards"]}
                    for method in ("ridge", "retrain"):
                        row[f"{method}_seconds"] = trial[f"{method}_seconds"]
                        row.update({f"{method}_{m}": trial[method][m] for m in METRICS})
                    row["time_ratio"] = row["ridge_seconds"] / row["retrain_seconds"]
                    rows.append(row)
    group_fields = ("dataset", "backbone", "fraction")
    write_csv(output, "user-deletion-ratios.csv", summarize_paired(rows, group_fields,
              [k for k in rows[0] if k not in (*group_fields, "seed")]))
    return rows
