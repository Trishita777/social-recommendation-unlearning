"""Render matched SoRecremover comparison tables from finalized runs."""

import argparse
import json
from pathlib import Path

from itertools import groupby
from math import prod, sqrt
from statistics import mean, stdev

from benchmark_results import (
    ABLATION_VARIANTS, BACKBONES, DATASETS, METHODS, METRICS, SEEDS,
    ablation_results, deletion_results, primary_results, ridge_run, scorer_results, write_csv,
)
from run_partition_deletion_sweep import comparison_rows

PAIRED_95 = 4.302652729696142  # Two-sided Student-t critical value with two degrees of freedom.


def read(path):
    return json.loads(path.read_text())


def matched(result_dir, pattern):
    paths = [result_dir / pattern.format(seed=seed) for seed in SEEDS]
    if not all(path.is_file() for path in paths):
        return []
    rows = [read(path) for path in paths]
    assert [row["seed"] for row in rows] == list(SEEDS)
    return rows


def verify(left, right):
    keys = ("dataset", "backbone", "seed", "split_hash", "social_hash", "deletion_hash")
    for first, second in zip(left, right, strict=True):
        for key in keys:
            if first[key] != second[key]:
                raise ValueError(f"Unexpected pairing for {key}")


def paired_margin(values):
    return PAIRED_95 * stdev(values) / sqrt(len(values))


def interval(values):
    half_width = paired_margin(values)
    center = mean(values)
    return f"$[{center-half_width:+.5f},\\ {center+half_width:+.5f}]$"


def with_sd(values, digits):
    return "$" + rf"{mean(values):.{digits}f}\pm{stdev(values):.{digits}f}" + "$"


def scientific(value):
    if value == 0:
        return "$0$"
    mantissa, exponent = f"{value:.1e}".split("e")
    return "$" + rf"{mantissa}\times 10^{{{int(exponent)}}}" + "$"


def table(output, name, label, caption, header, rows, alignment, wide=True, group_first=False):
    float_name, size = ("table*", r"\textwidth") if wide else ("table", r"\columnwidth")
    lines = [rf"\begin{{{float_name}}}[t]", r"\centering\small\setlength{\tabcolsep}{3pt}",
             rf"\caption{{{caption}}}\label{{{label}}}",
             rf"\begin{{tabular*}}{{{size}}}{{@{{\extracolsep{{\fill}}}}{alignment}@{{}}}}",
             r"\toprule", header + r" \\", r"\midrule"]
    if group_first or header.startswith(("Dataset &", "Backbone &")):
        groups = [(key, list(group)) for key, group in groupby(rows, key=lambda row: row[0])]
        for index, (group_name, group) in enumerate(groups):
            if index:
                lines.append(r"\midrule")
            for n, (_, *cells) in enumerate(group):
                label = (rf"\multirow{{{len(group)}}}{{*}}{{{group_name}}}" if len(group) > 1
                         else group_name) if n == 0 else ""
                lines.append(" & ".join([label, *cells]) + r" \\")
    else:
        lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines += [r"\bottomrule", r"\end{tabular*}", rf"\end{{{float_name}}}"]
    (output / name).write_text("\n".join(lines) + "\n")


def main_ranking_table(groups, output):
    rows = []
    for index, backbone in enumerate(BACKBONES):
        start = index * len(METRICS)
        scores = {method: [value for dataset in DATASETS.values()
                           for value in groups[dataset][method][start:start + len(METRICS)]]
                  for method in METHODS}
        partitioned = [values for method, values in scores.items() if method != "Retrain"]
        best = [max(column) for column in zip(*partitioned, strict=True)]
        for method, values in scores.items():
            cells = []
            for value, winner in zip(values, best, strict=True):
                cell = f"{value:.5f}"
                if method == "Retrain":
                    cell = rf"\underline{{{cell}}}"
                elif value == winner:
                    cell = rf"\textbf{{{cell}}}"
                cells.append(cell)
            rows.append([backbone, method, *cells])
    header = "\n".join([
        r"\multirow{3}{*}{Backbone} & \multirow{3}{*}{Method} & \multicolumn{4}{c}{Epinions} & \multicolumn{4}{c}{Yelp2018} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        r" & & \multicolumn{2}{c}{Recall} & \multicolumn{2}{c}{NDCG} & \multicolumn{2}{c}{Recall} & \multicolumn{2}{c}{NDCG} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r" & & @10 & @20 & @10 & @20 & @10 & @20 & @10 & @20",
    ])
    table(output, "main-benchmark-table.tex", "tab:benchmark-utility",
          r"Full-catalog ranking for retained users after 1\% user deletion. Values are means over three seeds. "
          r"Bold marks the best partitioned method for each backbone, dataset and metric. "
          r"Underlined values give the gold standard, Retrain.",
          header, rows, "llrrrrrrrr", group_first=True)


def main_ablation_table(summary, output):
    means = {(row["dataset"], row["backbone"], row["variant"], row["metric"]): row["mean"] for row in summary}
    rows = []
    for variant, label in ABLATION_VARIANTS.items():
        metric, fmt = ("recall@20", ".3f") if variant == "full" else ("delta_recall@20", "+.3f")
        cells = [f"${100 * means[ds, backbone, variant, metric]:{fmt}}$"
                 for ds in DATASETS for backbone in BACKBONES]
        rows.append([label, *cells])
    header = "\n".join([r"\multirow{2}{*}{Variant} & \multicolumn{2}{c}{Epinions} & \multicolumn{2}{c}{Yelp2018} \\",
                        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r" & DiffNet++ & ODSR & DiffNet++ & ODSR"])
    table(output, "main-ablation-table.tex", "tab:ablation-overview",
          r"Ablations at 1\% user deletion. Full gives mean Recall@20 (\%). Each other row gives the "
          r"mean paired change from Full in percentage points over the same three seeds. "
          r"Negative values indicate lower recall.", header, rows, "lrrrr", wide=False)


def main_timing_table(sweep, output):
    lines = [
        r"\begin{table}[t]", r"\centering\small",
        r"\caption{Wall-clock seconds at 1\% user deletion. Each pair ran on the same GPU with Retrain first. "
        r"Underlined times give the gold standard, Retrain, which uses native scoring for ODSR. "
        r"Mean ratios average the three seedwise ratios.}\label{tab:benchmark-cost}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
        r" & & \multicolumn{3}{c}{Paired updates} \\", r"\cmidrule(lr){3-5}",
        r"Dataset & Seed & SoRecremover ($S$) & Retrain ($R$) & $S/R$ \\", r"\midrule",
    ]
    csv_rows = []
    fields = ("ridge_seconds", "retrain_seconds", "time_ratio")
    for backbone in BACKBONES:
        if csv_rows:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{backbone}}}}} \\")
        for dataset_index, (ds, dataset) in enumerate(DATASETS.items()):
            runs = [r for r in sweep if (r["backbone"], r["dataset"], r["fraction"]) == (backbone, ds, .01)]
            if [r["seed"] for r in runs] != list(SEEDS):
                raise ValueError(f"Expected seeds {SEEDS} for {backbone} on {dataset}")
            if dataset_index:
                lines.append(r"\addlinespace")
            summary = {"seed": "Mean", **{key: mean(run[key] for run in runs) for key in fields}}
            for index, row in enumerate([*runs, summary]):
                ours, retrain, ratio = (row[key] for key in fields)
                label = rf"\multirow{{{len(runs) + 1}}}{{*}}{{{dataset}}}" if index == 0 else ""
                lines.append(rf"{label} & {row['seed']} & {ours:.1f} & \underline{{{retrain:.1f}}} & {ratio:.2f} \\")
                csv_rows.append({"backbone": backbone, "dataset": dataset, "seed": row["seed"],
                                 "sorecremover_seconds": ours, "retrain_seconds": retrain, "time_ratio": ratio})
    lines += [r"\bottomrule\end{tabular*}", r"\end{table}"]
    (output / "main-timing-table.tex").write_text("\n".join(lines) + "\n")
    write_csv(output, "main-timing.csv", csv_rows)


def intervals(root, output):
    scorer_root = root / "sorecremover_component_ablation"
    local_root = root / "sorecremover_component_ablation_local"
    variant_order = ("without_catalog_pooling", "without_low_rank", "without_diffusion",
                     "without_ridge", "without_social_partition")
    rows = []
    for ds, label in DATASETS.items():
        for backbone in BACKBONES:
            src = matched(scorer_root, f"{backbone}-{ds}-{{seed}}.json")
            controls = matched(local_root, f"{backbone}-{ds}-{{seed}}.json") if ds == "epinions" else src
            verify(src, controls)
            result = []
            for name in variant_order:
                runs = controls if name == "without_social_partition" else src
                deltas = [row["variants"][name]["utility"]["recall@20"] -
                          row["variants"]["full"]["utility"]["recall@20"] for row in runs]
                result.append(interval(deltas))
            rows.append([label, backbone, *result])
    table(output, "uncertainty-results.tex", "tab:ablation-intervals",
          r"Exploratory 95\% paired intervals for Recall@20 changes relative to SoRecremover.",
          r"Dataset & Backbone & No pooling & No low-rank & No diffusion & No ridge & Interaction only",
          rows, "llccccc")


def assignment(root, output):
    rows = []
    for ds, label in DATASETS.items():
        runs = matched(root / "popets_revision", f"scope-DiffNet++-{ds}-{{seed}}.json")
        if runs:
            percentages = [100 * row["reassigned_fraction"] for row in runs]
            rows.append([label, *(f"{mean(row[key] for row in runs):.0f}" for key in
                                   ("uniform_refits", "high_activity_refits", "one_shard_refits")),
                         with_sd(percentages, 1)])
    if rows:
        table(output, "assignment-audit-results.tex", "tab:assignment-audit",
              r"Affected shards by request type at 1\% user deletion. Moved is the share of users who switch shards "
              r"after a uniform request and label alignment (mean $\pm$ SD).",
              r"Dataset & Uniform & Active & One shard & Moved (\%)",
              rows, "lrrrr", wide=False)


def assignment_payoff(root, output):
    revision = root / "popets_revision"
    rows = []
    for dataset, label in DATASETS.items():
        runs = matched(revision, f"assignment-payoff-DiffNet++-{dataset}-{{seed}}.json")
        if not runs:
            continue
        scope = matched(revision, f"scope-DiffNet++-{dataset}-{{seed}}.json")
        if scope:
            verify(scope, runs)
        methods = ("social_assignment", "hash_assignment")
        percentages = [
            mean(100 * row[method]["within_shard_pairs"] / row["retained_social_pairs"] for row in runs)
            for method in methods
        ]
        refits = [mean(row[method]["affected_shards"] for row in runs) for method in methods]
        rows.append([label, *(f"{value:.1f}" for value in percentages),
                     " / ".join(f"{value:.1f}" for value in refits)])
    if rows:
        table(output, "assignment-payoff-results.tex", "tab:assignment-payoff",
              r"Within-shard social links and affected shards at 1\% user deletion. The last column "
              r"counts affected shards for the learned and hash shard mappings.",
              r"Dataset & Learned (\%) & Hash (\%) & Affected shards",
              rows, "lrrr", wide=False)


def partition_reassignment(runs):
    after_deletion = [100 * row["reassigned_fraction"] for row in runs]
    restarts = [100 * mean(r["reassigned_fraction"] for r in row["same_graph_restarts"])
                for row in runs]
    return after_deletion, restarts


def partition_and_ranking_audits(root, output):
    revision = root / "popets_revision"
    partition_rows = []
    ranking_rows = []
    for dataset, label in DATASETS.items():
        scope = matched(revision, f"scope-DiffNet++-{dataset}-{{seed}}.json")
        variation = matched(revision, f"partition-variation-DiffNet++-{dataset}-{{seed}}.json")
        rankings = matched(revision, f"neighbor-ranking-DiffNet++-{dataset}-{{seed}}.json")
        if variation:
            if scope:
                verify(scope, variation)
            after_deletion, restarts = partition_reassignment(variation)
            differences = [after - restart for after, restart in zip(after_deletion, restarts, strict=True)]
            partition_rows.append([label, with_sd(after_deletion, 1), with_sd(restarts, 1),
                                   f"{mean(differences):+.1f}"])
        if rankings:
            if variation:
                verify(variation, rankings)
            elif scope:
                verify(scope, rankings)
            for key, cohort in (("former_neighbors", "Former neighbors"),
                                ("other_retained", "Other retained users")):
                rows = [row[key] for row in rankings]
                agreement = []
                for metric, digits in (("mean_top20_overlap", 1), ("identical_ordered_top20", 2)):
                    values = [100 * row[metric] for row in rows]
                    agreement.append(f"{mean(values):.{digits}f} "
                                     f"[{min(values):.{digits}f}, {max(values):.{digits}f}]")
                ranking_rows.append([
                    label, cohort, f"{mean(row['users'] for row in rows):,.0f}",
                    *agreement,
                ])
    if partition_rows:
        table(output, "partition-variation-results.tex", "tab:partition-variation",
              r"Changes in shard membership after deletion and after restarting on the same graph. Rates are "
              r"mean $\pm$ SD after label alignment. Difference is deletion minus restart, in "
              r"percentage points.",
              r"Dataset & Deletion (\%) & Restart (\%) & Difference",
              partition_rows, "lrrr", wide=False)
    if ranking_rows:
        table(output, "neighbor-ranking-results.tex", "tab:neighbor-ranking",
              r"Top-20 agreement under the original and rebuilt shard mappings. Overlap is the percentage "
              r"of shared items. Exact agreement also requires the same order. Brackets show the "
              r"range.",
              r"Dataset & User group & Users & Overlap (\%) & Exact agreement (\%)",
              ranking_rows, "llrrr")


def attribution_scores(root, dataset, backbone):
    revision = root / "popets_revision"
    runs = matched(revision, f"attribution-{backbone}-{dataset}-{{seed}}.json")
    if not runs:
        return []
    paired = matched(revision, f"paired-{backbone}-{dataset}-{{seed}}.json")
    source = matched(root / "sorecremover_component_ablation", f"{backbone}-{dataset}-{{seed}}.json")
    verify(runs, source)
    if paired:
        verify(runs, paired)
    metric = "recall@20"
    return [
        [run["ultrare"]["native"][metric] for run in runs],
        [run["ultrare"]["utility"][metric] for run in runs],
        [run["hash"]["utility"][metric] for run in runs],
        [run["ridge_only"]["utility"][metric] for run in runs],
        [run["sorecremover"]["utility"][metric] for run in paired] if paired else
        [run["variants"]["full"]["utility"][metric] for run in source],
    ]


def attribution(root, output):
    rows = []
    for ds, label in DATASETS.items():
        for backbone in BACKBONES:
            values = attribution_scores(root, ds, backbone)
            if values:
                rows.append([label, backbone, *[f"{mean(v):.5f}" for v in values],
                             interval([a-b for a, b in zip(values[-1], values[2])])])
    if rows:
        table(output, "matched-attribution-results.tex", "tab:matched-attribution",
              r"Effects of scoring and shard mapping on Epinions at 1\% user deletion. UltraRE+ adds "
              r"the retained scorer. The final column gives an exploratory 95\% paired interval.",
              r"Dataset & Backbone & UltraRE & UltraRE+ & Hash & EASE & SoRecremover & SoRecremover $-$ Hash",
              rows, "llrrrrrc")


def matched_comparisons(root):
    revision = root / "popets_revision"
    for ds, label in DATASETS.items():
        for backbone in BACKBONES:
            paths = [revision / f"paired-{backbone}-{ds}-{seed}.json" for seed in SEEDS]
            runs = []
            for seed, path in zip(SEEDS, paths, strict=True):
                if not path.is_file():
                    continue
                run = read(path)
                if (run["dataset"], run["backbone"], run["seed"], run["mode"]) != (ds, backbone, seed, "paired"):
                    raise ValueError(f"Unexpected comparison identity in {path}")
                runs.append(run)
            if runs:
                yield label, backbone, runs


def paired_effects(runs):
    deltas = [run["sorecremover"]["utility"]["recall@20"] - run["retrain"]["utility"]["recall@20"]
              for run in runs]
    ratios = [run["sorecremover"]["seconds"] / run["retrain"]["seconds"] for run in runs]
    return deltas, ratios


def matched_timing(root, output):
    ranking_rows, timing_rows = [], []
    for label, backbone, runs in matched_comparisons(root):
        setting = f"{label}, {backbone}"
        ours = [run["sorecremover"] for run in runs]
        retrain = [run["retrain"] for run in runs]
        native = mean(row["native"]["recall@20"] for row in retrain)
        recall_s, recall_r = [mean(row["utility"]["recall@20"] for row in group) for group in (ours, retrain)]
        time_s, time_r = [mean(row["seconds"] for row in group) for group in (ours, retrain)]
        deltas, ratios = paired_effects(runs)
        ranking_rows.append(rf"{setting} & {len(runs)} & \underline{{{native:.5f}}} & "
                            rf"{recall_s:.5f} & \underline{{{recall_r:.5f}}} \\")
        uncertainty = interval(deltas) if len(runs) == len(SEEDS) else "---"
        timing_rows.append(rf"{setting} & {time_s:.1f} & \underline{{{time_r:.1f}}} & "
                           rf"{mean(ratios):.2f} & {uncertainty} \\")
    if ranking_rows:
        start = r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}"
        lines = [r"\begin{table}[!tbp]", r"\centering\small\setlength{\tabcolsep}{3pt}",
                 r"\caption{Separate fits at 1\% deletion. Both SoRecremover ($S$) and Retrain ($R$) rebuild "
                 r"the shared scorer inside the timer. Order alternates by seed. Native gives Retrain's backbone "
                 r"Recall@20. $\Delta$ is the exploratory 95\% paired interval for $S-R$ in Recall@20. Dashes "
                 r"mark pilots. Underlined values mark the gold standard, Retrain.}\label{tab:matched-scorer}",
                 start, r"\toprule", r" &  & \multicolumn{3}{c}{Recall@20} \\", r"\cmidrule(lr){3-5}",
                 r"Dataset, backbone & Runs & Native & $S$ & $R$ \\", r"\midrule", *ranking_rows,
                 r"\bottomrule", r"\end{tabular*}", r"\par\smallskip", start, r"\toprule",
                 r" & \multicolumn{2}{c}{Time (s)} &  &  \\", r"\cmidrule(lr){2-3}",
                 r"Dataset, backbone & $S$ & $R$ & $S/R$ & $\Delta$ \\", r"\midrule", *timing_rows,
                 r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
        (output / "matched-scorer-results.tex").write_text("\n".join(lines) + "\n")


def numerical_checks(root, output):
    revision = root / "popets_revision"
    reuse_rows = []
    for backbone in BACKBONES:
        runs = matched(revision, f"reuse-{backbone}-epinions-{{seed}}.json")
        for index, run in enumerate(runs, 1):
            reuse_rows.append([
                backbone, str(index), str(run["refits"]),
                f"{run['selective_seconds']:.1f}", f"{run['fresh_seconds']:.1f}",
                scientific(run["max_score_difference"]), f"{100*run['identical_top20']:.2f}",
            ])
    if reuse_rows:
        table(output, "reuse-check-results.tex", "tab:reuse-check",
              r"Training one shard model or all ten on Epinions at 1\% user deletion. "
              r"Each request targets one shard. Both times include rebuilding the scorer.",
              r"Backbone & Run & Shards & \shortstack{One\\(s)} & \shortstack{All\\(s)} & \shortstack{Max. score\\difference} & \shortstack{Top-20\\agree. (\%)}",
              reuse_rows, "lrrrrrr", wide=False)
    parallel = matched(revision, "parallel-epinions-{seed}.json")
    if parallel:
        rows = []
        for key in ("1", "2"):
            runs = [run[key] for run in parallel]
            rows.append([key, *(f"{mean(run[k] for run in runs):.1f}" for k in
                                ("expert_seconds", "wall_seconds", "sum_fit_seconds")),
                         with_sd([run["utility"]["recall@20"] for run in runs], 5)])
        table(output, "parallel-audit-results.tex", "tab:parallel-audit",
              r"One- and two-GPU retraining on DiffNet++/Epinions. Total time includes scorer "
              r"reconstruction. Recall@20 is mean $\pm$ SD.",
              r"GPUs & \shortstack{Training\\wall (s)} & \shortstack{Total\\(s)} & \shortstack{Training\\sum (s)} & Recall@20",
              rows, "lrrrr", wide=False)


def ridge_audit(root, output):
    rows, fixed_rows = [], []
    for ds, label in DATASETS.items():
        files = [root / "popets_revision" / f"ridge-audit-{ds}-{seed}.json" for seed in SEEDS]
        runs = [read(file) for file in files if file.is_file()]
        if not runs:
            continue
        for cap in runs[0]["caps"]:
            results = [run["caps"][cap] for run in runs]
            rows.append([label, str(len(runs)), cap, f"{mean(run['count'] for run in results):.0f}",
                         f"{mean(run['utility']['recall@20'] for run in results):.5f}",
                         f"{100*mean(run['test_positive_coverage'] for run in results):.1f}",
                         f"{mean(run['seconds'] for run in results):.1f}"])
        results = [run["fixed_catalog"] for run in runs]
        fixed_rows.append([label, str(len(runs)), f"{mean(run['refit_seconds'] for run in results):.1f}",
                           f"{mean(run['downdate_seconds'] for run in results):.1f}",
                           scientific(max(run["maximum_coefficient_difference"] for run in results)),
                           f"{mean(run['changed_items'] for run in results):.0f}"])
    if rows:
        table(output, "ridge-catalog-results.tex", "tab:ridge-catalog",
              r"Standalone EASE ranking quality and wall-clock fit time by catalog size. Coverage is the share of test interactions with an "
              r"item in the fitted catalog.",
              r"Dataset & Runs & Cap & \shortstack{Items\\fitted} & Recall@20 & \shortstack{Coverage\\(\%)} & Fit (s)",
              rows, "lrrrrrr", wide=False)
        table(output, "ridge-downdate-results.tex", "tab:ridge-downdate",
              r"Wall-clock time for a fixed-catalog EASE update and fresh fit. Error is the maximum absolute coefficient "
              r"difference. Catalog difference counts items present in only one of the original and "
              r"rebuilt catalogs.",
              r"Dataset & Runs & \shortstack{Fresh\\fit (s)} & \shortstack{Downdate\\(s)} & Max. error & \shortstack{Catalog\\difference}",
              fixed_rows, "lrrrrr", wide=False)


def learning_rates(root, output):
    rows = []
    for ds, label in DATASETS.items():
        base = matched(root / "diffnet_retraining_extension", f"{ds}_lr0.002_{{seed}}.json")
        candidates = [(rate, matched(root / "popets_revision", f"lr-{ds}-{{seed}}-{rate}.json"))
                      for rate in (".004", ".008")]
        if not base or not all(runs for _, runs in candidates):
            continue
        rates = [("0.002", base), *candidates]
        selected = [max(rates, key=lambda entry: entry[1][i]["budgets"]["30"]["validation_recall_at_20"])[0]
                    for i in range(len(base))]
        for rate, runs in rates:
            verify(runs, base)
            budget = [run["budgets"]["30"] for run in runs]
            rows.append([label, f"{float(rate):.3f}",
                         with_sd([row["validation_recall_at_20"] for row in budget], 5),
                         with_sd([row["utility"]["recall@20"] for row in budget], 5),
                         str(selected.count(rate))])
    if rows:
        table(output, "extended-lr-results.tex", "tab:extended-lr",
              r"DiffNet++ learning-rate sensitivity at 30 epochs (mean $\pm$ SD).",
              r"Dataset & \shortstack{Learning\\rate} & \shortstack{Validation\\Recall@20} & \shortstack{Test\\Recall@20} & \shortstack{Runs\\selected}",
              rows, "lrrrr", wide=False)


def expanded_grid_scoring(root, output):
    ds = "yelp2018"
    folder = root / "popets_revision"
    native = matched(root / "diffnet_scorer_audit", f"{ds}_{{seed}}.json")
    new_paths = [folder / f"expanded-scorer-{ds}-{seed}.json" for seed in SEEDS[1:]]
    if not native or not all(path.is_file() for path in new_paths):
        return
    new = [read(path) for path in new_paths]
    verify(new, native[1:])
    for run in new:
        lr = run["learning_rate"]
        seed = run["seed"]
        candidate = read(folder / f"lr-{ds}-{seed}-.004.json")
        assert lr == .004
        expected = candidate["budgets"]["30"]["validation_recall_at_20"]
        measured = run["training"]["best_validation_recall_at_20"]
        if abs(measured - expected) > 1e-8:
            raise ValueError("Expanded-grid replay did not recover the selected checkpoint")
    original = [row["results"]["30"]["full_with_retained_scorer"] for row in native]
    expanded = [original[0], *(row["retained_scorer"] for row in new)]
    rows = [[name, *(with_sd([r[metric] for r in records], 5)
                     for metric in ("recall@20", "ndcg@20"))]
            for name, records in (("Original grid", original), ("Expanded grid", expanded))]
    table(output, "expanded-grid-scorer-results.tex", "tab:expanded-grid-scorer",
          r"DiffNet++ on Yelp2018 with the original and expanded learning-rate grids (mean $\pm$ "
          r"SD).",
          r"Grid & Recall@20 & NDCG@20", rows, "lrr", wide=False)


BLUE = "#165681"
ORANGE = "#a54416"
GRAY = "#69747b"
TEAL = "#007C78"
GOLD = "#C68C22"
CORAL = "#C96A57"
METHOD_COLORS = {
    "Retrain": "#536273",
    "RecEraser": "#D08B35",
    "GraphEraser": "#527EB8",
    "GUIDE-Fast": "#A7659B",
    "UltraRE": "#68894C",
    "EEMU adaptation": "#C66560",
    "SoRecremover": TEAL,
}
SERIES = ((BLUE, "o", "-"), (ORANGE, "s", "--"))
RATES = (0.001, 0.005, 0.01, 0.05, 0.10)
USER_COUNTS = {"epinions": 18_202, "yelp2018": 45_919}


def save_figure(fig, output, name):
    import matplotlib.pyplot as plt

    fig.savefig(output / name, metadata={"CreationDate": None})
    plt.close(fig)


def parity_line(axis, value, vertical=True):
    line = axis.axvline if vertical else axis.axhline
    line(value, color=GRAY, ls=(0, (3, 3)), lw=0.85)


def assignment_ranking_figure(root, output):
    import matplotlib.pyplot as plt

    revision = root / "popets_revision"
    audits = []
    for dataset in DATASETS:
        partition = matched(revision, f"partition-variation-DiffNet++-{dataset}-{{seed}}.json")
        rankings = matched(revision, f"neighbor-ranking-DiffNet++-{dataset}-{{seed}}.json")
        if not partition or not rankings:
            return
        verify(partition, rankings)
        audits.append((partition_reassignment(partition), rankings))

    fig, (shards, ranking) = plt.subplots(1, 2, sharey=True, figsize=(7, 2.30), layout="constrained")
    for row, (reassignment, rankings) in enumerate(audits):
        for series, values in enumerate(reassignment):
            color = ("#5578B4", "#C96A57")[series]
            label = ("After user deletion", "Same-graph restarts")[series]
            shards.barh(row + (-0.14, 0.14)[series], mean(values), height=0.23,
                        xerr=stdev(values), color=color, capsize=2, label=label if row == 0 else None)
        for series, cohort in enumerate(("former_neighbors", "other_retained")):
            color = ("#2C8C82", "#8868B2")[series]
            label = ("Former social neighbors", "Other retained users")[series]
            overlap = [100 * run[cohort]["mean_top20_overlap"] for run in rankings]
            center = mean(overlap)
            ranking.barh(row + (-0.14, 0.14)[series], center, height=0.23,
                         xerr=[[center - min(overlap)], [max(overlap) - center]],
                         color=color, capsize=2, label=label if row == 0 else None)
    shards.set(title="(a) Changes in shard membership", xlabel="Retained users changing shards (%)",
               xlim=(0, 45), xticks=(0, 10, 20, 30, 40),
               yticks=range(len(audits)), yticklabels=DATASETS.values(), ylim=(1.45, -0.45))
    ranking.set(title="(b) Top-20 item overlap", xlabel="Items shared by both lists (%)",
                 xlim=(0, 100), xticks=(0, 25, 50, 75, 100))
    for axis in (shards, ranking):
        axis.grid(axis="x")
        axis.set_title(axis.get_title(), pad=24)
        axis.legend(loc="lower left", bbox_to_anchor=(0, 1.0),
                    ncols=2, columnspacing=0.8, handletextpad=0.4,
                    borderaxespad=0.3, fontsize=7)
    save_figure(fig, output, "assignment-ranking-audit.pdf")


def matched_figure(root, output):
    import matplotlib.pyplot as plt

    comparisons = list(matched_comparisons(root))
    if not comparisons:
        return
    fig, (utility, timing) = plt.subplots(1, 2, figsize=(7, 2.34), layout="constrained", sharey=True)
    labels = []
    for row, (dataset, backbone, runs) in enumerate(comparisons):
        labels.append(f"{dataset} / {backbone} ({len(runs)})")
        deltas, ratios = paired_effects(runs)
        center = 100 * mean(deltas)
        ratio = mean(ratios)
        replicated = len(runs) == len(SEEDS)
        color = "#366CA3" if replicated else GOLD
        margin = 100 * paired_margin(deltas) if replicated else None
        utility.barh(row, center, height=0.58, xerr=margin, color=color, capsize=2)
        timing.barh(row, ratio, height=0.58, color=color)
        timing.annotate(f"{ratio:.2f}", (ratio, row), xytext=(6, 0), textcoords="offset points", va="center")
    utility.set(title="(a) Ranking quality", yticks=range(len(labels)), yticklabels=labels,
                ylim=(len(labels) - 0.5, -0.5), xlabel="Recall@20 difference (pp)")
    timing.set(title="(b) Unlearning time", xlabel="Unlearning time ratio")
    timing.margins(x=0.20)
    for axis, parity in ((utility, 0), (timing, 1)):
        parity_line(axis, parity)
        axis.grid(axis="x")
    save_figure(fig, output, "matched-retraining-tradeoff.pdf")


def benchmark_ranking_figure(groups, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(7, 3.8),
                             layout="constrained")
    textures = ("", "//")
    for column, label in enumerate(DATASETS.values()):
        methods = groups[label]
        ticks = range(len(methods))
        colors = [METHOD_COLORS[method] for method in methods]
        axes[0, column].set_title(label)
        for row, metric in enumerate(("Recall@20", "NDCG@20")):
            axis = axes[row, column]
            for index, texture in enumerate(textures):
                score_index = 2 * row + 1 + 4 * index
                scores = [100 * values[score_index] for values in methods.values()]
                axis.bar([tick + (-0.19, 0.19)[index] for tick in ticks], scores,
                         width=0.36, color=colors, hatch=texture,
                         edgecolor="#ffffff", linewidth=0.35)
            axis.grid(axis="y")
            if column == 0:
                axis.set_ylabel(f"{metric} (%)")
        labels = [name.replace(" adaptation", "\nadaptation") for name in methods]
        axes[1, column].set_xticks(ticks, labels, rotation=35, ha="right", fontsize=7)
    handles = [Patch(facecolor=GRAY, edgecolor="white", hatch=texture, label=backbone)
               for backbone, texture in zip(BACKBONES, textures, strict=True)]
    fig.legend(handles=handles, loc="outside lower center", ncols=2)
    save_figure(fig, output, "benchmark-ranking.pdf")


def benchmark_radar_figure(root, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    sweep = root / "owner_ridge_deletion_sweep"
    groups = {(dataset, backbone): matched(sweep, f"{backbone}-{dataset}-{{seed}}-0.01.json")
              for dataset in DATASETS for backbone in BACKBONES}
    if not all(groups.values()):
        return

    # Equal-length spokes with an explicit common origin of 80 index points.
    directions = ((-sqrt(3) / 2, 0.5), (sqrt(3) / 2, 0.5), (0, -1))
    floor, ceiling = 80, 140
    colors = {"DiffNet++": "#4E55A2", "ODSR": "#A74612"}

    def point(direction, index):
        radius = (index - floor) / (ceiling - floor)
        return tuple(radius * coordinate for coordinate in direction)

    def outline(indices):
        vertices = [point(direction, index) for direction, index in zip(directions, indices, strict=True)]
        return tuple(zip(*vertices, vertices[0]))

    fig, axes = plt.subplots(2, 2, figsize=(7, 5.25))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.105, top=0.86,
                        wspace=0.08, hspace=0.37)
    for row, (dataset, name) in enumerate(DATASETS.items()):
        for column, backbone in enumerate(BACKBONES):
            axis = axes[row, column]
            color = colors[backbone]
            runs = groups[dataset, backbone]
            indices = [100 * mean(run["ridge"][metric] for run in runs)
                       / mean(run["retrain"][metric] for run in runs)
                       for metric in ("recall@20", "ndcg@20")]
            indices.append(100 * mean(run["retrain_seconds"] for run in runs)
                           / mean(run["ridge_seconds"] for run in runs))
            if not all(floor <= index <= ceiling for index in indices):
                raise ValueError(f"Radar scale excludes {dataset}/{backbone} scores: {indices}")

            axis.set(aspect="equal", xlim=(-1.78, 1.78), ylim=(-1.40, 0.55))
            axis.axis("off")
            axis.set_title(f"{name} / {backbone}", fontsize=12, fontweight="bold", pad=8)
            for level in (120, 140):
                axis.plot(*outline([level] * 3), color="#bdcbd0", lw=0.75, zorder=0)
            for direction in directions:
                axis.plot([0, direction[0]], [0, direction[1]], color="#bdcbd0", lw=0.75, zorder=0)
            axis.fill(*outline(indices), color=color, alpha=0.15, lw=0)
            axis.plot(*outline([100] * 3), color="#46545b", ls=(0, (4, 2)), lw=1.25, zorder=2)
            axis.plot(*outline(indices), color=color, lw=1.85, zorder=3)
            for direction, index in zip(directions, indices, strict=True):
                axis.plot(*point(direction, index), marker="o", ms=5.1, mfc=color, mec="white",
                          mew=0.85, zorder=5)

            for level in (80, 100, 120, 140):
                _, y = point(directions[2], level)
                axis.text(0.28, y, str(level), fontsize=8.0, color="#46545b",
                          va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.6))

            labels = (("Recall@20", -1.27, 0.37), ("NDCG@20", 1.27, 0.37),
                      ("Update speed", 0, -1.14))
            for (label, x, y), index in zip(labels, indices, strict=True):
                axis.text(x, y, label, fontsize=9.3, ha="center", va="center")
                axis.text(x, y - 0.20, f"{index:.1f}", color=color, fontsize=11,
                          fontweight="bold", ha="center", va="center")

    handles = [
        *(Line2D([], [], color=colors[backbone], marker="o", lw=1.85, ms=5.1,
                 label=f"SoRecremover / {backbone}") for backbone in BACKBONES),
        Line2D([], [], color="#46545b", ls=(0, (4, 2)), lw=1.25, label="Retrain reference (100)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncols=3,
               fontsize=9.5, handlelength=1.9, columnspacing=1.3, frameon=False)
    fig.text(0.5, 0.065, "Index, Retrain = 100. Higher is better on every axis.",
             ha="center", va="center", color="#263740", fontsize=9.5)
    fig.text(0.5, 0.030, "Scale starts at 80. A speed index of 120 means 1.20× the update speed.",
             ha="center", va="center", color="#46545b", fontsize=9)
    save_figure(fig, output, "benchmark-radar.pdf")


def sweep_figure(root, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    sweep = root / "owner_ridge_deletion_sweep"
    rates = [100 * rate for rate in RATES]
    groups = {
        (dataset, backbone): [matched(sweep, f"{backbone}-{dataset}-{{seed}}-{rate}.json")
                              for rate in RATES]
        for dataset in DATASETS for backbone in BACKBONES
    }
    if not all(all(group) for group in groups.values()):
        return
    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(7, 3.8), layout="constrained")
    for column, (dataset, label) in enumerate(DATASETS.items()):
        utility, timing = axes[:, column]
        utility.set_title(label)
        for backbone, (color, marker, _) in zip(BACKBONES, SERIES, strict=True):
            runs = groups[dataset, backbone]
            for key, method, style in (("ridge", "SoRecremover", "-"), ("retrain", "Retrain", "--")):
                recall = [100 * mean(run[key]["recall@20"] for run in condition) for condition in runs]
                seconds = [mean(run[f"{key}_seconds"] for run in condition) for condition in runs]
                series = dict(color=color, marker=marker, ls=style, label=f"{backbone} / {method}")
                utility.plot(rates, recall, **series)
                timing.plot(rates, seconds, **series)
        timing.set(xscale="log", yscale="log", xticks=rates,
                   xticklabels=[f"{rate:g}" for rate in rates], xlabel="User deletion ratio (%)",
                   yticks=(40, 100, 200, 400, 600))
        timing.yaxis.set_major_formatter(ScalarFormatter())
        timing.yaxis.set_minor_formatter(NullFormatter())
        for axis in (utility, timing):
            axis.grid(axis="y")
            axis.tick_params(axis="x", which="minor", bottom=False)
    axes[0, 0].set_ylabel("Recall@20 (%)")
    axes[1, 0].set_ylabel("Unlearning time (s)")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    save_figure(fig, output, "deletion-rate-trends.pdf")


def scorer_attribution_figure(root, output):
    import matplotlib.pyplot as plt

    scores = [attribution_scores(root, "epinions", backbone) for backbone in BACKBONES]
    if not all(scores):
        return
    fig, (scorer, assignment_axis) = plt.subplots(1, 2, sharey=True, figsize=(7, 2.25), layout="constrained")
    for row, (native, augmented, hashed, _, learned) in enumerate(scores):
        left, right = 100 * mean(native), 100 * mean(augmented)
        scorer.barh(row - 0.14, left, height=0.23, color="#5A759A",
                    label="Native UltraRE" if row == 0 else None)
        scorer.barh(row + 0.14, right, height=0.23, color=CORAL,
                    label="With scoring stages" if row == 0 else None)
        for value, position in ((left, row - 0.14), (right, row + 0.14)):
            scorer.annotate(f"{value:.2f}", (value, position), xytext=(4, 0),
                            textcoords="offset points", va="center")
        deltas = [100 * (social - hashed_score) for social, hashed_score in zip(learned, hashed, strict=True)]
        center = mean(deltas)
        assignment_axis.barh(row, center, height=0.32, xerr=paired_margin(deltas),
                             color="#7D63A7", capsize=2)
        assignment_axis.annotate(f"{center:+.2f}", (center, row), xytext=(0, 9), textcoords="offset points",
                                 ha="center", va="bottom")
    scorer.set(title="(a) Add scoring stages to UltraRE", xlabel="Recall@20 (%)",
               yticks=range(len(BACKBONES)), yticklabels=BACKBONES, ylim=(1.55, -0.90),
               xlim=(0, 8.4), xticks=(0, 2, 4, 6, 8))
    assignment_axis.set(title="(b) Use the learned shard mapping", xlabel="Recall@20 difference (pp)",
                        xlim=(-0.08, 0.50), xticks=(0, 0.1, 0.2, 0.3, 0.4))
    scorer.legend(loc="upper right")
    parity_line(assignment_axis, 0)
    for axis in (scorer, assignment_axis):
        axis.grid(axis="x")
    save_figure(fig, output, "scorer-attribution.pdf")


def expected_coverage(users, shards, max_removed):
    size, remainder = divmod(users, shards)
    sizes = [size + 1] * remainder + [size] * (shards - remainder)
    coverage = []
    for removed in range(max_removed + 1):
        missed = [prod((users - shard - i) / (users - i) for i in range(removed)) for shard in sizes]
        coverage.append(sum(1 - probability for probability in missed))
    return coverage


def coverage_figure(root, output):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(3.42, 2.17), layout="constrained")
    for (dataset, label), (color, marker, line) in zip(DATASETS.items(), SERIES, strict=True):
        n_users = USER_COUNTS[dataset]
        counts = expected_coverage(n_users, 10, round(0.005 * n_users))
        axis.plot([100 * n / n_users for n in range(len(counts))], counts, color=color, ls=line, label=label)
        runs = matched(root / "owner_ridge_deletion_sweep", f"DiffNet++-{dataset}-{{seed}}-0.001.json")
        if runs:
            axis.plot(0.1, mean(run["affected_shards"] for run in runs), marker=marker, color=color, ls="none")
    axis.set(xlabel="User deletion ratio (%)", ylabel="Affected shards", xlim=(0, 0.505), ylim=(0, 10.6),
             xticks=(0, 0.1, 0.2, 0.3, 0.4, 0.5), yticks=(0, 2, 4, 6, 8, 10))
    axis.grid(axis="y")
    axis.legend(loc="lower right")
    save_figure(fig, output, "shard-coverage.pdf")


def timing_breakdown_figure(root, output):
    import matplotlib.pyplot as plt

    order = [(dataset, backbone) for dataset in DATASETS for backbone in BACKBONES]
    runs = [[ridge_run(root, backbone, dataset, seed) for seed in SEEDS] for dataset, backbone in order]
    training = [mean(trial["expert_refit_seconds"] for trial in group) for group in runs]
    scoring = [mean(trial["scorer_rebuild_seconds"] for trial in group) for group in runs]
    fig, axis = plt.subplots(figsize=(7, 1.99), layout="constrained")
    rows = range(len(runs))
    axis.barh(rows, training, height=0.45, color="#27786D", label="Shard retraining")
    axis.barh(rows, scoring, left=training, height=0.45, color="#DBA65D", label="Scorer reconstruction")
    for row, (first, second) in enumerate(zip(training, scoring, strict=True)):
        total = first + second
        axis.annotate(f"{total:.1f} s", (total, row), xytext=(5, 0),
                      textcoords="offset points", va="center")
    axis.set(yticks=rows, yticklabels=[f"{DATASETS[ds]} / {bb}" for ds, bb in order],
             ylim=(len(runs) - 0.55, -0.55), xlim=(0, 310), xlabel="Unlearning time (s)")
    axis.grid(axis="x")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.23), ncols=2)
    save_figure(fig, output, "timing-breakdown.pdf")


def ridge_cost_figure(root, output):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(3.42, 2.17), layout="constrained")
    for (dataset, label), (color, marker, line) in zip(DATASETS.items(), SERIES, strict=True):
        paths = [root / "popets_revision" / f"ridge-audit-{dataset}-{seed}.json" for seed in SEEDS]
        runs = [read(path) for path in paths if path.is_file()]
        if not runs:
            continue
        caps = sorted(runs[0]["caps"], key=int)
        times = [mean(run["caps"][cap]["seconds"] for run in runs) for cap in caps]
        recall = [100 * mean(run["caps"][cap]["utility"]["recall@20"] for run in runs) for cap in caps]
        axis.plot(times, recall, color=color, marker=marker, ls=line, label=label)
    axis.set(xscale="log", xticks=(1, 3, 10, 30, 100), xticklabels=(1, 3, 10, 30, 100),
             xlim=(0.9, 105), ylim=(5.5, 7.0), yticks=(5.5, 6.0, 6.5, 7.0),
             xlabel="Wall-clock fit time (s)", ylabel="Recall@20 (%)")
    axis.tick_params(axis="x", which="minor", bottom=False)
    axis.grid(axis="y")
    axis.legend(loc="lower right")
    save_figure(fig, output, "ridge-cost.pdf")


def render_figures(root, output, benchmark_scores):
    from matplotlib import rc_context

    with rc_context({
        "font.family": "DejaVu Sans", "font.size": 8.6, "axes.titlesize": 9.4,
        "axes.labelsize": 8.6, "legend.fontsize": 8.1, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "axes.axisbelow": True, "grid.color": "#dce2e6", "grid.linewidth": 0.6,
        "lines.linewidth": 1.25, "lines.markersize": 4.3, "pdf.fonttype": 42,
    }):
        for figure in (assignment_ranking_figure, matched_figure, benchmark_radar_figure, sweep_figure,
                       scorer_attribution_figure, coverage_figure, timing_breakdown_figure, ridge_cost_figure):
            figure(root, output)
        benchmark_ranking_figure(benchmark_scores, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plots", action="store_true", help="Also render the manuscript's result figures as PDFs.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for summary in (intervals, assignment, assignment_payoff, partition_and_ranking_audits, attribution, matched_timing,
                    numerical_checks, ridge_audit, learning_rates, expanded_grid_scoring):
        summary(args.results, args.output)
    ranking = primary_results(args.results, args.output)
    main_ranking_table(ranking, args.output)
    main_ablation_table(ablation_results(args.results, args.output), args.output)
    scorer_results(args.results, args.output)
    main_timing_table(deletion_results(args.results, args.output), args.output)
    baseline_rows = comparison_rows(args.results / "partition_baseline_deletion_sweep",
                                    args.results / "owner_ridge_deletion_sweep", args.results)
    if any(row["paired_seeds"] != len(SEEDS) for row in baseline_rows):
        raise ValueError("Incomplete matched baseline deletion sweep")
    write_csv(args.output, "partition-baseline-ratios.csv", baseline_rows)
    if args.plots:
        render_figures(args.results, args.output, ranking)
