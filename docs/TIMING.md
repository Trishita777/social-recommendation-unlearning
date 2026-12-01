# Interpreting the timing results

All times are wall-clock seconds. In Table 4, a timing pair is one Retrain run and one SoRecremover run with the same backbone, data split, deleted users, and GPU. For example, at seed 42 on DiffNet++ and Epinions, `39.6 / 44.5 = 0.89` after rounding. SoRecremover took about 11% less time on that request. For each backbone and dataset the paper computes the ratio separately for each seed, then averages those three ratios. Test ranking and the original model setup are outside the timer. The GPUs were shared, and the records do not measure concurrent server load. [Seed-level times](../results/paper/main-timing.csv)

| Experiment | Deletion and reference | Timer and order |
| --- | --- | --- |
| User deletion ratio sweep | Uniform users. The 1% requests cover all ten shards. Retrain uses native ODSR scores or, for DiffNet++, the same retained scoring stages as SoRecremover. | Retrain first in every pair. Time includes model training with validation and the scorer used for deployment. For native ODSR, the separate graph constructed solely for final evaluation is built after the timer. |
| Shared-scoring comparison | Uniform 1% requests and the same splits and deletion sets as the sweep. Each method rebuilds and calibrates all retained scoring stages. | Separately executed fits. Retrain runs first for even seeds and SoRecremover first for odd seeds. The native Retrain column reports utility from the same backbone, not an additional timed run. |
| Shard-reuse audit | 1% of Epinions users drawn from one shard. Compare rebuilding one shard plus the scorer with rebuilding ten shards plus the scorer. | The original nine reusable models and the retained scoring graph exist before timing. Selective updates run first. The saved totals do not break the scorer into stages. |
| Earlier benchmark replay | Original 30-epoch benchmark records, including separately scheduled method runs. | Earlier absolute times are useful for describing that replay. Use the paired sweep or shared-scoring runs for method-to-method timing ratios. |
| Standalone EASE | A double-precision CPU model using six threads. One experiment reselects the catalog by retained counts; another holds the original catalog fixed. | Both fresh fits time Gram construction, Cholesky inversion, and coefficient formation. Catalog selection and test evaluation are outside these timers. The fixed-catalog downdate begins with the original inverse already computed and times the inverse update plus coefficient formation. |

## Reconcile the Epinions results

- **ODSR.** SoRecremover and Retrain average 86.1 and 95.3 seconds in the sweep, and 234.3 and 226.7 seconds when both use shared scoring. The three requests have matching split, social, and deletion hashes. The sweep uses PyTorch 2.13 with CUDA 13.0 and the second experiment uses PyTorch 2.15 with CUDA 13.2 on a different server. Within the latter experiment, the added Retrain scorer takes 3.4 seconds on average and fitting SoRecremover's shards takes 230.4 seconds. The independent earlier native Retrain replay averages 396.6 seconds over runs of 336.1, 321.8 and 532.0 seconds. These experiments do not identify a cause for the remaining variance.
- **DiffNet++.** The three sweep pairs have a mean time ratio of 0.90. Seed 42 alone gives 39.6 seconds for SoRecremover and 44.5 seconds for Retrain. The separate, single completed shared-scoring pair for that seed gives 54.6 and 42.4 seconds, a ratio of 1.29, even on the same host/software stack. The faster method differs between these executions. The one-pair pilot cannot establish a reproducible timing advantage.
- **Single-shard requests.** At seed 42, selective refitting takes 55.4 seconds against 56.9 seconds for refitting all ten on that particular request. The 35.9-second earlier average and the 39.8-second sweep average are from different runs and uniformly sampled requests. A one-shard total includes rebuilding the global scorer. The measurements cannot establish the time of that single shard or attribute the small difference in two runs to a particular overhead.
- **EASE, cap of 16,384.** Reselecting catalog items after deletion gives fresh fits of 14.5, 45.6 and 52.9 seconds (mean 37.7). Later in each run, using the original catalog gives fresh fits of 15.4, 15.5 and 15.8 seconds (mean 15.6). Although both catalogs have 16,384 columns, an average of 255 item IDs belong to just one of the two sets. The matched update of the original inverse takes 2.1 seconds on average. The timings do not separate the effects of catalog identity from the non-randomized execution order.

## Reproduce from the bundled records

Table 4 reports all 12 seed-level pairs from the uniform 1% sweep on Epinions and Yelp2018. For each backbone and dataset, the mean ratio is the average of the three SoRecremover/Retrain time ratios computed before rounding. [Table 4 data](../results/paper/main-timing.csv)

From the repository root, run `python scripts/report_timing.py`. It uses the Python standard library, prints individual times and means, and verifies split, social and deletion hashes where those fields apply. The single-shard comparison uses distinct deletion sets of the same size. No model training or additional downloads are required.

The paths below are relative to `results/partition_social/`.

| Series | Files and fields |
| --- | --- |
| Uniform deletion sweep | `owner_ridge_deletion_sweep/{backbone}-epinions-{seed}-0.01.json`, fields `ridge_seconds` and `retrain_seconds`. |
| Shared-scoring fits | `popets_revision/paired-{backbone}-epinions-{seed}.json`, fields `sorecremover.seconds`, `retrain.seconds`, `sorecremover.refit_seconds` and `retrain.scorer_seconds`. On Epinions there are three ODSR pairs and one completed DiffNet++ pair. |
| Single-shard requests | `popets_revision/reuse-{backbone}-epinions-{seed}.json`, fields `selective_seconds` and `fresh_seconds`. |
| Earlier replay | For ODSR Retrain, index `benchmark_runs.json` directly by `ODSR/epinions/{seed}/retrain` and read `methods.retrain.update_seconds`. For the DiffNet++ partitioned model, read `update_seconds` from `owner_shard_ridge/diffnet_epinions_{seed}.json`. |
| Standalone ridge | `popets_revision/ridge-audit-epinions-{seed}.json`, fields `caps["16384"].seconds`, `fixed_catalog.refit_seconds`, `fixed_catalog.downdate_seconds` and `fixed_catalog.changed_items`. |
