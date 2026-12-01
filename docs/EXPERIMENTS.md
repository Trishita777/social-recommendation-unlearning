# Experiment guide

The primary benchmark crosses two backbones (DiffNet++ and ODSR), two datasets (Epinions and Yelp2018), and seeds 42, 43 and 44. Each 1% request removes the selected users, their item interactions and their incident social links. The main shard configuration has ten shards. The reported rankings use held-out test interactions for retained users. Score blending and checkpoint selection use validation data.

The result exporter writes the paper’s Table 1, Table 4 and main ablation table to `regenerated/main-benchmark-table.tex`, `regenerated/main-timing-table.tex` and `regenerated/main-ablation-table.tex`. The four [published CSV summaries](../results/paper) match the exporter’s outputs of the same names. Ranking scores and changes in the CSVs are on a 0–1 scale. The main ablation table expresses changes in percentage points.

For Table 4, the exporter uses the 12 uniform 1% deletion pairs from `owner_ridge_deletion_sweep/`. In `main-timing.csv`, each numeric seed identifies one pair. Each `Mean` row averages the three elapsed times for each method and the three within-seed time ratios separately. Table 8 gives the records removed by each seed’s deletion request. Rebuild its counts from the downloaded data with `python scripts/verify_popets_artifact.py --output regenerated` and read `regenerated/dataset-and-deletion-counts.csv`.

## Which command reproduces which comparison?

Run each script from the repository root. The `--help` output gives the full argument list. Place new runs in `rerun/` so they remain separate from the saved evidence under `results/partition_social/`.

| Paper comparison | Entry point | Recorded evidence under `results/partition_social/` |
| --- | --- | --- |
| Primary 1% rankings on both backbones and datasets | `run_partition_social.py` and, for the validation-selected DiffNet++ Retrain reference, `run_diffnet_scorer_audit.py` | `benchmark_runs.json`, `owner_shard_ridge/`, `odsr_epinions_ridge/`, `diffnet_scorer_audit/` |
| Uniform user deletion ratios and paired wall-clock times | `run_owner_ridge_deletion_sweep.py`; `run_partition_deletion_sweep.py` for the additional RecEraser/UltraRE comparison | `owner_ridge_deletion_sweep/`, `partition_baseline_deletion_sweep/` |
| Component removals, interaction-only groups and 10/20/50 shards | `run_sorecremover_component_ablation.py` | `sorecremover_component_ablation/`, `sorecremover_component_ablation_local/` |
| Shared scorer versus native scores, learned versus hashed groups, shard reuse, and repartitioning | `run_popets_revision.py` with the modes below | `popets_revision/` |
| Effect of rebuilding the user index before hashing | `audit_hash_index.py` | `hash_index_audit/aggregate.json` |
| Learning rate, epoch budget and rescoring | `run_diffnet_training_budget.py`, `run_diffnet_scorer_audit.py`, `run_popets_retrain_rate.py` | `diffnet_epinions_retrain_audit/`, `diffnet_yelp2018_retrain_audit/`, `diffnet_retraining_extension/`, `diffnet_scorer_audit/`, `popets_revision/` |
| Standalone ridge catalog and inverse updates | `run_popets_ridge_audit.py` | `popets_revision/ridge-audit-*.json` |
| Social links between shards. Table 7 compares shard predictions, global scores from low-rank reconstruction and diffusion, and their combination. | `run_partition_social.py --methods sorecremover_joint_edges` | `joint_edges/` |
| Sequential versus two-worker shard retraining; validation/test cohort comparison | `run_popets_parallel.py`; `profile_popets_validation.py` | `popets_revision/` |

### Benchmark and ablations

The component study removes catalog pooling, low-rank scoring, diffusion and ridge one at a time. Each comparison reuses the full scorer’s shard models and recalibrates the remaining scores. The partition study instead refits models with interaction-only groups, 20 shards or 50 shards. All seven variants have three paired seeds in each of the four backbone–dataset settings. The main table gives the changes in Recall@20 in percentage points. The companion `component-and-partition-ablation.csv` gives Recall, NDCG, refit counts and sample standard deviations. The interaction-only variant removes both social terms together. The study fixes λ at 0.5 for the learned partitioner.

For the adapted baselines, use `--methods receraser_social ultrare_social grapheraser_social guide_social eemu_partition`. The method identifiers for the full method and its no-ridge variant are `sorecremover_partition_ridge` and `sorecremover_partition_diffusion`. The ODSR benchmark uses the backbone’s native scores for Retrain. The DiffNet++ benchmark uses the retained scorer on the validation-selected Retrain checkpoint. Rerun that reference with `run_diffnet_scorer_audit.py`, using the 30-epoch results at a learning rate of 0.002. Calling the general runner with `--methods retrain` for DiffNet++ produces the native-score comparison at its default learning rate of 0.0005.

```bash
python scripts/run_sorecremover_component_ablation.py --dataset epinions --backbone ODSR \
  --seed 42 --device cuda:0 --ridge-on-cpu --variants full without_catalog_pooling \
  without_low_rank without_diffusion without_ridge without_social_partition shards20 shards50 \
  --output rerun/ablations
python scripts/run_owner_ridge_deletion_sweep.py --dataset epinions --backbone DiffNet++ \
  --seed 42 --device cuda:0 --rates .001 .005 .01 .05 .10 --output rerun/sweep
python scripts/run_partition_deletion_sweep.py --case DiffNet++:epinions:42 \
  --device cuda:0 --ridge-reference rerun/sweep --output rerun/baseline-sweep
```

In `regenerated/partition-baseline-ratios.csv`, each RecEraser or UltraRE run on DiffNet++/Epinions is paired with SoRecremover using the same split, social graph, seed and deletion request. The CSV reports Recall@20, NDCG@20 and paired differences for three seeds at six deletion ratios. The 36 pairs share 18 SoRecremover runs. Only the 2% pairs have matching recorded timing environments.

### Retained-data comparisons

```bash
python scripts/run_popets_revision.py --mode attribution --dataset epinions --backbone DiffNet++ \
  --seed 42 --device cuda:0 --output rerun/revision
python scripts/run_popets_revision.py --mode reuse --dataset epinions --backbone ODSR \
  --seed 42 --device cuda:0 --output rerun/revision
python scripts/audit_hash_index.py --output rerun/hash-index.json
```

| Mode | What changes |
| --- | --- |
| `paired` | Both SoRecremover and Retrain fit the same scoring components and each chooses its own blend weights. |
| `attribution` | On Epinions, add scoring to the same fitted UltraRE models or change only how SoRecremover forms groups. |
| `reuse` | Refit one affected shard or all ten under the original mapping, then compare scores and ordered lists for every retained user. |
| `scope`, `partition-variation`, `assignment-payoff` | Count affected shards, separate membership changes after deletion from variation across restarts, or count social links whose endpoints share a shard. These modes can run on CPU. |
| `neighbor-ranking` | Train under the original and rebuilt mappings on the same retained graph, then compare top-20 lists. |

The paper’s hashed-group ranking baseline hashes the original benchmark index. In the separate CPU indexing check, the same function is applied to upstream identifiers held fixed across deletion. That check measures changes in shard membership. It does not refit a recommender or test privacy leakage.

### Standalone ridge and timing

```bash
python scripts/run_popets_ridge_audit.py --dataset epinions --seed 42 \
  --device cpu --threads 6 --output rerun/ridge
python scripts/report_timing.py
```

The first command includes dense double-precision fits and requires substantial host memory. The second reads the saved records using the Python standard library. Published GPU measurements used NVIDIA H100 NVL hardware. The timing notes explain which measurements can be paired and where the records leave hardware contention unresolved. [Timing protocols](TIMING.md)
