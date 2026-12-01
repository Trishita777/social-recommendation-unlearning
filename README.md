# SoRecremover

This repository accompanies *SoRecremover: User-Level Unlearning in Social Recommendation*. Deleting an account can change another user's recommendations even if the two users had no social link. Their shard models contribute to a shared scorer that pools evidence about the same items. SoRecremover removes the account's item interactions and social links, refits the affected shard models, and rebuilds that scorer from retained interactions.

The paper evaluates **DiffNet++ and ODSR on Epinions and Yelp2018**. You can inspect the reported results in the browser, regenerate them from the recorded runs on a CPU, or download the data and fit the models yourself.

## Find a result from the paper

| Paper section | What to look for | Files to open |
| --- | --- | --- |
| RQ1 · Recommendation utility | Table 1 reports full-catalog Recall and NDCG at 10 and 20 after 1% user deletion. Table 2 compares Retrain and SoRecremover with the same scoring stages. | [Table 1 ranking results](results/paper/primary-benchmark.csv) · [Guide to the shared-scoring experiment](docs/EXPERIMENTS.md) |
| RQ2 · Unlearning efficiency | Table 3 compares refitting one shard with refitting all ten on the same request. Table 4 times SoRecremover and Retrain on uniformly sampled requests. | [Table 4 wall-clock times by seed](results/paper/main-timing.csv) · [Timing protocols and Table 3 records](docs/TIMING.md) |
| RQ3 · Ablation studies | Table 5 removes each scoring component and varies how users are grouped and how many shards are trained. Tables 6 and 7 examine shared scoring, hashed groups, and social links between shards. | [Component and partition ablations](results/paper/component-and-partition-ablation.csv) · [Experiment guide](docs/EXPERIMENTS.md) |
| RQ4 · User deletion ratio | Table 8 counts the records removed. Table 9 follows ranking, time, and shard refits across deletion ratios. Table 10 compares RecEraser and UltraRE with SoRecremover on DiffNet++ and Epinions. | [Table 9 results by deletion ratio](results/paper/user-deletion-ratios.csv) · [How to reproduce Tables 8 and 10](docs/EXPERIMENTS.md) |

**Retrain** is the gold standard for utility and time. It fits one backbone on all retained data. The shard-reuse test compares the update with refitting every shard under the original user groups and item catalog. Both the groups and the catalog can still reflect deleted records. The experiments measure ranking and agreement with retraining. Whether an observer can infer a deleted user's participation remains unmeasured.

At 1% deletion, SoRecremover leads the five partitioned baselines in mean Recall and NDCG for all four backbone–dataset combinations. On Epinions, adding its collaborative scoring stages to UltraRE closes 94–98% of UltraRE's mean Recall@20 gap to SoRecremover. Replacing learned groups with hashed groups changes mean Recall@20 by 0.08–0.22 percentage points on Epinions. The interaction-only comparisons leave the ranking benefit of social partitioning uncertain.

## Reproduce the tables on a CPU

Download and extract the repository ZIP. From the directory containing this README, run these commands with Python 3.10 or later. They use only the standard library and the bundled experiment records.

```bash
python scripts/summarize_popets_revision.py --results results/partition_social --output regenerated
python scripts/report_timing.py
```

The first command writes CSV and LaTeX tables to `regenerated/`. Its four CSVs with the same names as the [published result tables](results/paper/) should match byte for byte. For a quick check, Table 1 gives a mean Recall@20 of **0.06940** for SoRecremover and **0.07084** for Retrain with DiffNet++ on Epinions.

The second command prints the wall-clock measurements. A **timing pair** consists of two runs on the same split, deletion request, and GPU. For example, at seed 42 on DiffNet++ and Epinions, SoRecremover took **39.6 s** and Retrain took **44.5 s**. Table 4 averages the within-seed ratios over three seeds. In that sweep, Retrain ran first in every pair. [Timing protocols](docs/TIMING.md)

To also generate the paper's nine result plots as PDFs, install Matplotlib and rerun the exporter with `--plots`.

```bash
python -m pip install 'matplotlib>=3.7'
python scripts/summarize_popets_revision.py --results results/partition_social --output regenerated --plots
```

## Verify the data and refit a model

Install the project dependencies in a Python environment. For the GPU example, use a CUDA-enabled PyTorch build. The data downloader retrieves the six Epinions and Yelp2018 files from the upstream ODSR distribution and checks them against the [SHA-256 manifest](DATA_SHA256SUMS).

```bash
python -m pip install -e .
python scripts/fetch_data.py
python scripts/verify_popets_artifact.py --output regenerated
```

The verification script reconstructs the splits and 1% deletion requests. It writes the exact interaction and social-link counts for Table 8 to `regenerated/dataset-and-deletion-counts.csv`. To refit SoRecremover for one of the reported settings, run the following from the same directory.

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python scripts/run_partition_social.py --backbone ODSR --dataset epinions \
  --seed 42 --device cuda:0 --fraction 0.01 --shards 10 --epochs 30 \
  --validation-every 2 --methods sorecremover_partition_ridge \
  --output rerun/odsr-epinions-42.json
```

The primary benchmark used an NVIDIA H100 NVL GPU. The [experiment guide](docs/EXPERIMENTS.md) gives the entry points for both backbones, all ablations, the deletion-ratio sweeps, and the hash-index audit. The [timing notes](docs/TIMING.md) identify which operations each experiment measured.

## Code, records, and baselines

| Directory | Contents |
| --- | --- |
| [scripts](scripts/) | Training, deletion, analysis, and verification entry points |
| [src/social_unlearning](src/social_unlearning/) | Social recommendation backbone code used by the runners |
| [external](external/) | ODSR code and upstream ODSR and DiffNet++ licenses |
| [results/partition_social](results/partition_social/) | Recorded benchmark, ablation, timing, and verification runs |
| [results/paper](results/paper/) | The four published CSV summaries |

The benchmark adapts the partitioned baselines to the same social backbones and account deletion requests. In particular, the EEMU adaptation keeps interaction partitioning and score averaging, uses the backbone's standard training objective, and averages predictions directly at inference. The published EEMU also uses meta-training and per-user inference-time adaptation. [RecEraser](https://github.com/chenchongthu/Recommendation-Unlearning) · [UltraRE](https://github.com/ZhangYizhao/UltraRE) · [EEMU](https://github.com/alshabae/EEMU) · [ODSR and data](https://github.com/Rongfeng-Guo/ODSR-KDD-2026)
