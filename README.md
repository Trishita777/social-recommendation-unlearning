# SoRecremover

Research code for *SoRecremover: User-Level Unlearning in Social Recommendation*. A deletion removes a user’s item interactions and social links. SoRecremover refits the affected shard models and rebuilds a shared scorer using retained interactions. The experiments use DiffNet++ and ODSR on Epinions and Yelp2018.

## Results by research question

| Paper section | Question | Results |
| --- | --- | --- |
| RQ1 · Recommendation utility | How well does SoRecremover rank items for retained users compared with Retrain and the partitioned baselines? | [Recall and NDCG for all seven methods](results/paper/primary-benchmark.csv) |
| RQ2 · Unlearning efficiency | When does reusing shards save time, and how closely do the rankings match refitting all shards with fixed groups and catalog? | [Table 4 times and paired ratios](results/paper/main-timing.csv) · [Single-shard runs and timing protocols](docs/TIMING.md) |
| RQ3 · Ablation studies | How do the scoring components, user groups and shard count affect ranking? | [All component and partition comparisons](results/paper/component-and-partition-ablation.csv) |
| RQ4 · User deletion ratio | How do ranking, unlearning time and shard coverage change as more users request deletion? | [Results at each deletion ratio](results/paper/user-deletion-ratios.csv) |

## Reproduce the reported results

The repository includes the per-run records used in the paper. On a machine with Python 3.10 or later, run the following from the repository root. The GitHub Codespaces configuration installs the CPU dependencies automatically.

```bash
python -m pip install -e '.[plots]'
python scripts/summarize_popets_revision.py --results results/partition_social --output regenerated --plots
python scripts/report_timing.py
```

The first script produces ranking summaries, LaTeX tables and PDF figures from the saved records. Its `partition-baseline-ratios.csv` pairs all 36 RecEraser and UltraRE deletion runs with the corresponding SoRecremover runs. The timing report prints the individual runs behind the timing comparisons, including the one-run pilot. Both commands work on CPU without downloading the datasets. See the [experiment guide](docs/EXPERIMENTS.md) and [timing protocols](docs/TIMING.md).

## Refit a model

Install a CUDA-enabled PyTorch build for GPU training. Fetch the upstream ODSR data files, then verify the experiment splits and deletion requests. The download checks each file against the paper’s SHA-256 manifest.

```bash
python scripts/fetch_data.py
python scripts/verify_popets_artifact.py
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python scripts/run_partition_social.py --backbone ODSR --dataset epinions \
  --seed 42 --device cuda:0 --fraction 0.01 --shards 10 --epochs 30 \
  --validation-every 2 --methods sorecremover_partition_ridge \
  --output rerun/odsr-epinions-42.json
```

## What the comparisons establish

At 1% user deletion, SoRecremover has the highest mean Recall and NDCG among the evaluated partitioned methods on both primary datasets with both backbones. On Epinions, adding the shared scoring stages to UltraRE closes most of the Recall@20 gap. Rankings are close under learned and hashed user groups. The interaction-only comparisons do not establish a consistent benefit from adding social information to the partitioner.

Shard reuse is compared with retraining every shard under the **original user groups and item catalog**. Both can reflect deleted records. In a six-request audit, hashing rebuilt integer user indices moved about 89.9% of retained users to a different shard on each dataset. Hashing unchanged upstream user identifiers moved none. This check measures shard membership. The paper verifies model scores and recommendations. Privacy leakage from released scores remains unmeasured. Timing ratios apply to pairs within their stated protocol.

## Repository contents

| Path | Contents |
| --- | --- |
| `scripts/` | Training, deletion, analysis and verification entry points |
| `src/social_unlearning/` | Backbone implementation used by the runners |
| `external/DiffNetPlus/LICENSE` | Upstream license for the DiffNet++ port |
| `external/ODSR/` | ODSR implementation and upstream license |
| `results/paper/` | CSV tables for the four research questions, browsable on GitHub |
| `results/partition_social/` | Recorded benchmark, ablation, timing and verification results |
| `DATA_SHA256SUMS` | Checksums for the six upstream dataset files |

The social-backbone experiments adapt the published partitioning methods to a common deletion protocol. The EEMU adaptation uses standard backbone training and direct score averaging. The published EEMU method uses meta-training and inference-time adaptation. For the original implementations and dataset distribution, see [RecEraser](https://github.com/chenchongthu/Recommendation-Unlearning), [UltraRE](https://github.com/ZhangYizhao/UltraRE), [EEMU](https://github.com/alshabae/EEMU), and [ODSR](https://github.com/Rongfeng-Guo/ODSR-KDD-2026).
