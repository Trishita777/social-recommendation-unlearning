"""Test longer full retraining and a larger Adam rate under the matched protocol."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

import run_partition_social as runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=('epinions', 'yelp2018'))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--learning-rate', required=True, type=float)
    parser.add_argument('--budgets', required=True, type=int, nargs='+')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    budgets = sorted(set(args.budgets))
    if min(budgets) < 2 or any(budget % 2 for budget in budgets):
        parser.error('Budgets must be positive even numbers, matching checkpoint evaluation.')

    torch.set_num_threads(4)
    device = torch.device(args.device)
    raw = runner.load_data(args.dataset, args.seed)
    fraction = .01
    deleted = np.sort(np.random.default_rng(args.seed + 10000).permutation(raw.U)[:round(raw.U * fraction)])
    keep = np.setdiff1d(np.arange(raw.U), deleted)
    fit_args = SimpleNamespace(backbone='DiffNet++', seed=args.seed, epochs=budgets[-1],
                               validation_every=2, fast_shard_fit=True, diffnet_learning_rate=args.learning_rate)
    snapshots, trace = {}, {}

    class CaptureBudgets(runner.ShardValidation):
        """Record the validation-selected scoring state at each training budget."""

        def __init__(self, data, device):
            super().__init__(data, device)
            self.best_score = -1.
            self.best_epoch = None
            self.best = None

        def __call__(self, model):
            score, users, items = super().__call__(model)
            epoch = 2 * len(trace) if trace else 1
            trace[epoch] = score
            if score > self.best_score:
                self.best_score = score
                self.best_epoch = epoch
                self.best = users, items
            if epoch in budgets:
                snapshots[epoch] = (self.best_epoch, self.best_score, *self.best,
                                    perf_counter() - start, torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None)
            return score, users, items

    runner.ShardValidation = CaptureBudgets
    runner.synchronize(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    training = {}
    _, users, items = runner.fit_shard(raw, keep, {}, fit_args, device, training_log=training)
    data = runner.backbone_graph(raw, keep, 'DiffNet++', device)
    runner.synchronize(device)
    total = perf_counter() - start
    frozen = (training['best_epoch'], training['best_validation_recall_at_20'], users, items,
              total, torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None)

    def summarize(budget):
        # For budgets after patience stops training, reuse the final selected checkpoint.
        best_epoch, validation, users, items, elapsed, peak = snapshots.get(budget, frozen)
        utility = runner.evaluate_deployment(runner.Embeddings(users, items), data, device)
        return dict(best_epoch=best_epoch, validation_recall_at_20=validation, utility=utility,
                    fit_seconds=elapsed, peak_gpu_bytes=peak)

    results = {budget: summarize(budget) for budget in budgets}
    for budget, result in results.items():
        print(f'Budget {budget}: checkpoint {result["best_epoch"]}, '
              f'validation Recall@20={result["validation_recall_at_20"]:.6f}', flush=True)
    record = dict(completion='complete', backbone='DiffNet++', dataset=args.dataset, seed=args.seed,
                  fraction=fraction, deleted_users=len(deleted), deletion_hash=runner.digest(deleted),
                  split_hash=raw.meta['split_hash'], social_hash=raw.meta['social_hash'],
                  validation_every=2, learning_rate=args.learning_rate, training=training,
                  baseline_runner_sha256=hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
                  backbone_source_sha256=hashlib.sha256(
                      (runner.ROOT / 'src/social_unlearning/diffnet_plus.py').read_bytes()).hexdigest(),
                  audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  validation_trace=trace, budgets=results)
    runner.atomic_json(args.output, record)


if __name__ == '__main__':
    main()
