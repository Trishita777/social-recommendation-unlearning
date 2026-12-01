"""Compare longer DiffNet++ retraining and retained scorers on the same deletions."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import run_partition_social as scoring


class RidgeOnly(scoring.Embeddings):
    def __init__(self, base, ridge):
        super().__init__(base.users, base.items)
        self.ridge = ridge

    def score_batch(self, users):
        return self.ridge.score(users)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=('epinions', 'yelp2018'))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', required=True, type=Path)
    cli = parser.parse_args()

    learning_rate = .002
    torch.set_num_threads(4)
    device = torch.device(cli.device)
    args = SimpleNamespace(backbone='DiffNet++', seed=cli.seed, epochs=120, validation_every=2,
                           fast_shard_fit=True, diffnet_learning_rate=learning_rate)
    raw = scoring.load_data(cli.dataset, cli.seed)
    fraction = .01
    deleted = np.sort(np.random.default_rng(cli.seed + 10000)
                      .permutation(raw.U)[:round(raw.U * fraction)])
    keep = np.setdiff1d(np.arange(raw.U), deleted)
    trace = {}
    checkpoints = {}

    class CheckpointCapture(scoring.ShardValidation):
        def __init__(self, data, device):
            super().__init__(data, device)
            self.best_score = -1.0
            self.best = None

        def __call__(self, model):
            score, users, items = super().__call__(model)
            epoch = 2 * len(trace) if trace else 1
            trace[epoch] = score
            if score > self.best_score:
                self.best_score = score
                self.best = (epoch, users, items)
            if epoch == 30:
                checkpoints[epoch] = self.best
            return score, users, items

    scoring.ShardValidation = CheckpointCapture
    training = {}
    ids, users, items = scoring.fit_shard(raw, keep, {}, args, device, training_log=training)
    assert np.array_equal(ids, keep)
    checkpoints.setdefault(30, (training['best_epoch'], users, items))
    checkpoints[120] = (training['best_epoch'], users, items)
    data = scoring.backbone_graph(raw, keep, 'DiffNet++', device)
    results = {}
    ridge_only = None
    for budget, (epoch, users, items) in checkpoints.items():
        base = scoring.Embeddings(users, items)
        utility = scoring.evaluate_deployment(base, data, device)
        enhanced = scoring.combine([(keep, users, items)], data,
                                   scoring.PARTITION_RIDGE_METHOD, args, device)
        combined = scoring.evaluate_deployment(enhanced, data, device)
        without_ridge = [(rows, scorer.base) for rows, scorer in enhanced]
        svd_diffusion = scoring.evaluate_deployment(without_ridge, data, device)
        if ridge_only is None:
            ridge = enhanced[0][1].ridge
            ridge_only = scoring.evaluate_deployment(RidgeOnly(base, ridge), data, device)
        results[budget] = dict(
            best_epoch=epoch, validation_recall_at_20=trace[epoch], full_retraining=utility,
            full_with_svd_diffusion=svd_diffusion, full_with_retained_scorer=combined,
            calibration=enhanced.routing_diagnostics)
        print(f'Budget {budget}: checkpoint {epoch}, backbone and scoring controls complete', flush=True)
        del enhanced, without_ridge

    record = dict(
        completion='complete', backbone='DiffNet++', dataset=cli.dataset, seed=cli.seed,
        fraction=fraction, deleted_users=len(deleted), deletion_hash=scoring.digest(deleted),
        split_hash=raw.meta['split_hash'], social_hash=raw.meta['social_hash'],
        validation_every=args.validation_every, learning_rate=learning_rate,
        training=training, validation_trace=trace, results=results, ridge_only=ridge_only,
        trainer_sha256=hashlib.sha256(Path(scoring.__file__).read_bytes()).hexdigest(),
        scorer_sha256=hashlib.sha256(Path(scoring.__file__).read_bytes()).hexdigest(),
        backbone_source_sha256=hashlib.sha256(
            (scoring.ROOT / 'src/social_unlearning/diffnet_plus.py').read_bytes()).hexdigest(),
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    scoring.atomic_json(cli.output, record)


if __name__ == '__main__':
    main()
