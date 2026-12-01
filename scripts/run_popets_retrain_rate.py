"""Evaluate the full retained DiffNet++ scorer at an expanded-grid learning rate."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import run_partition_social as bench
from run_popets_revision import fit_scorer


def run(args):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    fit_args = SimpleNamespace(backbone="DiffNet++", seed=args.seed, epochs=30,
                               validation_every=2, fast_shard_fit=True, diffnet_learning_rate=args.learning_rate)
    raw = bench.load_data(args.dataset, args.seed)
    users = np.arange(raw.U)
    deleted = np.sort(np.random.default_rng(args.seed + 10000).permutation(raw.U)[:round(.01 * raw.U)])
    keep = np.setdiff1d(users, deleted)
    training = {}
    part = bench.fit_shard(raw, keep, {}, fit_args, device, training_log=training)
    data = bench.backbone_graph(raw, keep, "DiffNet++", device)
    ridge = bench.RetainedRidge(data, torch.device("cpu"))
    ridge.coefficients = ridge.coefficients.to(device)
    ridge.item_ids = ridge.item_ids.to(device)
    native = bench.Embeddings(part[1], part[2])
    scorer = fit_scorer([part], data, fit_args, device, ridge=ridge)
    result = dict(backbone="DiffNet++", dataset=args.dataset, seed=args.seed,
                  learning_rate=args.learning_rate, split_hash=raw.meta["split_hash"],
                  social_hash=raw.meta["social_hash"], deletion_hash=bench.digest(deleted),
                  training=training, native=bench.evaluate_deployment(native, data, device),
                  retained_scorer=bench.evaluate_deployment(scorer, data, device))
    args.output.mkdir(parents=True, exist_ok=True)
    bench.atomic_json(args.output / f"expanded-scorer-{args.dataset}-{args.seed}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("epinions", "yelp2018"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
