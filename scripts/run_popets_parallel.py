"""Measure true one- and two-GPU critical paths on the same retained experts."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import multiprocessing
from pathlib import Path

import numpy as np
import torch

import run_partition_social as bench
from run_popets_revision import fit_scorer, indexed_matrix, social_partition, timed


def warm_device(device):
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    torch.ones(1, device=device)
    torch.cuda.synchronize(device)


def run(args):
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Two visible CUDA devices are required")
    args.backbone = "DiffNet++"
    args.shards, args.epochs, args.validation_every = 10, 30, 2
    args.fast_shard_fit = True
    raw = bench.load_data(args.dataset, args.seed)
    full = np.arange(raw.U)
    deleted = np.sort(np.random.default_rng(args.seed + 10000).permutation(raw.U)[:round(.01 * raw.U)])
    keep = np.setdiff1d(full, deleted)
    owner = social_partition(raw, args, indexed_matrix(raw))
    cfg = dict(seed=args.seed, lr=.001, emb_size=64, n_layer=3, tau=.2, reg=0., batch_size=2048)
    jobs = [(shard, raw, keep[owner[keep] == shard]) for shard in range(args.shards)]
    assert len(np.unique(owner[deleted])) == args.shards
    result = dict(dataset=args.dataset, backbone=args.backbone, seed=args.seed,
                  split_hash=raw.meta["split_hash"], social_hash=raw.meta["social_hash"],
                  deletion_hash=bench.digest(deleted), host=os.environ.get('RUN_HOST_LABEL'),
                  torch_version=torch.__version__)
    with ExitStack() as stack:
        workers = [
            (f"cuda:{i}", stack.enter_context(ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"))))
            for i in range(2)
        ]
        for future in [executor.submit(warm_device, name) for name, executor in workers]:
            future.result()

        def build(workers):
            (parts, timing), expert_seconds = timed(
                lambda: bench.fit_shards(jobs, cfg, args, device, None, keep, workers), device)
            data = bench.backbone_graph(raw, keep, args.backbone, device)
            model = fit_scorer([parts[k] for k in sorted(parts)], data, args, device)
            return model, data, timing, expert_seconds

        order = (1, 2) if args.seed % 2 == 0 else (2, 1)
        for count in order:
            print(f"{args.dataset}/{args.seed}: {count} GPU(s)", flush=True)
            (model, data, fits, expert_seconds), seconds = timed(lambda: build(workers[:count]), device)
            metrics = bench.evaluate_deployment(model, data, device)
            result[str(count)] = dict(
                wall_seconds=seconds, expert_seconds=expert_seconds,
                utility=metrics, sum_fit_seconds=sum(fit["fit_seconds"] for fit in fits),
            )
            del model, data
    args.output.mkdir(parents=True, exist_ok=True)
    bench.atomic_json(args.output / f"parallel-{args.dataset}-{args.seed}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("epinions", "yelp2018"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
