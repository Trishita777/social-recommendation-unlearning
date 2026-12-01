"""Compare retained-only EASE fits and exact fixed-catalog inverse downdates."""

import argparse
from pathlib import Path

import numpy as np
import torch

import run_partition_social as bench
from run_popets_revision import RidgeScores, indexed_matrix, timed


def catalog(matrix, cap):
    counts = np.asarray(matrix.sum(axis=0)).ravel()
    eligible = np.flatnonzero(counts >= 3)
    ordered = eligible[np.argsort(-counts[eligible], kind="stable")]
    return np.sort(ordered[:cap])


def precision(matrix, device):
    gram = torch.as_tensor((matrix.T @ matrix).toarray(), device=device)
    gram.diagonal().add_(150.)
    return torch.cholesky_inverse(torch.linalg.cholesky(gram))


def coefficients(inverse):
    value = inverse / -inverse.diagonal().clone()
    value.diagonal().zero_()
    return value


def exact_delete(before, deleted, device):
    rows = torch.as_tensor(deleted.toarray(), device=device)
    projected = rows @ before
    system = torch.eye(rows.shape[0], device=device, dtype=before.dtype) - projected @ rows.T
    correction = torch.cholesky_solve(projected, torch.linalg.cholesky(system))
    return before + projected.T @ correction


def run(args):
    output = args.output / f"ridge-audit-{args.dataset}-{args.seed}.json"
    if output.is_file():
        raise FileExistsError(f"Use a fresh output directory to repeat the audit: {output}")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    raw = bench.load_data(args.dataset, args.seed)
    full = indexed_matrix(raw)
    removed = np.sort(np.random.default_rng(args.seed + 10000).permutation(raw.U)
                      [:round(.01 * raw.U)])
    keep = np.setdiff1d(np.arange(raw.U), removed)
    data = bench.backbone_graph(raw, keep, "ODSR", device)
    retained = full[keep]
    result = dict(dataset=args.dataset, seed=args.seed, split_hash=raw.meta["split_hash"],
                  deletion_hash=bench.digest(removed), threads=args.threads, device=str(device), caps={})
    for cap in args.caps:
        print(f"{args.dataset}/{args.seed}: cap={cap}", flush=True)
        selected = catalog(retained, cap)
        interactions = retained[:, selected].tocsr()
        coef, seconds = timed(lambda: coefficients(precision(interactions, device)), device)
        ridge = bench.RetainedRidge.__new__(bench.RetainedRidge)
        ridge.item_num = raw.I
        ridge.item_ids = torch.as_tensor(selected, device=device)
        ridge.interactions = interactions.astype(np.float32)
        ridge.coefficients = coef.float()
        metrics = bench.evaluate_deployment(RidgeScores(ridge), data, device)
        positives = data.test[:, 1]
        result["caps"][str(cap)] = dict(
            count=len(selected), seconds=seconds, utility=metrics,
            test_positive_coverage=float(np.isin(positives, selected).mean()),
        )
        del coef, ridge
    cap = 16384
    original_catalog = catalog(full, cap)
    original = full[:, original_catalog]
    original_inverse = precision(original, device)
    kept_rows = original[keep]
    fresh, fresh_seconds = timed(lambda: coefficients(precision(kept_rows, device)), device)
    deleted_rows = original[removed]
    updated, update_seconds = timed(
        lambda: coefficients(exact_delete(original_inverse, deleted_rows, device)), device)
    error = max((fresh[i:i+256] - updated[i:i+256]).abs().max().item()
                for i in range(0, len(original_catalog), 256))
    result["fixed_catalog"] = dict(
        count=len(original_catalog), refit_seconds=fresh_seconds,
        downdate_seconds=update_seconds, maximum_coefficient_difference=error,
        changed_items=int(len(np.setxor1d(original_catalog, catalog(retained, cap)))),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    bench.atomic_json(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("epinions", "yelp2018"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--caps", nargs="+", type=int, default=(4096, 8192, 16384, 24576))
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
