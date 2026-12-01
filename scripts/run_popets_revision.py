"""Matched SoRecremover experiments for scorer attribution and deletion scope."""

import argparse
import hashlib
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import TruncatedSVD

import run_partition_social as bench


class RidgeScores(bench.Embeddings):
    def __init__(self, ridge):
        empty = ridge.coefficients.new_empty((0, 0))
        super().__init__(empty, empty)
        self.ridge = ridge

    def score_batch(self, users):
        return self.ridge.score(users)


def fit_scorer(parts, data, args, device, ridge=None):
    rows = [data.mapping[ids] for ids, _, _ in parts]
    catalogs = bench.support_weighted_item_catalogs(
        data, rows, torch.stack([items for _, _, items in parts]))
    groups = [(idx, bench.Embeddings(part[1], catalog))
              for idx, part, catalog in zip(rows, parts, catalogs)]
    return recover(groups, data, args, device, ridge)


def recover(groups, data, args, device, ridge=None):
    blend = bench.combine_partition_svd(groups, data, args, device, use_diffusion=True)
    return bench.calibrate_retained_ridge(blend, data, args, device, ridge=ridge)


def timed(fn, device):
    bench.synchronize(device)
    start = time.perf_counter()
    result = fn()
    bench.synchronize(device)
    return result, time.perf_counter() - start


def indexed_matrix(raw):
    return sp.csr_matrix((np.ones(len(raw.train)), raw.train.T),
                         shape=(raw.U, raw.I))


def social_partition(raw, args, matrix):
    features = TruncatedSVD(n_components=32, random_state=args.seed).fit_transform(matrix)
    return bench.partition(raw, bench.PARTITION_RIDGE_METHOD, args.shards, args.seed, features)


def hash_partition(users, args):
    # One assignment per persistent indexed ID, independent of all graph records.
    def shard(user):
        digest = hashlib.blake2b(f"{args.seed}:{user}".encode(), digest_size=8).digest()
        return int.from_bytes(digest, "little") % args.shards
    return np.fromiter((shard(u) for u in users), dtype=np.int64, count=len(users))


def fit_experts(raw, keep, owner, cfg, args, device):
    return [bench.fit_shard(raw, members, cfg, args, device)
            for shard in range(args.shards)
            if len(members := keep[owner[keep] == shard])]


def comparison(raw, keep, owner, cfg, args, device):
    def build_partitioned():
        parts, refit_seconds = timed(lambda: fit_experts(raw, keep, owner, cfg, args, device), device)
        data = bench.backbone_graph(raw, keep, args.backbone, device)
        model = fit_scorer(parts, data, args, device)
        return model, data, refit_seconds

    def build_monolithic():
        fit_args = SimpleNamespace(**(vars(args) | {"fast_shard_fit": args.backbone == "DiffNet++", "diffnet_learning_rate": .002}))
        part = bench.fit_shard(raw, keep, cfg, fit_args, device)
        data = bench.backbone_graph(raw, keep, args.backbone, device)
        base = bench.Embeddings(part[1], part[2])
        model, scorer_seconds = timed(lambda: fit_scorer([part], data, args, device), device)
        return model, base, data, scorer_seconds

    def monolithic():
        (model, base, data, scorer_seconds), seconds = timed(build_monolithic, device)
        return dict(
            seconds=seconds, scorer_seconds=scorer_seconds,
            utility=bench.evaluate_deployment(model, data, device),
            native=bench.evaluate_deployment(base, data, device),
        )

    def partitioned():
        (model, data, refit_seconds), seconds = timed(build_partitioned, device)
        return dict(seconds=seconds, refit_seconds=refit_seconds,
                    utility=bench.evaluate_deployment(model, data, device))

    methods = [("retrain", monolithic), ("sorecremover", partitioned)]
    if args.seed % 2:
        methods.reverse()
    result = {}
    for name, method in methods:
        print(f"{args.backbone}/{args.dataset}/{args.seed}: {name}", flush=True)
        result[name] = method()
    return result


def controls(raw, keep, matrix, cfg, args, device):
    data = bench.backbone_graph(raw, keep, args.backbone, device)
    ridge, seconds = timed(lambda: bench.RetainedRidge(data, device), device)
    result = {
        "ridge_only": dict(seconds=seconds, items=len(ridge.item_ids),
                           utility=bench.evaluate_deployment(RidgeScores(ridge), data, device))
    }
    hashed = hash_partition(np.arange(raw.U), args)
    print(f"{args.backbone}/{args.dataset}/{args.seed}: hash assignment", flush=True)
    parts = fit_experts(raw, keep, hashed, cfg, args, device)
    model = fit_scorer(parts, data, args, device, ridge)
    result["hash"] = dict(utility=bench.evaluate_deployment(model, data, device),
                          min_shard=int(np.bincount(hashed).min()),
                          max_shard=int(np.bincount(hashed).max()))
    del model, parts
    # Give UltraRE's unmodified expert scores the same three retained-data stages.
    print(f"{args.backbone}/{args.dataset}/{args.seed}: UltraRE + retained scorer", flush=True)
    features = TruncatedSVD(n_components=32, random_state=args.seed).fit_transform(matrix)
    ultra = bench.partition(raw, "ultrare_social", args.shards, args.seed, features)
    fit_args = SimpleNamespace(**(vars(args) | {"fast_shard_fit": False}))
    parts = fit_experts(raw, keep, ultra, cfg, fit_args, device)
    base = bench.combine(parts, data, "ultrare_social", args, device)
    model = recover([(np.arange(len(keep)), base)], data, args, device, ridge)
    result["ultrare"] = dict(native=bench.evaluate_deployment(base, data, device),
                             utility=bench.evaluate_deployment(model, data, device))
    return result


def retained_partition_graph(raw, keep):
    mapping = np.full(raw.U, -1)
    mapping[keep] = np.arange(len(keep))
    filtered = {"U": len(keep), "I": raw.I}
    for name in ("train", "val", "test", "social"):
        pairs = getattr(raw, name)
        if name == "social":
            mapped = mapping[pairs]
            filtered[name] = mapped[(mapped >= 0).all(axis=1)]
        else:
            pairs = pairs[mapping[pairs[:, 0]] >= 0].copy()
            pairs[:, 0] = mapping[pairs[:, 0]]
            filtered[name] = pairs
    return SimpleNamespace(**filtered)


def reassigned_fraction(first, second, shards):
    """Measure assignment disagreement after maximum-overlap label matching."""
    counts = np.zeros((shards, shards), dtype=np.int64)
    np.add.at(counts, (first, second), 1)
    left, right = linear_sum_assignment(counts, maximize=True)
    return 1 - int(counts[left, right].sum()) / len(first)


def scope(raw, keep, deleted, owner, matrix, args):
    kept_owner = social_partition(retained_partition_graph(raw, keep), args, matrix[keep])
    degrees = np.asarray(matrix.sum(axis=1)).ravel()
    highest_activity = np.lexsort((np.arange(raw.U), -degrees))[:len(deleted)]
    return dict(reassigned_fraction=reassigned_fraction(owner[keep], kept_owner, args.shards),
                uniform_refits=len(np.unique(owner[deleted])),
                high_activity_refits=len(np.unique(owner[highest_activity])),
                one_shard_refits=1)


def partition_variation(raw, keep, owner, matrix, args):
    retained = retained_partition_graph(raw, keep)
    interactions = matrix[keep]
    retained_owner = social_partition(retained, args, interactions)
    alternative_runs = []
    for offset in range(1, 5):
        seed = args.seed + 1000 * offset
        alternative_args = SimpleNamespace(**(vars(args) | {"seed": seed}))
        alternative_owner = social_partition(retained, alternative_args, interactions)
        alternative_runs.append(dict(
            seed=seed,
            reassigned_fraction=reassigned_fraction(retained_owner, alternative_owner, args.shards),
        ))
    return dict(
        reassigned_fraction=reassigned_fraction(owner[keep], retained_owner, args.shards),
        same_graph_restarts=alternative_runs,
    )


def assignment_payoff(raw, deleted, owner, args):
    """Compare the local social graphs and refit coverage under two assignments."""
    deleted_mask = np.zeros(raw.U, dtype=bool)
    deleted_mask[deleted] = True
    retained_links = raw.social[~deleted_mask[raw.social].any(axis=1)]
    undirected_links = np.unique(np.sort(retained_links, axis=1), axis=0)
    source, target = undirected_links.T
    hashed = hash_partition(np.arange(raw.U), args)
    return dict(
        retained_social_pairs=len(undirected_links),
        social_assignment=dict(
            within_shard_pairs=int(np.count_nonzero(owner[source] == owner[target])),
            affected_shards=len(np.unique(owner[deleted])),
        ),
        hash_assignment=dict(
            within_shard_pairs=int(np.count_nonzero(hashed[source] == hashed[target])),
            affected_shards=len(np.unique(hashed[deleted])),
        ),
    )


@torch.no_grad()
def ordered_top20(scorer, data):
    ranked = np.empty((len(data.keep), 20), dtype=np.int64)
    for rows, model in scorer:
        for first in range(0, len(rows), 128):
            local = np.arange(first, min(first + 128, len(rows)))
            global_rows = rows[local]
            scores = model.score_batch(local)
            mask_rows, observed = bench.observed_batch_indices(data.positives, global_rows)
            scores[mask_rows, observed] = -torch.inf
            ranked[global_rows] = scores.topk(20, dim=1).indices.cpu().numpy()
    return ranked


def neighbor_ranking(raw, keep, deleted, owner, matrix, cfg, args, device):
    retained = retained_partition_graph(raw, keep)
    repartitioned = np.full(raw.U, -1)
    repartitioned[keep] = social_partition(retained, args, matrix[keep])
    data = bench.backbone_graph(raw, keep, args.backbone, device)
    ranked = {}
    assignments = [("fixed", owner), ("repartitioned", repartitioned)]
    if args.seed % 2:
        assignments.reverse()
    for name, assignment in assignments:
        print(f"{args.dataset}/{args.seed}: training {name} assignment", flush=True)
        parts = fit_experts(raw, keep, assignment, cfg, args, device)
        scorer = fit_scorer(parts, data, args, device)
        ranked[name] = ordered_top20(scorer, data)
        del parts, scorer

    removed = np.zeros(raw.U, dtype=bool)
    removed[deleted] = True
    former_neighbor = np.zeros(raw.U, dtype=bool)
    source, target = raw.social.T
    former_neighbor[source[removed[target]]] = True
    former_neighbor[target[removed[source]]] = True
    linked = former_neighbor[keep]
    fixed, fresh = ranked["fixed"], ranked["repartitioned"]
    overlap = (fixed[:, :, None] == fresh[:, None, :]).any(axis=2).mean(axis=1)
    exact = (fixed == fresh).all(axis=1)
    cohorts = {
        cohort: dict(
            users=int(mask.sum()),
            mean_top20_overlap=float(overlap[mask].mean()) if mask.any() else None,
            identical_ordered_top20=float(exact[mask].mean()) if mask.any() else None,
        )
        for cohort, mask in (("former_neighbors", linked), ("other_retained", ~linked))
    }
    return dict(
        reassigned_fraction=reassigned_fraction(owner[keep], repartitioned[keep], args.shards),
        **cohorts,
    )


def reuse_targets(owner, seed):
    order = np.random.default_rng(seed + 10000).permutation(len(owner))
    return np.sort(order[owner[order] == 0][:round(.01 * len(owner))])


def reuse_check(raw, owner, cfg, args, device):
    targets = reuse_targets(owner, args.seed)
    keep = np.setdiff1d(np.arange(raw.U), targets)
    print("Training the unchanged shard models on their original data.", flush=True)
    cached = {k: bench.fit_shard(raw, np.flatnonzero(owner == k), cfg, args, device)
              for k in range(1, args.shards)}
    data = bench.backbone_graph(raw, keep, args.backbone, device)
    def selective():
        affected = bench.fit_shard(raw, keep[owner[keep] == 0], cfg, args, device)
        return fit_scorer([affected, *cached.values()], data, args, device)
    def fresh():
        return fit_scorer(fit_experts(raw, keep, owner, cfg, args, device), data, args, device)

    print("Timing retraining of the affected shard model.", flush=True)
    update, update_sec = timed(selective, device)
    print("Timing retraining of all shard models.", flush=True)
    reference, fresh_sec = timed(fresh, device)
    max_score_difference = 0.
    top20_agreement = []
    for (rows, updated), (ref_rows, ref_model) in zip(update, reference, strict=True):
        assert np.array_equal(rows, ref_rows)
        for first in range(0, len(rows), 128):
            users = np.arange(first, min(first + 128, len(rows)))
            up, ref = updated.score_batch(users), ref_model.score_batch(users)
            max_score_difference = max(max_score_difference, (up-ref).abs().max().item())
            batch_rows, observed = bench.observed_batch_indices(data.positives, rows[users])
            up[batch_rows, observed] = -torch.inf
            ref[batch_rows, observed] = -torch.inf
            up_top = up.topk(20, dim=1).indices
            ref_top = ref.topk(20, dim=1).indices
            top20_agreement.extend((up_top == ref_top).all(1).cpu().tolist())
    return dict(deleted=len(targets), deletion_hash=bench.digest(targets),
                assignment_hash=bench.digest(owner), refits=1, selective_seconds=update_sec,
                fresh_seconds=fresh_sec, max_score_difference=max_score_difference,
                identical_top20=float(np.mean(top20_agreement)),
                selective=bench.evaluate_deployment(update, data, device),
                fresh=bench.evaluate_deployment(reference, data, device))


def run(args):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    args.epochs, args.validation_every = 30, 2
    args.shards, args.fast_shard_fit = 10, True
    if device.type == "cuda":
        fraction = .10 if args.mode == "neighbor-ranking" else .20
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    raw = bench.load_data(args.dataset, args.seed)
    users = np.arange(raw.U)
    deleted = np.sort(np.random.default_rng(args.seed + 10000).permutation(raw.U)[:round(.01 * raw.U)])
    keep = np.setdiff1d(users, deleted)
    cfg = dict(seed=args.seed, lr=.001, emb_size=64, n_layer=3, tau=.2, reg=0., batch_size=2048)
    if args.backbone == "ODSR":
        eps, ssl, dropout = {"epinions": (.46, .18, .14), "yelp2018": (.54, .43, .17),
                             "douban-book": (.57, .58, .01)}[args.dataset]
        cfg.update(eps=eps, ssl_reg=ssl, dropout=dropout)
    matrix = indexed_matrix(raw)
    owner = social_partition(raw, args, matrix)
    result = dict(
        backbone=args.backbone, dataset=args.dataset, seed=args.seed, mode=args.mode,
        split_hash=raw.meta["split_hash"], social_hash=raw.meta["social_hash"],
        deletion_hash=bench.digest(deleted), host=os.environ.get('RUN_HOST_LABEL'),
        torch_version=torch.__version__, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
    )
    if args.mode == "paired":
        result.update(comparison(raw, keep, owner, cfg, args, device))
    elif args.mode == "attribution":
        result.update(controls(raw, keep, matrix, cfg, args, device))
    elif args.mode == "scope":
        result.update(scope(raw, keep, deleted, owner, matrix, args))
    elif args.mode == "partition-variation":
        result.update(partition_variation(raw, keep, owner, matrix, args))
    elif args.mode == "assignment-payoff":
        result.update(assignment_payoff(raw, deleted, owner, args))
    elif args.mode == "neighbor-ranking":
        result.update(neighbor_ranking(raw, keep, deleted, owner, matrix, cfg, args, device))
    else:
        result.update(reuse_check(raw, owner, cfg, args, device))
    args.output.mkdir(parents=True, exist_ok=True)
    bench.atomic_json(args.output / f"{args.mode}-{args.backbone}-{args.dataset}-{args.seed}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("DiffNet++", "ODSR"), required=True)
    parser.add_argument("--dataset", choices=("epinions", "yelp2018", "douban-book"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=(
        "paired", "attribution", "scope", "reuse", "partition-variation", "neighbor-ranking",
        "assignment-payoff",
    ), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
