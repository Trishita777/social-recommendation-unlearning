"""Measure SoRecremover component contributions with matched account deletion."""

import argparse
import os
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

import run_partition_social as benchmark


FULL = 'full'
SCORER_VARIANTS = (FULL, 'without_catalog_pooling', 'without_low_rank',
                   'without_diffusion', 'without_ridge')
CONTROLS = (*SCORER_VARIANTS, 'without_social_partition', 'shards20', 'shards50')


def retained_diffusion(groups, data, args, device):
    interactions = sp.csr_matrix(
        (np.ones(len(data.train), dtype=np.float32), data.train.T),
        shape=(len(data.keep), data.item_num),
    )
    counts = np.asarray(interactions.sum(axis=0)).ravel()
    rng = np.random.default_rng(args.seed + 41000)
    users = rng.permutation(np.unique(data.val[:, 0]))[:2048]
    calibration = data.val[np.isin(data.val[:, 0], users)]
    diagnostics = {}
    if len(calibration):
        groups, diagnostics = benchmark.calibrate_partition_diffusion(
            groups, interactions, counts, data, calibration, device)
    return benchmark.ScoredGroups(groups, diagnostics)


def build_scorer(parts, data, args, device, variant, ridge):
    if ridge is None and (variant == FULL or variant not in SCORER_VARIANTS):
        return benchmark.combine(parts, data, benchmark.PARTITION_RIDGE_METHOD, args, device)

    rows = [data.mapping[ids] for ids, _, _ in parts]
    items = torch.stack([item_vectors for _, _, item_vectors in parts])
    if variant != 'without_catalog_pooling':
        items = benchmark.support_weighted_item_catalogs(data, rows, items)
    groups = [(ids, benchmark.Embeddings(part[1], catalog))
              for ids, part, catalog in zip(rows, parts, items)]

    if variant == 'without_low_rank':
        groups = retained_diffusion(groups, data, args, device)
    else:
        groups = benchmark.combine_partition_svd(
            groups, data, args, device, use_diffusion=variant != 'without_diffusion')
    if variant == 'without_ridge':
        return groups
    return benchmark.calibrate_retained_ridge(groups, data, args, device, ridge=ridge)


def fit_experts(raw, kept, deleted, svd, cfg, args, device, variant):
    method = benchmark.PARTITION_RIDGE_METHOD
    if variant == 'without_social_partition':
        # UltraRE's transport path uses the same quotas and cost scaling without
        # social features or a neighbor penalty. Supply the normalized first view.
        owner = benchmark.partition(raw, 'ultrare_social', args.shards, args.seed, normalize(svd))
    else:
        owner = benchmark.partition(raw, method, args.shards, args.seed, svd)
    affected = set(owner[deleted])
    jobs = []
    for shard in range(args.shards):
        members = np.flatnonzero(owner == shard)
        users = kept[owner[kept] == shard] if shard in affected else members
        if len(users):
            jobs.append((shard, raw, users))
    print(f'{args.backbone}/{args.dataset}/{args.seed}: fitting {len(jobs)} experts ({variant})',
          flush=True)
    fitted, training = benchmark.fit_shards(jobs, cfg, args, device, None, kept, [])
    return list(fitted.values()), dict(
        refitted_shards=sum(shard in affected for shard in fitted),
        assignment_hash=benchmark.digest(owner), training=training,
    )


def run(cli):
    torch.set_num_threads(4)
    device = torch.device(cli.device)
    if device.type == 'cuda' and cli.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(cli.memory_fraction, device)

    args = SimpleNamespace(**vars(cli), shards=10, epochs=30, validation_every=2,
                           aggregation_epochs=10, fraction=.01, fast_shard_fit=True)
    raw = benchmark.load_data(args.dataset, args.seed)
    deleted = np.sort(np.random.default_rng(args.seed + 10000).permutation(raw.U)
                      [:max(1, round(raw.U * args.fraction))])
    kept = np.setdiff1d(np.arange(raw.U), deleted)
    source_sha256 = hashlib.sha256(Path(benchmark.__file__).read_bytes()).hexdigest()
    metadata = dict(ridge_device='cpu' if args.ridge_on_cpu else args.device,
                    backbone=args.backbone, dataset=args.dataset, seed=args.seed,
                    fraction=args.fraction, epochs=args.epochs, validation_every=args.validation_every,
                    split_hash=raw.meta['split_hash'], social_hash=raw.meta['social_hash'],
                    deletion_hash=benchmark.digest(deleted), source_sha256=source_sha256,
                    torch_version=torch.__version__, host=os.environ.get('RUN_HOST_LABEL'))
    path = args.output / f'{args.backbone}-{args.dataset}-{args.seed}.json'
    result = json.loads(path.read_text()) if path.is_file() else dict(metadata, variants={})
    if any(result.get(key) != value for key, value in metadata.items()):
        raise ValueError(f'Existing result uses a different protocol or environment: {path}')
    pending = [variant for variant in args.variants if variant not in result['variants']]
    scoring_pending = any(variant in SCORER_VARIANTS for variant in pending)
    if scoring_pending:
        pending = [*SCORER_VARIANTS, *(v for v in pending if v not in SCORER_VARIANTS)]
    if not pending:
        return
    interactions = sp.csr_matrix((np.ones(len(raw.train)), raw.train.T), shape=(raw.U, raw.I))
    svd = TruncatedSVD(n_components=min(32, raw.I - 1), random_state=args.seed).fit_transform(interactions)
    cfg = dict(seed=args.seed, lr=.001, emb_size=64, n_layer=3, tau=.2, reg=0., batch_size=2048)
    if args.backbone == 'ODSR':
        eps, ssl_reg, dropout = {'epinions': (.46, .18, .14), 'yelp2018': (.54, .43, .17)}[args.dataset]
        cfg.update(eps=eps, ssl_reg=ssl_reg, dropout=dropout)
    data = benchmark.backbone_graph(raw, kept, args.backbone, device)
    ridge = None
    shared = None
    scorer_results = {}
    for variant in pending:
        args.shards = {'shards20': 20, 'shards50': 50}.get(variant, 10)
        if variant in SCORER_VARIANTS:
            if shared is None:
                shared = fit_experts(raw, kept, deleted, svd, cfg, args, device, FULL)
            parts, diagnostics = shared
        else:
            parts, diagnostics = fit_experts(raw, kept, deleted, svd, cfg, args, device, variant)
        if args.ridge_on_cpu and ridge is None:
            print('Fitting shared item associations on CPU', flush=True)
            ridge = benchmark.RetainedRidge(data, torch.device('cpu'))
            ridge.coefficients = ridge.coefficients.to(device)
            ridge.item_ids = ridge.item_ids.to(device)
        model = build_scorer(parts, data, args, device, variant, ridge)
        utility = benchmark.evaluate_deployment(model, data, device)
        record = dict(utility=utility, shards=args.shards, **diagnostics)
        if variant in SCORER_VARIANTS:
            scorer_results[variant] = record
            if len(scorer_results) == len(SCORER_VARIANTS):
                result['variants'].update(scorer_results)
                benchmark.atomic_json(path, result)
        else:
            result['variants'][variant] = record
            benchmark.atomic_json(path, result)
        print(f'COMPLETE {variant}: Recall@20={utility["recall@20"]:.6f}', flush=True)
        del model, parts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbone', choices=('ODSR', 'DiffNet++'), required=True)
    parser.add_argument('--dataset', choices=('epinions', 'yelp2018'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--memory-fraction', type=float)
    parser.add_argument('--ridge-on-cpu', action='store_true')
    parser.add_argument('--variants', choices=CONTROLS, nargs='+', default=SCORER_VARIANTS)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
