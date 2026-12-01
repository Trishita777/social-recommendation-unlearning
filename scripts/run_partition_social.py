"""Fixed-partition user-withdrawal benchmark on ODSR and DiffNet++."""
import argparse
import hashlib
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.utils.extmath import randomized_svd
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F

from partition_odsr import ODSR, ROOT, atomic_json, digest, evaluate, graph, load_data
from partition_odsr import loss_terms, negatives, observed_batch_indices, seed_everything
from social_unlearning.diffnet_plus import DiffNetPlus, make_graph, training_examples, user_batch


PARTITION_DIFFUSION_METHOD = 'sorecremover_partition_diffusion'
PARTITION_RIDGE_METHOD = 'sorecremover_partition_ridge'
OWNER_DIFFUSION_METHODS = (PARTITION_DIFFUSION_METHOD, PARTITION_RIDGE_METHOD)
JOINT_EDGE_METHOD = 'sorecremover_joint_edges'
EDGE_METHODS = ('eemu_partition', JOINT_EDGE_METHOD)
BASELINES = ('receraser_social', 'ultrare_social', 'grapheraser_social', 'guide_social', 'eemu_partition')
METHODS = ('retrain', *BASELINES, *OWNER_DIFFUSION_METHODS, JOINT_EDGE_METHOD)
SOCIAL_WEIGHT = 0.5
LOCAL_SUPPORT_PRIOR = 4.0


def capacity_assignment(scores, capacities):
    """Greedily harden affinity/transport scores subject to shard capacities."""
    owners = np.full(len(scores), -1, dtype=np.int64)
    remaining = capacities.copy()
    for flat in np.argsort(-scores, axis=None, kind='stable'):
        user, shard = divmod(int(flat), len(capacities))
        if owners[user] < 0 and remaining[shard]:
            owners[user] = shard
            remaining[shard] -= 1
    if np.any(owners < 0):
        raise ValueError('Partition capacities did not cover every user')
    return owners


def social_adjacency(raw):
    edges = raw.social
    adjacency = sp.csr_matrix((np.ones(len(edges)), edges.T), shape=(raw.U, raw.U))
    return adjacency.maximum(adjacency.T)


def guide_partition(raw, adjacency, shards, seed):
    """Sparse GPFB-Fast relaxation with training-activity strata."""
    activity = np.bincount(raw.train[:, 0], minlength=raw.U)
    cutoffs = np.unique(np.quantile(activity, [.2, .4, .6, .8]))
    _, strata = np.unique(np.searchsorted(cutoffs, activity, side='left'), return_inverse=True)
    fairness = np.eye(strata.max() + 1)[strata]
    sizes = fairness.sum(axis=0)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.zeros_like(degree)
    np.power(degree, -.5, out=inverse, where=degree > 0)
    normalized = sp.diags(inverse) @ adjacency @ sp.diags(inverse)
    # Scale each stratum's penalty for the graph size; use the sparse F(F^T H) product.
    penalty = .01 / sizes.max()
    target = sizes[:, None] / math.sqrt(raw.U * shards)
    rng = np.random.default_rng(seed)
    embedding, _ = np.linalg.qr(rng.normal(size=(raw.U, shards)))
    for _ in range(10):
        update = (10 * embedding + normalized @ embedding
                  + penalty * fairness @ (target - fairness.T @ embedding))
        left, _, right = np.linalg.svd(update, full_matrices=False)
        embedding = left @ right
    centers = KMeans(n_clusters=shards, n_init=10, max_iter=50, random_state=seed)
    distances = centers.fit_transform(embedding)
    owners = np.empty(raw.U, dtype=np.int64)
    remainder_offset = 0
    for group in range(len(sizes)):
        users = np.flatnonzero(strata == group)
        capacity = np.bincount((np.arange(len(users)) + remainder_offset) % shards, minlength=shards)
        owners[users] = capacity_assignment(-distances[users], capacity)
        remainder_offset = (remainder_offset + len(users)) % shards
    return owners


def guide_repair(data, adjacency, users, active, backbone, device):
    """Fold mirror neighbors into self messages without copying other user vectors."""
    retained = adjacency[users][:, active]
    local = adjacency[users][:, users]
    missing = np.asarray(retained.sum(1) - local.sum(1)).ravel().astype(np.int64)
    if backbone == 'DiffNet++':
        mirror_rows = np.repeat(np.arange(len(users)), missing)
        loops = np.column_stack((mirror_rows, mirror_rows))
        data.edges['uu'] = np.concatenate((data.edges['uu'], loops))
        original_ids = users[mirror_rows]
        data.edge_keys['uu'] = np.concatenate((data.edge_keys['uu'], original_ids * adjacency.shape[0] + original_ids))
    else:
        local = local.astype(np.float32)
        local.setdiag(1 + missing)
        degrees = np.asarray(local.sum(1)).ravel()
        normalized = (sp.diags(1 / degrees) @ local).tocoo()
        coordinates = torch.as_tensor(np.stack((normalized.row, normalized.col)), device=device, dtype=torch.long)
        values = torch.as_tensor(normalized.data, device=device, dtype=data.adj_uu.dtype)
        data.adj_uu = torch.sparse_coo_tensor(coordinates, values, normalized.shape).coalesce()


def guide_affected_shards(adjacency, owners, deleted):
    neighbors = np.unique(adjacency[deleted].indices)
    return set(owners[np.concatenate((deleted, neighbors))])


def pyramid_histograms(adjacency, seed):
    dimensions = min(6, adjacency.shape[0])
    if adjacency.nnz:
        vectors, _, _ = randomized_svd(adjacency, n_components=dimensions, random_state=seed)
        magnitudes = np.abs(vectors) * math.sqrt(adjacency.shape[0])
        coordinates = magnitudes / (1 + magnitudes)
    else:
        coordinates = np.zeros((adjacency.shape[0], dimensions))
    coordinates = np.pad(coordinates, ((0, 0), (0, 6 - dimensions)))
    return [np.stack([np.bincount((column * bins).astype(int), minlength=bins)
                      for column in coordinates.T]) / len(coordinates)
            for bins in (1, 2, 4, 8)]


def guide_weights(adjacency, parts, active, seed):
    query = pyramid_histograms(adjacency[active][:, active], seed)
    scores = []
    for users, _, _ in parts:
        shard = pyramid_histograms(adjacency[users][:, users], seed)
        matches = [np.minimum(q, p).sum() for q, p in zip(query, shard)]
        scores.append(matches[-1] + sum((matches[i] - matches[i+1]) / 2**(3-i) for i in range(3)))
    return np.asarray(scores) / sum(scores)


def partition(raw, method, shards, seed, features=None):
    rng = np.random.default_rng(seed)
    if method == 'grapheraser_social':
        # Sparse, capacity-constrained label propagation on the social relation.
        edges = raw.social
        adj = sp.csr_matrix((np.ones(len(edges)), edges.T), shape=(raw.U, raw.U))
        adj = adj.maximum(adj.T)
        cap = math.ceil(raw.U / shards * 1.05)
        owner = np.empty(raw.U, dtype=np.int64)
        owner[rng.permutation(raw.U)] = np.arange(raw.U) % shards
        counts = np.bincount(owner, minlength=shards)
        for _ in range(30):
            votes = adj @ np.eye(shards)[owner]
            gain = votes.max(1) - votes[np.arange(raw.U), owner]
            moved = 0
            for user in np.argsort(-gain, kind='stable'):
                source = owner[user]
                target = int(votes[user].argmax())
                if gain[user] > 0 and counts[target] < cap and counts[source] > 1:
                    owner[user] = target
                    counts[source] -= 1
                    counts[target] += 1
                    moved += 1
            if moved == 0:
                break
        return owner

    cap = np.bincount(np.arange(raw.U) % shards, minlength=shards)
    social = None
    if method in OWNER_DIFFUSION_METHODS:
        # Compare user preferences and the preferences exposed by social neighbors.
        edges = raw.social
        adjacency = sp.csr_matrix((np.ones(len(edges)), edges.T), shape=(raw.U, raw.U))
        adjacency = adjacency.maximum(adjacency.T)
        social = normalize(adjacency, norm='l1')
        preferences = normalize(features)
        context = normalize(social @ preferences)
        views = [preferences, math.sqrt(SOCIAL_WEIGHT) * context]
        features = np.concatenate(views, axis=1)
    centers = features[rng.choice(raw.U, shards, replace=False)]
    owner = None
    for _ in range(20):
        cost = ((features[:, None] - centers[None]) ** 2).sum(2)
        if social is not None and owner is not None:
            # Marginal loss in retained social neighbors if this user moves.
            neighbor_share = social @ np.eye(shards)[owner]
            cost += SOCIAL_WEIGHT * (neighbor_share.max(axis=1, keepdims=True) - neighbor_share)
        scores = -cost
        if method in ('ultrare_social', *OWNER_DIFFUSION_METHODS):
            # Entropic transport with prescribed uniform user mass and shard capacity.
            scale = max(float(np.median(cost)) * 0.1, 1e-6)
            kernel = np.exp(-cost / scale).clip(min=1e-20)
            column = np.ones(shards)
            for _ in range(50):
                row = 1 / (kernel @ column)
                column = cap / (kernel.T @ row)
            scores = row[:, None] * kernel * column
        updated = capacity_assignment(scores, cap)
        if np.array_equal(owner, updated):
            break
        owner = updated
        centers = np.stack([features[owner == shard].mean(0) for shard in range(shards)])
    return owner


def eemu_edge_shards(raw, shards, seed):
    """Randomly balance each training profile across interaction shards."""
    rng = np.random.default_rng(seed)
    order = np.argsort(raw.train[:, 0], kind='stable')
    breaks = np.flatnonzero(np.diff(raw.train[order, 0])) + 1
    assignments = np.empty(len(raw.train), dtype=np.int64)
    for group in np.split(order, breaks):
        if len(group):
            assignments[rng.permutation(group)] = (np.arange(len(group)) + rng.integers(shards)) % shards

    # Assign undirected social pairs together to keep reverse links in one shard.
    _, pair_mapping = np.unique(np.sort(raw.social, axis=1), axis=0, return_inverse=True)
    n_pairs = int(pair_mapping.max()) + 1 if len(pair_mapping) else 0
    social_assignments = np.empty(n_pairs, dtype=np.int64)
    social_assignments[rng.permutation(n_pairs)] = np.arange(n_pairs) % shards
    return [SimpleNamespace(**{
        **vars(raw),
        'train': raw.train[assignments == shard],
        'social': raw.social[social_assignments[pair_mapping] == shard],
    }) for shard in range(shards)]


def joint_edge_shards(raw, shards, seed):
    """Keep each social pair beside one endpoint's preference history."""
    interactions = sp.csr_matrix((np.ones(len(raw.train)), raw.train.T), shape=(raw.U, raw.I))
    features = TruncatedSVD(n_components=min(32, raw.I - 1), random_state=seed).fit_transform(interactions)
    homes = partition(raw, PARTITION_RIDGE_METHOD, shards, seed, features)
    pairs, inverse = np.unique(np.sort(raw.social, axis=1), axis=0, return_inverse=True)
    left, right = np.sort(homes[pairs], axis=1).T
    social_owner = left.copy()
    for first in range(shards):
        for second in range(first + 1, shards):
            crossing = np.flatnonzero((left == first) & (right == second))
            social_owner[crossing[1::2]] = second
    return [SimpleNamespace(**{
        **vars(raw), 'train': raw.train[homes[raw.train[:, 0]] == shard],
        'social': raw.social[social_owner[inverse] == shard],
    }) for shard in range(shards)]


def edge_shard_users(raw_shard):
    return np.union1d(raw_shard.train[:, 0], raw_shard.social.ravel())


def edge_shard_affected(raw_shards, deleted):
    return {shard for shard, raw_shard in enumerate(raw_shards)
            if np.isin(raw_shard.train[:, 0], deleted).any() or np.isin(raw_shard.social, deleted).any()}


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def backbone_graph(raw, users, backbone, device):
    if backbone == 'DiffNet++':
        return make_graph(raw, users)
    return graph(raw, users, device)


def odsr_batches(data, rng, batch_size, device):
    order = rng.permutation(len(data.train))
    for start in range(0, len(order), batch_size):
        batch = data.train[order[start:start + batch_size]]
        u, p = torch.as_tensor(batch, device=device).T
        n = torch.as_tensor(negatives(data, batch[:, 0], rng), device=device)
        yield u, p, n


def diffnet_batches(data, rng, batch_size, device):
    examples = training_examples(data, rng, negative_draws=8)
    order = rng.permutation(sorted(examples))
    for start in range(0, len(order), batch_size):
        yield user_batch(examples, order[start:start + batch_size], device)


class ODSRItemPropagation(ODSR):
    """Compute only the item rows of ODSR's bipartite propagation."""
    def __init__(self, data, cfg, device):
        super().__init__(data, cfg, device)
        adjacency = self.sparse_norm_adj
        indices = adjacency.indices()
        item_rows = indices[0] >= self.user_num
        item_indices = indices[:, item_rows].clone()
        item_indices[0] -= self.user_num
        self.item_from_users = torch.sparse_coo_tensor(
            item_indices, adjacency.values()[item_rows], (self.item_num, self.user_num),
            is_coalesced=True,
        )
        del self.sparse_norm_adj

    def forward(self, current_ssl_mode=None):
        h_u, h_i = self.embedding_dict['user_emb'], self.embedding_dict['item_emb']
        social_state = h_u.clone()
        user_layers, item_layers = [h_u], [h_i]
        for layer in self.layers:
            next_i = torch.sparse.mm(self.item_from_users, h_u)
            h_u, social_state, _ = layer(
                h_i, social_state, self.adj_ui, self.adj_uu, current_ssl_mode, self.eps)
            h_i = next_i
            user_layers.append(h_u)
            item_layers.append(h_i)
        pooling = F.softmax(self.alphas, dim=0).view(1, -1, 1)
        return ((torch.stack(user_layers, dim=1) * pooling).sum(dim=1),
                (torch.stack(item_layers, dim=1) * pooling).sum(dim=1))


def cached_diffnet_batches(data, rng, batch_size, device, positives):
    examples = {}
    for user, pos in positives:
        if len(pos) == data.item_num:
            raise ValueError('User has no negative items')
        neg = rng.integers(data.item_num, size=len(pos) * 8)
        invalid = pos[np.minimum(np.searchsorted(pos, neg), len(pos) - 1)] == neg
        while invalid.any():
            neg[invalid] = rng.integers(data.item_num, size=int(invalid.sum()))
            invalid = pos[np.minimum(np.searchsorted(pos, neg), len(pos) - 1)] == neg
        neg = np.unique(neg)
        labels = np.empty(len(pos) + len(neg), dtype=np.float32)
        labels[:len(pos)] = 1
        labels[len(pos):] = 0
        examples[user] = np.concatenate((pos, neg)), labels
    order = rng.permutation(sorted(examples))
    for start in range(0, len(order), batch_size):
        yield user_batch(examples, order[start:start + batch_size], device)


class ShardValidation:
    """Reuse checkpoint-validation candidates and masks throughout a fit."""
    def __init__(self, data, device):
        truth = {}
        for user, item in data.val:
            truth.setdefault(int(user), set()).add(int(item))
        users = list(truth)
        self.k = min(20, data.item_num)
        self.count = len(users)
        self.batches = []
        for start in range(0, len(users), 128):
            batch = users[start:start + 128]
            rows, items = torch.as_tensor(observed_batch_indices(data.positives, batch), device=device)
            self.batches.append((torch.as_tensor(batch, device=device), rows, items,
                                 [truth[u] for u in batch]))

    @torch.no_grad()
    def __call__(self, model):
        model.eval()
        users, items = model()
        hits = 0.
        for user_ids, mask_rows, mask_items, truth in self.batches:
            scores = users[user_ids] @ items.T
            scores[mask_rows, mask_items] = -torch.inf
            tops = scores.topk(self.k, dim=1).indices.cpu().numpy()
            for top, positives in zip(tops, truth):
                hits += sum(i in positives for i in top) / len(positives)
        return hits / max(self.count, 1), users.detach(), items.detach()


def fit_shard(raw, users, cfg, args, device, guide=None, active=None, training_log=None):
    seed_everything(args.seed)
    data = backbone_graph(raw, users, args.backbone, device)
    optimize = getattr(args, 'fast_shard_fit', False)
    if guide is not None:
        guide_repair(data, guide, users, active, args.backbone, device)
    # Give independent shards a common data-independent item coordinate system.
    item_generator = torch.Generator(device=device).manual_seed(args.seed + 1_000_000)
    if args.backbone == 'DiffNet++':
        model = DiffNetPlus(data, 64, device)
        nn.init.normal_(model.item_embeddings, std=.01, generator=item_generator)
        if optimize:
            positives = [(user, np.array(sorted(items), dtype=np.int64))
                         for user, items in enumerate(data.positives) if items]

            def batches(data, rng, batch_size, device):
                return cached_diffnet_batches(data, rng, batch_size, device, positives)
        else:
            batches = diffnet_batches
        loss_fn = model.loss
        batch_size = 512
        lr = getattr(args, 'diffnet_learning_rate', .0005)
    else:
        model_type = ODSRItemPropagation if optimize else ODSR
        model = model_type(data, cfg, device).to(device)
        nn.init.xavier_uniform_(model.embedding_dict['item_emb'], generator=item_generator)
        batches = odsr_batches
        loss_fn = lambda u, p, n: loss_terms(model, u, p, n)
        batch_size = cfg['batch_size']
        lr = cfg['lr']
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(args.seed)
    best_score = -1
    best = None
    best_epoch = None
    steps = 0
    patience = 0
    validation = ShardValidation(data, device) if optimize else None
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in batches(data, rng, batch_size, device):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(*batch)
            if optimize:
                losses.append(loss.detach())
            elif not torch.isfinite(loss):
                raise ValueError('Nonfinite shard loss')
            loss.backward()
            optimizer.step()
            steps += 1
        if losses and not torch.isfinite(torch.stack(losses)).all():
            raise ValueError('Nonfinite shard loss')
        if epoch == 1 or epoch % args.validation_every == 0 or epoch == args.epochs:
            if validation is None:
                metrics, (users_emb, items_emb, _) = evaluate(model, data, data.val, device, recall_only=True)
                score = metrics.get('recall@20', 0)
            else:
                score, users_emb, items_emb = validation(model)
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best = (data.keep, users_emb.clone(), items_emb.clone())
                patience = 0
            else:
                patience += 1
            if patience >= 10:
                break
    if training_log is not None:
        training_log.update(epochs=epoch, best_epoch=best_epoch, optimizer_steps=steps,
                            best_validation_recall_at_20=best_score,
                            stopped_on_patience=patience >= 10)
    return best


class Embeddings(nn.Module):
    def __init__(self, users, items):
        super().__init__()
        self.users = users
        self.items = items

    def forward(self):
        return self.users, self.items


def shard_item_support(data, shard_rows):
    owners = np.empty(len(data.keep), dtype=np.int64)
    for shard, rows in enumerate(shard_rows):
        owners[rows] = shard
    train_users, train_items = data.train.T
    counts = np.bincount(
        owners[train_users] * data.item_num + train_items,
        minlength=len(shard_rows) * data.item_num,
    ).reshape(len(shard_rows), data.item_num)
    return owners, counts


def support_weighted_item_catalogs(data, shard_rows, items, counts=None):
    """Shrink each local catalog toward a consensus weighted by item evidence."""
    if counts is None:
        _, counts = shard_item_support(data, shard_rows)
    counts = torch.as_tensor(counts, device=items.device, dtype=items.dtype)
    evidence = counts.log1p()
    total_evidence = evidence.sum(0)
    consensus = (evidence.unsqueeze(-1) * items).sum(0) / total_evidence.clamp_min(1e-8).unsqueeze(-1)
    consensus = torch.where(total_evidence[:, None] > 0, consensus, items.mean(0))
    local_fraction = (counts / (counts + LOCAL_SUPPORT_PRIOR)).unsqueeze(-1)
    return torch.lerp(consensus.unsqueeze(0), items, local_fraction)


class ScoredGroups(list):
    def __init__(self, groups, diagnostics):
        super().__init__(groups)
        self.routing_diagnostics = diagnostics


def evaluate_deployment(model, data, device, pairs=None, *, recall_only=False):
    pairs = data.test if pairs is None else pairs
    if isinstance(model, Embeddings):
        metrics, _ = evaluate(model, data, pairs, device, recall_only=recall_only)
        return metrics

    totals = {}
    evaluated = 0
    for rows, shard_model in model:
        mapping = np.full(len(data.keep), -1, dtype=np.int64)
        mapping[rows] = np.arange(len(rows))
        shard_test = pairs[mapping[pairs[:, 0]] >= 0].copy()
        shard_test[:, 0] = mapping[shard_test[:, 0]]
        shard_data = SimpleNamespace(
            item_num=data.item_num,
            positives=[data.positives[row] for row in rows],
        )
        metrics, _ = evaluate(shard_model, shard_data, shard_test, device, recall_only=recall_only)
        count = metrics.pop('evaluated_users')
        evaluated += count
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + count * value
    return {**{name: value / evaluated for name, value in totals.items()}, 'evaluated_users': evaluated}


def standardize_score_scale(users, items):
    """Scale each user's dot products to unit catalog standard deviation."""
    centered = items - items.mean(dim=0)
    covariance = centered.T @ centered / len(items)
    variance = ((users @ covariance) * users).sum(dim=1, keepdim=True)
    return users / variance.clamp_min(1e-12).sqrt()


def combine_partition_svd(groups, data, args, device, use_diffusion=False):
    """Recover cross-shard item evidence from the current interaction graph."""
    train_users, train_items = data.train.T
    interactions = sp.csr_matrix(
        (np.ones(len(train_users), dtype=np.float32), (train_users, train_items)),
        shape=(len(data.keep), data.item_num),
    )
    item_counts = np.asarray(interactions.sum(axis=0)).ravel()
    item_weights = np.maximum(item_counts, 1) ** -.25
    weighted = normalize(interactions.multiply(item_weights).tocsr(), norm='l2')
    rank = min(128, *weighted.shape)
    left, singular, right = randomized_svd(weighted, n_components=rank, random_state=args.seed)
    global_users = torch.as_tensor(left * singular, device=device)
    global_items = torch.as_tensor(right.T.copy(), device=device)
    global_users = standardize_score_scale(global_users, global_items)
    local_users = [standardize_score_scale(model.users, model.items) for _, model in groups]

    def blended(weight):
        if weight == 0:
            return groups
        return [
            (rows, Embeddings(torch.cat((users * (1 - weight), global_users[rows] * weight), dim=1),
                              torch.cat((model.items, global_items), dim=1)))
            for (rows, model), users in zip(groups, local_users)
        ]

    rng = np.random.default_rng(args.seed + 41000)
    calibration_users = rng.permutation(np.unique(data.val[:, 0]))[:2048]
    calibration = data.val[np.isin(data.val[:, 0], calibration_users)]
    scores = {}
    if len(calibration):
        for weight in (0., .25, .5, .75, 1.):
            scores[weight] = evaluate_deployment(blended(weight), data, device, calibration, recall_only=True)['recall@20']
    weight = max(scores, key=lambda value: (scores[value], -value)) if scores else 0.
    selected = blended(weight)
    diagnostics = {
        'svd_rank': rank,
        'svd_weight': weight,
        'calibration_users': len(calibration_users),
        'calibration_recall_at_20': scores,
    }
    if use_diffusion and len(calibration):
        selected, diffusion = calibrate_partition_diffusion(
            selected, interactions, item_counts, data, calibration, device)
        diagnostics.update(diffusion)
    return ScoredGroups(selected, diagnostics)


class DiffusionScores(Embeddings):
    def __init__(self, model, rows, transitions, user_items, item_weights, weight):
        super().__init__(model.users, model.items)
        self.rows = rows
        self.transitions = transitions
        self.user_items = user_items
        self.item_weights = item_weights
        self.weight = weight

    def score_batch(self, users):
        rows = self.rows[users]
        start = torch.from_numpy(self.user_items[rows].toarray().T.copy()).to(self.items.device)
        item_to_user, user_to_item = self.transitions
        scores = (user_to_item @ (item_to_user @ start)).T.contiguous()
        scores *= self.item_weights
        # Exclude paths that return to observed items when setting the score scale.
        scores.masked_fill_(start.T.bool(), 0)
        scale = scores.std(dim=1, keepdim=True, correction=0).clamp_min(1e-12)
        return (1 - self.weight) * (self.users[users] @ self.items.T) + self.weight * scores / scale


def calibrate_partition_diffusion(groups, interactions, item_counts, data, calibration, device):
    # User -> item -> user -> item on retained interactions. Penalize item popularity.
    user_items = normalize(interactions, norm='l1')
    item_users = normalize(interactions.T.tocsr(), norm='l1')

    def sparse(matrix):
        return torch.sparse_csr_tensor(
            torch.as_tensor(matrix.indptr, device=device),
            torch.as_tensor(matrix.indices, device=device),
            torch.as_tensor(matrix.data, device=device),
            size=matrix.shape,
        )

    transitions = sparse(item_users.T.tocsr()), sparse(user_items.T.tocsr())
    item_weights = torch.as_tensor(np.maximum(item_counts, 1) ** -.5, device=device)
    models = [(rows, Embeddings(standardize_score_scale(model.users, model.items), model.items))
              for rows, model in groups]

    def blended(weight):
        if weight == 0:
            return groups
        return [(rows, DiffusionScores(model, rows, transitions, user_items, item_weights, weight))
                for rows, model in models]

    scores = {weight: evaluate_deployment(blended(weight), data, device, calibration, recall_only=True)['recall@20']
              for weight in (0., .05, .15, .35, .65)}
    weight = max(scores, key=lambda value: (scores[value], -value))
    return blended(weight), {'diffusion_weight': weight, 'diffusion_calibration_recall_at_20': scores}


class ShardScoreEnsemble(Embeddings):
    def __init__(self, experts, positives, item_num):
        users, items, _, _ = experts[0]
        super().__init__(users, items)
        self.experts = experts
        self.positives = positives
        self.item_num = item_num

    def score_batch(self, users):
        user_ids = torch.as_tensor(users, device=self.items.device)
        scores = self.items.new_zeros((len(users), self.item_num))
        seen = torch.zeros_like(scores, dtype=torch.bool)
        rows, items = torch.as_tensor(
            observed_batch_indices(self.positives, users), device=scores.device)
        seen[rows, items] = True
        for profiles, item_vectors, item_ids, eligible in self.experts:
            logits = profiles.index_select(0, user_ids) @ item_vectors.T
            unavailable = seen.index_select(1, item_ids) | ~eligible[user_ids, None]
            logits.masked_fill_(unavailable, -torch.inf)
            probabilities = logits.softmax(dim=1).nan_to_num_(nan=0)
            scores.index_add_(1, item_ids, probabilities)
        return scores.div_(len(self.experts))


def combine_partition_scores(parts, data, edge_shards=None):
    shard_rows = [data.mapping[ids] for ids, _, _ in parts]
    if edge_shards is None:
        _, counts = shard_item_support(data, shard_rows)
    else:
        counts = [np.bincount(shard.train[:, 1], minlength=data.item_num) for shard in edge_shards]
        shard_rows = [data.mapping[np.unique(shard.train[:, 0])] for shard in edge_shards]
    interactions = sp.csr_matrix(
        (np.ones(len(data.train), dtype=np.float32), data.train.T),
        shape=(len(data.keep), data.item_num),
    )
    experts = []
    for rows, (ids, owner_embeddings, vectors), count in zip(shard_rows, parts, counts):
        supported = count > 0
        if not supported.any():
            continue
        active_vectors = vectors[supported]
        history = interactions[:, supported]
        profiles = normalize(history, norm='l1') @ active_vectors.cpu().numpy()
        profiles = torch.as_tensor(profiles, device=vectors.device)
        # Fold in users absent from this shard using its own item coordinates.
        if edge_shards is None:
            profiles[rows] = owner_embeddings
        else:
            profiles[rows] = owner_embeddings[np.searchsorted(ids, data.keep[rows])]
        eligible = np.diff(history.indptr) > 0
        eligible[rows] = True
        experts.append((standardize_score_scale(profiles, active_vectors), active_vectors,
                        torch.as_tensor(np.flatnonzero(supported), device=vectors.device),
                        torch.as_tensor(eligible, device=vectors.device)))
    return ShardScoreEnsemble(experts, data.positives, data.item_num)


class JointEdgeScores(Embeddings):
    """Blend native expert scores with low-rank and local-walk graph scores."""
    def __init__(self, ensemble, users, items, walks, item_to_user, user_to_item, item_weights):
        super().__init__(users, items)
        self.ensemble = ensemble
        self.walks = walks
        self.item_to_user = item_to_user
        self.user_to_item = user_to_item
        self.item_weights = item_weights
        self.weights = (1., 0., 0.)

    @staticmethod
    def normalize_scores(scores):
        return scores / scores.std(dim=1, keepdim=True, correction=0).clamp_min(1e-12)

    def diffusion_scores(self, users):
        start = torch.from_numpy(self.walks[users].toarray().T.copy()).to(self.items.device)
        diffusion = (self.user_to_item @ (self.item_to_user @ start)).T.contiguous()
        return diffusion * self.item_weights

    def components(self, users, active=(True, True, True)):
        local = self.ensemble.score_batch(users) if active[0] else None
        latent = self.users[users] @ self.items.T if active[1] else None
        diffusion = self.diffusion_scores(users) if active[2] else None
        return tuple(self.normalize_scores(score) if score is not None else None
                     for score in (local, latent, diffusion))

    def score_batch(self, users):
        active = tuple(weight != 0 for weight in self.weights)
        return sum(weight * score for weight, score in zip(self.weights, self.components(users, active))
                   if score is not None)


def calibrate_joint_edge_scores(parts, data, raw_shards, args, device):
    ensemble = combine_partition_scores(parts, data, edge_shards=raw_shards)
    interactions = sp.csr_matrix((np.ones(len(data.train), dtype=np.float32), data.train.T),
                                 shape=(len(data.keep), data.item_num))
    counts = np.maximum(np.asarray(interactions.sum(axis=0)).ravel(), 1)
    weighted = normalize(interactions.multiply(counts ** -.25).tocsr(), norm='l2')
    rank = min(128, *weighted.shape)
    left, singular, right = randomized_svd(weighted, n_components=rank, random_state=args.seed)
    walks = normalize(interactions, norm='l1')

    def sparse(matrix):
        return torch.sparse_csr_tensor(torch.as_tensor(matrix.indptr, device=device),
                                       torch.as_tensor(matrix.indices, device=device),
                                       torch.as_tensor(matrix.data, device=device),
                                       size=matrix.shape)

    model = JointEdgeScores(ensemble, torch.as_tensor(left * singular, device=device),
                            torch.as_tensor(right.T.copy(), device=device), walks,
                            sparse(normalize(interactions.T.tocsr(), norm='l1').T.tocsr()),
                            sparse(walks.T.tocsr()), torch.as_tensor(counts ** -.5, device=device))
    candidates = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.), (.5, .5, 0.),
                  (.5, 0., .5), (.2, .4, .4), (0., .5, .5), (.1, .2, .7), (.1, .7, .2))
    rng = np.random.default_rng(args.seed + 41000)
    users = rng.permutation(np.unique(data.val[:, 0]))[:2048]
    truth = {int(u): set() for u in users}
    for user, item in data.val[np.isin(data.val[:, 0], users)]:
        truth[user].add(item)
    totals = dict.fromkeys(candidates, 0.)
    with torch.no_grad():
        for batch in np.array_split(users, max(1, math.ceil(len(users) / 128))):
            if not len(batch):
                continue
            components = model.components(batch)
            rows, items = observed_batch_indices(data.positives, batch)
            for weights in candidates:
                scores = sum(weight * score for weight, score in zip(weights, components))
                scores[rows, items] = -torch.inf
                for user, top in zip(batch, scores.topk(min(20, data.item_num), dim=1).indices.cpu().numpy()):
                    totals[weights] += sum(item in truth[user] for item in top) / len(truth[user])
    model.weights = max((weights for weights in candidates if weights[0] > 0), key=totals.get)
    model.graph_only_weights = max((weights for weights in candidates if weights[0] == 0), key=totals.get)
    model.routing_diagnostics = dict(svd_rank=rank, calibration_users=len(users),
                                     component_weights=dict(zip(('shards', 'svd', 'diffusion'), model.weights)),
                                     validation_recall_at_20=[
                                         dict(weights=weights, recall=total / max(len(users), 1))
                                         for weights, total in totals.items()
                                     ])
    return model


class RetainedRidge:
    """Fit a zero-diagonal item ridge scorer on the supported retained catalog."""
    def __init__(self, data, device):
        counts = np.bincount(data.train[:, 1], minlength=data.item_num)
        supported = np.flatnonzero(counts >= 3)
        ordered = supported[np.argsort(-counts[supported], kind='stable')]
        selected = np.sort(ordered[:16384])
        self.item_ids = torch.as_tensor(selected, device=device)
        self.item_num = data.item_num
        self.regularization = 150.
        matrix = sp.csr_matrix((np.ones(len(data.train), dtype=np.float32), data.train.T),
                               shape=(len(data.keep), data.item_num))
        self.interactions = matrix[:, selected].tocsr()
        gram = torch.as_tensor((self.interactions.T @ self.interactions).toarray(), device=device)
        if not len(selected):
            self.coefficients = gram
            return
        gram.diagonal().add_(self.regularization)
        precision = torch.cholesky_inverse(torch.linalg.cholesky(gram))
        precision.div_(-precision.diagonal().clone())
        precision.diagonal().zero_()
        self.coefficients = precision

    def score(self, users):
        device = self.coefficients.device
        scores = self.coefficients.new_zeros((len(users), self.item_num))
        if len(self.item_ids):
            batch = self.interactions[users].tocsr()
            history = torch.sparse_csr_tensor(
                torch.as_tensor(batch.indptr, device=device),
                torch.as_tensor(batch.indices, device=device),
                torch.as_tensor(batch.data, device=device),
                size=batch.shape,
            )
            scores[:, self.item_ids] = history @ self.coefficients
        return scores


class OwnerRidgeScores(Embeddings):
    def __init__(self, base, rows, ridge):
        super().__init__(base.users, base.items)
        self.base = base
        self.rows = rows
        self.ridge = ridge
        self.weight = 0.

    def base_scores(self, users):
        if hasattr(self.base, 'score_batch'):
            return self.base.score_batch(users)
        return self.users[users] @ self.items.T

    def score_batch(self, users):
        original = self.base_scores(users)
        if self.weight == 0.:
            return original
        local = JointEdgeScores.normalize_scores(original)
        ridge = JointEdgeScores.normalize_scores(self.ridge.score(self.rows[users]))
        return (1 - self.weight) * local + self.weight * ridge


@torch.no_grad()
def calibrate_retained_ridge(groups, data, args, device, *, ridge=None):
    if ridge is None:
        ridge = RetainedRidge(data, device)
    models = [(rows, OwnerRidgeScores(model, rows, ridge)) for rows, model in groups]
    rng = np.random.default_rng(args.seed + 41000)
    selected = rng.permutation(np.unique(data.val[:, 0]))[:2048]
    truth = {int(u): set() for u in selected}
    for user, item in data.val[np.isin(data.val[:, 0], selected)]:
        truth[user].add(item)
    candidates = (0., .15, .30, .50, .70, .85, .95, 1.)
    totals = dict.fromkeys(candidates, 0.)
    validation_users = np.zeros(len(data.keep), dtype=bool)
    validation_users[selected] = True
    for rows, model in models:
        users = np.flatnonzero(validation_users[rows])
        for start in range(0, len(users), 128):
            batch = users[start:start + 128]
            global_users = rows[batch]
            original = model.base_scores(batch)
            local = JointEdgeScores.normalize_scores(original)
            recovered = JointEdgeScores.normalize_scores(ridge.score(global_users))
            mask = torch.as_tensor(observed_batch_indices(data.positives, global_users), device=device)
            for weight in candidates:
                scores = ((1 - weight) * local + weight * recovered) if weight else original.clone()
                scores[mask[0], mask[1]] = -torch.inf
                top = scores.topk(min(20, data.item_num), dim=1).indices.cpu().numpy()
                for user, items in zip(global_users, top):
                    totals[weight] += sum(item in truth[user] for item in items) / len(truth[user])
    weight = max(candidates[:-1], key=totals.get) if len(ridge.item_ids) else 0.
    for _, model in models:
        model.weight = weight
    return ScoredGroups(models, dict(
        **groups.routing_diagnostics,
        ridge_catalog_size=len(ridge.item_ids),
        ridge_regularization=ridge.regularization,
        ridge_weight=weight,
        ridge_validation_recall_at_20={
            w: total / max(len(selected), 1) for w, total in totals.items()
        },
    ))


def combine(parts, data, method, args, device, guide=None, edge_shards=None):
    if method == JOINT_EDGE_METHOD:
        return calibrate_joint_edge_scores(parts, data, edge_shards, args, device)

    items = torch.stack([part[2] for part in parts])
    if method == 'eemu_partition':
        # A dot product in concatenated shard coordinates gives mean shard scores.
        users = items.new_zeros((len(data.keep), len(parts), items.shape[-1]))
        for shard, (ids, embedding, _) in enumerate(parts):
            users[data.mapping[ids], shard] = embedding
        combined_items = items.transpose(0, 1).reshape(data.item_num, -1) / args.shards
        return Embeddings(users.flatten(1), combined_items)

    if method in OWNER_DIFFUSION_METHODS:
        rows = [data.mapping[ids] for ids, _, _ in parts]
        catalogs = support_weighted_item_catalogs(data, rows, items)
        groups = [(part_rows, Embeddings(part[1], catalog))
                  for part_rows, part, catalog in zip(rows, parts, catalogs)]
        if method in OWNER_DIFFUSION_METHODS:
            combined = combine_partition_svd(
                groups, data, args, device, use_diffusion=method in OWNER_DIFFUSION_METHODS)
            if method == PARTITION_RIDGE_METHOD:
                return calibrate_retained_ridge(combined, data, args, device)
            return combined
        return groups

    users = torch.empty((len(data.keep), items.shape[-1]), device=device)
    for ids, embedding, _ in parts:
        users[data.mapping[ids]] = embedding

    if method == 'guide_social':
        weights = torch.as_tensor(guide_weights(guide, parts, data.keep, args.seed), device=device, dtype=items.dtype)
        return Embeddings(users, (weights[:, None, None] * items).sum(0))

    if method == 'ultrare_social' or len(parts) == 1:
        return Embeddings(users, items.mean(0))

    seed_everything(args.seed)
    if method == 'receraser_social':
        attention = nn.Sequential(nn.Linear(items.shape[-1], 32), nn.ReLU(), nn.Linear(32, 1)).to(device)

        def item_vectors(ids):
            vectors = items[:, ids]
            weights = attention(vectors).softmax(dim=0)
            return (weights * vectors).sum(0)
    else:
        attention = nn.Embedding(1, len(parts)).to(device)
        nn.init.zeros_(attention.weight)

        def item_vectors(ids):
            weights = attention.weight.flatten().softmax(dim=0)
            return (weights[:, None, None] * items[:, ids]).sum(0)

    optimizer = torch.optim.Adam(attention.parameters(), lr=0.01)
    rng = np.random.default_rng(args.seed)
    val_seen = [positive.copy() for positive in data.positives]
    for user, item in data.val:
        val_seen[user].add(int(item))
    sampler_data = SimpleNamespace(item_num=data.item_num, positives=val_seen)
    for _ in range(args.aggregation_epochs):
        order = rng.permutation(len(data.val))
        for start in range(0, len(order), 2048):
            batch = data.val[order[start:start + 2048]]
            u, p = torch.as_tensor(batch, device=device).T
            n = torch.as_tensor(negatives(sampler_data, batch[:, 0], rng), device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.softplus(-(users[u] * (item_vectors(p) - item_vectors(n))).sum(1)).mean()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return Embeddings(users, item_vectors(slice(None)))


def fit_shard_worker(shard, raw, users, cfg, args, device_name, guide, active):
    torch.set_num_threads(1)
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    training = {'shard': shard, 'users': len(users), 'device': str(device)}
    start = time.perf_counter()
    ids, user_vectors, item_vectors = fit_shard(raw, users, cfg, args, device, guide, active, training)
    training['fit_seconds'] = time.perf_counter() - start
    training['peak_gpu_bytes'] = torch.cuda.max_memory_allocated(device)
    return (ids, user_vectors.cpu().numpy(), item_vectors.cpu().numpy()), training


def fit_shards(jobs, cfg, args, device, guide, active, workers):
    fitted, training = {}, []
    if not workers:
        for shard, raw, users in jobs:
            record = {'shard': shard, 'users': len(users)}
            fitted[shard] = fit_shard(raw, users, cfg, args, device, guide, active, record)
            training.append(record)
        return fitted, training

    futures = []
    for index, (shard, raw, users) in enumerate(jobs):
        name, executor = workers[index % len(workers)]
        futures.append(executor.submit(fit_shard_worker, shard, raw, users, cfg, args, name, guide, active))
    for future in futures:
        (ids, user_vectors, item_vectors), record = future.result()
        fitted[record['shard']] = (
            ids, torch.as_tensor(user_vectors, device=device), torch.as_tensor(item_vectors, device=device))
        training.append(record)
    return fitted, training


def run(args):
    requested = [torch.device(name) for name in getattr(args, 'shard_devices', [])]
    if any(d.type != 'cuda' or d.index is None or d.index >= torch.cuda.device_count()
           for d in requested) or len(set(requested)) != len(requested):
        raise ValueError('Shard devices must be distinct visible CUDA devices with explicit indices')
    with ExitStack() as stack:
        workers = [
            (str(d), stack.enter_context(ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context('spawn'))))
            for d in requested
        ]
        run_benchmark(args, workers)


def _prepare_original_partition(raw, method, cfg, args, fit_args, device, workers):
    synchronize(device)
    setup = time.perf_counter()
    before = None
    original_training = []
    guide = None
    raw_shards = None
    if method == 'retrain':
        owner = np.zeros(raw.U, dtype=np.int64)
        parts = 1
        partition_seconds = 0.0
    elif method in EDGE_METHODS:
        partition_edges = joint_edge_shards if method == JOINT_EDGE_METHOD else eemu_edge_shards
        raw_shards = partition_edges(raw, args.shards, args.seed)
        parts = args.shards
        partition_seconds = time.perf_counter() - setup
    elif method == 'guide_social':
        guide = social_adjacency(raw)
        parts = args.shards
        owner = guide_partition(raw, guide, parts, args.seed)
        partition_seconds = time.perf_counter() - setup
    else:
        features = None
        if method != 'grapheraser_social':
            ui = sp.csr_matrix((np.ones(len(raw.train)), raw.train.T), shape=(raw.U, raw.I))
            features = TruncatedSVD(n_components=min(32, raw.I - 1), random_state=args.seed).fit_transform(ui)
        owner = partition(raw, method, args.shards, args.seed, features)
        parts = args.shards
        partition_seconds = time.perf_counter() - setup
    if raw_shards is None:
        original_users = [np.flatnonzero(owner == shard) for shard in range(parts)]
        raw_shards = [raw] * parts
    else:
        original_users = [edge_shard_users(raw_shard) for raw_shard in raw_shards]
    if method != 'retrain':
        all_users = np.arange(raw.U)
        jobs = [(shard, raw_shard, ids) for shard, (raw_shard, ids)
                in enumerate(zip(raw_shards, original_users)) if len(ids)]
        before, original_training = fit_shards(jobs, cfg, fit_args, device, guide, all_users, workers)
        if method == JOINT_EDGE_METHOD:
            print(f'Fitted {len(before)} initial edge shards', flush=True)
        initial_order = sorted(before)
        combine([before[shard] for shard in initial_order],
                backbone_graph(raw, all_users, args.backbone, device), method, args, device, guide,
                edge_shards=[raw_shards[shard] for shard in initial_order])
    synchronize(device)
    setup_seconds = time.perf_counter() - setup if before is not None else None
    return (owner if method not in EDGE_METHODS else None, guide, raw_shards, original_users,
            before, original_training, partition_seconds, setup_seconds)


def run_benchmark(args, workers, *, raw=None, original_partitions=None):
    # Sweep callers reuse this cache only with the same data, method setup and device.
    reuse_original_partitions = original_partitions is not None
    if original_partitions is None:
        original_partitions = {}
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if min(args.epochs, args.aggregation_epochs, args.validation_every) < 1:
        raise ValueError('Epoch budgets and validation interval must be positive')
    if raw is None:
        raw = load_data(args.dataset, args.seed)
    n_delete = max(1, round(raw.U * args.fraction))
    if not 0 < args.fraction < 1 or n_delete >= raw.U or not 2 <= args.shards <= raw.U:
        raise ValueError('Need a nonempty retained graph and at least two valid shards')
    deleted = np.sort(np.random.default_rng(args.seed + 10000).permutation(raw.U)[:n_delete])
    keep = np.setdiff1d(np.arange(raw.U), deleted)
    dataset_config = {
        'epinions': dict(eps=.46, ssl_reg=.18, dropout=.14),
        'yelp2018': dict(eps=.54, ssl_reg=.43, dropout=.17),
        'douban-book': dict(eps=.57, ssl_reg=.58, dropout=.01),
    }
    cfg = dict(seed=args.seed, lr=.001, emb_size=64, n_layer=3, tau=.2, reg=0.,
               batch_size=2048, **(dataset_config[args.dataset] if args.backbone == 'ODSR' else {}))
    results = dict(backbone=args.backbone, dataset=args.dataset, seed=args.seed, fraction=args.fraction,
                   shards=args.shards, epochs=args.epochs, aggregation_epochs=args.aggregation_epochs,
                   validation_every=args.validation_every, split_hash=raw.meta['split_hash'],
                   deleted_users=len(deleted), deletion_hash=digest(deleted), social_hash=raw.meta['social_hash'],
                   gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   device=str(device), shard_devices=[name for name, _ in workers],
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   completion='partial', methods={})
    if args.backbone == 'DiffNet++':
        implementation = ROOT / 'src/social_unlearning/diffnet_plus.py'
        results['backbone_source_sha256'] = hashlib.sha256(implementation.read_bytes()).hexdigest()
        results['backbone_recipe'] = dict(dimension=64, learning_rate=.0005, users_per_batch=512, negative_draws=8)
    for method in METHODS:
        if method not in args.methods:
            continue
        fit_args = (SimpleNamespace(**{**vars(args), 'fast_shard_fit': True})
                    if method in (JOINT_EDGE_METHOD, *OWNER_DIFFUSION_METHODS) else args)
        print('START', args.dataset, args.seed, method, flush=True)
        if method not in original_partitions:
            original_partitions[method] = _prepare_original_partition(
                raw, method, cfg, args, fit_args, device, workers)
        (owner, guide, raw_shards, original_users, before, original_training,
         partition_seconds, setup_seconds) = original_partitions[method]
        if not reuse_original_partitions:
            del original_partitions[method]
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        elapsed_start = time.perf_counter()
        if method in EDGE_METHODS:
            affected = edge_shard_affected(raw_shards, deleted)
        elif guide is not None:
            affected = guide_affected_shards(guide, owner, deleted)
        else:
            affected = set(owner[deleted])
        jobs, reused, retained_shards = [], {}, {}
        for shard, (users, raw_shard) in enumerate(zip(original_users, raw_shards)):
            retained = np.setdiff1d(users, deleted)
            if method in EDGE_METHODS and shard in affected:
                train = raw_shard.train[~np.isin(raw_shard.train[:, 0], deleted)]
                social = raw_shard.social[~np.isin(raw_shard.social, deleted).any(1)]
                raw_shard = SimpleNamespace(**{**vars(raw_shard), 'train': train, 'social': social})
                retained = edge_shard_users(raw_shard)
            if len(retained):
                retained_shards[shard] = raw_shard
                if shard in affected:
                    jobs.append((shard, raw_shard, retained))
                else:
                    reused[shard] = before[shard]
        fitted, update_training = fit_shards(
            jobs, cfg, fit_args, device, guide, keep, workers if method != 'retrain' else [])
        fitted.update(reused)
        after = [fitted[shard] for shard in sorted(fitted)]
        if method == JOINT_EDGE_METHOD:
            synchronize(device)
            joint_refit_seconds = time.perf_counter() - elapsed_start
            print(f'Refit {len(jobs)} edge shards and reused {len(reused)}', flush=True)
        retained_data = backbone_graph(raw, keep, args.backbone, device)
        model = combine(after, retained_data, method, args, device, guide,
                        edge_shards=[retained_shards[shard] for shard in sorted(fitted)])
        synchronize(device)
        update_seconds = time.perf_counter() - elapsed_start
        peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
        start = time.perf_counter()
        metrics = evaluate_deployment(model, retained_data, device)
        row = dict(utility=metrics, partition_seconds=partition_seconds, original_setup_seconds=setup_seconds,
                   update_seconds=update_seconds, test_seconds=time.perf_counter() - start,
                   peak_gpu_bytes=peak, affected_shards=len(affected),
                   shard_users=[len(ids) for ids in original_users],
                   original_training=original_training, update_training=update_training)
        if method in EDGE_METHODS:
            row['shard_interactions'] = [len(raw_shard.train) for raw_shard in raw_shards]
            row['shard_social_edges'] = [len(raw_shard.social) for raw_shard in raw_shards]
            row['method_config'] = dict(partitioner='random per-user interaction edge sharding',
                                        social='disjoint random undirected pairs',
                                        aggregation='mean shard scores; absent shard-user contributes zero')
        else:
            row['within_shard_social_edge_fraction'] = float(np.mean(owner[raw.social[:, 0]] == owner[raw.social[:, 1]]))
        if method == JOINT_EDGE_METHOD:
            row['method_config'] = dict(
                partitioner='preference-based owner shards with jointly assigned incident social pairs',
                aggregation='validation-calibrated shard scores, retained SVD and retained diffusion')
            row['expert_refit_seconds'] = joint_refit_seconds
            row['scorer_rebuild_seconds'] = update_seconds - joint_refit_seconds
            row['calibration'] = model.routing_diagnostics
            selected_weights = model.weights
            row['aggregation_controls'] = {}
            for label, weights in (('shards_only', (1., 0., 0.)), ('graph_only', model.graph_only_weights)):
                model.weights = weights
                row['aggregation_controls'][label] = dict(
                    weights=weights, utility=evaluate_deployment(model, retained_data, device))
            model.weights = selected_weights
        if guide is not None:
            row['method_config'] = dict(partitioner='sparse GPFB-Fast with activity quotas',
                                        repair='mirror social neighbors',
                                        aggregation='normalized pyramid match on retained social graphs')
        if method in OWNER_DIFFUSION_METHODS:
            row['method_config'] = dict(social_weight=SOCIAL_WEIGHT, local_support_prior=LOCAL_SUPPORT_PRIOR)
        if method in OWNER_DIFFUSION_METHODS:
            row['calibration'] = model.routing_diagnostics
        results['methods'][method] = row
        atomic_json(args.output, results)
        print(method, row, flush=True)
    results['completion'] = 'complete'
    atomic_json(args.output, results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbone', choices=['ODSR', 'DiffNet++'], default='ODSR')
    parser.add_argument('--dataset', choices=['epinions', 'yelp2018', 'douban-book'], required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shard-devices', nargs='+', default=[], metavar='CUDA_DEVICE',
                        help='Fit independent shards concurrently, with one worker per listed CUDA device')
    parser.add_argument('--fraction', type=float, default=.01)
    parser.add_argument('--shards', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--aggregation-epochs', type=int, default=10)
    parser.add_argument('--validation-every', type=int, default=2)
    parser.add_argument('--methods', nargs='+', choices=METHODS,
                        default=(PARTITION_RIDGE_METHOD,))
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
