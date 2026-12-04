#!/usr/bin/env python3
"""GeneField v4.7.6: discover and confirm region/gene-group/direction triplets.

Run: python GeneField.py --input /path/to/spaceranger/outs --output result.json.gz
Input: ordinary 10x Visium H5 or MEX counts plus tissue positions. Only in-tissue
spots and Gene Expression features are used. Coordinates use the Visium array
frame in micrometers (100-um spot spacing). See README.md for input examples.
NPZ files with counts[n,p], coords[n,2] in um and optional exposure[n] also work.
Without external exposure, full input count totals are selected automatically.
Confirmation uses group BH and within-candidate member BH with a strict majority.
The final selection has no calibrated strict-majority triplet FDR guarantee.
With exposure, the existing exposure offset analysis is used.

Python: trips, info = run(counts, coords, total=None, params=None)
JSON/JSON.GZ output: trips (significant=True selects confirmed results), info,
and metadata (including ordered Visium barcode and gene identities).
Tested with Python 3.12; requires numpy, scipy, scikit-learn, threadpoolctl,
and h5py for H5 input. See README.md for tested versions.
"""
from __future__ import annotations

# User settings. Default paths are relative to this file; command-line paths
# are relative to the current working directory.
INPUT_PATH = "outs"
OUTPUT_PATH = None  # None: GeneField_result.json.gz next to the input
OVERWRITE = False   # True: allow replacing an existing result

PARAMETERS = {
    # Data split and local gradients
    "seed": 1729,  # random seed for the discovery (D) / holdout (H) split
    "discovery_fraction": 0.5,  # fraction of D; 0.5 uses paired random assignment of neighboring spots
    "spacing": None,  # spot spacing (um); None uses the median nearest-neighbor distance
    "grad_radius": 3.5,  # initial gradient neighborhood radius, in spot spacings
    "grad_bandwidth": 2.0,  # initial gradient Gaussian bandwidth, in spot spacings
    # Shared spatial field and gene groups
    "seed_radius": 4.5,  # base fitting radius, in spot spacings
    "min_genes": 5,  # minimum genes per group, at least 5
    "pooled_max_new_candidates": 200,  # maximum number of candidates
    "pooled_max_components": 3,  # maximum shared fields per region, 1-3
    "pooled_fit_radius_factor": 1.5,  # fitting radius = seed_radius x this factor
    "pooled_iterations": 5,  # alternating iterations of the shared negative binomial model
    "pooled_loading_penalty": 0.7,  # soft sparsity penalty on loadings, in loading standard errors
    "pooled_member_cos": 0.35,  # cosine threshold between a member free field and the shared field
    "pooled_member_posterior": 0.5,  # posterior probability threshold for member loadings
    "pooled_member_evidence_mode": 'all_D',  # member evidence: 'all_D' or within-D 'split'
    # Region construction and candidate deduplication
    "min_region": 40,  # minimum spots per candidate region, at least 12
    "region_evidence": 'joint',  # region evidence: 'joint' signal-to-noise ratio or 'coherence'
    "region_snr": 2.0,  # joint signal-to-noise threshold ('joint' only)
    "region_coherence": 0.5,  # direction coherence threshold ('coherence' only)
    "amplitude_ratio": 0.25,  # gradient amplitude floor relative to the anchor 25% quantile
    "region_direction_min": 0.5,  # unit direction coherence threshold
    "pooled_region_direction_min": 0.0,  # overrides region_direction_min; None keeps it
    "merge_region": 0.4,  # region Jaccard threshold for discovery deduplication
    "merge_genes": 0.5,  # gene Jaccard threshold for discovery deduplication
    "merge_direction": 0.7,  # direction cosine threshold for discovery deduplication
    "region_refinement": 'reuse_discovery',  # 'reuse_discovery' repeats grouping and growth once; 'none' disables
    "pooled_regional_max_representatives": 20,  # maximum parent candidates in the repeated pass
    # Holdout confirmation
    "minimum_log_gradient": 0.0255,  # lower bound of the group mean signed gradient projection, log rate / 100 um
    "direction_cos_min": 0.7,  # cosine threshold for group and member whole-field direction
    "min_gene_fraction": 0.5,  # fixed 0.5: BH-significant members must reach floor(m/2)+1
    "majority_combination": 'within_candidate_member_BH_rejection_count',  # fixed: strict majority of member BH
    "member_noise_independence": False,  # member independence is not claimed
    "correction": 'bh',  # fixed: group BH over the D family; member BH within each candidate
    "q_level": 0.05,  # significance level after correction
    "min_valid": 20,  # minimum H fitting spots; D and H each need at least this many
    "confirm_radius_um": 210.0,  # neighborhood radius of the confirmation gradient operator (um)
    "confirm_bandwidth_um": 150.0,  # Gaussian bandwidth of the confirmation gradient operator (um)
    "mean_width_um": 300.0,  # RBF width of the D mean model (um)
    "mean_max_centers": 24,  # maximum RBF centers of the D mean model
    "mean_min_D_per_basis": 8,  # D spots required per basis column
    "program_nuisance_degree": 1,  # free spatial term on H: 1 affine, 2 quadratic
    "member_mean_model": 'shared',  # member basis: 'shared', or 'individual' with a member D residual column
    "family_filter": 'discovery_prepared',  # fixed: candidates prepared on D form the family; H failures keep P=1
    # Numerical settings
    "threads": 1,  # numerical library threads; 1 is the reproducible default
    "glm_max_iter": 100,  # maximum quasi-Poisson IRLS iterations
    "glm_tol": 1e-08,  # relative IRLS convergence tolerance
    "rank_rtol": 1e-10,  # relative tolerance for numerical rank
    "max_condition": 100000000.0,  # maximum allowed condition number
    "max_leverage": 0.8,  # maximum allowed leverage
    # Model definition
    "confirmation_model": 'program_cone_iut',  # fixed
    "confirmation_response": 'poisson_loglink',  # fixed; input is raw integer counts
    "pooled_discovery": True,  # fixed; negative binomial shared spatial field
    "total_kind": 'exposure',  # without total, switches to 'library_total' (row sums of input counts)
}

# Initial spatial domains; feature selection and PCA use the discovery set only.
DOMAIN_CONFIG = {
    "target_size": 60,  # target domain size (spots)
    "max_size": 120,  # maximum domain size (spots)
    "min_valid": 12,  # minimum spots with a valid gradient per domain
    "n_hvg": 200,  # maximum highly variable genes
    "n_pcs": 20,  # maximum principal components
    "smooth_radius_factor": 3.5,  # smoothing radius / spot spacing
    "smooth_bandwidth_factor": 2.0,  # smoothing bandwidth / spot spacing
    "adjacency_radius_factor": 1.3,  # adjacency radius / spot spacing
    "merge_small": True,  # merge domains with too few valid spots
}

import argparse
import csv
import gzip
import hashlib
import json
import math
import time
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree, distance
from scipy.special import logsumexp
from scipy.stats import f as fisher_f
from scipy.stats import t as student_t
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

__version__ = '4.7.6'
REVISION = 'baseline_all_candidates_member_BH_majority_20261020'
GENE_GROUP_DISCOVERY_METHOD = 'NB_shared_spatial_field_only'
GLM_PARAMETER_KEYS = frozenset({'glm_max_iter', 'glm_tol', 'rank_rtol', 'max_condition', 'max_leverage'})


def _config(config):
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a mapping or None")
    result = dict(DOMAIN_CONFIG)
    if config is not None:
        unknown = set(config) - set(result)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        result.update(config)
    for key in ("target_size", "max_size", "min_valid", "n_hvg", "n_pcs"):
        value = result[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        result[key] = int(value)
    if result["target_size"] > result["max_size"]:
        raise ValueError("target_size must not exceed max_size")
    if result["min_valid"] > result["max_size"]:
        raise ValueError("min_valid must not exceed max_size")
    for key in ("smooth_radius_factor", "smooth_bandwidth_factor", "adjacency_radius_factor"):
        value = float(result[key])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
        result[key] = value
    if not isinstance(result["merge_small"], (bool, np.bool_)):
        raise ValueError("merge_small must be boolean")
    result["merge_small"] = bool(result["merge_small"])
    return result


def _embedding(counts, exposure, cfg):
    """Fit the complete expression transformation using D rows alone."""
    median_exposure = float(np.median(exposure))
    if sparse.issparse(counts):
        transformed = counts.multiply((median_exposure / exposure)[:, None]).tocsr()
        transformed.data = np.log1p(transformed.data)
        mean = np.asarray(transformed.mean(axis=0)).ravel()
        variance = np.maximum(np.asarray(transformed.power(2).mean(axis=0)).ravel() - mean**2, 0)
    else:
        transformed = np.log1p(counts * (median_exposure / exposure)[:, None])
        variance = np.var(transformed, axis=0)
    selected = np.argsort(-variance, kind="stable")[:cfg["n_hvg"]]
    expression = transformed[:, selected]
    if sparse.issparse(expression):
        expression = expression.toarray()
    n_components = min(cfg["n_pcs"], counts.shape[0] - 1, len(selected))
    if n_components < 1 or not np.any(np.ptp(expression, axis=0) > 0):
        scores = np.zeros((counts.shape[0], max(1, n_components)))
        explained = np.zeros(scores.shape[1])
        pca_fitted = False
    else:
        pca = PCA(n_components=n_components, svd_solver="full")
        scores = pca.fit_transform(expression)
        explained = pca.explained_variance_ratio_
        pca_fitted = True
    return scores, {
        "normalization": "log1p(counts_D / exposure_D * median(exposure_D))",
        "median_exposure_D": median_exposure,
        "hvg_indices": selected.astype(int).tolist(),
        "hvg_variances_D": variance[selected].astype(float).tolist(),
        "pca_components": int(scores.shape[1]),
        "pca_fitted": pca_fitted,
        "pca_solver": "full",
        "pca_explained_variance_ratio_D": explained.astype(float).tolist(),
    }


def _smooth(scores, coords_d, coords_all, spacing, cfg):
    tree = cKDTree(coords_d)
    neighborhoods = tree.query_ball_point(
        coords_all, cfg["smooth_radius_factor"] * spacing, return_sorted=True
    )
    bandwidth = cfg["smooth_bandwidth_factor"] * spacing
    smoothed = np.empty((len(coords_all), scores.shape[1]), dtype=float)
    fallback = 0
    for index, neighbors in enumerate(neighborhoods):
        if not neighbors:
            distance, nearest = tree.query(coords_all[index])
            candidates = tree.query_ball_point(coords_all[index], np.nextafter(distance, np.inf))
            squared = np.sum((coords_d[candidates] - coords_all[index]) ** 2, axis=1)
            nearest = min(row for row, d2 in zip(candidates, squared) if d2 == squared.min())
            smoothed[index] = scores[nearest]
            fallback += 1
            continue
        indices = np.asarray(neighbors, dtype=int)
        squared = np.sum((coords_d[indices] - coords_all[index]) ** 2, axis=1)
        weights = np.exp(-0.5 * squared / bandwidth**2)
        smoothed[index] = weights @ scores[indices] / weights.sum()
    return smoothed, fallback


def _adjacency(coords, radius):
    pairs = cKDTree(coords).query_pairs(radius, output_type="ndarray")
    if len(pairs) == 0:
        return sparse.csr_matrix((len(coords), len(coords)), dtype=np.int8)
    rows = np.concatenate((pairs[:, 0], pairs[:, 1]))
    cols = np.concatenate((pairs[:, 1], pairs[:, 0]))
    graph = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(coords), len(coords)))
    graph.sort_indices()
    return graph


def _ward_blocks(embedding, graph, members, cfg):
    """Cut one connected-component Ward tree, then split oversized nodes."""
    n = len(members)
    if n == 1:
        return [members.copy()]
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=0,
        linkage="ward",
        connectivity=graph[members][:, members],
        compute_full_tree=True,
    ).fit(embedding[members])
    children = model.children_
    sizes = np.ones(2 * n - 1, dtype=int)
    for i, (left, right) in enumerate(children):
        sizes[n + i] = sizes[left] + sizes[right]
    frontier = {2 * n - 2}
    target = max(1, math.ceil(n / cfg["target_size"]))
    while len(frontier) < target:
        latest = max(frontier)
        frontier.remove(latest)
        frontier.update(int(node) for node in children[latest - n])
    pending = sorted(frontier, reverse=True)
    cut = []
    while pending:
        node = pending.pop()
        if sizes[node] > cfg["max_size"]:
            pending.extend(int(child) for child in children[node - n])
        else:
            cut.append(node)
    blocks = []
    for root in cut:
        leaves, pending = [], [root]
        while pending:
            node = pending.pop()
            if node < n:
                leaves.append(node)
            else:
                pending.extend(int(child) for child in children[node - n])
        blocks.append(np.sort(members[leaves]))
    return blocks


def _merge_small(blocks, embedding, graph, valid, cfg):
    """Merge connected small-valid blocks by Ward cost, with fixed tie breaks."""
    blocks = {i: block for i, block in enumerate(blocks)}
    merges = 0
    while True:
        labels = np.empty(len(embedding), dtype=int)
        for key, block in blocks.items():
            labels[block] = key
        candidates = sorted(
            (int(valid[block].sum()), len(block), int(block.min()), key)
            for key, block in blocks.items()
            if valid[block].sum() < cfg["min_valid"]
        )
        changed = False
        for _, _, _, key in candidates:
            block = blocks[key]
            neighbor_ids = np.unique(labels[graph[block].indices])
            options = []
            centroid = embedding[block].mean(axis=0)
            for other in neighbor_ids:
                if other == key or len(block) + len(blocks[other]) > cfg["max_size"]:
                    continue
                neighbor = blocks[other]
                cost = len(block) * len(neighbor) / (len(block) + len(neighbor))
                cost *= float(np.sum((centroid - embedding[neighbor].mean(axis=0)) ** 2))
                options.append((cost, int(neighbor.min()), int(other)))
            if options:
                other = min(options)[2]
                blocks[key] = np.sort(np.concatenate((block, blocks.pop(other))))
                merges += 1
                changed = True
                break
        if not changed:
            return list(blocks.values()), merges


def make_domain_seeds(counts_D, exposure_D, coords_D, coords_all, discovery_ids, valid_mask, spacing, config=None):
    """Return disjoint, exhaustive, connected all-location R0 blocks and metadata."""
    cfg = _config(config)
    coords = np.asarray(coords_all, dtype=float)
    coords_d = np.asarray(coords_D, dtype=float)
    exposure = np.asarray(exposure_D, dtype=float)
    ids = np.asarray(discovery_ids)
    valid = np.asarray(valid_mask)
    counts = sparse.csr_matrix(counts_D, dtype=float, copy=True) if sparse.issparse(counts_D) else np.asarray(counts_D, dtype=float)
    if sparse.issparse(counts):
        counts.sum_duplicates()
    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) == 0 or not np.all(np.isfinite(coords)):
        raise ValueError("coords_all must be a nonempty finite N by 2 array")
    if counts.ndim != 2 or min(counts.shape) < 1:
        raise ValueError("counts_D must be a nonempty D by genes matrix")
    n_d = counts.shape[0]
    if ids.shape != (n_d,) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("discovery_ids must be an integer vector aligned to counts_D")
    if np.any(ids < 0) or np.any(ids >= len(coords)) or len(np.unique(ids)) != n_d:
        raise ValueError("discovery_ids must be unique valid all-location indices")
    if coords_d.shape != (n_d, 2) or not np.all(np.isfinite(coords_d)) or not np.allclose(coords_d, coords[ids], rtol=0, atol=1e-10):
        raise ValueError("coords_D must match coords_all[discovery_ids]")
    if exposure.shape != (n_d,) or not np.all(np.isfinite(exposure)) or np.any(exposure <= 0):
        raise ValueError("exposure_D must be finite, positive, and aligned to counts_D")
    values = counts.data if sparse.issparse(counts) else counts
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("counts_D must contain finite nonnegative values")
    if valid.shape != (len(coords),) or valid.dtype != np.bool_:
        raise ValueError("valid_mask must be a boolean vector aligned to coords_all")
    spacing = float(spacing)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be finite and positive")
    order = np.argsort(ids, kind="stable")
    ids, coords_d, exposure, counts = ids[order], coords_d[order], exposure[order], counts[order]
    embedding_d, features = _embedding(counts, exposure, cfg)
    embedding, fallback = _smooth(embedding_d, coords_d, coords, spacing, cfg)
    graph = _adjacency(coords, cfg["adjacency_radius_factor"] * spacing)
    n_components, component_labels = connected_components(graph, directed=False)
    blocks = []
    for component in range(n_components):
        members = np.flatnonzero(component_labels == component)
        blocks.extend(_ward_blocks(embedding, graph, members, cfg))
    merges = 0
    if cfg["merge_small"]:
        blocks, merges = _merge_small(blocks, embedding, graph, valid, cfg)
    blocks.sort(key=lambda block: (*coords[block].mean(axis=0), int(block.min())))
    summaries = [
        {
            "block_id": i,
            "size": int(len(block)),
            "valid_count": int(valid[block].sum()),
            "skip_insufficient_valid": bool(valid[block].sum() < cfg["min_valid"]),
            "centroid": coords[block].mean(axis=0).astype(float).tolist(),
            "min_index": int(block.min()),
            "geometry_component": int(component_labels[block[0]]),
        }
        for i, block in enumerate(blocks)
    ]
    metadata = {
        "algorithm": "D-only log-rate HVG PCA; Gaussian averaging; connected Ward domains",
        "version": __version__,
        "expression_source": "discovery_only",
        "config": cfg,
        "spacing": spacing,
        "n_locations": len(coords),
        "n_discovery": n_d,
        "n_genes": counts.shape[1],
        "discovery_ids": ids.astype(int).tolist(),
        "features": features,
        "adjacency_edges": int(graph.nnz // 2),
        "geometry_component_sizes": np.bincount(component_labels).astype(int).tolist(),
        "nearest_D_fallback_count": fallback,
        "small_block_merges": merges,
        "n_blocks": len(blocks),
        "blocks": summaries,
        "skipped_block_ids": [item["block_id"] for item in summaries if item["skip_insufficient_valid"]],
    }
    return blocks, metadata


def quadratic_ball_minimum(H, f, constant, radius):
    """Global minimum of u'Hu+2f'u+constant on ||u||<=radius."""
    H = np.asarray(H, float)
    f = np.asarray(f, float)
    if H.shape != (len(f), len(f)) or radius < 0:
        raise ValueError('Invalid quadratic ball dimensions or radius')
    if not (np.isfinite(H).all() and np.isfinite(f).all()
            and np.isfinite(constant) and np.isfinite(radius)):
        raise ValueError('Quadratic ball inputs must be finite')
    if len(f) == 0 or radius == 0:
        return dict(lower_bound=float(constant), primal=float(constant),
                    duality_gap=0., multiplier=0., solution=np.zeros(len(f)))
    H = (H + H.T) / 2
    ev, Q = np.linalg.eigh(H)
    gamma = Q.T @ f
    scale = max(np.max(np.abs(ev)), np.linalg.norm(f) / radius, 1e-100)
    tolerance = 64 * np.finfo(float).eps * scale
    boundary = max(0., -float(ev[0]))
    denominator = ev + boundary
    singular = denominator <= tolerance
    in_range = np.linalg.norm(gamma[singular]) <= tolerance * radius
    u0 = np.divide(-gamma, denominator, out=np.zeros_like(gamma), where=~singular)
    if in_range and np.linalg.norm(u0) <= radius:
        multiplier = boundary
        spectral_u = u0
        if boundary > 0:
            spectral_u[0] += np.sqrt(max(0., radius**2 - u0 @ u0))
    else:
        lo = boundary
        hi = boundary + max(scale, np.linalg.norm(f) / radius, 1e-100)
        def squared_norm(lam):
            den = ev + lam
            if np.any(den <= 0):
                return np.inf
            return float(np.sum((gamma / den)**2))
        while squared_norm(hi) > radius**2:
            hi = boundary + 2 * (hi - boundary)
        for _ in range(100):
            mid = (lo + hi) / 2
            if squared_norm(mid) > radius**2:
                lo = mid
            else:
                hi = mid
        multiplier = hi
        spectral_u = -gamma / (ev + multiplier)
    solution = Q @ spectral_u
    primal = float(solution @ H @ solution + 2 * f @ solution + constant)
    cert_multiplier = max(multiplier, boundary + tolerance)
    cert_denominator = ev + cert_multiplier
    dual = float(constant - cert_multiplier * radius**2
                 - np.sum(gamma**2 / cert_denominator))
    rounding = 256 * np.finfo(float).eps * (
        abs(constant) + abs(cert_multiplier) * radius**2
        + np.sum(np.abs(gamma**2 / cert_denominator)) + scale * radius**2)
    lower = min(dual - rounding, primal)
    return dict(lower_bound=lower, primal=primal,
                duality_gap=float(max(0., primal - lower)),
                multiplier=float(cert_multiplier), solution=solution)


class JointFieldConfidence:
    """One shared coefficient set covers the complete frozen group field."""
    def __init__(self, beta, covariance, derivatives, field, df, rank_rtol=1e-10):
        beta = np.asarray(beta, float)
        covariance = np.asarray(covariance, float)
        derivatives = np.asarray(derivatives, float)
        field = np.asarray(field, float)
        if derivatives.shape != (len(field), 2, len(beta)) or field.shape[1] != 2:
            raise ValueError('Expected derivatives[R,2,p], field[R,2], beta[p]')
        if covariance.shape != (len(beta), len(beta)) or df <= 0:
            raise ValueError('Invalid coefficient covariance or residual df')
        if not all(np.isfinite(x).all() for x in (beta, covariance, derivatives, field)):
            raise ValueError('Nonfinite field confidence inputs')
        norms = np.linalg.norm(field, axis=1)
        if np.any(norms <= 1e-12):
            raise ValueError('Every frozen target direction must be nonzero')
        v = (field / norms[:, None]).reshape(-1) / np.sqrt(len(field))
        A = derivatives.reshape(-1, len(beta)) / np.sqrt(len(field))
        basis_u, basis_s, _ = np.linalg.svd(A, full_matrices=False)
        basis_keep = basis_s > rank_rtol * (basis_s[0] if len(basis_s) else 0.)
        self.geometry_rank = int(basis_keep.sum())
        self.max_attainable_cosine = float(np.linalg.norm(basis_u[:, basis_keep].T @ v))
        eigen, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
        if eigen[0] < -1e-9 * max(eigen[-1], 1e-100):
            raise ValueError('Coefficient covariance is not PSD')
        factor = vectors * np.sqrt(np.maximum(eigen, 0.))[None, :]
        U, singular, _ = np.linalg.svd(A @ factor, full_matrices=False)
        keep = singular > rank_rtol * (singular[0] if len(singular) else 0.)
        self.F = U[:, keep] * singular[keep][None, :]
        self.d = int(keep.sum())
        if self.d == 0:
            raise ValueError('No estimable uncertainty in the spatial field')
        if self.d != self.geometry_rank:
            raise ValueError('Field covariance loses a geometrically estimable direction')
        self.g = A @ beta
        self.v = v
        self.df = float(df)
        self.energy = float(self.g @ self.g)
        self.parallel = float(v @ self.g)
        self.point_cosine = self.parallel / np.sqrt(self.energy) if self.energy > 0 else 0.
        self.point_rms = float(np.sqrt(self.energy))
        self.projection_factor = self.F.T @ v
        self.field_gram = self.F.T @ self.F

    def radius(self, alpha):
        if not 0 < alpha <= 1:
            raise ValueError('alpha must lie in (0,1]')
        return float(np.sqrt(self.d * fisher_f.isf(alpha, self.d, self.df)))

    def _contrast_radius(self, alpha):
        """One-sided linear-contrast cutoff, NOT a joint field coverage radius."""
        if not 0 < alpha <= 1:
            raise ValueError('alpha must lie in (0,1]')
        return float(max(0., student_t.isf(min(alpha, .5), self.df)))

    def bounds(self, alpha, cosine_min, minimum_rms=0.):
        """Geometric certificates for the contrast-IUT tests."""
        if not 0 < cosine_min < 1 or minimum_rms < 0:
            raise ValueError('Invalid direction or RMS thresholds')
        r = self._contrast_radius(alpha)
        if not np.isfinite(r):
            return dict(direction_pass=False, magnitude_pass=False,
                        signed_projection_lower=-np.inf, cone_lower=-np.inf,
                        rms_lower=0., max_duality_gap=np.inf)
        a = self.projection_factor
        H = np.outer(a, a) - cosine_min**2 * self.field_gram
        f = self.parallel * a - cosine_min**2 * (self.F.T @ self.g)
        c = self.parallel**2 - cosine_min**2 * self.energy
        cone = quadratic_ball_minimum(H, f, c, r)
        signed = float(self.parallel - r * np.linalg.norm(a))
        amplitude_lower = float(self.parallel - r*np.linalg.norm(a))
        return dict(direction_pass=bool(signed > 0 and cone['lower_bound'] > 0),
                    magnitude_pass=bool(amplitude_lower > minimum_rms),
                    signed_projection_lower=signed, cone_lower=cone['lower_bound'],
                    rms_lower=max(0., amplitude_lower),
                    amplitude_lower=amplitude_lower,
                    direction_test_radius=r, amplitude_test_radius=r,
                    max_duality_gap=cone['duality_gap'])

    def p_values(self, cosine_min=.7, minimum_rms=.051, report_alpha=.05):
        if not 0 < cosine_min < 1 or minimum_rms < 0:
            raise ValueError('Invalid direction or RMS thresholds')
        floor = 1e-12
        def direction_pass(alpha):
            return self.bounds(alpha, cosine_min, minimum_rms)['direction_pass']
        if not direction_pass(.5):
            direction = 1.
        elif direction_pass(floor):
            direction = floor
        else:
            lo, hi = floor, .5
            for _ in range(45):
                mid = (lo + hi) / 2
                if direction_pass(mid):
                    hi = mid
                else:
                    lo = mid
            direction = float(hi)
        if minimum_rms == 0:
            magnitude = 0.
        else:
            se = np.linalg.norm(self.projection_factor)
            stat = (self.parallel-minimum_rms)/se if se > 0 else -np.inf
            magnitude = float(max(floor, student_t.sf(stat, self.df)))
        return dict(p_direction=direction, p_magnitude=magnitude,
                    p_test=max(direction, magnitude),
                    group_field_cosine=float(self.point_cosine),
                    group_field_rms=self.point_rms, field_confidence_dimension=self.d,
                    max_attainable_cosine=self.max_attainable_cosine,
                    confidence_radius=self.radius(report_alpha),
                    direction_calibration='cone_iut_t',
                    amplitude_calibration='projection_t',
                    direction_radius_is_joint_confidence_radius=False,
                    amplitude_estimand='mean_signed_projection_per100um',
                    projection_amplitude_is_sufficient_for_rms=True,
                    **self.bounds(report_alpha, cosine_min, minimum_rms))


def _fit_poisson_loglink(Y, Z, totals, params):
    """Quasi-Poisson log-link fits with a fixed library-size offset."""
    n, m = Y.shape
    p = Z.shape[1]
    beta = np.zeros((p, m))
    covariance = np.zeros((m, p, p))
    eligible = np.zeros(m, bool)
    diagnostics = []
    offset = np.log(totals)
    for g in range(m):
        y = Y[:, g]
        diag = dict(converged=False, iterations=0, invalid_reason=None,
                    max_leverage=None, condition=None)
        diagnostics.append(diag)
        if y.sum() <= 0:
            diag["invalid_reason"] = "all_zero_validation_gene"
            continue
        b = np.zeros(p)
        b[0] = np.log(y.sum()/totals.sum())

        def objective(current):
            eta = offset+Z@current
            if np.any(eta < -700) or np.any(eta > 700) or not np.isfinite(eta).all():
                return np.inf, None
            mu = np.exp(eta)
            return float(np.sum(mu-y*eta)), mu

        value, mu = objective(b)
        for iteration in range(params["glm_max_iter"]):
            diag["iterations"] = iteration+1
            score = Z.T@(y-mu)
            if np.max(np.abs(score)) <= params["glm_tol"]*(1+y.sum()):
                diag["converged"] = True
                break
            information = Z.T@(mu[:, None]*Z)
            try:
                step = np.linalg.solve(information, score)
            except np.linalg.LinAlgError:
                diag["invalid_reason"] = "singular_glm_information"
                break
            accepted = False
            for halving in range(32):
                proposal = b+step*(.5**halving)
                new_value, new_mu = objective(proposal)
                if new_value <= value+1e-12*max(1., abs(value)):
                    b, value, mu = proposal, new_value, new_mu
                    accepted = True
                    break
            if not accepted:
                diag["invalid_reason"] = "glm_line_search_failed"
                break
        if not diag["converged"]:
            score = Z.T@(y-mu)
            diag["converged"] = bool(np.max(np.abs(score)) <= params["glm_tol"]*(1+y.sum()))
        if not diag["converged"]:
            diag["invalid_reason"] = diag["invalid_reason"] or "glm_not_converged"
            continue
        try:
            weighted_u, singular, vt = np.linalg.svd(np.sqrt(mu[:, None])*Z, full_matrices=False)
        except np.linalg.LinAlgError:
            diag["invalid_reason"] = "glm_information_svd_failed"
            continue
        condition = singular[0]/singular[-1] if singular[-1] > 0 else np.inf
        diag["condition"] = float(condition)
        if singular[-1] <= params["rank_rtol"]*singular[0] or condition > params["max_condition"]:
            diag["invalid_reason"] = "ill_conditioned_glm_information"
            continue
        leverage = np.sum(weighted_u**2, axis=1)
        diag["max_leverage"] = float(leverage.max())
        if leverage.max() >= params["max_leverage"]:
            diag["invalid_reason"] = "excessive_glm_leverage"
            continue
        bread = (vt.T/singular[None, :]**2)@vt
        score_residual = (y-mu)/(1-leverage)
        influence = bread@Z.T
        cov = (influence*score_residual[None, :]**2)@influence.T
        if (not np.isfinite(cov).all()
                or np.linalg.norm(y-mu) <= 100*np.finfo(float).eps*max(np.linalg.norm(y), 1e-12)):
            diag["invalid_reason"] = "degenerate_glm_score_variance"
            continue
        beta[:, g], covariance[g], eligible[g] = b, cov, True
    return beta, covariance, eligible, diagnostics


def adjust_family(p_values, family_membership=None):
    """Benjamini-Hochberg adjustment of a frozen family; excluded records retain adjusted P=1."""
    p = np.asarray(p_values, float)
    p = np.where(np.isfinite(p), np.clip(p, 0, 1), 1.0)
    if family_membership is not None:
        mask = np.asarray(family_membership)
        if mask.dtype != np.bool_ or mask.shape != p.shape or mask.ndim != 1:
            raise ValueError("family_membership must be a matching boolean vector")
        result = np.ones(len(p), float)
        result[mask] = adjust_family(p[mask])
        return result
    m = len(p)
    if not m:
        return p.copy()
    order = np.argsort(p, kind="stable")
    raw = p[order] * m / np.arange(1, m+1)
    adjusted = np.minimum.accumulate(raw[::-1])[::-1]
    result = np.empty(m, float)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def _total_kind(value):
    if not isinstance(value, str) or value not in ("library_total", "exposure"):
        raise ValueError("total_kind must be library_total or exposure")
    return value


def _positive_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(name + " must be a finite positive number")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(name + " must be a finite positive number") from None
    if not np.isfinite(value) or value <= 0:
        raise ValueError(name + " must be a finite positive number")
    return value


def _positive_int(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _indices(value, name, upper=None, allow_empty=False):
    raw = np.asarray(value)
    if raw.ndim != 1 or (not allow_empty and raw.size == 0):
        raise ValueError(name + " must be a nonempty one-dimensional integer index array")
    if raw.dtype.kind not in "iu" or raw.dtype.kind == "b":
        raise ValueError(name + " must contain integer indices, without truncation or coercion")
    if np.any(raw < 0) or (upper is not None and np.any(raw >= upper)):
        raise ValueError(name + " index outside global bounds")
    if raw.size and np.max(raw) > np.iinfo(np.intp).max:
        raise ValueError(name + " index exceeds platform integer bounds")
    result = raw.astype(np.intp, copy=True)
    if len(np.unique(result)) != len(result):
        raise ValueError(name + " indices must be unique")
    return result


def _coordinates(value):
    if np.iscomplexobj(value):
        raise ValueError("coords must be real n x 2 in um")
    coords = np.asarray(value, float)
    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) == 0 or not np.isfinite(coords).all():
        raise ValueError("coords must be finite nonempty n x 2 in um")
    return np.ascontiguousarray(coords)


def _glm_parameters(overrides):
    if overrides is not None and not isinstance(overrides, Mapping):
        raise ValueError("glm_params must be a mapping")
    overrides = dict(overrides or {})
    unknown = set(overrides) - GLM_PARAMETER_KEYS
    if unknown:
        raise ValueError("unknown GLM parameter keys: " + ", ".join(sorted(map(str, unknown))))
    params = {key: PARAMETERS[key] for key in GLM_PARAMETER_KEYS}
    params.update(overrides)
    params["glm_max_iter"] = _positive_int(params["glm_max_iter"], "glm_max_iter")
    for key in ("glm_tol", "rank_rtol", "max_condition", "max_leverage"):
        params[key] = _positive_real(params[key], key)
    if params["rank_rtol"] >= 1 or params["max_leverage"] >= 1 or params["max_condition"] <= 1:
        raise ValueError("rank_rtol/max_leverage must be <1 and max_condition must be >1")
    return params


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def public_metadata(frozen):
    """Copy the JSON-safe metadata; never expose sparse internal operators."""
    return json.loads(json.dumps(_json_safe(frozen["metadata"]), allow_nan=False))


def _validate_frozen(frozen):
    if not isinstance(frozen, Mapping):
        raise ValueError("frozen must be a model from freeze_candidate_basis")
    _total_kind(frozen.get("total_kind", "library_total"))
    n = _positive_int(frozen.get("n_global_spots"), "frozen n_global_spots")
    ng = frozen.get("n_global_genes")
    if ng is not None:
        ng = _positive_int(ng, "frozen n_global_genes")
    for key in ("R", "S", "D"):
        _indices(frozen[key], "frozen " + key, n)
    _indices(frozen["G"], "frozen G", ng)
    if not np.isin(frozen["R"], frozen["S"]).all():
        raise ValueError("frozen S must contain every R point")
    B = np.asarray(frozen["B_S"])
    deriv = np.asarray(frozen["derivatives"])
    V = np.asarray(frozen["V"])
    weights = np.asarray(frozen["gene_weights"])
    if B.ndim != 2 or B.shape[0] != len(frozen["S"]) or B.shape[1] < 3 or not np.isfinite(B).all():
        raise ValueError("frozen B_S dimensions or values are invalid")
    if deriv.shape != (len(frozen["R"]), 2, B.shape[1]) or not np.isfinite(deriv).all():
        raise ValueError("frozen derivatives dimensions or values are invalid")
    if V.shape != (len(frozen["R"]), 2) or not np.isfinite(V).all() or np.any(np.linalg.norm(V, axis=1) <= 1e-12):
        raise ValueError("frozen V dimensions or directions are invalid")
    if weights.shape != (len(frozen["G"]),) or not np.isfinite(weights).all() or np.any(weights <= 0) or not np.isclose(weights.sum(), 1.):
        raise ValueError("frozen gene weights must be positive and sum to one")
    return n, ng


def _sample_response(frozen, counts, ids, totals, *, sample):
    """Check global spot/column mappings before selecting any fitting rows."""
    n, ng = _validate_frozen(frozen)
    ids = _indices(ids, sample, n)
    if sample == "D":
        if not np.array_equal(np.sort(ids), np.sort(frozen["D"])):
            raise ValueError("D indices must exactly equal the frozen discovery partition")
    elif np.intersect1d(ids, frozen["D"]).size:
        raise ValueError("H must be independent of D indices")
    if sparse.issparse(counts):
        if np.iscomplexobj(counts.data):
            raise ValueError("counts must be real")
        counts = counts.tocsr(copy=True)
        counts.sum_duplicates()
        if not np.isfinite(counts.data).all() or np.any(counts.data < 0):
            raise ValueError("counts must be finite and nonnegative")
    else:
        if np.iscomplexobj(counts):
            raise ValueError("counts must be real")
        counts = np.asarray(counts, float)
        if not np.isfinite(counts).all() or np.any(counts < 0):
            raise ValueError("counts must be finite and nonnegative")
    if counts.ndim != 2 or counts.shape[0] != len(ids) or counts.shape[1] == 0:
        raise ValueError(sample + " counts rows/columns do not match supplied global indices")
    if np.iscomplexobj(totals):
        raise ValueError("totals must be real")
    totals = np.asarray(totals, float)
    if totals.shape != (len(ids),) or not np.isfinite(totals).all() or np.any(totals <= 0):
        raise ValueError("totals must be positive finite and match every supplied row")
    if frozen.get("total_kind", "library_total") == "library_total":
        row_sums = np.asarray(counts.sum(axis=1, dtype=float)).ravel()
        if not np.isfinite(row_sums).all() or np.any(totals + 1e-10 * np.maximum(row_sums, 1.) < row_sums):
            raise ValueError("total must be >= the sum of all supplied count columns")
    if ng is not None and counts.shape[1] != ng:
        raise ValueError("counts must have the frozen whole-panel width")
    if np.max(frozen["G"]) >= counts.shape[1]:
        raise ValueError("frozen G exceeds supplied global count columns")
    columns = np.asarray(frozen["G"], int)
    lookup = {int(s): i for i, s in enumerate(ids)}
    positions = np.array([i for i, s in enumerate(frozen["S"]) if int(s) in lookup], int)
    rows = np.array([lookup[int(frozen["S"][i])] for i in positions], int)
    selected = counts[rows][:, columns]
    if sparse.issparse(selected):
        selected = selected.toarray()
    return ids, rows, np.asarray(frozen["B_S"])[positions], np.asarray(selected, float), totals


def build_operator(coords, radius_um=210., bandwidth_um=150., min_neighbors=6):
    """Geometry-only local-linear Gaussian WLS, slopes per 100 um."""
    coords = _coordinates(coords)
    radius_um = _positive_real(radius_um, "radius_um")
    bandwidth_um = _positive_real(bandwidth_um, "bandwidth_um")
    min_neighbors = _positive_int(min_neighbors, "min_neighbors", 3)
    neighbors = cKDTree(coords).query_ball_point(coords, radius_um)
    rows=[];cols=[];vx=[];vy=[];valid=np.zeros(len(coords),bool)
    for i,nb in enumerate(neighbors):
        nb=np.asarray(nb,int)
        if len(nb)<min_neighbors:continue
        delta=coords[nb]-coords[i]
        weights=np.exp(-np.sum(delta**2,axis=1)/(2*bandwidth_um**2))
        X=np.column_stack([np.ones(len(nb)),delta/100.])
        XtW=X.T*weights
        information=XtW@X
        if np.linalg.cond(information)>1e8:continue
        A=np.linalg.solve(information,XtW)
        rows.extend([i]*len(nb));cols.extend(nb);vx.extend(A[1]);vy.extend(A[2]);valid[i]=True
    shape=(len(coords),len(coords))
    return dict(Tx=sparse.csr_matrix((vx,(rows,cols)),shape=shape),
                Ty=sparse.csr_matrix((vy,(rows,cols)),shape=shape),valid=valid,
                n_global_spots=len(coords),
                contract=dict(input="log conditional mean RNA proportion",coordinate_units="um",
                  output_units="per 100 um",radius_um=radius_um,bandwidth_um=bandwidth_um,
                  min_neighbors=min_neighbors,kernel="Gaussian truncated at radius",
                  boundary="all observed coordinates, including R-external neighbors",
                  condition_max=1e8))


def _farthest_centers(x,k):
    first=int(np.argmin(np.sum((x-x.mean(0))**2,axis=1)))
    selected=[first];nearest=np.sum((x-x[first])**2,axis=1)
    for _ in range(1,k):
        nxt=int(np.argmax(nearest))
        if nearest[nxt]<=1e-20:break
        selected.append(nxt);nearest=np.minimum(nearest,np.sum((x-x[nxt])**2,axis=1))
    return x[selected]


def _candidate_geometry(coords,D,R,width_um,max_centers,min_D_per_basis,
                        op,n_genes,total_kind):
    """Construct only geometry-dependent support, mean basis and operator map."""
    TxR=op["Tx"].tocsr()[R];TyR=op["Ty"].tocsr()[R]
    S=np.unique(np.concatenate([R,TxR.indices,TyR.indices]))
    dmask=np.isin(S,D);dcoords=coords[S[dmask]]
    if len(dcoords)<12:raise ValueError("too few discovery points on support")
    center=dcoords.mean(0)
    scale=float(np.sqrt(np.mean(np.sum((dcoords-center)**2,axis=1))))
    if scale<=1e-12:raise ValueError("degenerate discovery geometry")
    z=(coords[S]-center)/scale
    affine=np.column_stack([np.ones(len(S)),z])
    if np.linalg.matrix_rank(affine[dmask])<3:raise ValueError("rank-deficient discovery affine tail")
    metadata=dict(model="rbf",support_ids=S.tolist(),n_support=len(S),n_discovery_support=int(dmask.sum()),
                  n_global_spots=len(coords),n_global_genes=n_genes,
                  total_kind=total_kind,
                  center_um=center.tolist(),scale_um=scale,width_um=width_um,
                  max_centers=max_centers,min_D_per_basis=min_D_per_basis,
                  basis_selection="D geometry only; no validation expression; no truth",
                  support_definition="union of every nonzero T row neighbor for R")
    k=max(1,min(max_centers,len(dcoords)//min_D_per_basis-3))
    centers=_farthest_centers(dcoords,k)
    K=np.exp(-distance.cdist(coords[S],centers,"sqeuclidean")/(2*width_um**2))
    projection=np.linalg.lstsq(affine[dmask],K[dmask],rcond=1e-10)[0]
    residual=K-affine@projection
    _,singular,vt=np.linalg.svd(residual[dmask],full_matrices=False)
    rank=int(np.sum(singular>max(singular[0]*1e-8,1e-12)))
    if not rank:raise ValueError("no resolved D RBF component")
    transform=vt[:rank].T*np.sqrt(len(dcoords))/singular[:rank]
    B=np.column_stack([affine,residual@transform])
    metadata.update(centers_um=centers.tolist(),n_centers=len(centers),
                    rbf_rank=rank,rbf_singular_values=singular.tolist(),
                    affine_projection=projection.tolist(),rbf_transform=transform.tolist())
    if np.linalg.matrix_rank(B[dmask])<B.shape[1]:raise ValueError("D basis not full rank")
    derivatives=np.stack([TxR[:,S]@B,TyR[:,S]@B],axis=1)
    metadata.update(n_basis=B.shape[1],operator_contract=op["contract"],
                    group_response="sum_g w_Dg counts_g; weights normalized to sum 1",
                    group_target="T log(sum_g w_Dg pi_g), not mean unit-gene direction")
    return dict(R=R,S=S,D=D,B_S=B,derivatives=derivatives,
                n_global_spots=len(coords),n_global_genes=n_genes,
                total_kind=total_kind,
                operator_x_S=TxR[:,S],operator_y_S=TyR[:,S],
                metadata=metadata)


def freeze_candidate_basis(coords, discovery_ids, candidate, *, operator,
                           width_um=300., max_centers=24, min_D_per_basis=8,
                           n_genes=None, total_kind="library_total",
                           geometry_cache=None):
    """Return D-frozen arrays; this function has no validation-expression input."""
    coords=_coordinates(coords)
    total_kind=_total_kind(total_kind)
    D=_indices(discovery_ids,"D",len(coords))
    if n_genes is not None:n_genes=_positive_int(n_genes,"n_genes")
    if not isinstance(candidate,Mapping):raise ValueError("candidate must be a mapping")
    R=_indices(candidate["R"],"R",len(coords));G=_indices(candidate["G"],"G",n_genes)
    if np.iscomplexobj(candidate["V"]):raise ValueError("V must be real")
    V=np.asarray(candidate["V"],float)
    if V.shape!=(len(R),2) or not np.isfinite(V).all():raise ValueError("V must be |R| x 2")
    norms=np.linalg.norm(V,axis=1)
    if not np.isfinite(norms).all() or np.any(norms<=1e-12):raise ValueError("undefined frozen direction")
    V=V/norms[:,None]
    width_um=_positive_real(width_um,"width_um")
    max_centers=_positive_int(max_centers,"max_centers")
    min_D_per_basis=_positive_int(min_D_per_basis,"min_D_per_basis")
    op=operator
    if not isinstance(op,Mapping) or op.get("n_global_spots")!=len(coords):
        raise ValueError("operator global mapping does not match coords")
    for key in ("Tx","Ty"):
        if not sparse.issparse(op[key]) or op[key].shape!=(len(coords),len(coords)) or np.iscomplexobj(op[key].data) or not np.isfinite(op[key].data).all():
            raise ValueError("operator must contain finite real n x n sparse Tx/Ty")
    valid=np.asarray(op["valid"])
    if valid.dtype.kind!="b" or valid.shape!=(len(coords),):raise ValueError("operator valid mask must be boolean length n")
    if not op["valid"][R].all():raise ValueError("operator undefined at some frozen R points")
    if np.iscomplexobj(candidate.get("gene_scale",[])):raise ValueError("gene_scale must be real")
    weights=np.asarray(candidate.get("gene_scale",np.ones(len(G))),float)
    if weights.shape!=(len(G),) or not np.isfinite(weights).all() or np.any(weights<=0):
        raise ValueError("gene_scale must contain D-frozen positive weights for G")
    weights=weights/weights.max();weights=weights/weights.sum()
    if geometry_cache is not None and not isinstance(geometry_cache,dict):
        raise ValueError("geometry_cache must be a caller-owned dictionary or None")
    arguments=(coords,D,R,width_um,max_centers,min_D_per_basis,op,n_genes,total_kind)
    if geometry_cache is None:
        geometry=_candidate_geometry(*arguments)
    else:
        key=(tuple(D),tuple(R),width_um,max_centers,min_D_per_basis,n_genes,total_kind)
        if key not in geometry_cache:
            geometry_cache[key]=deepcopy(_candidate_geometry(*arguments))
        geometry=deepcopy(geometry_cache[key])
    return dict(geometry,G=G,V=V,gene_weights=weights)


def field_metrics(gradient,V):
    gradient=np.asarray(gradient,float)
    if gradient.ndim==2:gradient=gradient[:,None,:]
    norms=np.linalg.norm(gradient,axis=2)
    directional=np.sum(gradient*V[:,None,:],axis=2)/np.maximum(norms,1e-12)
    flat=gradient.transpose(1,0,2).reshape(gradient.shape[1],-1)
    v=V.ravel();den=np.linalg.norm(flat,axis=1)*np.linalg.norm(v)
    global_cos=np.divide(flat@v,den,out=np.zeros(len(flat)),where=den>1e-12)
    return dict(mean_unit_cosine=float(directional.mean()),median_magnitude=float(np.median(norms)),
                global_field_cosine=float(global_cos[0]) if len(global_cos)==1 else global_cos.tolist(),
                n_zero_or_near_zero_gradient=int(np.sum(norms<=1e-12)))


def fit_frozen_logmean(frozen, validation_counts, validation_ids, validation_total,
                      *, fit_genes=True, fit_group=True, glm_params=None):
    """Fit H counts only; rows follow validation_ids, in any unique order."""
    if not isinstance(fit_genes,(bool,np.bool_)) or not isinstance(fit_group,(bool,np.bool_)) or not (fit_genes or fit_group):
        raise ValueError("fit_genes/fit_group must be boolean and select at least one fit")
    params=_glm_parameters(glm_params)
    H,hrows,Z,Y,totals=_sample_response(frozen,validation_counts,validation_ids,validation_total,sample="H")
    p=Z.shape[1];n=len(Z)
    if n<=p+2 or np.linalg.matrix_rank(Z)<p:
        raise ValueError("insufficient H support or rank; frozen basis is not changed")
    def fit(response):
        beta,covariance,eligible,diagnostics=_fit_poisson_loglink(response,Z,totals[hrows],params)
        gradient=np.einsum("rdp,pg->rgd",frozen["derivatives"],beta)
        return dict(beta=beta,covariance=covariance,df=n-p,Z_H=Z,
                    derivatives=frozen["derivatives"],V=frozen["V"],gradient=gradient,
                    eligible=eligible,diagnostics=diagnostics,n_H=n,n_basis=p,
                    validation_ids=H[hrows],metrics=field_metrics(gradient,frozen["V"]) if eligible.all() else None,
                    all_members_eligible=bool(eligible.all()),
                    covariance_scope="quasi-Poisson HC3; approximate, correct conditional mean and independent H spots required")
    output=dict(metadata=public_metadata(frozen),group_fit=None,gene_fit=None)
    if fit_genes:output["gene_fit"]=fit(Y)
    if fit_group:output["group_fit"]=fit((Y@frozen["gene_weights"])[:,None])
    return output


def compact_fit(result):
    """JSON-friendly point diagnostics. Coefficients/arrays remain in full API."""
    if result is None:return None
    return _json_safe(dict(n_H=result["n_H"],n_basis=result["n_basis"],df=result["df"],
                n_eligible=int(result["eligible"].sum()),n_members=len(result["eligible"]),
                all_members_eligible=result["all_members_eligible"],metrics=result["metrics"],
                invalid_reasons=[d["invalid_reason"] for d in result["diagnostics"] if d["invalid_reason"]],
                max_leverage=max((d["max_leverage"] for d in result["diagnostics"] if d["max_leverage"] is not None),default=None),
                max_condition=max((d["condition"] for d in result["diagnostics"] if d["condition"] is not None),default=None)))


def fit_discovery_group_potential(frozen, discovery_counts, discovery_ids, discovery_total,
                                  *, glm_params=None):
    """Fit the D group log mean without evaluating a D gradient or direction."""
    params=_glm_parameters(glm_params)
    D,rows,Z,Y,totals=_sample_response(frozen,discovery_counts,discovery_ids,discovery_total,sample="D")
    p=Z.shape[1]
    common=dict(df=len(Z)-p,Z_D=Z,discovery_ids=D[rows],potential=None)
    if len(Z)<=p+2 or np.linalg.matrix_rank(Z)<p:
        return dict(common,eligible=False,invalid_reason="insufficient D support or rank",beta=None,covariance=None,diagnostics=[])
    response=(Y@frozen["gene_weights"])[:,None]
    beta,covariance,eligible,diagnostics=_fit_poisson_loglink(response,Z,totals[rows],params)
    if not eligible.all():
        return dict(common,eligible=False,invalid_reason=diagnostics[0]["invalid_reason"],
                    beta=beta,covariance=covariance,diagnostics=diagnostics)
    return dict(common,eligible=True,invalid_reason=None,beta=beta,covariance=covariance,
                diagnostics=diagnostics,potential=(frozen["B_S"]@beta)[:,0])


def compress_discovery_potential_basis(frozen, discovery_counts, discovery_ids, discovery_total,
                                       *, residual_rank_rtol=1e-8, glm_params=None,
                                       nuisance_degree=2):
    """D-compress a flexible potential into free nuisance + one D residual."""
    if "operator_x_S" not in frozen or "operator_y_S" not in frozen:
        raise ValueError("compression needs the frozen finite-bandwidth operators on S")
    if not isinstance(nuisance_degree,(int,np.integer)) or isinstance(nuisance_degree,(bool,np.bool_)) or nuisance_degree not in (1,2):
        raise ValueError('nuisance_degree must be 1 or 2')
    residual_rank_rtol=_positive_real(residual_rank_rtol,"residual_rank_rtol")
    if residual_rank_rtol>=1:raise ValueError("residual_rank_rtol must be <1")
    dfit=fit_discovery_group_potential(frozen,discovery_counts,discovery_ids,discovery_total,
                                     glm_params=glm_params)
    if not dfit["eligible"]:
        return dict(eligible=False,invalid_reason=dfit["invalid_reason"],discovery_fit=dfit,compressed_frozen=None)
    dmask=np.isin(frozen["S"],np.asarray(discovery_ids,int))
    one,x,y=frozen["B_S"][:,:3].T
    polynomial=(np.column_stack([one,x,y]) if nuisance_degree==1
                else np.column_stack([one,x,y,x*x,x*y,y*y]))
    if np.linalg.matrix_rank(polynomial[dmask])!=polynomial.shape[1]:
        return dict(eligible=False,invalid_reason=("D quadratic nuisance rank deficient" if nuisance_degree==2 else "D affine nuisance rank deficient"),discovery_fit=dfit,compressed_frozen=None)
    potential=dfit["potential"]
    projection=np.linalg.lstsq(polynomial[dmask],potential[dmask],rcond=residual_rank_rtol)[0]
    residual=potential-polynomial@projection
    residual_scale=float(np.sqrt(np.mean(residual[dmask]**2)))
    reference_scale=max(1.,float(np.sqrt(np.mean((potential[dmask]-potential[dmask].mean())**2))))
    include_residual=residual_scale>residual_rank_rtol*reference_scale
    B=np.column_stack([polynomial,residual/residual_scale]) if include_residual else polynomial
    if np.linalg.matrix_rank(B[dmask],tol=residual_rank_rtol*np.linalg.norm(B[dmask],2))!=B.shape[1]:
        return dict(eligible=False,invalid_reason="D compressed basis rank deficient",discovery_fit=dfit,compressed_frozen=None)
    derivatives=np.stack([frozen["operator_x_S"]@B,frozen["operator_y_S"]@B],axis=1)
    V=frozen["V"]
    metadata=dict(frozen["metadata"],model=("D_flexible_potential_plus_affine_nuisance" if nuisance_degree==1 else "D_flexible_potential_plus_quadratic_nuisance"),
                  parent_model=frozen["metadata"]["model"],parent_n_basis=frozen["B_S"].shape[1],
                  n_basis=B.shape[1],residual_included=include_residual,
                  residual_rank_rtol=residual_rank_rtol,residual_scale_D=residual_scale,
                  potential_polynomial_projection_D=projection.tolist(),
                  direction_source="unchanged discovery candidate V",
                  D_gradient_evaluated=False,
                  normalize_amplitude=False,
                  scale_floor_quantile=None,
                  absolute_scale_floor=None,
                  H_coefficients=("unrestricted affine nuisance plus one frozen D-potential residual; each member coefficients fitted independently" if nuisance_degree==1 else "unrestricted affine/quadratic nuisance plus one frozen D-potential residual"),
                  target="weighted-group finite-bandwidth field, optionally divided by frozen D field norm")
    if nuisance_degree==1:metadata['nuisance_degree']=1
    compressed=dict(frozen,B_S=B,derivatives=derivatives,V=V,metadata=_json_safe(metadata))
    represented=polynomial@projection+(residual if include_residual else 0.)
    return dict(eligible=True,invalid_reason=None,compressed_frozen=compressed,discovery_fit=dfit,
                potential=potential,potential_residual=residual,residual_included=include_residual,
                n_basis=B.shape[1],n_nonconstant_basis=B.shape[1]-1,
                D_potential_representation_max_abs_error=float(np.max(np.abs(represented-potential))),
                V=V,derivatives=derivatives)


def freeze_individual_member_bases(base_frozen, group_compressed, discovery_counts,
                                   discovery_ids, discovery_total, glm_params=None,
                                   *, residual_rank_rtol=1e-8):
    """Add each member's own D potential residual to the frozen group basis."""
    _validate_frozen(base_frozen)
    _validate_frozen(group_compressed)
    for key in ("R", "S", "D", "G"):
        if not np.array_equal(base_frozen[key], group_compressed[key]):
            raise ValueError("base and compressed models must share ordered " + key)
    for key in ("n_global_spots", "n_global_genes"):
        if base_frozen.get(key) != group_compressed.get(key):
            raise ValueError("base and compressed models have different " + key)
    if base_frozen.get("total_kind", "library_total") != group_compressed.get("total_kind", "library_total"):
        raise ValueError("base and compressed models must share total_kind")
    if group_compressed["metadata"].get("normalize_amplitude", False):
        raise ValueError("individual member bases require unnormalized group fields")
    if not all(key in group_compressed for key in ("operator_x_S", "operator_y_S")):
        raise ValueError("individual member bases require full support operators")
    residual_rank_rtol = _positive_real(residual_rank_rtol, "residual_rank_rtol")
    if residual_rank_rtol >= 1:
        raise ValueError("residual_rank_rtol must be <1")
    params = _glm_parameters(glm_params)
    _, rows, Z, Y, totals = _sample_response(
        base_frozen, discovery_counts, discovery_ids, discovery_total,
        sample="D")
    members = [None] * len(base_frozen["G"])
    dmask = np.isin(base_frozen["S"], np.asarray(discovery_ids, int))
    group_B = np.asarray(group_compressed["B_S"])
    if len(Z) <= Z.shape[1] + 2 or np.linalg.matrix_rank(Z) < Z.shape[1]:
        return members
    group_D = group_B[dmask]
    if np.linalg.matrix_rank(group_D, tol=residual_rank_rtol * np.linalg.norm(group_D, 2)) != group_B.shape[1]:
        raise ValueError("group compressed basis is not full rank on D")
    beta, _, eligible, diagnostics = _fit_poisson_loglink(Y, Z, totals[rows], params)
    for position in np.flatnonzero(eligible):
        potential = np.asarray(base_frozen["B_S"]) @ beta[:, position]
        try:
            projection = np.linalg.lstsq(group_D, potential[dmask], rcond=residual_rank_rtol)[0]
            residual = potential - group_B @ projection
            residual_scale = float(np.sqrt(np.mean(residual[dmask]**2)))
            reference_scale = max(1., float(np.std(potential[dmask])))
            include_residual = residual_scale > residual_rank_rtol * reference_scale
            B = np.column_stack([group_B, residual / residual_scale]) if include_residual else group_B.copy()
            if np.linalg.matrix_rank(B[dmask], tol=residual_rank_rtol * np.linalg.norm(B[dmask], 2)) != B.shape[1]:
                continue
        except np.linalg.LinAlgError:
            continue
        derivatives = np.stack([group_compressed["operator_x_S"] @ B,
                                group_compressed["operator_y_S"] @ B], axis=1)
        represented = group_B @ projection + (residual if include_residual else 0.)
        gene_id = int(base_frozen["G"][position])
        metadata = dict(group_compressed["metadata"],
            model="D_group_compressed_plus_individual_member_residual",
            parent_model=group_compressed["metadata"]["model"],
            n_basis=B.shape[1], n_group_basis=group_B.shape[1],
            member_position=int(position), member_gene_id=gene_id,
            individual_residual_included=bool(include_residual),
            individual_residual_scale_D=residual_scale,
            individual_residual_rank_rtol=residual_rank_rtol,
            individual_potential_projection_D=projection.tolist(),
            individual_flexible_coefficients_D=beta[:, position].tolist(),
            individual_D_fit_diagnostics=diagnostics[position],
            D_potential_representation_max_abs_error=float(np.max(np.abs(represented-potential))),
            individual_basis_selection="D individual flexible log mean residual; no H expression or truth",
            H_coefficients="unrestricted group compressed basis plus resolved individual D residual",
            direction_source="unchanged D group direction",
            group_response="singleton member count; weight one",
            group_target="individual member finite-bandwidth log-mean field",
            target="individual member finite-bandwidth log-mean direction relative to frozen group V",
            true_mean_bias_controlled=False)
        members[position] = dict(group_compressed, G=np.array([gene_id], dtype=int),
            gene_weights=np.ones(1), B_S=B, derivatives=derivatives,
            V=np.asarray(group_compressed["V"]).copy(), metadata=_json_safe(metadata))
    return members


def _nb_objective(y, eta, phi):
    mu = np.exp(np.clip(eta, -20., 20.))
    return np.sum(y * eta - (y + 1. / phi) * np.log1p(phi * mu), axis=0)


def _gene_nb_fit(y, offset, X, phi, max_iter=16, ridge=0.02):
    """Vectorized independent count fits and working coefficient covariance."""
    ng = y.shape[1]
    coef = np.zeros((ng, X.shape[1]))
    coef[:, 0] = np.log(np.maximum(y.sum(0) / np.exp(offset).sum(), 1e-8))
    penalty = np.r_[0., np.repeat(ridge, X.shape[1]-1)]
    for _ in range(max_iter):
        eta = offset[:, None] + X @ coef.T
        mu = np.exp(np.clip(eta, -20., 20.))
        w = mu / (1. + mu * phi[None, :])
        score = ((y-mu) / (1. + mu*phi[None, :])).T @ X - coef*penalty
        H = np.einsum('ig,ia,ib->gab', w, X, X)
        H += np.diag(penalty + 1e-8)[None]
        try:
            delta = np.linalg.solve(H, score[..., None])[..., 0]
        except np.linalg.LinAlgError:
            delta = np.einsum('gab,gb->ga', np.linalg.pinv(H), score)
        delta /= np.maximum(np.max(np.abs(delta), axis=1), 1.)[:, None]
        coef += delta
        if np.max(np.abs(delta)) < 1e-5:
            break
    eta = offset[:, None] + X @ coef.T
    mu = np.exp(np.clip(eta, -20., 20.))
    w = mu / (1. + mu*phi[None, :])
    H = np.einsum('ig,ia,ib->gab', w, X, X)
    H += np.diag(penalty + 1e-8)[None]
    covariance = np.linalg.pinv(H)
    return coef, covariance


def _basis(coords, center, span):
    x = (coords-center) / span
    return np.column_stack((np.ones(len(x)), x[:, 0], x[:, 1],
                            x[:, 0]**2, x[:, 0]*x[:, 1], x[:, 1]**2))


def _profile_metric(coords, center, span):
    """Energy of exact quadratic gradients on the actual geometric seed."""
    x = (coords-center) / span
    A = np.zeros((len(x), 2, 5))
    A[:, 0, 0] = 1.; A[:, 1, 1] = 1.
    A[:, 0, 2] = 2*x[:, 0]; A[:, 0, 3] = x[:, 1]
    A[:, 1, 3] = x[:, 0]; A[:, 1, 4] = 2*x[:, 1]
    Q = np.einsum('ida,idb->ab', A, A) / len(A)
    eig, U = np.linalg.eigh(Q)
    root = (U*np.sqrt(np.maximum(eig, 1e-8))) @ U.T
    invroot = (U/np.sqrt(np.maximum(eig, 1e-8))) @ U.T
    return Q, root, invroot


def _shared_nb_refit(y, offset, X, phi, independent, cov, initial, params):
    """Alternate positive soft loadings and a common count-level potential."""
    fcoef = np.array(initial, float)
    f = X[:, 1:] @ fcoef
    size = np.sqrt(np.mean((f-f.mean())**2))
    if size < 1e-10:
        return None
    fcoef /= size
    alpha = independent[:, 0].copy()
    amplitudes = np.zeros(y.shape[1])
    for _ in range(params['pooled_iterations']):
        f = X[:, 1:] @ fcoef
        if not np.any(amplitudes):
            denom = np.sum(f*f)
            amplitudes = np.maximum(0., (X[:, 1:] @ independent[:, 1:].T).T @ f / max(denom, 1e-12))
        for _ in range(4):
            eta = offset[:, None] + alpha[None] + f[:, None]*amplitudes[None]
            mu = np.exp(np.clip(eta, -20., 20.))
            w = mu/(1.+phi[None]*mu)
            score = (y-mu)/(1.+phi[None]*mu)
            h00 = w.sum(0)+1e-8
            h01 = (w*f[:, None]).sum(0)
            h11 = (w*f[:, None]**2).sum(0)+1e-8
            s0 = score.sum(0)
            s1 = (score*f[:, None]).sum(0)
            info = np.maximum(h11-h01*h01/h00, 1e-8)
            da = (s1-h01*s0/h00)/info
            da -= params['pooled_loading_penalty']/np.sqrt(info)
            da = np.clip(da, -.5, .5)
            newa = np.maximum(0., amplitudes+da)
            alpha += np.clip((s0-h01*(newa-amplitudes))/h00, -.5, .5)
            amplitudes = newa
        active = amplitudes > 1e-8
        if active.sum() < params['min_genes']:
            return None
        eta = offset[:, None] + alpha[None] + f[:, None]*amplitudes[None]
        mu = np.exp(np.clip(eta, -20., 20.))
        w = mu/(1.+phi[None]*mu)
        pooled_w = (w*amplitudes[None]**2).sum(1)
        pooled_s = (((y-mu)/(1.+phi[None]*mu))*amplitudes[None]).sum(1)
        U = X[:, 1:]
        H = (U.T*pooled_w) @ U + np.eye(5)*.02
        step = np.linalg.solve(H, U.T @ pooled_s - .02*fcoef)
        step /= max(np.max(np.abs(step)), 1.)
        fcoef += step
        f = U @ fcoef
        size = np.sqrt(np.mean((f-f.mean())**2))
        if not np.isfinite(size) or size < 1e-10:
            return None
        fcoef /= size
        amplitudes *= size
    return fcoef, amplitudes


def _independent_nb(y, offset, X):
    baseline = np.exp(offset[:, None]) * np.maximum(y.sum(0)/np.exp(offset).sum(), 1e-8)[None]
    phi_raw = np.maximum(0., np.sum((y-baseline)**2-baseline, axis=0)
                         / np.maximum(np.sum(baseline**2, axis=0), 1e-12))
    shrink = len(y)/(len(y)+40.)
    phi = np.clip(shrink*phi_raw+(1-shrink)*np.median(phi_raw), .01, 2.)
    coef, covariance = _gene_nb_fit(y, offset, X, phi)
    return coef, covariance[:, 1:, 1:], phi


def _member_loading_estimates(y, offset, f, phi):
    """Unrestricted NB loading estimates and their conditional information SE."""
    f=np.asarray(f,float)-np.mean(f)
    alpha=np.log(np.maximum(y.sum(0)/np.exp(offset).sum(),1e-8))
    a=np.zeros(y.shape[1])
    for _ in range(12):
        eta=offset[:,None]+alpha[None]+f[:,None]*a[None]
        mu=np.exp(np.clip(eta,-20.,20.))
        w=mu/(1.+phi[None]*mu)
        score=(y-mu)/(1.+phi[None]*mu)
        h00=w.sum(0)+1e-8
        h01=(w*f[:,None]).sum(0)
        h11=(w*f[:,None]**2).sum(0)+1e-8
        s0=score.sum(0);s1=(score*f[:,None]).sum(0)
        information=np.maximum(h11-h01*h01/h00,1e-8)
        da=np.clip((s1-h01*s0/h00)/information,-.5,.5)
        d0=np.clip((s0-h01*da)/h00,-.5,.5)
        a+=da;alpha+=d0
        if max(np.max(np.abs(da)),np.max(np.abs(d0)))<1e-5:break
    eta=offset[:,None]+alpha[None]+f[:,None]*a[None]
    mu=np.exp(np.clip(eta,-20.,20.));w=mu/(1.+phi[None]*mu)
    h00=w.sum(0)+1e-8;h01=(w*f[:,None]).sum(0)
    information=np.maximum((w*f[:,None]**2).sum(0)-h01*h01/h00,1e-8)
    return a,1./np.sqrt(information)


def _loading_membership(observed, se):
    """Heteroscedastic D-only null/slab empirical-Bayes responsibilities."""
    a=np.asarray(observed,float);v=np.maximum(np.asarray(se,float)**2,1e-10)
    null=-.5*(np.log(2*np.pi*v)+a*a/v)
    positive=a[a>0]
    if len(positive)<5:
        return np.zeros(len(a)),dict(prevalence=.002,slab_mean=0.,slab_sd=0.)
    starts=np.unique(np.maximum(np.quantile(positive,[.80,.95,.99]),1e-6))
    best=None
    upper=max(float(np.max(a*a)),float(np.max(v[np.isfinite(v)])),1e-5)
    upper=min(upper,100.)
    for initial_mean in starts:
        pi=.05;mean=float(initial_mean);tau2=max(mean**2*.1,1e-8)
        previous=-np.inf
        for _ in range(60):
            alt=-.5*(np.log(2*np.pi*(v+tau2))+(a-mean)**2/(v+tau2))
            terms=np.stack((np.log1p(-pi)+null,np.log(pi)+alt))
            normal=logsumexp(terms,axis=0)
            r=np.exp(terms[1]-normal)
            pi=float(np.clip(r.mean(),.002,.35))
            mean=max(float(np.sum(r*a/(v+tau2))/max(np.sum(r/(v+tau2)),1e-12)),1e-8)
            def loss(t):
                return float(.5*np.sum(r*(np.log(v+t)+(a-mean)**2/(v+t))))
            optimum=minimize_scalar(loss,bounds=(0.,upper),method='bounded',options={'xatol':1e-7})
            tau2=max(float(optimum.x),0.)
            ll=float(normal.sum())
            if abs(ll-previous)<1e-6:break
            previous=ll
        alt=-.5*(np.log(2*np.pi*(v+tau2))+(a-mean)**2/(v+tau2))
        terms=np.stack((np.log1p(-pi)+null,np.log(pi)+alt))
        normal=logsumexp(terms,axis=0);ll=float(normal.sum())
        if best is None or ll>best[0]:
            best=(ll,np.exp(terms[1]-normal),dict(prevalence=pi,slab_mean=mean,slab_sd=float(np.sqrt(tau2))))
    return best[1],best[2]


def _train_pooled_potentials(y, offset, X, Q, root, invroot, p, prefit=None):
    """Only these count rows determine comparison potentials; reuse exact fits."""
    selected = y.sum(0) >= 3
    if selected.sum() < p['min_genes'] or len(y) < 12 or np.linalg.matrix_rank(X)<6:
        return []
    y = y[:, selected]
    coef, C, phi = (_independent_nb(y, offset, X) if prefit is None
                   else prefit)
    prof = coef[:, 1:] @ root
    variance = np.maximum(np.einsum('gab,ab->g', C, Q), 1e-8)
    standardized = prof/np.sqrt(variance[:, None])
    standardized *= np.minimum(1., 4./np.maximum(np.linalg.norm(standardized, axis=1), 1e-12))[:, None]
    M = standardized.T @ standardized
    eig, vectors = np.linalg.eigh(M)
    potentials = []
    for v in vectors[:, np.argsort(eig)[::-1][:p['pooled_max_components']]].T:
        z = standardized @ v
        if np.sum(np.maximum(-z-1., 0.)) > np.sum(np.maximum(z-1., 0.)):
            v = -v
        fit = _shared_nb_refit(y, offset, X, phi, coef, C, invroot @ v, p)
        if fit is not None:
            potentials.append(fit[0])
    return potentials


def pooled_gene_modules(yD, exposureD, coordsD, target_coords, R, eligible, p):
    """Return at most three NB-pooled groups and auditable D-only diagnostics."""
    G = np.asarray(eligible, int)
    diagnostic = dict(n_fit_spots=0, n_initial_components=0, n_groups=0,
                      model='NB_shared_quadratic_potential_nonnegative_loadings',
                      member_evidence='D_internal_split_independent_NB_member_field_against_training_half_potential')
    if len(G) < p['min_genes'] or len(R) < 12:
        return [], diagnostic
    center = target_coords[R].mean(0)
    span = p['seed_radius']
    ids = np.asarray(cKDTree(coordsD).query_ball_point(center, span*p['pooled_fit_radius_factor']), int)
    diagnostic['n_fit_spots'] = len(ids)
    if len(ids) < 30:
        return [], diagnostic
    yy = np.asarray(yD[np.ix_(ids, G)], float)
    local_nonzero = yy.sum(0) >= 3
    G = G[local_nonzero]; yy = yy[:, local_nonzero]
    if len(G) < p['min_genes']:
        return [], diagnostic
    e = np.asarray(exposureD[ids], float)
    e /= e.mean(); offset = np.log(e)
    X = _basis(coordsD[ids], center, span)
    if np.linalg.matrix_rank(X) < 6:
        return [], diagnostic
    Q, root, invroot = _profile_metric(target_coords[R], center, span)
    all_D=p.get('pooled_member_evidence_mode','split')=='all_D'
    if all_D:
        train=evidence=np.arange(len(ids))
        diagnostic['member_evidence']='D_all_adaptive_free_gene_NB_fields_discovery_selection_only_not_independent_test_evidence'
        diagnostic['internal_evidence_is_statistically_independent']=False
    else:
        rng = np.random.default_rng(p['seed']+int(np.sum(R))*7919)
        perm = rng.permutation(len(ids))
        train, evidence = perm[:len(ids)//2], perm[len(ids)//2:]
    prefit=_independent_nb(yy,offset,X) if all_D else None
    directions = _train_pooled_potentials(yy[train],offset[train],X[train],Q,root,invroot,p,prefit=prefit)
    diagnostic.update(n_initial_components=len(directions),n_internal_train=len(train),
                      n_internal_evidence=len(evidence))
    if not directions:
        return [], diagnostic
    coef, C, phi = prefit if all_D else _independent_nb(yy,offset,X)
    evidence_coef = coef if all_D else _independent_nb(yy[evidence],offset[evidence],X[evidence])[0]
    prof = evidence_coef[:, 1:] @ root
    groups = []; group_diagnostics = []
    for initial in directions:
        fit = _shared_nb_refit(yy, offset, X, phi, coef, C, initial, p)
        if fit is None:
            continue
        fcoef, loadings = fit
        estimates, loading_se = _member_loading_estimates(yy,offset,X[:,1:]@fcoef,phi)
        posterior, mixture_info = _loading_membership(estimates,loading_se)
        active = (loadings > 1e-8) & (posterior >= p['pooled_member_posterior'])
        if active.sum() < p['min_genes']:
            continue
        op = initial @ root
        norms = np.linalg.norm(prof, axis=1)*np.linalg.norm(op)
        cosine = (prof @ op)/np.maximum(norms, 1e-12)
        keep = active & (cosine >= p['pooled_member_cos']) & (yy[evidence].sum(0)>=3)
        selected = np.sort(G[keep])
        if len(selected) < p['min_genes'] or any(np.array_equal(selected, old) for old in groups):
            continue
        groups.append(selected)
        group_diagnostics.append(dict(n_members=len(selected),
            median_independent_internal_split_cosine=float(np.median(cosine[keep])),
            median_dispersion=float(np.median(phi[keep])),
            n_positive_loadings=int(np.sum(loadings>1e-8)),
            n_posterior_members=int(active.sum()),
            median_membership_posterior=float(np.median(posterior[keep])),
            membership_model='heteroscedastic_loading_null_positive_slab_empirical_Bayes',
            mixture=mixture_info))
        if p.get('pooled_member_evidence_mode','split')=='all_D':
            group_diagnostics[-1]['median_full_D_free_member_field_cosine']=group_diagnostics[-1].pop('median_independent_internal_split_cosine')
    diagnostic['n_groups'] = len(groups)
    diagnostic['groups'] = group_diagnostics
    return groups, diagnostic


def partial_conjunction(p_values, k):
    """Bonferroni P value for at least k directional members, retaining original m."""
    original = np.asarray(p_values)
    if np.iscomplexobj(original):
        raise ValueError('Member P values must be real')
    values = np.asarray(original, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('Member P values must be a finite vector in [0,1]')
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 1 <= k <= len(values):
        raise ValueError('Partial conjunction k must be an integer in [1,m]')
    remaining = len(values)-int(k)+1
    ordered = np.sort(values)
    return float(min(1., remaining*ordered[int(k)-1]))


def _majority_configuration(params):
    """Validate the adopted BH-count rule; this is not a majority P value."""
    method = params.get('majority_combination', 'within_candidate_member_BH_rejection_count')
    independence = params.get('member_noise_independence', False)
    if method != 'within_candidate_member_BH_rejection_count':
        raise ValueError('majority_combination must be within_candidate_member_BH_rejection_count')
    if not isinstance(independence, (bool, np.bool_)) or independence:
        raise ValueError('member_noise_independence must be False; independence is not established by this rule')
    if params.get('min_gene_fraction', .5) != .5:
        raise ValueError('ALL_BH_majority requires min_gene_fraction=0.5 (strict majority)')
    if params.get('correction', 'bh') != 'bh':
        raise ValueError('ALL_BH_majority requires correction=bh')
    if params.get('family_filter', 'discovery_prepared') != 'discovery_prepared':
        raise ValueError('ALL_BH_majority requires family_filter=discovery_prepared')
    return method, False


def _glm_params(params):
    return {k: params[k] for k in ('glm_max_iter', 'glm_tol', 'rank_rtol', 'max_condition', 'max_leverage')}


def prepare_program_candidates(coords, discovery_counts, discovery_ids,
                               discovery_total, candidates, params):
    """Prepare confirmation bases on D without changing discovered R/G/V."""
    operator = build_operator(coords, radius_um=params['confirm_radius_um'],
                              bandwidth_um=params['confirm_bandwidth_um'])
    result, models = [], []
    geometry_cache = {}
    for candidate in candidates:
        trip = dict(candidate)
        trip.update(program_prepared=False, program_preparation_error=None,
                    direction_source='unchanged_initial_discovery_gradient_direction',
                    preparation_used_validation_expression=False)
        model = None
        try:
            base = freeze_candidate_basis(coords, discovery_ids, trip,
                width_um=params['mean_width_um'], max_centers=params['mean_max_centers'],
                min_D_per_basis=params['mean_min_D_per_basis'], operator=operator,
                n_genes=discovery_counts.shape[1], total_kind=params.get('total_kind', 'library_total'),
                geometry_cache=geometry_cache)
            base['V'] = np.asarray(candidate['V']).copy()
            compressed = compress_discovery_potential_basis(base, discovery_counts,
                discovery_ids, discovery_total, glm_params=_glm_params(params),
                nuisance_degree=params.get('program_nuisance_degree',2))
            if not compressed['eligible']:
                raise ValueError('D_fit: ' + str(compressed['invalid_reason']))
            model = compressed['compressed_frozen']
            if not all(np.array_equal(model[key],candidate[key]) for key in ('R','G','V')):
                raise ValueError('Confirmation preparation changed discovered R/G/V')
            trip['program_basis_metadata'] = model['metadata']
            trip['program_prepared'] = True
            trip['discovery_potential_representation_error'] = compressed['D_potential_representation_max_abs_error']
            if params.get('member_mean_model', 'shared') == 'individual':
                model['member_models'] = freeze_individual_member_bases(base, model,
                    discovery_counts, discovery_ids, discovery_total, glm_params=_glm_params(params))
                trip['member_basis_metadata'] = [m['metadata'] if m is not None else None for m in model['member_models']]
        except (ValueError, np.linalg.LinAlgError) as exc:
            model = None
            trip.update(program_preparation_error=str(exc), program_prepared=False)
        result.append(trip)
        models.append(model)
    return result, models


def _confirmation_threshold(params):
    """Return the single H signed-projection threshold; zero disables this gate."""
    value=params['minimum_log_gradient']
    if (isinstance(value,(bool,np.bool_))
        or not isinstance(value,(int,float,np.integer,np.floating))
        or not np.isfinite(value) or value<0):
        raise ValueError('minimum_log_gradient must be finite and nonnegative')
    return float(value)


def _initial(candidate, params):
    majority_method, independence = _majority_configuration(params)
    threshold = _confirmation_threshold(params)
    m = len(candidate['G'])
    result = dict(candidate)
    result.update(p_test=1., p_direction=1., p_magnitude=1., p_group=1., p_major=1.,
                  p_adjusted=1., q_test=1., significant=False, candidate_only=True,
                  numerical_eligible=False, inference_valid=False, assumptions_verified=False,
                  invalid_reason=None, rejection_stage=None, n_valid=0, df=0,
                  n_members=m, required_members=m//2+1,
                  p_member=[1.]*m, member_field_cosine=[None]*m,
                  n_member_eligible=0, n_member_nominal=0,
                  confirmation_model='program_cone_iut', confirmation_response='poisson_loglink',
                  primary_test='group_BH_intersect_member_BH_majority',
                  decision_rule='ALL_BH_majority',
                  direction_cos_min=params['direction_cos_min'],
                  minimum_signed_projection=threshold,
                  whole_field_direction_estimand='dot(vec(V),vec(T_log_mean))/norm(vec(V))/norm(vec(T_log_mean))',
                  amplitude_estimand='mean_R_signed_projection_of_group_log_mean_gradient_per100um',
                  member_fraction=.5,
                  member_claim='exploratory_at_least_k_member_BH_rejections_no_calibrated_majority_P',
                  old_mean_unit_gene_cosine_confirmed=False,
                  multiplicity_method='bh',
                  multiplicity_dependence_assumption='independent_or_PRDS_null_p_values',
                  multiplicity_exploratory=True,
                  error_control_target='no_FDR_guarantee_for_final_intersection_selection; group_BH_stage_only_targets_group_FDR_under_assumptions',
                  inference_method='HC3_linear_contrast_cone_IUT_t_group_BH_and_exploratory_member_BH_count',
                  calibration_scope='original_approximate_H_models; group_BH_requires_independent_or_PRDS_null_P; final_H_member_filtered_subset_does_not_inherit_group_FDR_guarantee',
                  member_support_is_primary=True,
                  majority_combination=majority_method,
                  member_noise_independence_assumed=independence,
                  majority_member_dependence_assumption='member_BH_requires_independent_or_PRDS_valid_null_P_for_member_FDR; count_is_not_partial_conjunction_test',
                  member_BH_dependence_assumption='independent_or_PRDS_null_p_values; not established by this algorithm',
                  majority_pvalue_source=None, majority_pvalue_reference=None,
                  majority_triplet_FDR_control_claim=False,
                  p_test_scope='group_direction_AND_magnitude_only',
                  q_test_scope='group_only_NOT_strict_majority_triplet',
                  p_major_used_for_decision=False,
                  p_major_role='reference_PC_only_NOT_used_by_this_rule',
                  reference_PC_method='bonferroni')
    return result


def _freeze_confirmation_family(candidates, models):
    """Freeze family membership before any H-expression fitting."""
    prepared = np.zeros(len(candidates), bool)
    for i, (candidate, model) in enumerate(zip(candidates, models)):
        flag = candidate.get('program_prepared')
        if not isinstance(flag, (bool, np.bool_)) or bool(flag) != (model is not None):
            raise ValueError('discovery_prepared requires consistent D preparation records')
        prepared[i] = model is not None
    mask = prepared.copy()
    mask.setflags(write=False)
    info = dict(family_filter='discovery_prepared', n_discovered=len(candidates),
                n_family=int(mask.sum()), n_D_prepared=int(prepared.sum()),
                family_membership=mask.tolist(),
                family_frozen_before_validation=True,
                family_filter_uses_validation_expression=False)
    return mask, info


def confirm_program_candidates(candidates, models, validation_counts,
                               validation_ids, validation_total, params):
    """Confirm a D-frozen family, retaining all candidates in the output."""
    majority_method, independence = _majority_configuration(params)
    if len(candidates) != len(models):
        raise ValueError('Candidate/model count mismatch')
    family_mask, family_info = _freeze_confirmation_family(candidates, models)
    output = []
    for candidate, model in zip(candidates, models):
        trip = _initial(candidate, params)
        output.append(trip)
        if model is None:
            trip.update(invalid_reason=candidate['program_preparation_error'], rejection_stage='discovery_model_unavailable')
            continue
        try:
            individual = isinstance(model, Mapping) and 'member_models' in model
            fits = fit_frozen_logmean(model, validation_counts, validation_ids, validation_total,
                                      fit_genes=not individual, fit_group=True, glm_params=_glm_params(params))
            group = fits['group_fit']
            trip.update(n_valid=group['n_H'], df=group['df'], rank=group['n_basis'],
                        group_fit_diagnostics=compact_fit(group),
                        member_fit_diagnostics=compact_fit(fits['gene_fit']))
            if group['n_H'] < params['min_valid']:
                raise ValueError('insufficient_validation_support')
            if not group['eligible'].all():
                raise ValueError('group_fit_ineligible')
            confidence = JointFieldConfidence(group['beta'][:,0], group['covariance'][0],
                group['derivatives'], group['V'], group['df'], rank_rtol=params['rank_rtol'])
            tested = confidence.p_values(cosine_min=params['direction_cos_min'],
                minimum_rms=trip['minimum_signed_projection'], report_alpha=params['q_level'])
            trip.update(tested, p_group=tested['p_test'], numerical_eligible=True, inference_valid=True,
                        group_coefficients=group['beta'][:,0], group_coefficient_covariance=group['covariance'][0])
            genes = fits['gene_fit']
            if individual:
                member_fits = []
                for member_model in model['member_models']:
                    try:
                        mf = None if member_model is None else fit_frozen_logmean(member_model,
                            validation_counts, validation_ids, validation_total, fit_genes=True,
                            fit_group=False, glm_params=_glm_params(params))['gene_fit']
                    except (ValueError, np.linalg.LinAlgError):
                        mf = None
                    member_fits.append(mf)
            else:
                member_fits = [genes] * len(candidate['G'])
            member_p = np.ones(len(candidate['G']))
            member_cos = np.full(len(candidate['G']), np.nan)
            member_valid = np.zeros(len(candidate['G']), bool)
            member_errors = [None] * len(candidate['G'])
            coefficients = []
            for g, fit in enumerate(member_fits):
                j = 0 if individual else g
                coefficients.append(None if fit is None else fit['beta'][:, j])
                if fit is None:
                    member_errors[g] = 'member_D_or_H_fit_unavailable'
                    continue
                if not fit['eligible'][j]:
                    member_errors[g] = fit['diagnostics'][j]['invalid_reason']
                    continue
                try:
                    member = JointFieldConfidence(fit['beta'][:,j], fit['covariance'][j],
                        fit['derivatives'], fit['V'], fit['df'], rank_rtol=params['rank_rtol'])
                    member_cos[g] = member.point_cosine
                    p = member.p_values(cosine_min=params['direction_cos_min'], minimum_rms=0.,
                                        report_alpha=params['q_level'])
                    member_p[g] = p['p_direction']
                    member_valid[g] = True
                except (ValueError, np.linalg.LinAlgError) as exc:
                    member_errors[g] = str(exc)
            majority = partial_conjunction(member_p, trip['required_members'])
            trip.update(p_member=member_p, member_field_cosine=member_cos,
                        member_numerically_valid=member_valid, member_invalid_reasons=member_errors,
                        member_coefficients=coefficients if individual else genes['beta'],
                        member_fit_diagnostics=[compact_fit(f) for f in member_fits] if individual else compact_fit(genes),
                        member_mean_model='individual' if individual else 'shared',
                        n_member_eligible=int(member_valid.sum()),
                        n_member_nominal=int(np.sum(member_p <= params['q_level'])),
                        p_major=majority, p_test=tested['p_test'])
        except (ValueError, np.linalg.LinAlgError) as exc:
            trip.update(invalid_reason=str(exc), rejection_stage='validation_model_unavailable',
                        p_test=1., p_direction=1., p_magnitude=1., p_group=1., p_major=1.,
                        inference_valid=False, numerical_eligible=False)
    family_info['n_H_eligible'] = sum(t['inference_valid'] for t in output)
    shared_info = {key: value for key, value in family_info.items() if key != 'family_membership'}
    for trip, included in zip(output, family_mask):
        trip.update(shared_info, family_membership=bool(included),
                    family_exclusion_reason=None if included else 'discovery_model_unavailable')
    apply_member_BH_majority(output, family_mask, params['q_level'])
    family_info.update(decision_rule='ALL_BH_majority',
        q_test_scope='group_only_NOT_strict_majority_triplet',
        majority_triplet_FDR_control_claim=False,
        group_BH_family_uses_H_member_filter=False)
    family_info['confirmation_main_minimum_signed_projection']=_confirmation_threshold(params)
    return output, family_info


def apply_member_BH_majority(trips, family_mask, alpha=.05):
    """Apply the adopted decision to the entire D-frozen family in place."""
    mask = np.asarray(family_mask, bool)
    if mask.shape != (len(trips),):
        raise ValueError('Family length mismatch')
    if not np.isfinite(alpha) or not 0 < alpha < .5:
        raise ValueError('alpha must be in (0,.5)')
    pg = np.asarray([max(t['p_direction'], t['p_magnitude']) for t in trips], float)
    for t, included, p in zip(trips, mask, pg):
        if bool(t['family_membership']) != bool(included):
            raise ValueError('H output changed frozen family')
        if not t['inference_valid'] and p != 1.:
            raise ValueError('H failure must retain P=1')
        if p != t['p_group']:
            raise ValueError('Group P must be max(direction, magnitude)')
    group_q = adjust_family(pg, mask)
    reference_p = np.asarray([max(p, t['p_major']) for p, t in zip(pg, trips)])
    reference_q = adjust_family(reference_p, mask)
    for t, included, p, qg, rp, rq in zip(trips, mask, pg, group_q, reference_p, reference_q):
        m = len(t['G']); k = m//2 + 1
        if m == 0 or t['required_members'] != k or len(t['p_member']) != m:
            raise ValueError('Strict majority or full frozen member vector mismatch')
        member_q = adjust_family(t['p_member'])
        count = int(np.sum(member_q <= alpha))
        member_pass = count >= k
        group_pass = bool(included and t['inference_valid'] and qg <= alpha)
        significant = bool(group_pass and member_pass)
        if not included:
            stage = 'discovery_model_unavailable'
        elif not t['inference_valid']:
            stage = 'validation_model_unavailable'
        elif not group_pass:
            stage = 'group_BH_not_significant'
        elif not member_pass:
            stage = 'member_BH_majority_not_met'
        else:
            stage = 'confirmed_exploratory_member_BH_majority'
        t.update(q_member_BH=member_q, q_group_BH=float(qg),
            n_member_BH_significant=count, member_BH_majority_pass=bool(member_pass),
            group_BH_pass=group_pass, group_confirmed=group_pass,
            group_BH_family_size=int(mask.sum()), member_BH_family_size=m,
            group_BH_family_uses_H_member_filter=False,
            reference_PC_p_test=float(rp), reference_PC_q_test=float(rq),
            reference_PC_p_major=float(t['p_major']),
            reference_PC_significant=bool(included and t['inference_valid'] and rq <= alpha),
            significant=significant, candidate_only=not significant,
            concordant_confirmed=significant, p_test=float(p), q_test=float(qg),
            p_adjusted=float(qg), rejection_stage=stage,
            rejection_components_nominal=dict(direction=t['p_direction'] > alpha,
                amplitude=t['p_magnitude'] > alpha, member_BH_majority=not member_pass),
            rejection_components_decision=dict(group_BH=not group_pass,
                member_BH_majority=not member_pass))
    return trips


def _validate(counts, coords, total, params):
    if params is not None and not isinstance(params, Mapping):
        raise TypeError('params must be a mapping or None')
    p = dict(PARAMETERS)
    unknown = set(params or {}) - set(p)
    if unknown:
        raise ValueError('unknown parameter(s): '+', '.join(sorted(unknown)))
    p.update(params or {})
    if p['confirmation_model'] != 'program_cone_iut':
        raise ValueError('confirmation_model must be program_cone_iut')
    if p['confirmation_response'] != 'poisson_loglink':
        raise ValueError('confirmation_response must be poisson_loglink')
    _majority_configuration(p)
    if not isinstance(p['pooled_discovery'], (bool, np.bool_)):
        raise ValueError('pooled_discovery must be boolean')
    if not p['pooled_discovery']:
        raise ValueError('pooled_discovery=False is unsupported: gene groups are discovered only by the shared spatial field')
    if p['pooled_member_evidence_mode'] not in ('split','all_D'):
        raise ValueError('pooled_member_evidence_mode must be split or all_D')
    if not isinstance(p['pooled_regional_max_representatives'],(int,np.integer)) or p['pooled_regional_max_representatives']<1:
        raise ValueError('pooled_regional_max_representatives must be a positive integer')
    if not isinstance(p['member_noise_independence'],(bool,np.bool_)):
        raise ValueError('member_noise_independence must be boolean')
    if p['total_kind'] not in ('library_total', 'exposure'):
        raise ValueError('total_kind must be library_total or exposure')
    if total is None:
        p.update(total_kind='library_total')
    for key in ('pooled_region_direction_min',):
        if p[key] is not None and (not np.isscalar(p[key]) or isinstance(p[key],(bool,np.bool_))
            or not np.isfinite(p[key]) or not 0<=p[key]<=1):
            raise ValueError(key+' must be None or finite in [0,1]')
    if not isinstance(p['program_nuisance_degree'],(int,np.integer)) or isinstance(p['program_nuisance_degree'],(bool,np.bool_)) or p['program_nuisance_degree'] not in (1,2):
        raise ValueError('program_nuisance_degree must be 1 or 2')
    for k in ('pooled_max_new_candidates', 'pooled_max_components', 'pooled_iterations'):
        if not isinstance(p[k], (int, np.integer)) or p[k] < 1:
            raise ValueError(k+' must be a positive integer')
    if p['pooled_max_components'] > 3:
        raise ValueError('pooled_max_components must be at most three')
    if not np.isfinite(p['pooled_fit_radius_factor']) or p['pooled_fit_radius_factor'] < 1:
        raise ValueError('pooled_fit_radius_factor must be finite and >=1')
    if not np.isfinite(p['pooled_loading_penalty']) or p['pooled_loading_penalty'] < 0:
        raise ValueError('pooled_loading_penalty must be finite and nonnegative')
    if not np.isfinite(p['pooled_member_cos']) or not 0 <= p['pooled_member_cos'] < 1:
        raise ValueError('pooled_member_cos must be finite in [0,1)')
    if not np.isfinite(p['pooled_member_posterior']) or not 0 < p['pooled_member_posterior'] < 1:
        raise ValueError('pooled_member_posterior must be finite in (0,1)')
    if p['family_filter'] != 'all' and p['confirmation_model'] != 'program_cone_iut':
        raise ValueError('discovery_prepared family_filter requires program_cone_iut')
    if sparse.issparse(counts):
        counts = counts.toarray()
    y = np.asarray(counts, dtype=float)
    c = np.asarray(coords, dtype=float)
    if y.ndim != 2 or min(y.shape) < 5 or c.shape != (y.shape[0], 2):
        raise ValueError('counts must be n x p (n,p>=5), coords must be n x 2')
    if not np.all(np.isfinite(y)) or (y < 0).any() or not np.all(np.isfinite(c)):
        raise ValueError('counts and coordinates must be finite; counts nonnegative')
    if len(np.unique(c, axis=0)) != len(c):
        raise ValueError('duplicate spatial coordinates do not define distinct locations')
    if p['total_kind'] == 'exposure':
        if total is None or np.iscomplexobj(total):
            raise ValueError('exposure requires an explicit positive finite total vector')
        L = np.asarray(total, float); mode = 'provided_exposure_rate'
        if L.shape != (len(y),) or not np.isfinite(L).all() or (L <= 0).any():
            raise ValueError('exposure must be a positive finite n-vector')
    elif total is None:
        L = y.sum(1); mode = 'input_panel_proportion'
    else:
        L = np.asarray(total, float); mode = 'provided_total_proportion'
        if L.shape != (len(y),) or not np.isfinite(L).all() or (L < y.sum(1)-1e-8).any():
            raise ValueError('total must be finite n-vector and at least the input panel sum')
    if (L <= 0).any():
        raise ValueError('zero-library spots must be removed explicitly')
    if p['member_mean_model'] not in ('shared', 'individual'):
        raise ValueError('member_mean_model must be shared or individual')
    if p['region_refinement'] not in ('none', 'reuse_discovery'):
        raise ValueError("region_refinement must be 'none' or 'reuse_discovery'")
    if not np.isfinite(p['min_gene_fraction']) or not 0 < p['min_gene_fraction'] <= 1:
        raise ValueError('min_gene_fraction must be finite in (0,1]')
    if not 0.2 <= p['discovery_fraction'] <= 0.8:
        raise ValueError('discovery_fraction must be in [0.2,0.8]')
    for k in ('grad_radius','grad_bandwidth','seed_radius',
              'confirm_radius_um','confirm_bandwidth_um','mean_width_um'):
        if not np.isfinite(p[k]) or p[k] <= 0: raise ValueError(k+' must be finite and positive')
    if p['min_genes'] < 5 or p['min_region'] < 12:
        raise ValueError('min_genes>=5 and min_region>=12 required')
    for k in ('min_genes','min_region','threads',
              'mean_max_centers','mean_min_D_per_basis'):
        if not isinstance(p[k], (int,np.integer)) or p[k]<1:
            raise ValueError(k+' must be a positive integer')
    for k in ('region_coherence','amplitude_ratio',
              'merge_region','merge_genes','merge_direction','region_direction_min'):
        if not np.isfinite(p[k]) or not 0<=p[k]<=1:
            raise ValueError(k+' must be finite in [0,1]')
    if not np.isfinite(p['region_snr']) or p['region_snr']<0:
        raise ValueError('region_snr must be finite and nonnegative')
    if p['region_evidence'] not in ('joint','coherence'):
        raise ValueError('region_evidence must be joint or coherence')
    if p['confirmation_response']=='poisson_loglink' and np.any(y!=np.floor(y)):
        raise ValueError('poisson_loglink requires raw integer counts')
    if p['confirmation_model']=='program_cone_iut':
        if p['confirmation_response']!='poisson_loglink':
            raise ValueError('program_cone_iut requires poisson_loglink raw counts')
        if p['correction'] != 'bh':
            raise ValueError('ALL_BH_majority requires correction=bh')
        if not 0<p['q_level']<0.5 or not 0<p['direction_cos_min']<1:
            raise ValueError('q_level must be in (0,.5), direction_cos_min in (0,1)')
        threshold=p['minimum_log_gradient']
        if (isinstance(threshold,(bool,np.bool_))
            or not isinstance(threshold,(int,float,np.integer,np.floating))
            or not np.isfinite(threshold) or threshold<0):
            raise ValueError('minimum_log_gradient must be finite and nonnegative')
        if not isinstance(p['min_valid'],(int,np.integer)) or p['min_valid']<8:
            raise ValueError('min_valid must be an integer >=8')
        if not 0<p['rank_rtol']<1 or not 0<p['max_leverage']<1 or not p['max_condition']>1:
            raise ValueError('invalid rank, leverage or condition threshold')
    return y, c, L, mode, p


def split_spots(coords, fraction=0.5, seed=1729):
    """Random assignment within disjoint geometric pairs, never expression strata."""
    n = len(coords); rng = np.random.default_rng(seed)
    if fraction != 0.5:
        mark = rng.random(n) < fraction
        return np.flatnonzero(mark), np.flatnonzero(~mark)
    tree = cKDTree(coords); unused = np.ones(n, bool); D, H = [], []
    for i in rng.permutation(n):
        if not unused[i]: continue
        unused[i] = False
        kk = min(12, n)
        while True:
            js = np.atleast_1d(tree.query(coords[i], k=kk)[1])
            js = js[unused[js]]
            if len(js) or kk == n: break
            kk = min(2*kk, n)
        if not len(js):
            (D if rng.random()<0.5 else H).append(int(i)); continue
        j = int(js[0]); unused[j] = False
        a,b = (i,j) if rng.random()<0.5 else (j,i)
        D.append(int(a)); H.append(int(b))
    return np.array(sorted(D)), np.array(sorted(H))


def local_operators(source, targets, radius, bandwidth):
    """Sparse WLS intercept/derivative maps, with no expression-derived neighbours."""
    nb = cKDTree(source).query_ball_point(targets, radius)
    rows=[]; cols=[]; vals=[[],[],[]]; valid=np.zeros(len(targets),bool)
    for i, js in enumerate(nb):
        js=np.array(js,int)
        if len(js)<6: continue
        delta=source[js]-targets[i]; Z=np.column_stack((np.ones(len(js)),delta))
        w=np.exp(-np.sum(delta*delta,axis=1)/(2*bandwidth**2))
        M=(Z.T*w)@Z
        if np.linalg.cond(M)>1e7: continue
        A=np.linalg.solve(M,Z.T*w); valid[i]=True
        rows.extend([i]*len(js)); cols.extend(js.tolist())
        for d in range(3): vals[d].extend(A[d].tolist())
    mats=[sparse.csr_matrix((v,(rows,cols)),shape=(len(targets),len(source))) for v in vals]
    return mats,valid


def _unit(x):
    norm=np.linalg.norm(x,axis=-1)
    return x/np.maximum(norm[...,None],1e-15)


def _component(mask, adjacency, anchor):
    ids=np.flatnonzero(mask)
    if not len(ids):return ids
    n,labels=connected_components(adjacency[ids][:,ids],directed=False)
    hits=np.bincount(labels[np.isin(ids,anchor)],minlength=n)
    if hits.max()==0:return np.array([],int)
    size=np.bincount(labels,minlength=n)
    best=int(np.lexsort((size,hits))[-1])
    return ids[labels==best]


def grow_candidate(B, noise, initial, G, adjacency, p, joint_noise=None):
    """Continuous group support; all input is discovery-derived."""
    b=B[:,G,:]
    norms=np.linalg.norm(b,axis=2)
    soft=b/np.sqrt(np.maximum(norms**2+noise[:,G],1e-30))[:,:,None]
    resultant=soft.mean(1);coherence=np.linalg.norm(resultant,axis=1)
    direction_coherence=np.linalg.norm(_unit(b).mean(1),axis=1)
    amp=np.linalg.norm(b.mean(1),axis=1)
    floor=float(np.quantile(amp[initial],0.25))*p['amplitude_ratio']
    joint_snr=None
    if p['region_evidence']=='joint':
        if joint_noise is None:raise ValueError('joint region evidence requires aggregate covariance')
        vx,vy,cxy=joint_noise(G)
        trace=vx+vy
        ridge=np.maximum(trace*1e-8,1e-20)
        vx=vx+ridge;vy=vy+ridge
        det=vx*vy-cxy*cxy
        mean_b=b.mean(1)
        squared=(vy*mean_b[:,0]**2+vx*mean_b[:,1]**2-2*cxy*mean_b[:,0]*mean_b[:,1])/np.maximum(det,1e-40)
        joint_snr=np.sqrt(np.maximum(squared,0))
        mask=(joint_snr>=p['region_snr'])&(amp>=floor)&(direction_coherence>=p['region_direction_min'])
    elif p['region_evidence']=='coherence':
        mask=(coherence>=p['region_coherence'])&(amp>=floor)
    else:raise ValueError('region_evidence must be joint or coherence')
    R=_component(mask,adjacency,initial)
    if len(R)<p['min_region']:return None
    V=_unit(resultant[R])
    return dict(R=R,G=G,V=V,effect=float(coherence[R].mean()),
                spot_supported=np.ones(len(R),bool),coherence=coherence[R],
                direction_coherence=direction_coherence[R],
                discovery_amplitude=float(amp[R].mean()),
                joint_snr=None if joint_snr is None else joint_snr[R])


def _jaccard(a,b):
    return len(np.intersect1d(a,b))/max(len(np.union1d(a,b)),1)


def deduplicate(candidates,p,return_diagnostics=False):
    """Training-only representative selection; no post-confirmation merging."""
    out=[]
    for t in sorted(candidates,key=lambda t:-(t['effect']*np.sqrt(len(t['R'])*len(t['G'])))):
        redundant=False
        for old in out:
            if _jaccard(t['R'],old['R'])<p['merge_region'] or _jaccard(t['G'],old['G'])<p['merge_genes']:continue
            shared,it,io=np.intersect1d(t['R'],old['R'],return_indices=True)
            cosine=float(np.mean(np.sum(t['V'][it]*old['V'][io],axis=1)))
            if cosine>=p['merge_direction']:
                redundant=True;break
        if not redundant:out.append(t)
    kept=out[:p['max_candidates']]
    if return_diagnostics:
        return kept,dict(n_after_dedup=len(out),n_discarded_by_candidate_cap=max(len(out)-len(kept),0))
    return kept


def discover(counts, coords, total=None, params=None):
    """Discover R/G, optionally repeating the same grouping/growth once on D."""
    start=time.time();y,c,L,mode,p=_validate(counts,coords,total,params)
    spacing=p['spacing'] or float(np.median(cKDTree(c).query(c,k=2)[0][:,1]))
    if not np.isfinite(spacing) or spacing<=0:raise ValueError('spacing must be positive')
    z=(c-c.mean(0))/spacing
    D,H=split_spots(z,p['discovery_fraction'],p['seed'])
    if min(len(D),len(H))<p['min_valid']:raise ValueError('too few spots in split')
    X=y/L[:,None];XD=X[D]
    mats,valid=local_operators(z[D],z,p['grad_radius'],p['grad_bandwidth'])
    scale_floor=(1/L[D].mean() if p['total_kind']=='exposure'
                 else 1/np.maximum(L[D].mean(),1))
    scale=1/np.maximum(XD.mean(0),scale_floor)
    B=np.stack([mats[d]@XD for d in (1,2)],axis=2)*scale[None,:,None]
    dm,_=local_operators(z[D],z[D],p['grad_radius'],p['grad_bandwidth'])
    residual=XD-dm[0]@XD
    leverage=dm[0].diagonal();sigma=residual**2/np.maximum(1-leverage[:,None],0.1)**2
    count_floor=(XD/L[D,None] if p['total_kind']=='exposure'
                 else XD/np.maximum(L[D,None],1))
    sigma=np.maximum(sigma,count_floor)
    noise=sum(M.multiply(M)@sigma for M in mats[1:])*scale[None,:]**2
    pairs=cKDTree(z).query_pairs(1.3,output_type='ndarray')
    adjacency=sparse.coo_matrix((np.ones(len(pairs)*2),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(len(z),len(z))).tocsr()
    scaled_residual=residual/np.maximum(1-leverage[:,None],0.1)*scale[None,:]
    poisson_scaled=count_floor*scale[None,:]**2
    Mprod=[mats[1].multiply(mats[1]),mats[2].multiply(mats[2]),mats[1].multiply(mats[2])]
    joint_cache={}
    def joint_noise(G):
        key=tuple(G)
        if key not in joint_cache:
            vg=scaled_residual[:,G].mean(1)**2
            floor=poisson_scaled[:,G].sum(1)/len(G)**2
            vg=np.maximum(vg,floor)
            joint_cache[key]=tuple(M@vg for M in Mprod)
        return joint_cache[key]
    seed_start=time.time()
    regions,domain_info=make_domain_seeds(y[D],L[D],c[D],c,D,valid,spacing)
    seed_seconds=time.time()-seed_start
    eligible=np.flatnonzero(XD.sum(0)>0)
    pooled_candidates=[];trace=[]
    group_cache={};growth_cache={}
    cache_hits=dict(shared_groups=0,region_growth=0)
    growth_params=(p if p['pooled_region_direction_min'] is None
        else dict(p,region_direction_min=p['pooled_region_direction_min']))
    def groups_for(anchor):
        key=tuple(anchor)
        if key not in group_cache:
            group_cache[key]=pooled_gene_modules(y[D],L[D],z[D],z,anchor,eligible,p)
        else:cache_hits['shared_groups']+=1
        return deepcopy(group_cache[key])
    def region_for(anchor,group):
        key=(tuple(anchor),tuple(group))
        if key not in growth_cache:
            growth_cache[key]=grow_candidate(B,noise,anchor,group,adjacency,growth_params,joint_noise)
        else:cache_hits['region_growth']+=1
        return deepcopy(growth_cache[key])
    for s,R0 in enumerate(regions):
        R0=R0[valid[R0]]
        if len(R0)<domain_info['config']['min_valid']:continue
        pooled_groups, pooled_info=groups_for(R0)
        new_kept=0
        for group, group_info in zip(pooled_groups, pooled_info.get('groups',[])):
            t=region_for(R0,group)
            if t is None:continue
            t['seeds']=[s];t['discovery_branch']='pooled_NB_shared_potential'
            t['pooled_discovery_model']=pooled_info['model']
            t['pooled_member_evidence']=pooled_info['member_evidence']
            t['pooled_group_diagnostics']=group_info
            t['pooled_region_direction_min_used']=growth_params['region_direction_min']
            pooled_candidates.append(t);new_kept+=1
        trace.append(dict(seed=s,n_spots=len(R0),n_modules=0,n_grown=0,
            n_pooled_modules=len(pooled_groups),n_pooled_grown=new_kept,
            pooled_fit_spots=pooled_info['n_fit_spots']))
    pre_pooled=len(pooled_candidates)
    pooled_p=dict(p,max_candidates=p['pooled_max_new_candidates'])
    pooled_candidates,pooled_dedup_info=deduplicate(pooled_candidates,pooled_p,return_diagnostics=True)
    if p['region_refinement']=='reuse_discovery':
        originals=list(pooled_candidates);proposed=[];reuse_trace=[]
        for representative in originals[:p['pooled_regional_max_representatives']]:
            groups,grouping=groups_for(representative['R'])
            grown=0
            for group,group_info in zip(groups,grouping.get('groups',[])):
                trial=region_for(representative['R'],group)
                if trial is None:continue
                trial.update(seeds=representative['seeds'],
                    discovery_branch='pooled_NB_shared_potential',
                    pooled_discovery_model=grouping['model'],
                    pooled_member_evidence=grouping['member_evidence'],
                    pooled_group_diagnostics=group_info,
                    pooled_region_direction_min_used=growth_params['region_direction_min'],
                    discovery_reuse_parent_R=representative['R'],
                    discovery_reuse_parent_G=representative['G'])
                proposed.append(trial);grown+=1
            reuse_trace.append(dict(n_parent_spots=len(representative['R']),
                n_parent_genes=len(representative['G']),n_modules=len(groups),
                n_grown=grown,n_fit_spots=grouping['n_fit_spots']))
        proposed=deduplicate(proposed,dict(p,max_candidates=p['pooled_max_new_candidates']))
        identities={(tuple(t['R']),tuple(t['G'])) for t in originals}
        proposed=[t for t in proposed if (tuple(t['R']),tuple(t['G'])) not in identities]
        n_parents=min(len(originals),p['pooled_regional_max_representatives'])
        proposed=proposed[:max(0,p['pooled_max_new_candidates']-n_parents)]
        keep_original=max(0,p['pooled_max_new_candidates']-len(proposed))
        pooled_candidates=originals[:keep_original]+proposed
        pooled_dedup_info.update(discovery_reuse_trace=reuse_trace,
            n_reuse_new_candidates=len(proposed),n_initial_pooled_candidates=len(originals),
            n_original_pool_removed_for_shared_budget=max(len(originals)-keep_original,0),
            n_final_pool_candidates=len(pooled_candidates))
    candidates=pooled_candidates
    dedup_info=dict(n_after_dedup=0,n_discarded_by_candidate_cap=0,
        n_original_before_dedup=0,n_pooled_before_dedup=pre_pooled,
        n_pooled_after_dedup=pooled_dedup_info['n_after_dedup'],
        n_pooled_discarded_by_candidate_cap=pooled_dedup_info['n_discarded_by_candidate_cap'],
        n_pooled_exact_duplicates=0,n_original_candidates=0,
        n_pooled_candidates=len(candidates))
    if p['region_refinement']=='reuse_discovery':
        dedup_info['discovery_reuse']=pooled_dedup_info
    pre=pre_pooled
    for t in candidates:
        t['coords_R']=c[t['R']]
        t['gene_scale']=scale[t['G']]
        t['id']=hashlib.sha256(t['R'].astype('<i8').tobytes()+t['G'].astype('<i8').tobytes()).hexdigest()[:16]
        t['gene_coverage']=np.mean(np.linalg.norm(B[t['R']][:,t['G']],axis=2)>0,axis=0)
    info=dict(version=__version__,revision=REVISION,
              gene_group_discovery_method=GENE_GROUP_DISCOVERY_METHOD,
              params=p,proportion_target=mode,
              total_kind=p['total_kind'],response_target=mode,spacing=spacing,
              normalization_source='input_counts_row_sum' if total is None else 'provided_total',
              discovery_ids=D,validation_ids=H,n_seeds=len(regions),n_genes_eligible=len(eligible),
              initial_region_method='discovery_spatial_domains',
              initial_region_metadata=domain_info,initial_regions=regions,
              initial_region_seconds=seed_seconds,
              discovery_cache=dict(shared_group_entries=len(group_cache),
                  region_growth_entries=len(growth_cache),**cache_hits),
              n_candidates_before_dedup=pre,n_candidates=len(candidates),discovery_trace=trace,
              **dedup_info,
              discovery_seconds=time.time()-start)
    return candidates,info


def run(counts, coords, total=None, params=None):
    """Return (trips, info); params overrides the settings at the top of this file."""
    if params is not None and not isinstance(params, Mapping):
        raise TypeError('params must be a mapping or None')
    effective = dict(PARAMETERS)
    effective.update(params or {})
    start = time.time()
    with threadpool_limits(limits=effective['threads']):
        candidates, info = discover(counts, coords, total, effective)
        prm = info['params']
        D, H = info['discovery_ids'], info['validation_ids']
        yD = counts.tocsr()[D].toarray() if sparse.issparse(counts) else np.asarray(counts)[D]
        LD = yD.sum(1, dtype=float) if total is None else np.asarray(total)[D]
        frozen, models = prepare_program_candidates(np.asarray(coords), yD, D, LD, candidates, prm)
        yH = counts.tocsr()[H].toarray() if sparse.issparse(counts) else np.asarray(counts)[H]
        LH = yH.sum(1, dtype=float) if total is None else np.asarray(total)[H]
        trips, family_info = confirm_program_candidates(frozen, models, yH, H, LH, prm)
        info.update(family_info)
        info.update(n_program_prepared=sum(t['program_prepared'] for t in trips),
            confirmation_target='group_BH_and_exploratory_member_BH_majority',
            old_mean_unit_gene_cosine_confirmed=False)
    info.update(n_significant=sum(bool(t['significant']) for t in trips), seconds=time.time()-start,
        n_jobs_requested=1, n_jobs_effective=1, inference=info['params']['confirmation_model'],
        calibration_scope='approximate H models and BH dependence assumptions; final member-filtered selection has no strict-majority triplet FDR guarantee')
    return trips, info


def serializable(value):
    if isinstance(value, dict):
        return {str(key): serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return serializable(value.tolist())
    if isinstance(value, np.generic):
        return serializable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _settings_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(__file__).resolve().parent / path).resolve()


def _visium_reject_hd_path(path):
    path = Path(path)
    parts = [part.lower() for part in path.parts]
    if path.suffix.lower() == '.parquet' or any(
        part in ('binned_outputs', 'segmented_outputs')
        or (part.startswith('square_') and part.endswith('um'))
        for part in parts
    ):
        raise ValueError('Visium HD/parquet inputs are unsupported; use classic Visium array coordinates')


def _visium_text_rows(path):
    """Read CSV/TSV, including explicitly supplied legacy .txt CSV files."""
    path = Path(path)
    opener = gzip.open if path.name.lower().endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        first = stream.readline()
        if not first:
            raise ValueError('Empty Visium table: ' + str(path))
        delimiter = '\t' if '\t' in first else ','
        stream.seek(0)
        rows = [[field.strip() for field in row]
                for row in csv.reader(stream, delimiter=delimiter)
                if row and any(field.strip() for field in row)]
    if not rows:
        raise ValueError('Empty Visium table: ' + str(path))
    return rows


def _visium_strings(values, label):
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError(label + ' must be a one-dimensional array')
    result = []
    for value in values:
        if isinstance(value, (bytes, np.bytes_)):
            value = value.decode('utf-8')
        elif not isinstance(value, (str, np.str_)):
            raise ValueError(label + ' must contain text values')
        value = str(value).strip()
        if not value:
            raise ValueError(label + ' contains an empty value')
        result.append(value)
    return result


def _visium_unique_barcodes(barcodes, label, reject_hd=True):
    if len(set(barcodes)) != len(barcodes):
        raise ValueError('Duplicate barcode in ' + label)
    for barcode in barcodes if reject_hd else ():
        prefix = barcode.lower().split('_')
        if len(prefix) >= 2 and prefix[0] == 's' and prefix[1].endswith('um'):
            raise ValueError('Visium HD bin barcodes are unsupported; use classic Visium')


def _visium_count_values(values):
    values = np.asarray(values)
    if values.dtype.kind not in 'iuf' or not np.isfinite(values).all():
        raise ValueError('Visium counts must be finite real nonnegative integers')
    if np.any(values < 0) or np.any(values != np.floor(values)):
        raise ValueError('Visium counts must be finite real nonnegative integers')


def _visium_find_mex_file(directory, basename):
    for name in (basename, basename + '.gz'):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    raise ValueError('Missing Visium MEX file: ' + str(directory / basename))


def _visium_read_h5(path):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError('Reading Visium H5 requires h5py; install it with: pip install h5py') from exc
    required = ('data', 'indices', 'indptr', 'shape', 'barcodes',
                'features/id', 'features/name', 'features/feature_type')
    with h5py.File(path, 'r') as handle:
        if 'matrix' not in handle:
            raise ValueError('Visium H5 must contain the Space Ranger matrix group')
        group = handle['matrix']
        missing = [name for name in required if name not in group]
        if missing:
            raise ValueError('Missing Visium H5 datasets: ' + ', '.join(missing))
        shape = np.asarray(group['shape'][()])
        data = np.asarray(group['data'][()])
        indices = np.asarray(group['indices'][()])
        indptr = np.asarray(group['indptr'][()])
        barcodes = _visium_strings(group['barcodes'][()], 'Matrix barcodes')
        gene_ids = _visium_strings(group['features/id'][()], 'Feature IDs')
        gene_names = _visium_strings(group['features/name'][()], 'Feature names')
        feature_types = _visium_strings(group['features/feature_type'][()], 'Feature types')
    if shape.shape != (2,) or shape.dtype.kind not in 'iu' or np.any(shape <= 0):
        raise ValueError('Visium H5 matrix shape must contain positive feature and barcode counts')
    n_features, n_barcodes = (int(value) for value in shape)
    if (len(barcodes) != n_barcodes or len(gene_ids) != n_features
            or len(gene_names) != n_features or len(feature_types) != n_features):
        raise ValueError('Visium H5 matrix dimensions do not match barcodes/features')
    _visium_count_values(data)
    if (data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1
            or indices.dtype.kind not in 'iu' or indptr.dtype.kind not in 'iu'
            or len(indices) != len(data) or len(indptr) != n_barcodes + 1
            or indptr[0] != 0 or indptr[-1] != len(data)
            or np.any(indptr[1:] < indptr[:-1])
            or np.any(indptr < 0) or np.any(indptr > len(data))
            or np.any(indices < 0) or np.any(indices >= n_features)):
        raise ValueError('Invalid sparse CSC structure in Visium H5 matrix')
    matrix = sparse.csc_matrix((data.astype(float), indices, indptr),
                               shape=(n_features, n_barcodes)).T.tocsr()
    return matrix, barcodes, gene_ids, gene_names, feature_types, [('matrix', path)]


def _visium_read_mex(directory):
    from scipy.io import mmread
    matrix_path = _visium_find_mex_file(directory, 'matrix.mtx')
    feature_path = _visium_find_mex_file(directory, 'features.tsv')
    barcode_path = _visium_find_mex_file(directory, 'barcodes.tsv')
    features = _visium_text_rows(feature_path)
    barcode_rows = _visium_text_rows(barcode_path)
    if any(len(row) < 3 for row in features):
        raise ValueError('Visium features.tsv must contain feature ID, name, and feature type')
    if any(len(row) != 1 for row in barcode_rows):
        raise ValueError('Visium barcodes.tsv must contain one barcode per row')
    gene_ids = _visium_strings([row[0] for row in features], 'Feature IDs')
    gene_names = _visium_strings([row[1] for row in features], 'Feature names')
    feature_types = _visium_strings([row[2] for row in features], 'Feature types')
    barcodes = _visium_strings([row[0] for row in barcode_rows], 'Matrix barcodes')
    opener = gzip.open if matrix_path.name.lower().endswith('.gz') else open
    with opener(matrix_path, 'rb') as stream:
        matrix = mmread(stream)
    if matrix.ndim != 2 or matrix.shape != (len(gene_ids), len(barcodes)):
        raise ValueError('Visium MEX matrix dimensions do not match features/barcodes')
    _visium_count_values(matrix.data if sparse.issparse(matrix) else matrix)
    matrix = sparse.csr_matrix(matrix, dtype=float).T.tocsr()
    return matrix, barcodes, gene_ids, gene_names, feature_types, [
        ('matrix', matrix_path), ('features', feature_path), ('barcodes', barcode_path)]


def _visium_positions_path(matrix_path, is_h5, positions_path):
    if positions_path is not None:
        selected = Path(positions_path).expanduser().resolve()
        _visium_reject_hd_path(selected)
        if not selected.is_file():
            raise ValueError('Visium positions file does not exist: ' + str(selected))
        return selected
    base = matrix_path.parent if is_h5 else matrix_path
    directories = [base / 'spatial', base.parent / 'spatial', base]
    for directory in directories:
        for name in ('tissue_positions.csv', 'tissue_positions_list.csv'):
            candidate = directory / name
            if candidate.is_file():
                return candidate
    if any((directory / 'tissue_positions.parquet').is_file() for directory in directories):
        raise ValueError('Visium HD tissue_positions.parquet is unsupported; classic Visium CSV is required')
    raise ValueError('Cannot locate Visium tissue_positions.csv or tissue_positions_list.csv; supply positions_path')


def _visium_read_positions(path):
    rows = _visium_text_rows(path)
    columns = ['barcode', 'in_tissue', 'array_row', 'array_col',
               'pxl_row_in_fullres', 'pxl_col_in_fullres']
    if rows[0][0].lower() == 'barcode':
        header = [name.lower() for name in rows.pop(0)]
        if len(set(header)) != len(header) or any(name not in header for name in columns):
            raise ValueError('Visium positions header must include: ' + ', '.join(columns))
        selected = [header.index(name) for name in columns]
        if any(len(row) != len(header) for row in rows):
            raise ValueError('Visium positions rows do not match the header')
        rows = [[row[index] for index in selected] for row in rows]
    elif any(len(row) != 6 for row in rows):
        raise ValueError('Legacy Visium positions must have six CSV columns')
    if not rows:
        raise ValueError('Visium positions table contains no positions')
    barcodes = _visium_strings([row[0] for row in rows], 'Positions barcodes')
    _visium_unique_barcodes(barcodes, 'positions table')
    try:
        numeric = np.asarray([row[1:] for row in rows], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('Visium positions contain nonnumeric coordinate values') from exc
    if not np.isfinite(numeric).all():
        raise ValueError('Visium positions must contain finite values')
    if np.any((numeric[:, 0] != 0) & (numeric[:, 0] != 1)):
        raise ValueError('Visium in_tissue must be 0 or 1')
    array = numeric[:, 1:3]
    if (np.any(array < 0) or np.any(array != np.floor(array))
            or np.any(array > np.iinfo(np.int32).max)):
        raise ValueError('Classic Visium array_row/array_col must be nonnegative integers')
    array = array.astype(np.int64)
    parity = (array[:, 0] + array[:, 1]) % 2
    if np.any(parity != parity[0]):
        raise ValueError('Positions violate classic Visium hexagonal array parity; HD arrays are unsupported')
    if len(np.unique(array, axis=0)) != len(array):
        raise ValueError('Duplicate Visium array coordinates')
    if len(np.unique(numeric[:, 3:5], axis=0)) != len(numeric):
        raise ValueError('Duplicate Visium full-resolution pixel coordinates')
    return barcodes, numeric[:, 0].astype(bool), array, numeric[:, [4, 3]]


def _visium_read_exposure(path, barcodes):
    rows = _visium_text_rows(path)
    header = [name.lower() for name in rows.pop(0)]
    if (len(set(header)) != len(header) or 'barcode' not in header
            or 'exposure' not in header):
        raise ValueError('Exposure CSV/TSV must have barcode and exposure column headers')
    if any(len(row) != len(header) for row in rows):
        raise ValueError('Exposure rows do not match the header')
    barcode_col, exposure_col = header.index('barcode'), header.index('exposure')
    keys = _visium_strings([row[barcode_col] for row in rows], 'Exposure barcodes')
    _visium_unique_barcodes(keys, 'exposure table', reject_hd=False)
    try:
        values = np.asarray([row[exposure_col] for row in rows], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('Exposure values must be numeric') from exc
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Exposure values must be finite and positive')
    lookup = dict(zip(keys, values))
    missing = [barcode for barcode in barcodes if barcode not in lookup]
    if missing:
        raise ValueError('Exposure table is missing required barcodes: ' + ', '.join(missing[:5]))
    return np.asarray([lookup[barcode] for barcode in barcodes], dtype=float)


def load_visium(input_path, positions_path=None, exposure_path=None):
    """Read classic Visium counts and express array coordinates in micrometers."""
    source = Path(input_path).expanduser().resolve()
    _visium_reject_hd_path(source)
    if source.is_dir():
        if (source / 'filtered_feature_bc_matrix.h5').is_file():
            matrix_path = source / 'filtered_feature_bc_matrix.h5'
        elif (source / 'filtered_feature_bc_matrix').is_dir():
            matrix_path = source / 'filtered_feature_bc_matrix'
        elif (source / 'matrix.mtx').is_file() or (source / 'matrix.mtx.gz').is_file():
            matrix_path = source
        else:
            if (source / 'binned_outputs').is_dir() or (source / 'spatial' / 'tissue_positions.parquet').is_file():
                raise ValueError('Visium HD outputs are unsupported; supply classic Visium outputs')
            raise ValueError('No filtered_feature_bc_matrix.h5 or Visium MEX matrix found in ' + str(source))
    elif source.is_file() and source.suffix.lower() in ('.h5', '.hdf5'):
        matrix_path = source
    else:
        raise ValueError('Visium input must be a Space Ranger outs directory, H5 file, or MEX directory')
    is_h5 = matrix_path.is_file()
    positions = _visium_positions_path(matrix_path, is_h5, positions_path)
    matrix, barcodes, gene_ids, gene_names, feature_types, files = (
        _visium_read_h5(matrix_path) if is_h5 else _visium_read_mex(matrix_path))
    _visium_unique_barcodes(barcodes, 'count matrix')
    matrix.sum_duplicates()
    _visium_count_values(matrix.data)
    gene_mask = np.asarray([kind == 'Gene Expression' for kind in feature_types], dtype=bool)
    if not gene_mask.any():
        raise ValueError('Visium matrix contains no Gene Expression features')
    position_barcodes, in_tissue, array, pixels = _visium_read_positions(positions)
    position_lookup = {barcode: index for index, barcode in enumerate(position_barcodes)}
    missing = [barcode for barcode in barcodes if barcode not in position_lookup]
    if missing:
        raise ValueError('Visium positions are missing matrix barcodes: ' + ', '.join(missing[:5]))
    position_ids = np.asarray([position_lookup[barcode] for barcode in barcodes], dtype=int)
    keep = in_tissue[position_ids]
    if not keep.any():
        raise ValueError('No matrix barcodes have in_tissue=1')
    kept_barcodes = [barcode for barcode, retained in zip(barcodes, keep) if retained]
    matrix = matrix[keep][:, gene_mask].tocsr()
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    if not np.isfinite(totals).all():
        raise ValueError('Visium Gene Expression row totals must be finite')
    if np.any(totals <= 0):
        invalid = [kept_barcodes[index] for index in np.flatnonzero(totals <= 0)[:5]]
        raise ValueError('Zero-UMI tissue spots must be handled explicitly: ' + ', '.join(invalid))
    array = array[position_ids[keep]]
    pixels = pixels[position_ids[keep]]
    coords = np.column_stack([50.0 * array[:, 1], 50.0 * np.sqrt(3.0) * array[:, 0]])
    files.append(('positions', positions))
    exposure = None
    if exposure_path is not None:
        exposure_file = Path(exposure_path).expanduser().resolve()
        if not exposure_file.is_file():
            raise ValueError('Exposure file does not exist: ' + str(exposure_file))
        exposure = _visium_read_exposure(exposure_file, kept_barcodes)
        files.append(('exposure', exposure_file))
    info = dict(
        format='10x_visium_h5' if is_h5 else '10x_visium_mex',
        files=[dict(role=role, path=str(path)) for role, path in files],
        barcodes=kept_barcodes,
        gene_ids=[value for value, retained in zip(gene_ids, gene_mask) if retained],
        gene_names=[value for value, retained in zip(gene_names, gene_mask) if retained],
        array_row=array[:, 0].tolist(), array_col=array[:, 1].tolist(),
        pixel_coords_fullres_xy=pixels.tolist(),
        coordinate_system='visium_array_um',
        coordinate_formula='x = 50 * array_col; y = 50 * sqrt(3) * array_row',
        spot_spacing_um=100.0,
        n_spots_before_tissue_filter=len(barcodes),
        n_spots_removed_outside_tissue=int((~keep).sum()),
    )
    return matrix, coords, exposure, info


def _load_npz_input(path):
    with np.load(path, allow_pickle=False) as data:
        missing = {'counts', 'coords'}.difference(data.files)
        if missing:
            raise ValueError('Missing NPZ arrays: ' + ', '.join(sorted(missing)))
        counts = np.array(data['counts'], copy=True)
        coords = np.array(data['coords'], copy=True)
        exposure = np.array(data['exposure'], copy=True) if 'exposure' in data.files else None
        if counts.ndim != 2 or coords.shape != (counts.shape[0], 2):
            raise ValueError('Expected counts[n,p] and coords[n,2] in matching row order')
        if exposure is not None and exposure.shape != (counts.shape[0],):
            raise ValueError('Expected exposure[n] in the counts row order')
        input_info = dict(format='npz', coordinate_system='input_um', files=[
            dict(role='npz', path=str(path))])
        for source, target, size in [('barcodes', 'barcodes', counts.shape[0]),
                                     ('gene_ids', 'gene_ids', counts.shape[1]),
                                     ('gene_names', 'gene_names', counts.shape[1]),
                                     ('genes', 'gene_names', counts.shape[1])]:
            if source in data.files and target not in input_info:
                values = np.asarray(data[source])
                if values.shape != (size,):
                    raise ValueError(source + ' must match the corresponding count-matrix dimension')
                input_info[target] = values.astype(str).tolist()
    return counts, coords, exposure, input_info


def main(argv=None):
    parser = argparse.ArgumentParser(description='GeneField v4.7.6: discover and confirm R/G/V triplets.')
    parser.add_argument('--input', type=Path,
                        help='Ordinary Visium Space Ranger outs directory, H5 file, MEX directory, or NPZ')
    parser.add_argument('--positions', type=Path,
                        help='Visium tissue_positions.csv or legacy headerless tissue_positions_list.csv')
    parser.add_argument('--exposure', type=Path,
                        help='Optional Visium CSV/TSV with barcode,exposure columns; default: total UMI per spot')
    parser.add_argument('--output', type=Path, help='Result .json or .json.gz')
    parser.add_argument('--overwrite', action='store_true', help='Allow replacement of the output file')
    args = parser.parse_args(argv)
    input_path = args.input.expanduser().resolve() if args.input is not None else _settings_path(INPUT_PATH)
    if (input_path.is_dir() and (input_path / 'data.npz').is_file()
            and not any((input_path / name).exists() for name in
                        ('filtered_feature_bc_matrix.h5', 'filtered_feature_bc_matrix',
                         'matrix.mtx', 'matrix.mtx.gz'))):
        input_path = input_path / 'data.npz'
    default_output_dir = input_path if input_path.is_dir() else input_path.parent
    output_path = (args.output.expanduser().resolve() if args.output is not None else
        _settings_path(OUTPUT_PATH) if OUTPUT_PATH is not None else default_output_dir / 'GeneField_result.json.gz')
    overwrite = bool(OVERWRITE or args.overwrite)
    if not input_path.exists():
        parser.error('Input does not exist: ' + str(input_path))
    if output_path.exists() and not overwrite:
        parser.error('Output already exists; choose another path or use --overwrite: ' + str(output_path))
    if output_path == input_path:
        parser.error('Input and output paths must differ')
    if not (output_path.name.endswith('.json') or output_path.name.endswith('.json.gz')):
        parser.error('Output must end in .json or .json.gz')
    try:
        if input_path.suffix.lower() == '.npz':
            if args.positions is not None or args.exposure is not None:
                raise ValueError('--positions and --exposure apply to Visium input; store NPZ exposure in the archive')
            counts, coords, exposure, input_info = _load_npz_input(input_path)
        else:
            counts, coords, exposure, input_info = load_visium(
                input_path, positions_path=args.positions, exposure_path=args.exposure)
        if any(output_path == Path(item['path']).resolve()
               or (output_path.exists() and output_path.samefile(item['path']))
               for item in input_info['files']):
            raise ValueError('Output must not replace an input file')
        trips, info = run(counts, coords, total=exposure)
    except (ValueError, TypeError, OSError, ImportError, KeyError) as exc:
        parser.error(str(exc))
    result = serializable(dict(trips=trips, info=info, metadata=dict(
        algorithm_version=__version__, revision=REVISION, algorithm_revision=REVISION,
        gene_group_discovery_method=GENE_GROUP_DISCOVERY_METHOD,
        total_key='exposure' if exposure is not None else None,
        total_kind=info['total_kind'], normalization_source=info['normalization_source'],
        input=input_info,
        entrypoint='GeneField.py', decision_rule=info['decision_rule'],
        q_test_scope=info['q_test_scope'],
        majority_triplet_FDR_control_claim=False,
        nonfinite_diagnostic_serialization='nonfinite diagnostic values are written as JSON null')))
    opener = gzip.open if output_path.name.endswith('.gz') else open
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with opener(output_path, 'wt' if overwrite else 'xt', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(output=str(output_path), n_candidates=len(trips),
        n_reports=sum(bool(t['significant']) for t in trips)), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
