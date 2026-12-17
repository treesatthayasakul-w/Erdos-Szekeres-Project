"""Erdős–Szekeres mini research project by Watcharapol (Part I) and Thanawat (Part II).

Search for configurations of 8 points with no three points collinear and no
five points forming a convex pentagon, the analysis of the configurations
found, and a joint conclusion, written up as a report on a web page.

Run:    streamlit run app.py --theme.base light
Needs:  streamlit, numpy, matplotlib, scikit-learn   (pandas comes with streamlit)
        thanawat_analysis.R in the same folder (shown in Part II)

The figures are drawn for a light page, which is why the command above asks
for the light theme.

Contents of this file
  A. Geometry      exact checks, order type, fast evaluation
  B. Search        random search, greedy search, genetic algorithm
  C. Experiments   the datasets and the comparison of the methods
  D. Analysis      geometric features, clustering, classification (Part II)
  E. Figures
  F. The report    Watcharapol, Thanawat, joint conclusion
"""
import ast
import csv
import inspect
import io
import math
import textwrap
import tokenize
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cmp_to_key
from html import escape
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, PercentFormatter
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ===========================================================================
# A. GEOMETRY
#
# Every configuration is 8 points with INTEGER coordinates in 0..GRID.
# Because the coordinates are integers, the orientation test below is exact:
# collinearity and convexity are decided without any floating-point tolerance.
#
# Two independent implementations are provided on purpose:
#   * an exact, easy-to-read reference (`verify`), based on convex hulls;
#   * a fast vectorised one (`evaluate`), based on point-in-triangle tests,
#     used inside the search loops.
# ===========================================================================

N_POINTS = 8
GRID = 1000        # coordinates are integers in 0..GRID
MIN_MARGIN = 0.02  # quality threshold, see `evaluate`


# ---------------------------------------------------------------------------
# Exact reference implementation (plain Python integers)
# ---------------------------------------------------------------------------

def orient(a, b, c):
    """> 0 if a -> b -> c turns left, < 0 if it turns right, 0 if collinear."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def as_int_points(points):
    return [(int(x), int(y)) for x, y in points]


def all_distinct(points):
    return len(set(points)) == len(points)


def collinear_triples(points):
    """All index triples (i, j, k) whose points lie on one line."""
    return [t for t in combinations(range(len(points)), 3)
            if orient(points[t[0]], points[t[1]], points[t[2]]) == 0]


def convex_hull(points):
    """Indices of the hull vertices, counter-clockwise (monotone chain).

    Points that lie on a hull edge are not reported as vertices.
    """
    idx = sorted(range(len(points)), key=lambda i: points[i])

    def half(seq):
        chain = []
        for i in seq:
            while len(chain) >= 2 and orient(points[chain[-2]], points[chain[-1]], points[i]) <= 0:
                chain.pop()
            chain.append(i)
        return chain

    lower, upper = half(idx), half(idx[::-1])
    return lower[:-1] + upper[:-1]


def in_convex_position(points):
    """True if every point is a vertex of the convex hull."""
    return len(convex_hull(points)) == len(points)


def convex_subsets(points, k):
    """All k-element index subsets that are in convex position."""
    return [s for s in combinations(range(len(points)), k)
            if in_convex_position([points[i] for i in s])]


def convex_layers(points):
    """Onion decomposition: list of hulls (index lists), outermost first."""
    remaining = list(range(len(points)))
    layers = []
    while remaining:
        if len(remaining) <= 2:
            layers.append(remaining)
            break
        hull = [remaining[i] for i in convex_hull([points[i] for i in remaining])]
        layers.append(hull)
        remaining = [i for i in remaining if i not in hull]
    return layers


def verify(points):
    """Exact check of the three conditions of the project.

    Returns a dict with one entry per condition and the overall verdict.
    """
    pts = as_int_points(points)
    distinct = all_distinct(pts)
    no_collinear = distinct and not collinear_triples(pts)
    pentagons = convex_subsets(pts, 5) if no_collinear else None
    return {
        "distinct": distinct,
        "no_three_collinear": no_collinear,
        "n_convex_pentagons": None if pentagons is None else len(pentagons),
        "valid": bool(no_collinear and not pentagons),
    }


# ---------------------------------------------------------------------------
# Order type: when are two configurations "the same structure"?
# ---------------------------------------------------------------------------

def order_type(points):
    """Canonical code of the order type of a configuration in general position.

    The order type records, for every triple of points, whether it turns left
    or right. It decides which subsets are in convex position, and it does not
    change under translation, rotation, scaling, or relabelling of the points.
    Mirror images are also given the same code here.

    Returns (code, order): `code` is a hex string, `order` is the canonical
    labelling of the points that produces it.
    """
    pts = as_int_points(points)
    n = len(pts)
    hull = convex_hull(pts)
    best = None
    for mirror in (1, -1):
        q = [(mirror * x, y) for x, y in pts]
        for p in hull:
            # p is a hull vertex, so all other points lie within an angle of
            # less than 180 degrees seen from p: "a is before b when p, a, b
            # turns left" is a strict total order.
            others = sorted((i for i in range(n) if i != p),
                            key=cmp_to_key(lambda a, b: -orient(q[p], q[a], q[b])))
            order = [p] + others
            bits = 0
            for i, j, k in combinations(order, 3):
                bits = (bits << 1) | (orient(q[i], q[j], q[k]) > 0)
            if best is None or bits < best[0]:
                best = (bits, order)
    return format(best[0], "014x"), best[1]


def shape_signature(points):
    """The 28 pairwise distances, sorted and divided by their mean.

    Unchanged by translation, rotation, reflection, scaling and relabelling:
    two configurations that differ only by such a transformation get the same
    signature. Used to reject near-copies of a configuration already stored.
    """
    P = np.asarray(points, dtype=float)
    i, j = np.triu_indices(len(P), k=1)
    distances = np.sort(np.hypot(P[i, 0] - P[j, 0], P[i, 1] - P[j, 1]))
    return distances / distances.mean()


# ---------------------------------------------------------------------------
# Fast vectorised evaluation (many configurations at once)
# ---------------------------------------------------------------------------

_TRI = np.array(list(combinations(range(N_POINTS), 3)))  # (56, 3)


def _pentagon_tables():
    """For each 5-subset: the 20 (triangle a,b,c ; other point d) pairs in it."""
    A, B, C, D = [], [], [], []
    for five in combinations(range(N_POINTS), 5):
        rows = [(a, b, c, d) for d in five
                for a, b, c in combinations([p for p in five if p != d], 3)]
        for store, col in zip((A, B, C, D), zip(*rows)):
            store.append(col)
    return (np.array(A), np.array(B), np.array(C), np.array(D))  # each (56, 20)


_A, _B, _C, _D = _pentagon_tables()


def evaluate(configs):
    """Evaluate a batch of configurations, shape (m, 8, 2), integer coordinates.

    Returns (n_pentagons, margin), each of length m.

    n_pentagons : number of 5-subsets in convex position. Five points are in
        convex position exactly when none of them lies inside a triangle
        formed by three of the others.
    margin : how far the configuration is from having three collinear points.
        For each triangle it is (height on the longest side) / (longest side);
        the margin is the minimum over the 56 triangles. It is 0 when three
        points are collinear or two points coincide, and it does not depend
        on position, rotation or scale.
    """
    P = np.asarray(configs, dtype=np.int64).reshape(-1, N_POINTS, 2)
    x, y = P[:, :, 0], P[:, :, 1]
    dx = x[:, None, :] - x[:, :, None]  # dx[m, i, j] = x_j - x_i
    dy = y[:, None, :] - y[:, :, None]
    # cross[m, i, j, k] = orient(p_i, p_j, p_k), exact in int64
    cross = dx[:, :, :, None] * dy[:, :, None, :] - dy[:, :, :, None] * dx[:, :, None, :]

    left = cross > 0
    s1, s2, s3 = left[:, _A, _B, _D], left[:, _B, _C, _D], left[:, _C, _A, _D]
    inside = (s1 == s2) & (s2 == s3)            # d inside triangle abc
    n_pentagons = (~inside.any(axis=2)).sum(axis=1)

    i, j, k = _TRI.T
    dist2 = dx ** 2 + dy ** 2
    longest2 = np.maximum(np.maximum(dist2[:, i, j], dist2[:, j, k]), dist2[:, i, k])
    margin = (np.abs(cross[:, i, j, k]) / np.maximum(longest2, 1)).min(axis=1)
    return n_pentagons, margin


def fitness(configs, min_margin=MIN_MARGIN):
    """Search objective, lower is better; 0 means a valid configuration.

    fitness = (number of convex pentagons) + (penalty in [0, 1] when the
    configuration is closer to collinearity than `min_margin`).

    The penalty rules out repeated points and collinear triples, so
    fitness == 0 always implies the three conditions of the project.

    min_margin = 0    : "basic" target, exactly the three conditions.
    min_margin = 0.02 : "robust" target, additionally no triangle is almost
                        flat. Such configurations keep their structure under
                        small coordinate changes and are readable in figures.
    """
    n_pentagons, margin = evaluate(configs)
    if min_margin > 0:
        penalty = np.clip(1.0 - margin / min_margin, 0.0, 1.0)
    else:
        penalty = (margin == 0).astype(float)
    return n_pentagons + penalty


# ===========================================================================
# B. SEARCH: three ways to look for 8 points with no convex pentagon
#
# All three use the same objective (`fitness`) and are compared by the same
# cost: the number of configurations evaluated until the first valid one.
#
#   random_search   baseline: draw independent random configurations.
#   greedy_search   baseline: move one point at a time, keep only
#                   improvements, restart when stuck.
#   genetic_search  proposed: a genetic algorithm (population, tournament
#                   selection, crossover, mutation, elitist survival).
#
# Default parameters of greedy_search and genetic_search were picked from a
# pilot sweep on separate random seeds (lowest mean cost on the robust target).
# ===========================================================================

@dataclass
class SearchResult:
    method: str
    success: bool
    evals: int                 # evaluations used (up to the first valid configuration)
    config: np.ndarray = None  # the valid configuration, shape (8, 2), if found
    trace: list = field(default_factory=list)  # (evaluation number, best fitness so far)
    snapshots: list = field(default_factory=list)  # the configuration at each entry of trace


class _Progress:
    """Remembers the best fitness seen and when each improvement happened."""

    def __init__(self):
        self.best = np.inf
        self.trace = []
        self.snapshots = []

    def update(self, evals, value, config):
        if value < self.best:
            self.best = float(value)
            self.trace.append((int(evals), float(value)))
            self.snapshots.append(np.array(config))


def _scan(progress, configs, batch_fitness, evals_before):
    """Record a batch evaluated in order; return index of first valid config or -1."""
    hits = np.flatnonzero(batch_fitness == 0)
    stop = hits[0] + 1 if hits.size else len(batch_fitness)
    for t in np.flatnonzero(batch_fitness[:stop] < progress.best):
        progress.update(evals_before + t + 1, batch_fitness[t], configs[t])
    return int(hits[0]) if hits.size else -1


def random_configs(rng, m):
    """m random configurations: 8 points uniform on the integer grid."""
    return rng.integers(0, GRID + 1, size=(m, N_POINTS, 2))


def _mutate_points(rng, configs, move, sigma):
    """Shift the points selected by `move` with a rounded Gaussian step."""
    step = np.rint(rng.normal(0.0, sigma, size=configs.shape)).astype(np.int64)
    return np.clip(configs + step * move[..., None], 0, GRID)


def pattern_configs(rng, m, p_341=0.63, ratio_341=(0.27, 0.55), ratio_44=(0.22, 0.46), jitter=0.30):
    """m random configurations built on the two layer patterns found in Part II.

    3-4-1: a triangle, a quadrilateral inside it, one point inside that.
    4-4  : a quadrilateral with a quadrilateral inside it.
    Each layer is drawn as points around a common centre at jittered angles.
    The share of 3-4-1 and the relative radii come from the valid dataset.
    """
    out = np.empty((m, N_POINTS, 2))
    centre = 500 + rng.uniform(-20, 20, size=(m, 1, 2))
    R = rng.uniform(380, 470, size=m)
    for n in range(m):
        if rng.random() < p_341:
            sizes, ratios = (3, 4, 1), (1.0, rng.uniform(*ratio_341), None)
        else:
            sizes, ratios = (4, 4), (1.0, rng.uniform(*ratio_44))
        pts = []
        for k, ratio in zip(sizes, ratios):
            if k == 1:
                radii = np.array([rng.uniform(0, 0.5) * ratios[1] * R[n]])
                angle = rng.uniform(0, 2 * np.pi, size=1)
            else:
                angle = rng.uniform(0, 2 * np.pi) + 2 * np.pi * (
                    np.arange(k) + rng.uniform(-jitter, jitter, size=k)) / k
                radii = ratio * R[n] * rng.uniform(0.8, 1.0, size=k)
            pts.append(np.column_stack([radii * np.cos(angle), radii * np.sin(angle)]))
        out[n] = np.vstack(pts)
    return np.clip(np.rint(out + centre), 0, GRID).astype(np.int64)


# ---------------------------------------------------------------------------
# Baseline 1: pure random search
# ---------------------------------------------------------------------------

def random_search(rng, budget, min_margin=MIN_MARGIN, batch=2000, sampler=random_configs):
    progress, evals = _Progress(), 0
    while evals < budget:
        configs = sampler(rng, min(batch, budget - evals))
        hit = _scan(progress, configs, fitness(configs, min_margin), evals)
        if hit >= 0:
            return SearchResult("random", True, evals + hit + 1, configs[hit], progress.trace, progress.snapshots)
        evals += len(configs)
    return SearchResult("random", False, evals, None, progress.trace, progress.snapshots)


# ---------------------------------------------------------------------------
# Baseline 2: simple greedy search (hill climbing with restarts)
# ---------------------------------------------------------------------------

def greedy_search(rng, budget, min_margin=MIN_MARGIN, sigma=200.0, patience=100,
                  sampler=random_configs):
    """Move one random point; accept the move only if fitness strictly improves.

    After `patience` rejected moves in a row the search is considered stuck
    and restarts from a new random configuration.
    """
    progress, evals = _Progress(), 0
    while evals < budget:
        current = sampler(rng, 1)[0]
        f_current = fitness(current, min_margin)[0]
        evals += 1
        progress.update(evals, f_current, current)
        rejected = 0
        while f_current > 0 and rejected < patience and evals < budget:
            move = np.zeros(N_POINTS, dtype=bool)
            move[rng.integers(N_POINTS)] = True
            candidate = _mutate_points(rng, current, move, sigma)
            f_candidate = fitness(candidate, min_margin)[0]
            evals += 1
            if f_candidate < f_current:
                current, f_current, rejected = candidate, f_candidate, 0
                progress.update(evals, f_current, current)
            else:
                rejected += 1
        if f_current == 0:
            return SearchResult("greedy", True, evals, current, progress.trace, progress.snapshots)
    return SearchResult("greedy", False, evals, None, progress.trace, progress.snapshots)


# ---------------------------------------------------------------------------
# Proposed: genetic algorithm
# ---------------------------------------------------------------------------

def genetic_search(rng, budget, min_margin=MIN_MARGIN, pop_size=10, offspring=10,
                   tournament=3, p_cross=0.7, p_mut=0.05, sigma=80.0, p_reset=0.02,
                   history=None, start=None, sampler=random_configs):
    """Genetic algorithm. One individual = one configuration (8 points).

    Each generation produces `offspring` children:
      1. selection : two parents per child, each the best of `tournament`
                     randomly chosen individuals;
      2. crossover : with probability `p_cross` the child takes every point
                     from one parent or the other at random (otherwise it is
                     a copy of the first parent);
      3. mutation  : one random point always moves by a Gaussian step, every
                     other point moves with probability `p_mut`, and a point
                     is replaced by a fresh random point with probability
                     `p_reset`;
      4. survival  : the best `pop_size` of parents and children together
                     form the next population (a child wins a tie against a
                     parent, so the population keeps moving on plateaus).

    `history`: pass an empty list to receive (population, fitness) after
    every generation, starting with the random initial population.
    `start`: optional configuration to start from. The first population is
    then this configuration and copies of it with one point moved.
    `sampler`: generator of the first population when `start` is not given.
    """
    progress = _Progress()
    if start is None:
        population = sampler(rng, pop_size)
    else:
        population = np.repeat(np.asarray(start, dtype=np.int64)[None], pop_size, axis=0)
        move = np.zeros((pop_size, N_POINTS), dtype=bool)
        move[np.arange(1, pop_size), rng.integers(N_POINTS, size=pop_size - 1)] = True
        population = _mutate_points(rng, population, move, sigma)
    fit = fitness(population, min_margin)
    hit = _scan(progress, population, fit, 0)
    if history is not None:
        history.append((population.copy(), fit.copy()))
    if hit >= 0:
        return SearchResult("ga", True, hit + 1, population[hit], progress.trace, progress.snapshots)
    evals = pop_size

    def select(m):
        entrants = rng.integers(len(population), size=(m, tournament))
        return entrants[np.arange(m), fit[entrants].argmin(axis=1)]

    while evals < budget:
        m = min(offspring, budget - evals)
        first, second = population[select(m)], population[select(m)]

        from_second = (rng.random((m, N_POINTS)) < 0.5) & (rng.random((m, 1)) < p_cross)
        children = np.where(from_second[:, :, None], second, first)

        move = rng.random((m, N_POINTS)) < p_mut
        move[np.arange(m), rng.integers(N_POINTS, size=m)] = True
        children = _mutate_points(rng, children, move, sigma)
        reset = rng.random((m, N_POINTS)) < p_reset
        children = np.where(reset[:, :, None], random_configs(rng, m), children)

        child_fit = fitness(children, min_margin)
        hit = _scan(progress, children, child_fit, evals)

        everyone = np.concatenate([children, population])
        everyone_fit = np.concatenate([child_fit, fit])
        survivors = np.argsort(everyone_fit, kind="stable")[:pop_size]
        population, fit = everyone[survivors], everyone_fit[survivors]
        if history is not None:
            history.append((population.copy(), fit.copy()))

        if hit >= 0:
            return SearchResult("ga", True, evals + hit + 1, children[hit], progress.trace, progress.snapshots)
        evals += m
    return SearchResult("ga", False, evals, None, progress.trace, progress.snapshots)


METHODS = {"random": random_search, "greedy": greedy_search, "ga": genetic_search}


# ===========================================================================
# C. EXPERIMENTS: the datasets and the comparison of the methods
#
# Every experiment draws its random numbers from a generator seeded with
# [seed, stage, ...], so the same seed always reproduces the same numbers.
# ===========================================================================

SEED = 1
BUDGET = 50_000     # evaluations allowed per search run
TARGETS = {"basic": 0.0, "robust": MIN_MARGIN}
TARGET_TITLE = {"basic": "Basic target: the three conditions",
                "robust": "Robust target: also no nearly flat triangle (margin at least 0.02)"}
MAX_PER_TYPE = 3    # stored configurations per order type
SHAPE_TOL = 0.05    # two stored configurations of one type differ by more than this
COORD_COLUMNS = [f"{axis}{i}" for i in range(1, N_POINTS + 1) for axis in "xy"]


def coordinates(config):
    return dict(zip(COORD_COLUMNS, (int(v) for v in np.asarray(config).ravel())))


def row_config(row):
    return np.array([row[c] for c in COORD_COLUMNS]).reshape(N_POINTS, 2)


def layer_sizes(config):
    """Sizes of the convex layers, outermost first, e.g. '4-3-1'."""
    return "-".join(str(len(layer)) for layer in convex_layers(as_int_points(config)))


def checked_candidate(config, source):
    """A valid configuration, relabelled canonically and checked exactly."""
    code, order = order_type(config)
    config = np.asarray(config)[order]
    assert verify(config)["valid"]
    return code, {"config": config, "source": source,
                  "margin": float(evaluate(config)[1][0]),
                  "signature": shape_signature(config)}


def survey_random(n, seed=SEED, batch=5000):
    """Number of convex pentagons in n random configurations."""
    rng = np.random.default_rng([seed, 0])
    counts = np.zeros(57, dtype=np.int64)   # pentagon counts, general position only
    n_valid = n_robust = done = 0
    while done < n:
        configs = random_configs(rng, min(batch, n - done))
        n_pent, margin = evaluate(configs)
        general = margin > 0
        counts += np.bincount(n_pent[general], minlength=57)
        n_valid += int(((n_pent == 0) & general).sum())
        n_robust += int(((n_pent == 0) & (margin >= MIN_MARGIN)).sum())
        done += len(configs)
    return {"n": n, "counts": counts, "n_valid": n_valid, "n_robust": n_robust,
            "mean_pentagons": float((counts * np.arange(57)).sum() / max(counts.sum(), 1))}


def collect_valid(runs, seed=SEED, progress=None):
    """Valid configurations from independent GA runs, grouped by order type.

    Returns {source name: {order type: [candidates]}}, one source per target.
    """
    sources = {}
    for t, (target, min_margin) in enumerate(TARGETS.items()):
        found = defaultdict(list)
        for run in range(runs):
            result = genetic_search(np.random.default_rng([seed, 2, t, run]), BUDGET,
                                    min_margin=min_margin)
            if result.success:
                code, item = checked_candidate(result.config, f"ga_{target}")
                found[code].append(item)
            if progress and (run + 1) % 20 == 0:
                progress((t * runs + run + 1) / (len(TARGETS) * runs))
        sources[f"ga_{target}"] = dict(found)
    return sources


def build_valid_dataset(sources):
    """Up to MAX_PER_TYPE configurations for every order type found.

    `sources` maps a source name to {order type: [candidates]}.
    Within one order type the candidates with the largest margin are kept,
    skipping near-copies (up to translation, rotation, reflection, scaling
    and relabelling) of a configuration already kept.
    Configurations of different order types can never be copies of each
    other, so no check is needed across types.
    """
    pooled = defaultdict(list)
    for found in sources.values():
        for code, items in found.items():
            pooled[code] += items
    ranking = sorted(pooled, key=lambda code: (-len(pooled[code]), code))

    configs, types = [], []
    for rank, code in enumerate(ranking, 1):
        chosen = []
        for item in sorted(pooled[code], key=lambda it: -it["margin"]):
            if len(chosen) == MAX_PER_TYPE:
                break
            if all(np.abs(item["signature"] - c["signature"]).max() >= SHAPE_TOL for c in chosen):
                chosen.append(item)
        type_id, layers = f"T{rank:02d}", layer_sizes(chosen[0]["config"])
        for item in chosen:
            configs.append({"config_id": f"V{len(configs) + 1:03d}", "type_id": type_id,
                            "order_type": code, "layers": layers,
                            "margin": round(item["margin"], 4),
                            "robust": int(item["margin"] >= MIN_MARGIN),
                            "found_by": item["source"], "n_convex_pentagons": 0,
                            **coordinates(item["config"])})
        types.append({"type_id": type_id, "order_type": code, "layers": layers,
                      **{f"hits_{name}": len(found.get(code, [])) for name, found in sources.items()},
                      "best_margin": round(max(it["margin"] for it in pooled[code]), 4),
                      "n_in_dataset": len(chosen)})
    return configs, types


def collect_random(n, seed=SEED):
    """Random configurations under the same margin rule, pentagons allowed."""
    rng = np.random.default_rng([seed, 3])
    kept = []
    while len(kept) < n:
        configs = random_configs(rng, 1000)
        n_pent, margin = evaluate(configs)
        for config, k, m in zip(configs, n_pent, margin):
            if m >= MIN_MARGIN and len(kept) < n:
                code, order = order_type(config)
                config = config[order]
                assert verify(config)["n_convex_pentagons"] == k
                kept.append({"config_id": f"R{len(kept) + 1:03d}", "order_type": code,
                             "layers": layer_sizes(config), "margin": round(float(m), 4),
                             "n_convex_pentagons": int(k), **coordinates(config)})
    return kept


def compare_methods(runs, seed=SEED, progress=None, sampler=random_configs, stage=1):
    """`runs` independent runs of every method on every target.

    `sampler` draws the starting configurations; `stage` selects the random seeds.

    Returns results[target][method] = list of SearchResult.
    """
    results = {target: {method: [] for method in METHODS} for target in TARGETS}
    steps, done = len(TARGETS) * len(METHODS) * runs, 0
    for t, (target, min_margin) in enumerate(TARGETS.items()):
        for m, (method, search) in enumerate(METHODS.items()):
            for run in range(runs):
                rng = np.random.default_rng([seed, stage, t, m, run])
                results[target][method].append(search(rng, BUDGET, min_margin=min_margin,
                                                      sampler=sampler))
                done += 1
                if progress and done % 5 == 0:
                    progress(done / steps)
    return results


def mann_whitney_p(x, y):
    """Two-sided Mann-Whitney U test: could two samples of costs come from the
    same distribution? Normal approximation with tie and continuity correction."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    _, inverse, counts = np.unique(np.concatenate([x, y]), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]   # tied values share a rank
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    variance = n1 * n2 / 12.0 * ((n + 1) - (counts ** 3 - counts).sum() / (n * (n - 1.0)))
    if variance <= 0:
        return 1.0
    z = max(abs(u - n1 * n2 / 2.0) - 0.5, 0.0) / math.sqrt(variance)
    return math.erfc(z / math.sqrt(2.0))


def summarise(outcomes):
    """One row per method for one target. `outcomes[method]` = list of SearchResult."""
    rows, capped = [], {}
    for method in METHODS:
        evals = np.array([r.evals for r in outcomes[method]])
        success = np.array([r.success for r in outcomes[method]])
        capped[method] = np.where(success, evals, BUDGET)   # a failed run costs the full budget
        to_success = np.where(success, evals, np.inf)
        codes = {order_type(r.config)[0] for r in outcomes[method] if r.success}
        rows.append({"method": method,
                     "success_rate": float(success.mean()),
                     "median_evals": float(np.median(to_success)),
                     "mean_evals_capped": float(capped[method].mean()),
                     "p90_evals": float(np.percentile(to_success, 90, method="higher")),
                     "distinct_order_types": len(codes),
                     "p_value_vs_ga": None})
    for row in rows:
        if row["method"] != "ga":
            row["p_value_vs_ga"] = mann_whitney_p(capped["ga"], capped[row["method"]])
    return rows


# ===========================================================================
# D. ANALYSIS (Part II): geometric features, clustering, classification
#
# Python version of thanawat_analysis.R, with the same features and methods.
# Coordinates are centred and divided by the mean pairwise distance, so no
# feature depends on position, rotation, scale or the order of the points.
# ===========================================================================

FEATURES = {"hull_size": "Points on the outer layer",
            "layer2_size": "Points on the second layer",
            "n_layers": "Number of convex layers",
            "n_quads": "Convex quadrilaterals",
            "hull_area": "Area of the convex hull",
            "dist_sd": "Spread of the distances",
            "dist_ratio": "Shortest / longest distance",
            "angle_sd": "Spread of the angles",
            "angle_min": "Smallest angle",
            "angle_max": "Largest angle",
            "inner_to_hull_ratio": "Inner / outer radius"}
LAYER_PATTERNS = ("3-4-1", "4-4")
N_CLUSTERS = 4
_OTHERS = np.array([[d for d in range(N_POINTS) if d not in t] for t in _TRI])


def n_quads(configs):
    """Number of convex quadrilaterals among the 70 groups of four points."""
    P = np.asarray(configs, dtype=np.int64).reshape(-1, N_POINTS, 2)
    x, y = P[:, :, 0], P[:, :, 1]
    dx = x[:, None, :] - x[:, :, None]
    dy = y[:, None, :] - y[:, :, None]
    left = (dx[:, :, :, None] * dy[:, :, None, :] - dy[:, :, :, None] * dx[:, :, None, :]) > 0
    a, b, c = (_TRI[:, k][:, None] for k in range(3))
    s1, s2, s3 = left[:, a, b, _OTHERS], left[:, b, c, _OTHERS], left[:, c, a, _OTHERS]
    return 70 - ((s1 == s2) & (s2 == s3)).sum(axis=(1, 2))


def extract_features(configs):
    """One row of geometric features per configuration."""
    P = np.asarray(configs, dtype=float).reshape(-1, N_POINTS, 2)
    P = P - P.mean(axis=1, keepdims=True)
    D = np.hypot(P[:, :, None, 0] - P[:, None, :, 0], P[:, :, None, 1] - P[:, None, :, 1])
    first, second = np.triu_indices(N_POINTS, k=1)
    distances = D[:, first, second]
    scale = distances.mean(axis=1, keepdims=True)
    distances = distances / scale
    i, j, k = _TRI.T
    a, b, c = D[:, j, k], D[:, i, k], D[:, i, j]
    A = np.degrees(np.arccos(np.clip((b ** 2 + c ** 2 - a ** 2) / (2 * b * c), -1, 1)))
    B = np.degrees(np.arccos(np.clip((a ** 2 + c ** 2 - b ** 2) / (2 * a * c), -1, 1)))
    angles = np.concatenate([A, B, 180 - A - B], axis=1)
    radius = np.hypot(P[:, :, 0], P[:, :, 1]) / scale
    rows = []
    for n, config in enumerate(np.asarray(configs).reshape(-1, N_POINTS, 2)):
        layers = convex_layers(as_int_points(config))
        hull = layers[0]
        inner = [p for p in range(N_POINTS) if p not in hull]
        x, y = (P[n, hull] / scale[n]).T
        rows.append({"hull_size": len(hull),
                     "layer2_size": len(layers[1]) if len(layers) > 1 else 0,
                     "n_layers": len(layers),
                     "hull_area": 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)),
                     "inner_to_hull_ratio": radius[n, inner].mean() / radius[n, hull].mean()
                     if inner else 0.0})
    table = pd.DataFrame(rows).assign(
        n_quads=n_quads(configs), dist_sd=distances.std(axis=1, ddof=1),
        dist_ratio=distances.min(axis=1) / distances.max(axis=1),
        angle_sd=angles.std(axis=1, ddof=1), angle_min=angles.min(axis=1),
        angle_max=angles.max(axis=1))
    return table[list(FEATURES)].astype(float)


def cluster_configurations(features):
    """Ward clustering and PCA of the standardised features.

    Returns (cluster number 1..N_CLUSTERS per row, PCA scores, explained shares).
    """
    varying = features.loc[:, features.std() > 0]
    Z = ((varying - varying.mean()) / varying.std()).to_numpy()
    raw = AgglomerativeClustering(N_CLUSTERS, linkage="ward").fit_predict(Z)
    number = {label: n for n, label in enumerate(dict.fromkeys(raw.tolist()), 1)}
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    sign = np.where(Vt[:, 0] > 0, -1.0, 1.0)     # same orientation as the R analysis
    sign[1] *= -1.0
    return (np.array([number[label] for label in raw.tolist()]),
            U * S * sign, S ** 2 / (S ** 2).sum())


def classify_configurations(without, containing):
    """Random forest: configurations without against those with a convex pentagon."""
    X = pd.concat([without, containing], ignore_index=True)
    y = np.array([0] * len(without) + [1] * len(containing))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y,
                                                        random_state=42)
    forest = RandomForestClassifier(500, random_state=42).fit(X_train, y_train)
    predicted = forest.predict(X_test)
    table = np.array([[int(((y_test == t) & (predicted == p)).sum()) for p in (0, 1)]
                      for t in (0, 1)])          # rows: actual, columns: predicted
    rule = (X["hull_size"] <= 4) & (X["layer2_size"] == 4)
    return {"confusion": table, "importance": dict(zip(X.columns, forest.feature_importances_)),
            "rule_correct": int((rule.to_numpy() == (y == 0)).sum()), "n": len(y)}


def analyse(configs, random_rows):
    """Everything shown in Part II, from the two datasets of Part I."""
    valid = extract_features([row_config(row) for row in configs])
    containing = extract_features([row_config(row) for row in random_rows
                                   if row["n_convex_pentagons"] > 0])
    clusters, scores, shares = cluster_configurations(valid)
    return {"valid": valid, "containing": containing, "clusters": clusters,
            "scores": scores, "shares": shares,
            "layers": np.array([row["layers"] for row in configs]),
            **classify_configurations(valid, containing)}


def pattern_check(n=100_000, seed=SEED):
    """The layer patterns 3-4-1 and 4-4 in plain random configurations.

    Both groups come from the same generator here, so a difference between
    them is not a difference between the search and the random dataset.
    """
    rng = np.random.default_rng([seed, 6])
    configs = random_configs(rng, n)
    parts = [evaluate(configs[k:k + 5000]) for k in range(0, n, 5000)]
    pentagons, margin = (np.concatenate(column) for column in zip(*parts))
    valid = configs[(pentagons == 0) & (margin > 0)]
    other = configs[(pentagons > 0) & (margin > 0)][:10_000]
    valid_layers = np.array([layer_sizes(c) for c in valid])
    other_layers = np.array([layer_sizes(c) for c in other])
    return {"n": n, "n_valid": len(valid),
            "valid_in_pattern": int(np.isin(valid_layers, LAYER_PATTERNS).sum()),
            "share_in_pattern": float(np.isin(other_layers, LAYER_PATTERNS).mean()),
            "quads": {pattern: (float(n_quads(valid[valid_layers == pattern]).mean()),
                                float(n_quads(other[other_layers == pattern]).mean()))
                      for pattern in LAYER_PATTERNS
                      if (valid_layers == pattern).any() and (other_layers == pattern).any()}}


# ===========================================================================
# E. FIGURES (matplotlib; every function returns a figure)
# ===========================================================================

SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRIDLINE, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# One fixed colour per method, used in every figure.
METHOD_ORDER = ["ga", "greedy", "random"]
METHOD_COLOR = {"ga": BLUE, "greedy": ORANGE, "random": AQUA}
METHOD_LABEL = {"ga": "Genetic algorithm", "greedy": "Greedy search", "random": "Random search"}

WIDTH = 7.2  # inches: figures are drawn for the width of the page column

_installed = {font.name for font in font_manager.fontManager.ttflist}
FONT = next((name for name in ("Segoe UI", "Helvetica Neue", "Arial") if name in _installed),
            "DejaVu Sans")

plt.rcParams.update({
    "font.family": FONT,
    "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "grid.color": GRIDLINE, "grid.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def square_frame(ax, pad=70):
    """Show the whole grid, with a thin border and no ticks."""
    ax.set_xlim(-pad, GRID + pad)
    ax.set_ylim(-pad, GRID + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(GRIDLINE)


def outline(ax, xy, corners, colour, alpha, linewidth):
    ring = xy[corners]
    ax.fill(ring[:, 0], ring[:, 1], facecolor=colour, alpha=alpha, edgecolor="none", zorder=1)
    ax.plot(*np.vstack([ring, ring[:1]]).T, color=colour, linewidth=linewidth, zorder=2)


def draw_config(ax, config, pentagon=None, size=42):
    """Draw one configuration with its convex layers (thin grey outlines).

    `pentagon`: optional 5 indices in convex position to highlight.
    """
    pts = as_int_points(config)
    xy = np.array(pts, dtype=float)
    for layer in convex_layers(pts):
        if len(layer) >= 2:
            loop = xy[layer + layer[:1]]
            ax.plot(loop[:, 0], loop[:, 1], color=AXIS, linewidth=1.0, zorder=1)
    if pentagon is not None:
        corners = [pentagon[i] for i in convex_hull([pts[i] for i in pentagon])]
        outline(ax, xy, corners, ORANGE, 0.18, 1.6)
    ax.scatter(xy[:, 0], xy[:, 1], s=size, color=BLUE, edgecolor=SURFACE,
               linewidth=1.3 if size > 20 else 0.7, zorder=3)
    ax.set_aspect("equal")
    ax.margins(0.12)
    ax.axis("off")


def fig_gallery(configs, labels, pentagons=None, columns=5):
    """Several configurations side by side, each scaled to fill its panel."""
    rows = -(-len(configs) // columns)
    fig, axes = plt.subplots(rows, columns, squeeze=False,
                             figsize=(WIDTH, rows * (WIDTH / columns + 0.28)))
    for ax in axes.flat:
        ax.axis("off")
    for n, (ax, config, label) in enumerate(zip(axes.flat, configs, labels)):
        draw_config(ax, config, None if pentagons is None else pentagons[n], size=140 / columns)
        ax.set_title(label, fontsize=8 if columns <= 5 else 7, color=INK_2,
                     fontweight="normal", loc="center", pad=3)
    fig.tight_layout(pad=0.4)
    return fig


def fig_points(points, five=None, lines=(), numbered=True, dim=True):
    """One configuration in the full grid.

    five  : a group of five points to outline in orange.
    lines : collinear triples to mark.
    dim   : draw the points outside `five` in grey.
    """
    points = as_int_points(points)
    xy = np.array(points, dtype=float)
    everyone = list(range(len(points)))
    chosen = everyone if five is None or not dim else list(five)
    rest = [i for i in everyone if i not in chosen]
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    if five is not None:
        corners = [five[i] for i in convex_hull([points[i] for i in five])]
        outline(ax, xy, corners, ORANGE, 0.18, 2.0)
    for triple in lines:
        ends = sorted(triple, key=lambda i: points[i])
        ax.plot(xy[[ends[0], ends[-1]], 0], xy[[ends[0], ends[-1]], 1],
                color=ORANGE, linewidth=2.0, zorder=2)
    ax.scatter(xy[rest, 0], xy[rest, 1], s=34, color=AXIS, edgecolor=SURFACE,
               linewidth=1.3, zorder=3)
    ax.scatter(xy[chosen, 0], xy[chosen, 1], s=38, color=BLUE, edgecolor=SURFACE,
               linewidth=1.3, zorder=4)
    if numbered:
        centre = xy.mean(axis=0)
        for i in everyone:
            away = xy[i] - centre
            away = away / (np.hypot(*away) or 1.0) * 85
            ax.text(*(xy[i] + away), str(i + 1), ha="center", va="center", fontsize=8.5,
                    fontweight="semibold" if i in chosen else "normal",
                    color=INK if i in chosen else MUTED, zorder=5)
    square_frame(ax, 130)
    return fig


def split_group(points, five):
    """(corners in hull order, points inside) for five of the points."""
    corners = [five[i] for i in convex_hull([points[i] for i in five])]
    return corners, [i for i in five if i not in corners]


def fig_group_grid(points, groups, columns=8):
    """Small pictures of groups of five points: orange outline if the five
    form a convex pentagon, grey with a ring around each inside point if not."""
    points = as_int_points(points)
    xy = np.array(points, dtype=float)
    rows = -(-len(groups) // columns)
    fig, axes = plt.subplots(rows, columns, squeeze=False,
                             figsize=(WIDTH, rows * (WIDTH / columns + 0.16)))
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    for ax, five in zip(axes.flat, groups):
        corners, inside = split_group(points, five)
        outline(ax, xy, corners, *((MUTED, 0.10) if inside else (ORANGE, 0.18)), 0.9)
        rest = [i for i in range(len(points)) if i not in five]
        ax.scatter(xy[rest, 0], xy[rest, 1], s=5, color=AXIS, linewidth=0, zorder=3)
        ax.scatter(xy[list(five), 0], xy[list(five), 1], s=7, color=BLUE, linewidth=0, zorder=4)
        if inside:
            ax.scatter(xy[inside, 0], xy[inside, 1], s=30, facecolor="none", edgecolor=INK,
                       linewidth=0.7, zorder=5)
        square_frame(ax, 120)
        ax.set_title(" ".join(str(i + 1) for i in five), fontsize=6.5, color=INK_2,
                     fontweight="normal", loc="left", pad=2)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.6)
    return fig


def fig_histogram(counts, title, note):
    """counts[k] = number of configurations with k convex pentagons."""
    share = counts / counts.sum()
    last = int(np.flatnonzero(counts)[-1])
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    ax.bar(np.arange(last + 1), share[:last + 1], width=0.72, color=BLUE)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.set_xlim(-1, last + 1)
    ax.set_title(title, pad=24)
    ax.text(0, 1.025, note, transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")
    ax.set_xlabel("Number of convex pentagons (out of 56 groups of five points)")
    ax.set_ylabel("Share of configurations")
    fig.tight_layout()
    return fig


def fig_trace(result):
    """Best fitness of one search run against the evaluations used."""
    steps = [step for step, _ in result.trace] + [result.evals]
    values = [value for _, value in result.trace]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.step(steps, values + values[-1:], where="post", color=BLUE, linewidth=2)
    ax.set_xlim(0, max(result.evals, 10) * 1.03)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.set_title("Best fitness during the run")
    ax.set_xlabel("Configurations evaluated")
    ax.set_ylabel("Best fitness so far")
    fig.tight_layout()
    return fig


def fig_success_curve(outcomes, title):
    """Share of runs that have found a valid configuration, by evaluations used."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.7))
    for method in METHOD_ORDER:
        runs = outcomes[method]
        found = np.sort([r.evals for r in runs if r.success])
        share = np.arange(1, len(found) + 1) / len(runs)
        median = np.median([r.evals if r.success else np.inf for r in runs])
        median_text = f"{median:,.0f}" if np.isfinite(median) else f"over {BUDGET:,}"
        ax.step(np.concatenate([found[:1], found, [BUDGET]]),
                np.concatenate([[0], share, share[-1:]]),
                where="post", color=METHOD_COLOR[method], linewidth=2,
                label=f"{METHOD_LABEL[method]} (median {median_text})")
    ax.set_xscale("log")
    ax.set_xlim(1, BUDGET)
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.set_title(title)
    ax.set_xlabel("Configurations evaluated (log scale)")
    ax.set_ylabel("Runs that have found\na valid configuration")
    ax.legend(loc="upper left", fontsize=9, handlelength=1.4, labelcolor=INK_2)
    fig.tight_layout()
    return fig


def best_so_far(result, grid):
    """Best fitness seen by a run at each evaluation count in `grid`."""
    steps = np.array([e for e, _ in result.trace])
    values = np.array([v for _, v in result.trace])
    position = np.searchsorted(steps, grid, side="right") - 1
    return np.where(position >= 0, values[np.maximum(position, 0)], np.nan)


def fig_convergence(outcomes, title):
    """Median best-so-far fitness of each method against evaluations used."""
    grid = np.unique(np.round(np.logspace(0, np.log10(BUDGET), 300)).astype(int))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.7))
    for method in METHOD_ORDER:
        curves = np.array([best_so_far(r, grid) for r in outcomes[method]])
        ax.plot(grid, np.median(curves, axis=0), color=METHOD_COLOR[method],
                linewidth=2, label=METHOD_LABEL[method])
    ax.set_xscale("log")
    ax.set_xlim(1, BUDGET)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.set_title(title)
    ax.set_xlabel("Configurations evaluated (log scale)")
    ax.set_ylabel("Best fitness so far,\nmedian of the runs")
    ax.legend(loc="upper right", fontsize=9, handlelength=1.4, labelcolor=INK_2)
    fig.tight_layout()
    return fig


CLUSTER_COLOR = {1: "#2a78d6", 2: "#eb6834", 3: "#12365f", 4: "#f0b429"}
PATTERN_MARKER = {"4-4": "s", "3-4-1": "^"}


def fig_clusters(analysis):
    """The configurations on the first two principal components."""
    fig, ax = plt.subplots(figsize=(WIDTH, 4.2))
    clusters, layers, scores = analysis["clusters"], analysis["layers"], analysis["scores"]
    for cluster in range(1, N_CLUSTERS + 1):
        for pattern in dict.fromkeys(layers[clusters == cluster]):
            member = (clusters == cluster) & (layers == pattern)
            ax.scatter(scores[member, 0], scores[member, 1], s=42,
                       marker=PATTERN_MARKER.get(pattern, "o"), color=CLUSTER_COLOR[cluster],
                       edgecolor=SURFACE, linewidth=0.8,
                       label=f"Cluster {cluster}, layers {pattern} ({member.sum()})")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_title("Valid configurations by geometric features")
    ax.set_xlabel(f"First principal component ({analysis['shares'][0]:.1%} of the variation)")
    ax.set_ylabel(f"Second principal component ({analysis['shares'][1]:.1%})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, fontsize=9,
              labelcolor=INK_2)
    fig.tight_layout()
    return fig


def fig_importance(importance):
    names = sorted(importance, key=importance.get)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.8))
    ax.barh([FEATURES[name] for name in names], [importance[name] for name in names],
            height=0.68, color=BLUE)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, labelcolor=INK_2)
    ax.set_title("Importance of each feature in the random forest")
    ax.set_xlabel("Share of the total importance")
    fig.tight_layout()
    return fig


def fig_quads(valid, containing):
    """Convex quadrilaterals in the two groups."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    low = int(min(valid.min(), containing.min()))
    bins = np.arange(low - 0.5, max(valid.max(), containing.max()) + 1.5, 2)
    for values, colour, label in ((valid, BLUE, "No convex pentagon"),
                                  (containing, ORANGE, "With convex pentagons")):
        ax.hist(values, bins=bins, weights=np.full(len(values), 1 / len(values)), color=colour,
                alpha=0.75, rwidth=0.9, label=label)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.set_title("Convex quadrilaterals with and without a convex pentagon")
    ax.set_xlabel("Number of convex quadrilaterals (out of 70 groups of four points)")
    ax.set_ylabel("Share of the group")
    ax.legend(loc="upper right", fontsize=9, labelcolor=INK_2)
    fig.tight_layout()
    return fig


LAYER_COLOR = (BLUE, AQUA, ORANGE)


def fig_layers(configs, labels):
    """Configurations with every convex layer filled in its own colour."""
    fig, axes = plt.subplots(1, len(configs), squeeze=False,
                             figsize=(WIDTH, WIDTH / len(configs) + 0.3))
    for ax, config, label in zip(axes.flat, configs, labels):
        points = as_int_points(config)
        xy = np.array(points, dtype=float)
        for layer, colour in zip(convex_layers(points), LAYER_COLOR):
            if len(layer) >= 3:
                outline(ax, xy, layer, colour, 0.15, 1.8)
            ax.scatter(xy[layer, 0], xy[layer, 1], s=46, color=colour, edgecolor=SURFACE,
                       linewidth=1.2, zorder=3)
        middle, half = (xy.max(axis=0) + xy.min(axis=0)) / 2, 0.56 * np.ptp(xy, axis=0).max()
        ax.set_xlim(middle[0] - half, middle[0] + half)
        ax.set_ylim(middle[1] - half, middle[1] + half)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(label, fontsize=9, color=INK_2, fontweight="normal", loc="center")
    fig.tight_layout(pad=0.5)
    return fig


def fig_guided(before, after):
    """Median evaluations per method, uniform start against pattern start."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5))
    for ax, target in zip(axes, TARGETS):
        for row, method in enumerate(reversed(METHOD_ORDER)):
            a, b = before[target][method], after[target][method]
            ax.plot([a, b], [row, row], color=AXIS, linewidth=2, zorder=1)
            ax.scatter([a], [row], s=60, color=MUTED, zorder=2,
                       label="Uniform start" if row == 0 else None)
            ax.scatter([b], [row], s=60, color=BLUE, zorder=2,
                       label="Pattern start" if row == 0 else None)
            for value, other, colour in ((a, b, INK_2), (b, a, BLUE)):
                side = 1 if value > other or (value == other and colour == INK_2) else -1
                ax.annotate(f"{value:,.0f}", (value, row), xytext=(8 * side, 0),
                            textcoords="offset points", ha="left" if side > 0 else "right",
                            va="center", fontsize=9, color=colour)
        ax.set_xscale("log")
        ax.set_xlim(3, 400_000)
        ax.set_xticks([10, 100, 1000, 10_000, 100_000], ["10", "100", "1,000", "10,000", "100,000"])
        ax.minorticks_off()
        ax.set_yticks(range(3), [METHOD_LABEL[m] for m in reversed(METHOD_ORDER)]
                      if target == "basic" else [""] * 3)
        ax.tick_params(axis="y", length=0, labelcolor=INK_2)
        ax.set_ylim(-0.5, 2.6)
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
        ax.set_title({"basic": "Basic target", "robust": "Robust target"}[target])
        ax.set_xlabel("Median evaluations (log scale)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, names, loc="lower center", ncols=2, fontsize=9, labelcolor=INK_2)
    return fig


# ===========================================================================
# F. THE REPORT: one section per author and a joint conclusion
# ===========================================================================

SECTIONS = {
    "watcharapol": ("Watcharapol", "AI-based construction of point configurations",
                    ("source-code", "valid-configurations", "visualizations", "comparison")),
    "thanawat": ("Thanawat", "Data science and pattern recognition",
                 ("analysis-code", "clustering", "patterns", "interpretation")),
    "conclusion": ("Conclusion", "Joint analysis by Watcharapol and Thanawat",
                   ("guided-search", "discussion")),
}
PARTS = {
    "source-code": "1. Python source code",
    "valid-configurations": "2. Collection of valid eight-point configurations",
    "visualizations": "3. Visualizations of selected configurations",
    "comparison": "4. Comparison of the search algorithms",
    "analysis-code": "1. Feature extraction and data analysis code",
    "clustering": "2. Clustering and pattern recognition results",
    "patterns": "3. Visualizations of geometric patterns",
    "interpretation": "4. Interpretation of the observed structures",
    "guided-search": "1. Search guided by the patterns",
    "discussion": "2. Discussion",
}

MENU_STYLE = """<style>
a.menu-bar {
    display: block; margin: 0 0 0.5rem 0; padding: 0.5rem 0.75rem;
    background: #ffffff; border: 1px solid #ffffff; border-radius: 0.5rem;
    color: #31333f !important; text-decoration: none !important;
    font-size: 0.875rem; line-height: 1.4;
}
a.menu-person { font-weight: 600; background: #e6effa; border-color: #e6effa; margin-top: 1rem; }
a.menu-bar:hover { border-color: #2a78d6; color: #2a78d6 !important; }
</style>"""

CODE_BOX = ("background: #f6f6f4; color: #0b0b0b; border-radius: 0.5rem; "
            "padding: 0.9rem 1rem; margin: 0 0 1rem 0; max-height: 26rem; overflow: auto; "
            "white-space: pre; font: 0.8rem/1.5 Menlo, Consolas, 'Courier New', monospace;")

CODE_TABS = {
    "Random generator": ("random_configs",),
    "Genetic algorithm": ("fitness", "genetic_search"),
    "Verification": ("orient", "convex_hull", "verify", "evaluate"),
    "Random and greedy search": ("random_search", "greedy_search"),
    "Pattern start": ("pattern_configs",),
    "Datasets": ("order_type", "shape_signature", "build_valid_dataset", "collect_random"),
}

GROUP_KINDS = ((0, "Convex pentagons: all five points are corners"),
               (1, "Not convex: one point inside the other four"),
               (2, "Not convex: two points inside the triangle of the other three"))

cached_survey = st.cache_data(show_spinner=False)(survey_random)
cached_random_dataset = st.cache_data(show_spinner=False)(collect_random)

# A block marked with @fragment is run again on its own when one of its
# controls is used, so the rest of the report does not have to be redrawn.
fragment = getattr(st, "fragment", lambda function: function)


@st.cache_resource
def memory():
    """Results of the long experiments, kept for as long as the server runs."""
    return {}


def remembered(key, compute, message):
    """Result of a long computation: computed once, with a progress bar."""
    store = memory()
    if key not in store:
        bar = st.progress(0.0, text=message)
        store[key] = compute(lambda done: bar.progress(done, text=message))
        bar.empty()
    return store[key]


def collection(runs, seed):
    """(valid configurations found, dataset rows, order type rows) from GA runs."""
    def collect(progress):
        sources = collect_valid(runs, seed, progress=progress)
        n_found = sum(len(items) for found in sources.values() for items in found.values())
        return (n_found,) + build_valid_dataset(sources)

    return remembered(("collection", runs, seed), collect, "Running the genetic algorithm...")


def section(anchor):
    name, topic, _ = SECTIONS[anchor]
    st.divider()
    st.title(name, anchor=anchor)
    st.markdown(f"**{topic}**")


def heading(anchor):
    st.header(PARTS[anchor], anchor=anchor)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def without_comments(source):
    """Source code with every comment and docstring removed."""
    source = textwrap.dedent(source)
    lines = source.splitlines()
    drop = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
                    and isinstance(first.value.value, str):
                drop.update(range(first.lineno - 1, first.end_lineno))
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            row, column = token.start
            lines[row - 1] = lines[row - 1][:column].rstrip()
            if not lines[row - 1]:
                drop.add(row - 1)
    kept = [line for i, line in enumerate(lines) if i not in drop]
    text = "\n".join(kept)
    while "\n\n\n\n" in text:
        text = text.replace("\n\n\n\n", "\n\n\n")
    return text.strip() + "\n"


def show_code(source):
    if hasattr(st, "html"):
        st.html(f'<pre style="{CODE_BOX}">{escape(source)}</pre>')
    else:
        st.text(source)


def csv_bytes(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def pentagon_label(count):
    if count is None:
        return "three points in line"
    if count == 0:
        return "no convex pentagon"
    return "1 convex pentagon" if count == 1 else f"{count} convex pentagons"


def first_pentagon(config):
    found = convex_subsets(as_int_points(config), 5)
    return found[0] if found else None


# --------------------------------------------------------------------------
# 1. Python source code
# --------------------------------------------------------------------------

def part_source_code(seed):
    heading("source-code")
    for tab, names in zip(st.tabs(list(CODE_TABS)), CODE_TABS.values()):
        with tab:
            show_code("\n\n".join(without_comments(inspect.getsource(globals()[name]))
                                  for name in names))
    with open(inspect.getsourcefile(part_source_code), encoding="utf-8") as source:
        st.download_button("Download the whole file (app.py)", without_comments(source.read()),
                           "app.py", "text/x-python")


# --------------------------------------------------------------------------
# 2. Collection of valid eight-point configurations
# --------------------------------------------------------------------------

SHORT_COLUMNS = ["config_id", "type_id", "layers", "margin", "robust", "found_by"]


def part_collection(seed):
    heading("valid-configurations")
    runs = st.select_slider("Runs of the genetic algorithm for each target",
                            options=[100, 200, 500, 1000, 2000], value=500,
                            key="collection_runs")
    n_found, configs, types = collection(runs, seed)
    first, second, third = st.columns(3)
    first.metric("Valid configurations found", f"{n_found:,}")
    second.metric("Different order types", len(types))
    third.metric("Kept in the dataset", len(configs))
    st.caption(f"Kept: at most {MAX_PER_TYPE} clearly different configurations per order type, "
               "each checked exactly. Coordinates are in the CSV file.")
    st.dataframe(pd.DataFrame(configs)[SHORT_COLUMNS], hide_index=True, height=250)
    left, right = st.columns(2)
    left.download_button("Download valid_configs.csv", csv_bytes(configs),
                         "valid_configs.csv", "text/csv")
    right.download_button("Download order_types.csv", csv_bytes(types),
                          "order_types.csv", "text/csv")

    st.subheader("Random comparison dataset")
    n = st.select_slider("Number of random configurations", options=[100, 200, 500, 1000],
                         value=200, key="random_size")
    rows = cached_random_dataset(n, seed)
    counts = np.array([row["n_convex_pentagons"] for row in rows])
    first, second = st.columns(2)
    first.metric("With no convex pentagon", f"{int((counts == 0).sum())} of {n}")
    second.metric("Average number of convex pentagons", f"{counts.mean():.1f}")
    st.download_button("Download random_configs.csv", csv_bytes(rows),
                       "random_configs.csv", "text/csv")
    survey_size = 200_000
    with st.spinner("Counting convex pentagons..."):
        survey = cached_survey(survey_size, seed)
    show(fig_histogram(survey["counts"],
                       f"Convex pentagons in {survey_size:,} random configurations",
                       f"{survey['n_valid']:,} have none: "
                       f"1 in {survey_size / max(survey['n_valid'], 1):,.0f}"))


# --------------------------------------------------------------------------
# 3. Visualizations of selected configurations
# --------------------------------------------------------------------------

TARGET_NAME = {"basic": "Basic target", "robust": "Robust target (margin at least 0.02)"}
DATASETS = {"random": "Random configurations", "valid": "Valid configurations"}


def part_visualizations(seed):
    heading("visualizations")
    _, configs, _ = collection(st.session_state.get("collection_runs", 500), seed)

    st.subheader("One valid configuration of every order type")
    firsts = {}
    for row in configs:
        firsts.setdefault(row["type_id"], row)
    show(fig_gallery([row_config(row) for row in firsts.values()],
                     [f"{row['type_id']}  ({row['layers']})" for row in firsts.values()],
                     columns=8))

    st.subheader("Individual configurations")
    random_rows = cached_random_dataset(st.session_state.get("random_size", 200), seed)
    explore(random_rows, configs, seed)


def show_checks(points):
    """The three conditions of the project, checked exactly."""
    report = verify(points)
    lines = collinear_triples(points) if report["distinct"] else []
    pentagons = report["n_convex_pentagons"]
    checks = [("Eight distinct points", "pass" if report["distinct"] else "fail"),
              ("No three points collinear",
               "not checked" if not report["distinct"] else
               "fail" if lines else "pass"),
              ("No convex pentagon",
               "not checked" if pentagons is None else
               f"fail ({pentagons} of 56)" if pentagons else "pass")]
    for label, outcome in checks:
        st.markdown(f"**{label}:** {outcome}")
    if report["valid"]:
        st.success("Valid configuration")
    else:
        st.error("Not valid")
    return lines


def show_all_groups(points):
    groups = list(combinations(range(N_POINTS), 5))
    for inside, label in GROUP_KINDS:
        members = [five for five in groups if len(split_group(points, five)[1]) == inside]
        st.markdown(f"**{label} ({len(members)})**")
        if members:
            show(fig_group_grid(points, members))


def show_ga_from(points, number, seed):
    """A GA run whose first population is `points` and copies of it with one point moved."""
    history = []
    result = genetic_search(np.random.default_rng([seed, 13, number]), BUDGET,
                            history=history, start=points)
    if not result.success:
        st.warning(f"No valid configuration was found within {BUDGET:,} evaluations.")
        return
    st.success(f"Valid configuration after {result.evals:,} evaluations "
               f"({len(history) - 1} generations).")
    before, after = st.columns(2)
    with before:
        show(fig_points(points, five=first_pentagon(points), numbered=False, dim=False))
        st.caption("Start")
    with after:
        show(fig_points(result.config, numbered=False))
        st.caption("Result")
    if ga_player is not None:
        st.markdown("**Best configuration of each generation**")
        ga_player(data={"key": f"{number}-{seed}-{result.evals}", "frames": ga_frames(history)},
                  key="ga_player")
    show(fig_trace(result))


def ga_frames(history):
    """Best configuration of every generation in which it changed, with its convex pentagons."""
    frames, last = [], None
    for generation, (population, fit) in enumerate(history):
        best = as_int_points(population[int(np.argmin(fit))])
        if best == last:
            continue
        last = best
        pentagons = [[list(best[i]) for i in split_group(best, five)[0]]
                     for five in convex_subsets(best, 5)]
        flat = flattest_triangle(best)
        frames.append({"generation": generation, "points": [list(p) for p in best],
                       "pentagons": pentagons,
                       "flat": [list(best[i]) for i in flat] if flat else []})
    return frames


def flattest_triangle(points, limit=MIN_MARGIN):
    """The three points closest to a line, if closer than `limit`, else None."""
    def flatness(triple):
        a, b, c = (points[i] for i in triple)
        longest = max((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for p, q in ((a, b), (b, c), (a, c)))
        return abs(orient(a, b, c)) / max(longest, 1)
    triple = min(combinations(range(len(points)), 3), key=flatness)
    return triple if flatness(triple) < limit else None


PLAYER_CSS = """
.player { max-width: 440px; margin: 0 auto; }
.player svg { width: 100%; height: auto; display: block; background: #fcfcfb;
              border: 1px solid #e1e0d9; border-radius: 8px; }
.player polygon { fill: rgba(235, 104, 52, 0.08); stroke: #eb6834; stroke-width: 3; }
.player polygon.flat { fill: none; stroke: #52514e; stroke-width: 4; stroke-dasharray: 14 10; }
.player circle { fill: #2a78d6; stroke: #fcfcfb; stroke-width: 6;
                 transition: cx 0.45s ease, cy 0.45s ease; }
.player .bar { display: flex; gap: 12px; align-items: center; margin-top: 8px; }
.player input { flex: 1; }
.player button { border: 1px solid #c3c2b7; background: #ffffff; border-radius: 6px;
                 padding: 4px 14px; cursor: pointer; font: inherit; }
.player .label { font-size: 0.9rem; color: #31333f; margin-top: 4px; text-align: center; }
"""
PLAYER_JS = """
export default function(component) {
    const { data, parentElement } = component;
    let root = parentElement.querySelector('.player');
    if (!root) {
        root = document.createElement('div');
        root.className = 'player';
        parentElement.appendChild(root);
    }
    if (root.dataset.key === data.key) return;
    root.dataset.key = data.key;
    if (root.timer) clearInterval(root.timer);
    root.timer = null;
    const frames = data.frames, last = frames.length - 1;
    root.innerHTML = `<svg viewBox="-60 -60 1120 1120"><g class="pent"></g><g class="dots"></g></svg>
        <div class="bar"><button>Play</button>
        <input type="range" min="0" max="${last}" value="0"></div>
        <div class="label"></div>`;
    const ns = 'http://www.w3.org/2000/svg';
    const pent = root.querySelector('.pent'), dots = root.querySelector('.dots');
    const button = root.querySelector('button'), slider = root.querySelector('input');
    const label = root.querySelector('.label');
    const circles = frames[0].points.map(() => {
        const c = document.createElementNS(ns, 'circle');
        c.setAttribute('r', 22);
        dots.appendChild(c);
        return c;
    });
    let at = 0;
    function draw(i) {
        at = i;
        const f = frames[i];
        f.points.forEach(([x, y], k) => {
            circles[k].setAttribute('cx', x);
            circles[k].setAttribute('cy', 1000 - y);
        });
        pent.innerHTML = f.pentagons.map(p =>
            `<polygon points="${p.map(([x, y]) => x + ',' + (1000 - y)).join(' ')}"/>`).join('') +
            (f.flat.length ? `<polygon class="flat" points="${
                f.flat.map(([x, y]) => x + ',' + (1000 - y)).join(' ')}"/>` : '');
        slider.value = i;
        const n = f.pentagons.length;
        label.textContent = `Generation ${f.generation}: ` +
            (n === 0 ? 'no convex pentagon' : n === 1 ? '1 convex pentagon' : `${n} convex pentagons`) +
            (f.flat.length ? ', three points almost in a line (dashed)' : n === 0 ? ', valid' : '');
    }
    function stop() {
        clearInterval(root.timer);
        root.timer = null;
        button.textContent = 'Play';
    }
    button.onclick = () => {
        if (root.timer) { stop(); return; }
        if (at >= last) draw(0);
        button.textContent = 'Pause';
        root.timer = setInterval(() => {
            draw(at + 1);
            if (at >= last) stop();
        }, 700);
    };
    slider.oninput = () => { stop(); draw(+slider.value); };
    draw(0);
}
"""
ga_player = (st.components.v2.component("ga_player", css=PLAYER_CSS, js=PLAYER_JS)
             if hasattr(getattr(st, "components", None), "v2") else None)


def show_configuration(row, seed):
    points = as_int_points(row_config(row))
    picture, checks = st.columns(2)
    with checks:
        st.markdown(f"#### {row['config_id']}")
        lines = show_checks(points)
        pentagons = convex_subsets(points, 5) if not lines and verify(points)["distinct"] else []
        highlighted = None
        if pentagons:
            highlighted = st.selectbox(f"Convex pentagon to show ({len(pentagons)})",
                                       [None] + pentagons, key=f"five_{row['config_id']}",
                                       format_func=lambda five: "None" if five is None else
                                       "Points " + " ".join(str(i + 1) for i in five))
    with picture:
        show(fig_points(points, five=highlighted, lines=lines))
    tabs = ["56 groups of five"]
    if row["n_convex_pentagons"]:
        tabs.append("Genetic algorithm from here")
    tabs = st.tabs(tabs)
    with tabs[0]:
        show_all_groups(points)
    if len(tabs) > 1:
        with tabs[1]:
            number = int("".join(ch for ch in row["config_id"] if ch.isdigit()) or 0)
            show_ga_from(points, number, seed)


TILE_CSS = """
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(64px, 1fr));
         gap: 1px; background: #e1e0d9; border: 1px solid #e1e0d9;
         max-height: 420px; overflow-y: auto; }
.tile { background: #fcfcfb; cursor: pointer; line-height: 0; }
.tile:hover { background: #e6effa; }
.tile.chosen { background: #e6effa; outline: 2px solid #2a78d6; outline-offset: -2px;
               position: relative; z-index: 1; }
.tile svg { width: 100%; height: auto; display: block; }
"""
TILE_JS = """
export default function(component) {
    const { data, setTriggerValue, parentElement } = component;
    let grid = parentElement.querySelector('.tiles');
    if (!grid) {
        grid = document.createElement('div');
        grid.className = 'tiles';
        parentElement.appendChild(grid);
    }
    const signature = data.names.join('|');
    if (grid.dataset.signature !== signature) {
        grid.dataset.signature = signature;
        grid.innerHTML = '';
        grid.scrollTop = 0;
        data.configs.forEach((points, index) => {
            const tile = document.createElement('div');
            tile.className = 'tile';
            tile.title = data.names[index];
            const dots = points.map(([x, y]) =>
                `<circle cx="${x}" cy="${1000 - y}" r="34" fill="#2a78d6"/>`).join('');
            tile.innerHTML = `<svg viewBox="-80 -80 1160 1160">${dots}</svg>`;
            tile.onclick = () => {
                grid.querySelectorAll('.tile.chosen').forEach(t => t.classList.remove('chosen'));
                tile.classList.add('chosen');
                setTriggerValue('clicked', index);
            };
            grid.appendChild(tile);
        });
        const chosen = grid.children[data.chosen];
        if (chosen) chosen.classList.add('chosen');
    }
}
"""
tile_grid = (st.components.v2.component("config_tiles", css=TILE_CSS, js=TILE_JS)
             if hasattr(getattr(st, "components", None), "v2") else None)


@fragment
def explore(random_rows, valid_rows, seed):
    if hasattr(st, "segmented_control"):
        dataset = st.segmented_control("Dataset", list(DATASETS), format_func=DATASETS.get,
                                       default="random", key="dataset",
                                       label_visibility="collapsed") or "random"
    else:
        dataset = st.radio("Dataset", list(DATASETS), format_func=DATASETS.get,
                           horizontal=True, label_visibility="collapsed")
    rows = random_rows if dataset == "random" else valid_rows
    st.caption(f"{len(rows)} configurations, points only. Click one to see it below.")
    pick_key = f"pick_{dataset}"
    pick = min(st.session_state.get(pick_key, 0), len(rows) - 1)
    if tile_grid is None:
        pick = st.selectbox("Configuration", range(len(rows)),
                            format_func=lambda i: rows[i]["config_id"])
    else:
        data = {"configs": [row_config(row).tolist() for row in rows],
                "names": [f"{row['config_id']}: {pentagon_label(row['n_convex_pentagons'])}"
                          for row in rows],
                "chosen": pick}
        result = tile_grid(data=data, key="config_tiles", on_clicked_change=lambda: None)
        if result.clicked is not None:
            pick = st.session_state[pick_key] = int(result.clicked)
    show_configuration(rows[pick], seed)


# --------------------------------------------------------------------------
# 4. Comparison of the search algorithms
# --------------------------------------------------------------------------

def number_text(value):
    return f"{value:,.0f}" if np.isfinite(value) else f"over {BUDGET:,}"


def reading(rows):
    """Plain sentences about one target, written from the numbers."""
    by = {row["method"]: row for row in rows}
    ga, greedy, rand = by["ga"], by["greedy"], by["random"]
    text = [f"A typical run of the genetic algorithm needed {number_text(ga['median_evals'])} "
            f"evaluations, greedy search {number_text(greedy['median_evals'])} and random "
            f"search {number_text(rand['median_evals'])}."]
    if np.isfinite(ga["median_evals"]) and np.isfinite(rand["median_evals"]):
        ratio = rand["median_evals"] / ga["median_evals"]
        text.append(f"Random search needed about {ratio:.1f} times as many evaluations as "
                    "the genetic algorithm." if ratio < 10 else
                    f"Random search needed about {ratio:.0f} times as many evaluations as "
                    "the genetic algorithm.")
    p = greedy["p_value_vs_ga"]
    if p >= 0.05:
        text.append("The genetic algorithm and greedy search are not clearly different: "
                    f"the gap between them is within the variation from run to run (p = {p:.2f}).")
    else:
        faster = ("The genetic algorithm" if ga["median_evals"] < greedy["median_evals"]
                  else "Greedy search")
        text.append(f"{faster} was the faster of the genetic algorithm and greedy search "
                    f"in these runs (p = {p:.3f}).")
    return " ".join(text)


@fragment
def part_comparison(seed):
    heading("comparison")
    runs = st.select_slider("Independent runs for each method and target",
                            options=[10, 20, 50, 100, 200], value=50, key="comparison_runs")
    results = remembered(("comparison", runs, seed),
                         lambda progress: compare_methods(runs, seed, progress=progress),
                         "Running the three search methods...")
    for tab, target in zip(st.tabs([TARGET_NAME[t] for t in TARGETS]), TARGETS):
        with tab:
            rows = summarise(results[target])
            by = {row["method"]: row for row in rows}
            st.dataframe(pd.DataFrame([{
                "Method": METHOD_LABEL[method],
                "Succeeded": f"{by[method]['success_rate']:.0%}",
                "Median evaluations": number_text(by[method]["median_evals"]),
                "90% of runs within": number_text(by[method]["p90_evals"]),
                "Order types found": by[method]["distinct_order_types"],
                "p-value": "" if by[method]["p_value_vs_ga"] is None
                           else f"{by[method]['p_value_vs_ga']:.2g}",
            } for method in METHOD_ORDER]), hide_index=True)
            st.markdown(reading(rows))
            show(fig_success_curve(results[target],
                                   "Share of runs with a valid configuration, by evaluations used"))
            show(fig_convergence(results[target],
                                 "Median best fitness, by evaluations used"))


# --------------------------------------------------------------------------
# Thanawat 1. Feature extraction and data analysis code
# --------------------------------------------------------------------------

R_SCRIPT = Path(__file__).with_name("thanawat_analysis.R")
R_TABS = {"Feature extraction": ("is_convex_polygon <-", "feat_A <-"),
          "Clustering": ("feature_cols <-", "df_model <-"),
          "Classification": ("df_model <-", "plot_point_config <-"),
          "Figures": ("plot_point_config <-", None)}


def part_analysis_code():
    heading("analysis-code")
    script = R_SCRIPT.read_text(encoding="utf-8")
    for tab, (start, end) in zip(st.tabs(list(R_TABS)), R_TABS.values()):
        with tab:
            stop = script.index(end) if end else len(script)
            show_code(script[script.index(start):stop].strip())
    st.download_button("Download the R script (thanawat_analysis.R)", script,
                       "thanawat_analysis.R", "text/plain")
    st.caption("The results below are computed on the datasets above by a Python version of "
               "this script, included in app.py.")


# --------------------------------------------------------------------------
# Thanawat 2. Clustering and pattern recognition results
# --------------------------------------------------------------------------

def current_datasets(seed):
    _, configs, _ = collection(st.session_state.get("collection_runs", 500), seed)
    return configs, cached_random_dataset(st.session_state.get("random_size", 200), seed)


def current_analysis(seed):
    configs, random_rows = current_datasets(seed)
    key = ("analysis", st.session_state.get("collection_runs", 500), len(random_rows), seed)
    return configs, remembered(key, lambda progress: analyse(configs, random_rows),
                               "Analysing the configurations...")


def part_clustering(seed):
    heading("clustering")
    configs, analysis = current_analysis(seed)
    valid, clusters, layers = analysis["valid"], analysis["clusters"], analysis["layers"]
    st.subheader("Clusters of valid configurations")
    st.markdown(f"{len(FEATURES)} features of each of the {len(configs)} valid configurations, "
                f"grouped into {N_CLUSTERS} clusters with Ward's method.")
    show(fig_clusters(analysis))
    shown = ["n_quads", "hull_area", "dist_sd", "angle_sd", "inner_to_hull_ratio"]
    means = valid[shown].groupby(clusters).mean()
    st.dataframe(pd.DataFrame([{
        "Cluster": cluster,
        "Layers": ", ".join(dict.fromkeys(layers[clusters == cluster])),
        "Configurations": int((clusters == cluster).sum()),
        **{FEATURES[name]: f"{means.loc[cluster, name]:.{1 if name in ('n_quads', 'angle_sd') else 2}f}"
           for name in shown}} for cluster in means.index]), hide_index=True)

    st.subheader("Recognition of configurations without a convex pentagon")
    table = analysis["confusion"]
    n_test, correct = int(table.sum()), int(np.trace(table))
    first, second, third = st.columns(3)
    first.metric("Correct on the test set", f"{correct} of {n_test}")
    second.metric("No pentagon, recognised", f"{table[0, 0]} of {table[0].sum()}")
    third.metric("With pentagon, recognised", f"{table[1, 1]} of {table[1].sum()}")
    st.caption("Random forest with 500 trees, trained on 80% of the configurations and tested on "
               "the other 20%. Thanawat's original run in R: 63 of 64 correct (98.4%).")
    show(fig_importance(analysis["importance"]))


# --------------------------------------------------------------------------
# Thanawat 3. Visualizations of geometric patterns
# --------------------------------------------------------------------------

def part_patterns(seed):
    heading("patterns")
    configs, analysis = current_analysis(seed)
    st.subheader("Layer patterns")
    names = {"4-4": "4-4: quadrilateral inside a quadrilateral",
             "3-4-1": "3-4-1: triangle, quadrilateral, one point"}
    examples = {}
    for row in configs:
        if row["layers"] in names and row["robust"]:
            examples.setdefault(row["layers"], row)
    if examples:
        show(fig_layers([row_config(row) for row in examples.values()],
                        [names[pattern] for pattern in examples]))
        st.caption("Blue: outer layer. Green: second layer. Orange: innermost point.")

    st.subheader("Typical configuration of each cluster")
    typical = []
    for cluster in range(1, N_CLUSTERS + 1):
        member = np.flatnonzero(analysis["clusters"] == cluster)
        scores = analysis["scores"][member]
        typical.append(member[np.argmin(((scores - scores.mean(axis=0)) ** 2).sum(axis=1))])
    show(fig_layers([row_config(configs[i]) for i in typical],
                    [f"Cluster {n}: {configs[i]['config_id']}" for n, i in enumerate(typical, 1)]))

    st.subheader("Convex quadrilaterals")
    show(fig_quads(analysis["valid"]["n_quads"], analysis["containing"]["n_quads"]))


# --------------------------------------------------------------------------
# Thanawat 4. Interpretation of the observed structures
# --------------------------------------------------------------------------

def part_interpretation(seed):
    heading("interpretation")
    _, analysis = current_analysis(seed)
    layers, valid, containing = analysis["layers"], analysis["valid"], analysis["containing"]
    counts = {pattern: int((layers == pattern).sum()) for pattern in LAYER_PATTERNS}
    st.markdown(f"""
- **Two layer patterns.** {sum(counts.values())} of the {len(layers)} valid configurations are
  3-4-1 ({counts['3-4-1']}) or 4-4 ({counts['4-4']}). The outer layer never has more than
  4 points: five points on it would already be a convex pentagon. The second layer has 4 points.
- **Few convex quadrilaterals.** {valid['n_quads'].mean():.1f} on average, against
  {containing['n_quads'].mean():.1f} when a convex pentagon is present.
- **Clusters.** The clusters follow the two layer patterns, which is expected because layer sizes
  are among the features. Inside each pattern the clusters differ in proportions such as hull area
  and spread of the angles.
- **Use in the search.** The two layer patterns can guide the genetic algorithm.
""")


# --------------------------------------------------------------------------
# Conclusion 1. Search guided by the patterns
# --------------------------------------------------------------------------

cached_pattern_check = st.cache_data(show_spinner=False)(pattern_check)


def guided_results(seed, runs):
    """(summary rows per target with a uniform start, the same with a pattern start)."""
    uniform = remembered(("comparison", runs, seed),
                         lambda progress: compare_methods(runs, seed, progress=progress),
                         "Running the three search methods...")
    guided = remembered(("guided", runs, seed),
                        lambda progress: compare_methods(runs, seed, progress=progress,
                                                         sampler=pattern_configs, stage=5),
                        "Running the guided search...")
    rows = []
    for target in TARGETS:
        before, after = summarise(uniform[target]), summarise(guided[target])
        for method in METHOD_ORDER:
            a, b = (next(row for row in side if row["method"] == method) for side in (before, after))
            cost = [[r.evals if r.success else BUDGET for r in side[target][method]]
                    for side in (uniform, guided)]
            rows.append({"target": target, "method": method, "before": a["median_evals"],
                         "after": b["median_evals"], "types_before": a["distinct_order_types"],
                         "types_after": b["distinct_order_types"], "p": mann_whitney_p(*cost)})
    return rows


def part_guided_search(seed):
    heading("guided-search")
    st.markdown("The first configurations are drawn with the layer patterns 3-4-1 and 4-4 instead of "
                "uniformly at random. Everything else in the three searches stays the same.")
    samples = np.random.default_rng([seed, 7])
    show(fig_gallery([*random_configs(samples, 5), *pattern_configs(samples, 5)],
                     ["Uniform start"] * 5 + ["Pattern start"] * 5))
    runs = st.select_slider("Independent runs for each method, target and start",
                            options=[10, 20, 50, 100, 200], value=50, key="guided_runs")
    rows = guided_results(seed, runs)
    cost = {side: {target: {row["method"]: min(row[side], BUDGET) for row in rows
                            if row["target"] == target} for target in TARGETS}
            for side in ("before", "after")}
    show(fig_guided(cost["before"], cost["after"]))
    st.dataframe(pd.DataFrame([{
        "Target": row["target"].capitalize(), "Method": METHOD_LABEL[row["method"]],
        "Uniform start": number_text(row["before"]), "Pattern start": number_text(row["after"]),
        "Order types, uniform": row["types_before"], "Order types, pattern": row["types_after"],
        "p-value": f"{row['p']:.2g}"} for row in rows]), hide_index=True)
    st.caption("Median evaluations until the first valid configuration. The runs that produced the "
               "dataset, from which the patterns were learned, are not counted.")
    return rows


# --------------------------------------------------------------------------
# Conclusion 2. Discussion
# --------------------------------------------------------------------------

def part_discussion(seed, rows):
    heading("discussion")
    configs, analysis = current_analysis(seed)
    with st.spinner("Checking the patterns on random configurations..."):
        check = cached_pattern_check(seed=seed)
    ga = {row["target"]: row for row in rows if row["method"] == "ga"}
    best = {target: min((row for row in rows if row["target"] == target),
                        key=lambda row: row["after"]) for target in TARGETS}
    in_pattern = int(np.isin(analysis["layers"], LAYER_PATTERNS).sum())
    share_valid = check["valid_in_pattern"] / (
        check["valid_in_pattern"] + check["share_in_pattern"] * (check["n"] - check["n_valid"]))
    quads = "; ".join(f"{pattern}: {a:.1f} against {b:.1f}"
                      for pattern, (a, b) in check["quads"].items())
    sentence = " ".join(
        f"On the {target} target the median of the genetic algorithm went from "
        f"{number_text(row['before'])} to {number_text(row['after'])} evaluations."
        for target, row in ga.items())
    st.markdown(f"""
**Common structure.** {in_pattern} of the {len(configs)} configurations in the dataset, and
{check['valid_in_pattern']} of the {check['n_valid']} valid ones among {check['n']:,} uniform random
configurations, have the layers 3-4-1 or 4-4.

**Features that avoid a convex pentagon.** Every valid configuration found has the layer pattern, but the pattern is not enough: about
{check['share_in_pattern']:.0%} of random configurations have it, and only about {share_valid:.1%} of
those are valid. Within one pattern, valid configurations have fewer convex quadrilaterals
({quads}). For 8 points, the number of convex quadrilaterals equals
14 + (groups of five with one inside point + 2 × convex pentagons) / 2, so a configuration
without a convex pentagon has at most 42.

**Strength of the classifier.** The simple rule "outer layer of at most 4 points, second layer of 4" already gets
{analysis['rule_correct']} of {analysis['n']} configurations right. The high accuracy of the random
forest therefore mostly reflects the layer pattern.

**Families.** The clusters recover two families, 3-4-1 and 4-4. The further split into
{N_CLUSTERS} clusters is one of proportions, and it is much coarser than the
{len({row['type_id'] for row in configs})} order types.

**Effect on the search.** {sentence} The lowest median with a pattern start was
{number_text(best['basic']['after'])} on the basic target ({METHOD_LABEL[best['basic']['method']].lower()})
and {number_text(best['robust']['after'])} on the robust target
({METHOD_LABEL[best['robust']['method']].lower()}).

**Conjecture.** Every set of 8 points in general position without a convex pentagon has the convex
layers 3-4-1 or 4-4. This is supported by the experiments only. It could be settled by checking
the complete list of order types of 8 points.

**Sixteen points without a convex hexagon.** Not tested here. The same method applies, but each
configuration has 8,008 groups of six points to check instead of 56 groups of five, so a faster check
and a smoother fitness function would be needed.
""")


# --------------------------------------------------------------------------
# Page layout
# --------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Erdős–Szekeres project")
    bars = "".join(
        f'<a class="menu-bar menu-person" href="#{person}" target="_self">{name}</a>'
        + "".join(f'<a class="menu-bar" href="#{part}" target="_self">{PARTS[part]}</a>'
                  for part in parts)
        for person, (name, _, parts) in SECTIONS.items())
    st.sidebar.markdown(MENU_STYLE + bars, unsafe_allow_html=True)
    seed = int(st.sidebar.number_input("Random seed", min_value=0, max_value=999_999,
                                       value=SEED, step=1))

    st.title("Erdős–Szekeres project")
    section("watcharapol")
    part_source_code(seed)
    part_collection(seed)
    part_visualizations(seed)
    part_comparison(seed)

    section("thanawat")
    part_analysis_code()
    part_clustering(seed)
    part_patterns(seed)
    part_interpretation(seed)

    section("conclusion")
    rows = part_guided_search(seed)
    part_discussion(seed, rows)


if __name__ == "__main__":
    main()
