"""Erdős–Szekeres mini research project by Watcharapol (Part I) and Thanawat (Part II).

Search for configurations of 8 points with no three points collinear and no
five points forming a convex pentagon, the analysis of the configurations
found, and a joint conclusion, written up as a report on a web page.

Run:    streamlit run app.py --theme.base light
Needs:  streamlit, numpy, matplotlib   (pandas comes with streamlit)
        thanawat_analysis.R and the folder thanawat (shown in Part II)
        a Thai font for the figures (packages.txt installs one on Streamlit Cloud)

The figures are drawn for a light page, which is why the command above asks
for the light theme.

Contents of this file
  A. Geometry      exact checks, order type, fast evaluation
  B. Search        random search, greedy search, genetic algorithm
  C. Experiments   the datasets and the comparison of the methods
  D. Analysis      the layer patterns in random configurations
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

# ===========================================================================
# LANGUAGE: Thai by default, English with the button at the top of the page
# ===========================================================================

def english():
    return st.session_state.get("lang", "th") == "en"


def L(en, th):
    """The text in the language of the page."""
    return en if english() else th


def say(pair):
    return L(*pair)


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
# D. ANALYSIS (Part II): the features Thanawat used, and a check of the layer patterns
# ===========================================================================

FEATURES = {"hull_size": ("Points on the outer layer", "จำนวนจุดบนเปลือกนูนชั้นนอกสุด"),
            "layer2_size": ("Points on the second layer", "จำนวนจุดบนเปลือกนูนชั้นที่ 2"),
            "n_layers": ("Number of convex layers", "จำนวนชั้นเปลือกนูน"),
            "n_quads": ("Convex quadrilaterals", "จำนวนรูปสี่เหลี่ยมนูน"),
            "hull_area": ("Area of the convex hull", "พื้นที่เปลือกนูน"),
            "dist_sd": ("Spread of the distances", "ส่วนเบี่ยงเบนมาตรฐานของระยะห่าง"),
            "dist_ratio": ("Shortest / longest distance", "ระยะสั้นสุด / ระยะยาวสุด"),
            "angle_sd": ("Spread of the angles", "ส่วนเบี่ยงเบนมาตรฐานของมุมภายใน"),
            "angle_min": ("Smallest angle", "มุมภายในที่เล็กที่สุด"),
            "angle_max": ("Largest angle", "มุมภายในที่ใหญ่ที่สุด"),
            "inner_to_hull_ratio": ("Inner / outer radius", "รัศมีจุดชั้นใน / ชั้นนอกสุด")}
LAYER_PATTERNS = ("3-4-1", "4-4")


def pattern_check(n=100_000, seed=SEED):
    """The layer patterns 3-4-1 and 4-4 in plain random configurations."""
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
            "share_in_pattern": float(np.isin(other_layers, LAYER_PATTERNS).mean())}


# ===========================================================================
# E. FIGURES (matplotlib; every function returns a figure)
# ===========================================================================

SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRIDLINE, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# One fixed colour per method, used in every figure.
METHOD_ORDER = ["ga", "greedy", "random"]
METHOD_COLOR = {"ga": BLUE, "greedy": ORANGE, "random": AQUA}
METHOD_LABEL = {"ga": ("Genetic algorithm", "Genetic Algorithm"),
                "greedy": ("Greedy search", "การค้นหาแบบละโมบ (Greedy)"),
                "random": ("Random search", "การค้นหาแบบสุ่ม")}

WIDTH = 7.2  # inches: figures are drawn for the width of the page column

_installed = {font.name for font in font_manager.fontManager.ttflist}
FONT = next((name for name in ("Segoe UI", "Helvetica Neue", "Arial") if name in _installed),
            "DejaVu Sans")
THAI_FONTS = ("Leelawadee UI", "Thonburi", "Sukhumvit Set", "Tahoma", "Loma", "Garuda", "Waree")


def thai_font():
    """Name of an installed font with Thai letters, or None."""
    def installed():
        names = {font.name for font in font_manager.fontManager.ttflist
                 if Path(font.fname).exists()}
        return next((name for name in THAI_FONTS if name in names), None)

    if installed() is None:
        for path in font_manager.findSystemFonts():
            if Path(path).stem.split("-")[0] in THAI_FONTS:
                font_manager.fontManager.addfont(path)
    return installed()


FONT_TH = thai_font()

plt.rcParams.update({
    "font.family": [FONT, FONT_TH] if FONT_TH else FONT,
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
    ax.set_xlabel(L("Number of convex pentagons (out of 56 groups of five points)", "จำนวนรูปห้าเหลี่ยมนูน (จากกลุ่มห้าจุดทั้งหมด 56 กลุ่ม)"))
    ax.set_ylabel(L("Share of configurations", "สัดส่วนของรูปแบบ"))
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
    ax.set_title(L("Best fitness during the run", "ค่าความเหมาะสมที่ดีที่สุดระหว่างการค้นหา (ยิ่งต่ำยิ่งดี)"))
    ax.set_xlabel(L("Configurations evaluated", "จำนวนรูปแบบที่ตรวจ"))
    ax.set_ylabel(L("Best fitness so far", "ค่าความเหมาะสมที่ดีที่สุด"))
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
        median_text = f"{median:,.0f}" if np.isfinite(median) else L(f"over {BUDGET:,}", f"เกิน {BUDGET:,}")
        ax.step(np.concatenate([found[:1], found, [BUDGET]]),
                np.concatenate([[0], share, share[-1:]]),
                where="post", color=METHOD_COLOR[method], linewidth=2,
                label=f"{say(METHOD_LABEL[method])} ({L("median", "มัธยฐาน")} {median_text})")
    ax.set_xscale("log")
    ax.set_xlim(1, BUDGET)
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.set_title(title)
    ax.set_xlabel(L("Configurations evaluated (log scale)", "จำนวนรูปแบบที่ตรวจ (สเกลลอการิทึม)"))
    ax.set_ylabel(L("Runs that have found\na valid configuration", "สัดส่วนรอบที่พบ\nรูปแบบที่ผ่านเงื่อนไข"))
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
                linewidth=2, label=say(METHOD_LABEL[method]))
    ax.set_xscale("log")
    ax.set_xlim(1, BUDGET)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.set_title(title)
    ax.set_xlabel(L("Configurations evaluated (log scale)", "จำนวนรูปแบบที่ตรวจ (สเกลลอการิทึม)"))
    ax.set_ylabel(L("Best fitness so far,\nmedian of the runs", "ค่าความเหมาะสมที่ดีที่สุด\n(มัธยฐานของทุกรอบ)"))
    ax.legend(loc="upper right", fontsize=9, handlelength=1.4, labelcolor=INK_2)
    fig.tight_layout()
    return fig


def fig_guided(before, after):
    """Median evaluations per method, uniform start against pattern start."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5))
    for ax, target in zip(axes, TARGETS):
        for row, method in enumerate(reversed(METHOD_ORDER)):
            a, b = before[target][method], after[target][method]
            ax.plot([a, b], [row, row], color=AXIS, linewidth=2, zorder=1)
            ax.scatter([a], [row], s=60, color=MUTED, zorder=2,
                       label=L("Uniform start", "เริ่มแบบสุ่ม") if row == 0 else None)
            ax.scatter([b], [row], s=60, color=BLUE, zorder=2,
                       label=L("Pattern start", "เริ่มจากโครงสร้าง") if row == 0 else None)
            for value, other, colour in ((a, b, INK_2), (b, a, BLUE)):
                side = 1 if value > other or (value == other and colour == INK_2) else -1
                ax.annotate(f"{value:,.0f}", (value, row), xytext=(8 * side, 0),
                            textcoords="offset points", ha="left" if side > 0 else "right",
                            va="center", fontsize=9, color=colour)
        ax.set_xscale("log")
        ax.set_xlim(3, 400_000)
        ax.set_xticks([10, 1000, 100_000], ["10", "1,000", "100,000"])
        ax.minorticks_off()
        ax.set_yticks(range(3), [say(METHOD_LABEL[m]) for m in reversed(METHOD_ORDER)]
                      if target == "basic" else [""] * 3)
        ax.tick_params(axis="y", length=0, labelcolor=INK_2)
        ax.set_ylim(-0.5, 2.6)
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
        ax.set_title({"basic": L("Basic target", "เป้าหมาย Basic"), "robust": L("Robust target", "เป้าหมาย Robust")}[target])
        ax.set_xlabel(L("Median evaluations (log scale)", "มัธยฐานจำนวนที่ตรวจ (สเกลลอการิทึม)"))
    handles, names = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, names, loc="lower center", ncols=2, fontsize=9, labelcolor=INK_2)
    return fig


# ===========================================================================
# F. THE REPORT: one section per author and a joint conclusion
# ===========================================================================

SECTIONS = {
    "watcharapol": (("Watcharapol", "Watcharapol"),
                    ("AI-based construction of point configurations",
                     "การสร้างรูปแบบการจัดวางจุดด้วย AI"),
                    ("source-code", "valid-configurations", "visualizations", "comparison")),
    "thanawat": (("Thanawat", "Thanawat"),
                 ("Data science and pattern recognition", "วิทยาการข้อมูลและการรู้จำรูปแบบ"),
                 ("analysis-code", "clustering", "patterns", "interpretation")),
    "conclusion": (("Conclusion", "บทสรุป"),
                   ("Joint analysis by Watcharapol and Thanawat",
                    "วิเคราะห์ร่วมกันโดย Watcharapol และ Thanawat"),
                   ("guided-search", "discussion")),
}
PARTS = {
    "source-code": ("1. Python source code", "1. โค้ด Python"),
    "valid-configurations": ("2. Collection of valid eight-point configurations",
                             "2. ชุดข้อมูลการจัดวางจุด 8 จุดที่ไม่มีห้าเหลี่ยมนูน"),
    "visualizations": ("3. Visualizations of selected configurations",
                       "3. ภาพการจัดวางจุดที่เลือก"),
    "comparison": ("4. Comparison of the search algorithms",
                   "4. การเปรียบเทียบวิธีค้นหา"),
    "analysis-code": ("1. Feature extraction and data analysis code",
                      "1. โค้ดสกัดคุณลักษณะและวิเคราะห์ข้อมูล"),
    "clustering": ("2. Clustering and pattern recognition results",
                   "2. ผลการจัดกลุ่มและการจำแนกประเภท"),
    "patterns": ("3. Visualizations of geometric patterns",
                 "3. ภาพโครงสร้างทางเรขาคณิต"),
    "interpretation": ("4. Interpretation of the observed structures",
                       "4. การตีความโครงสร้างที่พบ"),
    "guided-search": ("1. Search guided by the patterns",
                      "1. การค้นหาที่ใช้โครงสร้างช่วยนำทาง"),
    "discussion": ("2. Overall discussion", "2. อภิปรายผลภาพรวม"),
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
    ("Random generator", "สุ่มจุด"): ("random_configs",),
    ("Genetic algorithm", "Genetic Algorithm"): ("fitness", "genetic_search"),
    ("Verification", "การตรวจสอบ"): ("orient", "convex_hull", "verify", "evaluate"),
    ("Random and greedy search", "การค้นหาแบบสุ่มและละโมบ"): ("random_search", "greedy_search"),
    ("Pattern start", "เริ่มจากโครงสร้าง"): ("pattern_configs",),
    ("Datasets", "ชุดข้อมูล"): ("order_type", "shape_signature", "build_valid_dataset", "collect_random"),
}

GROUP_KINDS = (
    (0, ("Convex pentagons: all five points are corners",
         "ห้าเหลี่ยมนูน: ทั้งห้าจุดเป็นจุดยอดมุม")),
    (1, ("Not convex: one point inside the other four",
         "ไม่นูน: มีหนึ่งจุดอยู่ภายในอีกสี่จุด")),
    (2, ("Not convex: two points inside the triangle of the other three",
         "ไม่นูน: มีสองจุดอยู่ภายในสามเหลี่ยมของอีกสามจุด")))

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

    return remembered(("collection", runs, seed), collect, L("Running the genetic algorithm...", "กำลังรัน Genetic Algorithm..."))


def section(anchor):
    name, topic, _ = SECTIONS[anchor]
    st.divider()
    st.title(say(name), anchor=anchor)
    st.markdown(f"**{say(topic)}**")


def heading(anchor):
    st.header(say(PARTS[anchor]), anchor=anchor)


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
        return L("three points in line", "มีสามจุดอยู่บนเส้นตรงเดียวกัน")
    if count == 0:
        return L("no convex pentagon", "ไม่มีห้าเหลี่ยมนูน")
    return L("1 convex pentagon" if count == 1 else f"{count} convex pentagons",
             f"ห้าเหลี่ยมนูน {count} รูป")


def first_pentagon(config):
    found = convex_subsets(as_int_points(config), 5)
    return found[0] if found else None


# --------------------------------------------------------------------------
# 1. Python source code
# --------------------------------------------------------------------------

def part_source_code(seed):
    heading("source-code")
    for tab, names in zip(st.tabs([say(name) for name in CODE_TABS]), CODE_TABS.values()):
        with tab:
            show_code("\n\n".join(without_comments(inspect.getsource(globals()[name]))
                                  for name in names))
    with open(inspect.getsourcefile(part_source_code), encoding="utf-8") as source:
        st.download_button(L("Download the whole file (app.py)", "ดาวน์โหลดไฟล์ทั้งหมด (app.py)"), without_comments(source.read()),
                           "app.py", "text/x-python")


# --------------------------------------------------------------------------
# 2. Collection of valid eight-point configurations
# --------------------------------------------------------------------------

SHORT_COLUMNS = ["config_id", "type_id", "layers", "margin", "robust", "found_by"]


def part_collection(seed):
    heading("valid-configurations")
    runs = st.select_slider(L("Runs of the genetic algorithm for each target", "จำนวนรอบของ Genetic Algorithm ต่อหนึ่งเป้าหมาย"),
                            options=[100, 200, 500, 1000, 2000], value=500,
                            key="collection_runs")
    n_found, configs, types = collection(runs, seed)
    first, second, third = st.columns(3)
    first.metric(L("Valid configurations found", "รูปแบบที่ผ่านเงื่อนไขที่พบ"), f"{n_found:,}")
    second.metric(L("Different order types", "จำนวน Order type ที่ต่างกัน"), len(types))
    third.metric(L("Kept in the dataset", "เก็บไว้ในชุดข้อมูล"), len(configs))
    st.caption(L(f"Kept: at most {MAX_PER_TYPE} clearly different configurations per order type, "
                 "each checked exactly. Coordinates are in the CSV file.",
                 f"เก็บไม่เกิน {MAX_PER_TYPE} รูปแบบที่ต่างกันชัดเจนต่อหนึ่ง Order type "
                 "ทุกรูปแบบผ่านการตรวจสอบด้วยการคำนวณที่แม่นยำ พิกัดของจุดอยู่ในไฟล์ CSV"))
    st.dataframe(pd.DataFrame(configs)[SHORT_COLUMNS], hide_index=True, height=250)
    left, right = st.columns(2)
    left.download_button(L("Download valid_configs.csv", "ดาวน์โหลด valid_configs.csv"), csv_bytes(configs),
                         "valid_configs.csv", "text/csv")
    right.download_button(L("Download order_types.csv", "ดาวน์โหลด order_types.csv"), csv_bytes(types),
                          "order_types.csv", "text/csv")

    st.subheader(L("Random comparison dataset", "ชุดข้อมูลสุ่มสำหรับเปรียบเทียบ"))
    n = st.select_slider(L("Number of random configurations", "จำนวนรูปแบบที่สุ่ม"), options=[100, 200, 500, 1000],
                         value=200, key="random_size")
    rows = cached_random_dataset(n, seed)
    counts = np.array([row["n_convex_pentagons"] for row in rows])
    first, second = st.columns(2)
    first.metric(L("With no convex pentagon", "ไม่มีห้าเหลี่ยมนูน"), L(f"{int((counts == 0).sum())} of {n}",
                   f"{int((counts == 0).sum())} จาก {n}"))
    second.metric(L("Average number of convex pentagons", "จำนวนห้าเหลี่ยมนูนเฉลี่ย"), f"{counts.mean():.1f}")
    st.download_button(L("Download random_configs.csv", "ดาวน์โหลด random_configs.csv"), csv_bytes(rows),
                       "random_configs.csv", "text/csv")
    survey_size = 200_000
    with st.spinner(L("Counting convex pentagons...", "กำลังนับห้าเหลี่ยมนูน...")):
        survey = cached_survey(survey_size, seed)
    show(fig_histogram(survey["counts"],
                       L(f"Convex pentagons in {survey_size:,} random configurations",
                         f"จำนวนห้าเหลี่ยมนูนในรูปแบบสุ่ม {survey_size:,} รูปแบบ"),
                       L(f"{survey['n_valid']:,} have none: "
                         f"1 in {survey_size / max(survey['n_valid'], 1):,.0f}",
                         f"ไม่มีห้าเหลี่ยมนูนเลย {survey['n_valid']:,} รูปแบบ หรือ "
                         f"1 ใน {survey_size / max(survey['n_valid'], 1):,.0f}")))


# --------------------------------------------------------------------------
# 3. Visualizations of selected configurations
# --------------------------------------------------------------------------

TARGET_NAME = {"basic": ("Basic target", "เป้าหมาย Basic"),
               "robust": ("Robust target (margin at least 0.02)",
                          "เป้าหมาย Robust (ระยะเผื่ออย่างน้อย 0.02)")}
DATASETS = {"random": ("Random configurations", "รูปแบบสุ่ม"),
            "valid": ("Valid configurations", "รูปแบบที่ไม่มีห้าเหลี่ยมนูน")}


def part_visualizations(seed):
    heading("visualizations")
    _, configs, _ = collection(st.session_state.get("collection_runs", 500), seed)

    st.subheader(L("One valid configuration of every order type", "ตัวอย่างรูปแบบที่ไม่มีห้าเหลี่ยมนูนของแต่ละ Order type"))
    firsts = {}
    for row in configs:
        firsts.setdefault(row["type_id"], row)
    show(fig_gallery([row_config(row) for row in firsts.values()],
                     [f"{row['type_id']}  ({row['layers']})" for row in firsts.values()],
                     columns=8))

    st.subheader(L("Individual configurations", "ดูทีละรูปแบบ"))
    random_rows = cached_random_dataset(st.session_state.get("random_size", 200), seed)
    explore(random_rows, configs, seed)


def show_checks(points):
    """The three conditions of the project, checked exactly."""
    report = verify(points)
    lines = collinear_triples(points) if report["distinct"] else []
    pentagons = report["n_convex_pentagons"]
    passed, failed = L("pass", "ผ่าน"), L("fail", "ไม่ผ่าน")
    skipped = L("not checked", "ไม่ได้ตรวจ")
    checks = [(L("Eight distinct points", "จุดทั้งแปดไม่ซ้ำกัน"),
               passed if report["distinct"] else failed),
              (L("No three points collinear", "ไม่มีสามจุดใดอยู่บนเส้นตรงเดียวกัน"),
               skipped if not report["distinct"] else failed if lines else passed),
              (L("No convex pentagon", "ไม่มีห้าเหลี่ยมนูน"),
               skipped if pentagons is None else
               L(f"fail ({pentagons} of 56)", f"ไม่ผ่าน (พบ {pentagons} จาก 56 กลุ่ม)")
               if pentagons else passed)]
    for label, outcome in checks:
        st.markdown(f"**{label}:** {outcome}")
    if report["valid"]:
        st.success(L("Valid configuration", "ผ่านทุกเงื่อนไข"))
    else:
        st.error(L("Not valid", "ไม่ผ่านเงื่อนไข"))
    return lines


def show_all_groups(points):
    groups = list(combinations(range(N_POINTS), 5))
    for inside, label in GROUP_KINDS:
        members = [five for five in groups if len(split_group(points, five)[1]) == inside]
        st.markdown(f"**{say(label)} ({len(members)})**")
        if members:
            show(fig_group_grid(points, members))


def show_ga_from(points, number, seed):
    """A GA run whose first population is `points` and copies of it with one point moved."""
    history = []
    result = genetic_search(np.random.default_rng([seed, 13, number]), BUDGET,
                            history=history, start=points)
    if not result.success:
        st.warning(L(f"No valid configuration was found within {BUDGET:,} evaluations.", f"ไม่พบรูปแบบที่ผ่านเงื่อนไขภายในการตรวจ {BUDGET:,} ครั้ง"))
        return
    st.success(L(f"Valid configuration after {result.evals:,} evaluations "
                 f"({len(history) - 1} generations).",
                 f"พบรูปแบบที่ผ่านเงื่อนไขหลังตรวจ {result.evals:,} รูปแบบ "
                 f"({len(history) - 1} รุ่น)"))
    before, after = st.columns(2)
    with before:
        show(fig_points(points, five=first_pentagon(points), numbered=False, dim=False))
        st.caption(L("Start", "เริ่มต้น"))
    with after:
        show(fig_points(result.config, numbered=False))
        st.caption(L("Result", "ผลลัพธ์"))
    if ga_player is not None:
        st.markdown(L("**Best configuration of each generation**", "**รูปแบบที่ดีที่สุดของแต่ละรุ่น**"))
        ga_player(data={"key": f"{number}-{seed}-{result.evals}-{L('en', 'th')}",
                        "frames": ga_frames(history), "text": say(PLAYER_TEXT)},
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


PLAYER_TEXT = (
    {"play": "Play", "pause": "Pause", "generation": "Generation", "none": "no convex pentagon",
     "one": "1 convex pentagon", "many": "{n} convex pentagons",
     "flat": ", three points almost in a line (dashed)", "valid": ", valid"},
    {"play": "เล่น", "pause": "หยุด", "generation": "รุ่นที่", "none": "ไม่มีห้าเหลี่ยมนูน",
     "one": "ห้าเหลี่ยมนูน 1 รูป", "many": "ห้าเหลี่ยมนูน {n} รูป",
     "flat": " มีสามจุดเกือบอยู่บนเส้นตรงเดียวกัน (เส้นประ)", "valid": " ผ่านเงื่อนไข"})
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
    const text = data.text, frames = data.frames, last = frames.length - 1;
    root.innerHTML = `<svg viewBox="-60 -60 1120 1120"><g class="pent"></g><g class="dots"></g></svg>
        <div class="bar"><button>${text.play}</button>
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
        label.textContent = `${text.generation} ${f.generation}: ` +
            (n === 0 ? text.none : n === 1 ? text.one : text.many.replace('{n}', n)) +
            (f.flat.length ? text.flat : n === 0 ? text.valid : '');
    }
    function stop() {
        clearInterval(root.timer);
        root.timer = null;
        button.textContent = text.play;
    }
    button.onclick = () => {
        if (root.timer) { stop(); return; }
        if (at >= last) draw(0);
        button.textContent = text.pause;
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
            highlighted = st.selectbox(L(f"Convex pentagon to show ({len(pentagons)})", f"เลือกห้าเหลี่ยมนูนที่จะแสดง ({len(pentagons)} รูป)"),
                                       [None] + pentagons, key=f"five_{row['config_id']}",
                                       format_func=lambda five:
                                       L("None", "ไม่แสดง") if five is None else
                                       L("Points ", "จุด ") + " ".join(str(i + 1) for i in five))
    with picture:
        show(fig_points(points, five=highlighted, lines=lines))
    tabs = [L("56 groups of five", "กลุ่มห้าจุดทั้ง 56 กลุ่ม")]
    if row["n_convex_pentagons"]:
        tabs.append(L("Genetic algorithm from here", "รัน Genetic Algorithm จากรูปแบบนี้"))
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
        dataset = st.segmented_control("Dataset", list(DATASETS), format_func=lambda name: say(DATASETS[name]),
                                       default="random", key="dataset",
                                       label_visibility="collapsed") or "random"
    else:
        dataset = st.radio("Dataset", list(DATASETS), format_func=lambda name: say(DATASETS[name]),
                           horizontal=True, label_visibility="collapsed")
    rows = random_rows if dataset == "random" else valid_rows
    st.caption(L(f"{len(rows)} configurations, points only. Click one to see it below.", f"{len(rows)} รูปแบบ แสดงเฉพาะจุด กดที่รูปเพื่อดูรายละเอียดด้านล่าง"))
    pick_key = f"pick_{dataset}"
    pick = min(st.session_state.get(pick_key, 0), len(rows) - 1)
    if tile_grid is None:
        pick = st.selectbox(L("Configuration", "รูปแบบ"), range(len(rows)),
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
    return f"{value:,.0f}" if np.isfinite(value) else L(f"over {BUDGET:,}", f"เกิน {BUDGET:,}")


def reading(rows):
    """Plain sentences about one target, written from the numbers."""
    by = {row["method"]: row for row in rows}
    ga, greedy, rand = by["ga"], by["greedy"], by["random"]
    medians = [number_text(row["median_evals"]) for row in (ga, greedy, rand)]
    text = [L("A typical run of the genetic algorithm needed {} evaluations, greedy search {} "
              "and random search {}.",
              "โดยทั่วไป Genetic Algorithm ตรวจ {} รูปแบบจึงพบคำตอบ การค้นหาแบบละโมบ {} "
              "และการค้นหาแบบสุ่ม {}").format(*medians)]
    if np.isfinite(ga["median_evals"]) and np.isfinite(rand["median_evals"]):
        ratio = rand["median_evals"] / ga["median_evals"]
        ratio = f"{ratio:.1f}" if ratio < 10 else f"{ratio:.0f}"
        text.append(L(f"Random search needed about {ratio} times as many evaluations as "
                      "the genetic algorithm.",
                      f"การค้นหาแบบสุ่มต้องตรวจมากกว่า Genetic Algorithm ราว {ratio} เท่า"))
    p = greedy["p_value_vs_ga"]
    if p >= 0.05:
        text.append(L("The genetic algorithm and greedy search are not clearly different: "
                      f"the gap between them is within the variation from run to run (p = {p:.2f}).",
                      "Genetic Algorithm กับการค้นหาแบบละโมบไม่ต่างกันชัดเจน "
                      f"ผลต่างอยู่ในช่วงความแปรผันระหว่างรอบ (p = {p:.2f})"))
    else:
        ga_faster = ga["median_evals"] < greedy["median_evals"]
        text.append(L(f"{'The genetic algorithm' if ga_faster else 'Greedy search'} was the faster "
                      f"of the genetic algorithm and greedy search in these runs (p = {p:.3f}).",
                      f"เมื่อเทียบสองวิธีนี้ {'Genetic Algorithm' if ga_faster else 'การค้นหาแบบละโมบ'} "
                      f"เร็วกว่าในการทดลองนี้ (p = {p:.3f})"))
    return " ".join(text)


@fragment
def part_comparison(seed):
    heading("comparison")
    runs = st.select_slider(L("Independent runs for each method and target", "จำนวนรอบอิสระต่อวิธีและต่อเป้าหมาย"),
                            options=[10, 20, 50, 100, 200], value=50, key="comparison_runs")
    results = remembered(("comparison", runs, seed),
                         lambda progress: compare_methods(runs, seed, progress=progress),
                         L("Running the three search methods...", "กำลังรันวิธีค้นหาทั้งสาม..."))
    for tab, target in zip(st.tabs([say(TARGET_NAME[t]) for t in TARGETS]), TARGETS):
        with tab:
            rows = summarise(results[target])
            by = {row["method"]: row for row in rows}
            st.dataframe(pd.DataFrame([{
                L("Method", "วิธี"): say(METHOD_LABEL[method]),
                L("Succeeded", "สำเร็จ"): f"{by[method]['success_rate']:.0%}",
                L("Median evaluations", "มัธยฐานจำนวนที่ตรวจ"): number_text(by[method]["median_evals"]),
                L("90% of runs within", "90% ของรอบพบภายใน"): number_text(by[method]["p90_evals"]),
                L("Order types found", "Order type ที่พบ"): by[method]["distinct_order_types"],
                L("p-value", "ค่า p"): "" if by[method]["p_value_vs_ga"] is None
                           else f"{by[method]['p_value_vs_ga']:.2g}",
            } for method in METHOD_ORDER]), hide_index=True)
            st.markdown(reading(rows))
            show(fig_success_curve(results[target],
                                   L("Share of runs with a valid configuration, by evaluations used", "สัดส่วนรอบที่พบรูปแบบที่ผ่านเงื่อนไข เทียบกับจำนวนที่ตรวจ")))
            show(fig_convergence(results[target],
                                 L("Median best fitness, by evaluations used", "มัธยฐานของค่าความเหมาะสมที่ดีที่สุด (ยิ่งต่ำยิ่งดี)")))


# --------------------------------------------------------------------------
# Thanawat 1. Feature extraction and data analysis code
# --------------------------------------------------------------------------

R_SCRIPT = Path(__file__).with_name("thanawat_analysis.R")
R_TABS = {("Feature extraction", "การสกัดคุณลักษณะ"): ("is_convex_polygon <-", "feat_A <-"),
          ("Clustering", "การจัดกลุ่ม"): ("feature_cols <-", "df_model <-"),
          ("Classification", "การจำแนกประเภท"): ("df_model <-", "plot_point_config <-"),
          ("Figures", "กราฟและภาพ"): ("plot_point_config <-", None)}


def part_analysis_code():
    heading("analysis-code")
    script = R_SCRIPT.read_text(encoding="utf-8")
    for tab, (start, end) in zip(st.tabs([say(name) for name in R_TABS]), R_TABS.values()):
        with tab:
            stop = script.index(end) if end else len(script)
            show_code(script[script.index(start):stop].strip())
    st.download_button(L("Download the R script (thanawat_analysis.R)", "ดาวน์โหลดโค้ด R (thanawat_analysis.R)"), script,
                       "thanawat_analysis.R", "text/plain")
    st.caption(L("The results in this section are Thanawat's own, run in R on the datasets of this page "
                 "at Random seed = 1 (129 valid and 200 random configurations). They do not change "
                 "with the settings of the page.",
                 "ผลในส่วนนี้เป็นผลของ Thanawat ที่รันใน R โดยใช้ชุดข้อมูลของเว็บนี้ที่ Random seed = 1 "
                 "(รูปแบบที่ไม่มีห้าเหลี่ยมนูน 129 รูปแบบ และรูปแบบสุ่ม 200 รูปแบบ) "
                 "จึงไม่เปลี่ยนตามการตั้งค่าบนเว็บ"))
    st.dataframe(pd.DataFrame([{L("Name in the code", "ชื่อในโค้ด"): name,
                                L("Geometric feature", "คุณลักษณะทางเรขาคณิต"): say(text)}
                               for name, text in FEATURES.items()]), hide_index=True)


# --------------------------------------------------------------------------
# Thanawat 2. Clustering and pattern recognition results
# --------------------------------------------------------------------------

THANAWAT = Path(__file__).with_name("thanawat")


def part_clustering():
    heading("clustering")
    st.subheader(L("Clustering", "การจัดกลุ่ม (Hierarchical Clustering และ PCA)"))
    st.markdown(L("Hierarchical clustering (Ward's method, k = 4) of the 129 valid configurations, "
                  "using 11 features that do not depend on position or scale.",
                  "นำรูปแบบการจัดวางจุด 8 จุดที่ไม่มีห้าเหลี่ยมนูน 129 รูปแบบ มาสกัดคุณลักษณะทางเรขาคณิต 11 ตัว"
                  "ที่ไม่แปรเปลี่ยนตามพิกัดและขนาด แล้วจัดกลุ่มแบบลำดับชั้นด้วยวิธี Ward (k = 4)"))
    st.dataframe(pd.DataFrame({L("Structure", "โครงสร้าง"): ["3-4-1", "4-4"],
                               "Cluster 1": [0, 34], "Cluster 2": [46, 0],
                               "Cluster 3": [0, 14], "Cluster 4": [35, 0]}), hide_index=True)
    st.image(THANAWAT / "pca_clusters.png")
    st.markdown(L("""
- **Two main families.** The clusters separate 4-4 (clusters 1 and 3) from 3-4-1 (clusters 2 and 4)
  with no mixing.
- **Sub-clusters.** Each family splits in two by the proportions of distances, interior angles and
  hull area. Cluster 3 lies higher on PC2, and cluster 4 further right on PC1.
- **PCA.** The first two components explain 67.0% of the variance (PC1 47.9%, PC2 19.1%). PC1 is the
  main divider between 4-4 and 3-4-1.
""", """
- **แยกตระกูลโครงสร้างหลักได้:** 4-4 อยู่ใน Cluster 1 และ 3 ส่วน 3-4-1 อยู่ใน Cluster 2 และ 4
  โดยไม่มีการปะปนกัน
- **กลุ่มย่อย:** แต่ละตระกูลแบ่งได้อีก 2 กลุ่มตามสัดส่วนระยะห่าง มุมภายใน และพื้นที่เปลือกนูน
  Cluster 3 มีค่า PC2 สูงกว่า ส่วน Cluster 4 กระจายไปทางขวาตามค่า PC1
- **PCA:** องค์ประกอบหลัก 2 แกนแรกอธิบายความแปรปรวนรวมได้ 67.0% (PC1 47.9% และ PC2 19.1%)
  โดย PC1 เป็นตัวแบ่งหลักระหว่าง 4-4 กับ 3-4-1
"""))

    st.subheader(L("Classification", "การจำแนกประเภท (Random Forest)"))
    st.markdown(L("Random forest with 500 trees, trained on 80% of the configurations and tested on "
                  "the other 20% (64 configurations).",
                  "Random Forest 500 ต้น แบ่งชุดฝึกสอนร้อยละ 80 และชุดทดสอบร้อยละ 20 (64 ตัวอย่าง)"))
    first, second, third = st.columns(3)
    first.metric("Accuracy", "98.44%")
    second.metric(L("Sensitivity (with pentagon)", "Sensitivity (มีห้าเหลี่ยมนูน)"), "97.44%")
    third.metric(L("Specificity (no pentagon)", "Specificity (ไม่มีห้าเหลี่ยมนูน)"), "100%")
    with_pentagon = L("With pentagon", "มีห้าเหลี่ยมนูน")
    without = L("No pentagon", "ไม่มีห้าเหลี่ยมนูน")
    st.dataframe(pd.DataFrame({L("Predicted", "ผลทำนาย"): [with_pentagon, without],
                               L("Actual: ", "ค่าจริง: ") + with_pentagon: [38, 1],
                               L("Actual: ", "ค่าจริง: ") + without: [0, 25]}), hide_index=True)
    st.caption("95% CI 0.9160–0.9996, Kappa 0.9674, Balanced Accuracy 98.72%")

    st.subheader(L("Feature importance", "ความสำคัญของคุณลักษณะทางเรขาคณิต"))
    st.image(THANAWAT / "feature_importance.png")
    st.markdown(L("""
The four most important features:
1. **Convex quadrilaterals** (`n_quads`): directly related to the chance that another point completes
   a convex pentagon.
2. **Points on the second layer** (`layer2_size`): configurations without a convex pentagon have 4 there.
3. **Points on the outer layer** (`hull_size`): 5 or more would already form a convex pentagon, so
   only 3 or 4 are possible.
4. **Spread of the interior angles** (`angle_sd`): how evenly the angles of the triangles are spread.
""", """
คุณลักษณะที่สำคัญที่สุด 4 อันดับแรก:
1. **จำนวนรูปสี่เหลี่ยมนูน** (`n_quads`): สัมพันธ์โดยตรงกับโอกาสที่จุดที่เหลือจะกลายเป็นจุดยอดมุมนูนที่ 5
2. **จำนวนจุดบนเปลือกนูนชั้นที่ 2** (`layer2_size`): รูปแบบที่ไม่มีห้าเหลี่ยมนูนมี 4 จุดในชั้นนี้
3. **จำนวนจุดบนเปลือกนูนชั้นนอกสุด** (`hull_size`): ถ้ามีตั้งแต่ 5 จุดขึ้นไปจะเกิดห้าเหลี่ยมนูนทันที
   จึงมีได้เพียง 3 หรือ 4 จุด
4. **ส่วนเบี่ยงเบนมาตรฐานของมุมภายใน** (`angle_sd`): แสดงความสม่ำเสมอและการกระจายตัวของมุมภายในรูปสามเหลี่ยม
"""))


# --------------------------------------------------------------------------
# Thanawat 3. Visualizations of geometric patterns
# --------------------------------------------------------------------------

def part_patterns():
    heading("patterns")
    st.subheader(L("4-4: quadrilateral inside a quadrilateral", "4-4: สี่เหลี่ยมซ้อนสี่เหลี่ยม"))
    st.image(THANAWAT / "structure_4-4.png")
    st.markdown(L("The outer layer (solid blue) is P1, P2, P5, P8. The second layer (dashed green) is "
                  "P3, P4, P6, P7.",
                  "เปลือกนูนชั้นนอกสุด (เส้นทึบสีฟ้า) คือ P1, P2, P5, P8 และเปลือกนูนชั้นที่ 2 "
                  "(เส้นประสีเขียว) คือ P3, P4, P6, P7"))
    st.subheader(L("3-4-1: triangle, quadrilateral, centre point",
                   "3-4-1: สามเหลี่ยม-สี่เหลี่ยม-จุดศูนย์กลาง"))
    st.image(THANAWAT / "structure_3-4-1.png")
    st.markdown(L("The outer layer (solid blue) is P1, P2, P8. The second layer (dashed green) is "
                  "P3, P5, P6, P7. P4 is the single point inside.",
                  "เปลือกนูนชั้นนอกสุด (เส้นทึบสีฟ้า) คือ P1, P2, P8 เปลือกนูนชั้นที่ 2 (เส้นประสีเขียว) คือ "
                  "P3, P5, P6, P7 และชั้นในสุดคือ P4 เพียงจุดเดียว"))


# --------------------------------------------------------------------------
# Thanawat 4. Interpretation of the observed structures
# --------------------------------------------------------------------------

def part_interpretation():
    heading("interpretation")
    st.markdown(L("""
The configurations without a convex pentagon share two structures: **4-4** (a quadrilateral inside a
quadrilateral) and **3-4-1** (a triangle, a quadrilateral and one centre point).

In both, the outer layer has at most 4 points (`hull_size` ≤ 4) and the second layer always has 4
(`layer2_size` = 4). These properties can be used to improve the genetic algorithm.
""", """
รูปแบบการจัดวางจุด 8 จุดที่ไม่มีห้าเหลี่ยมนูนมีโครงสร้างร่วมกัน 2 แบบ คือ **4-4**
(สี่เหลี่ยมชั้นนอกซ้อนสี่เหลี่ยมชั้นใน) และ **3-4-1** (สามเหลี่ยมชั้นนอก สี่เหลี่ยมชั้นกลาง และจุดศูนย์กลาง 1 จุด)

หลักการสำคัญของทั้งสองโครงสร้างคือ เปลือกนูนชั้นนอกสุดมีไม่เกิน 4 จุด (`hull_size` ≤ 4)
และเปลือกนูนชั้นที่ 2 มี 4 จุดเสมอ (`layer2_size` = 4) ซึ่งนำไปใช้ปรับปรุง Genetic Algorithm ได้
"""))


# --------------------------------------------------------------------------
# Conclusion 1. Search guided by the patterns
# --------------------------------------------------------------------------

cached_pattern_check = st.cache_data(show_spinner=False)(pattern_check)


def guided_results(seed, runs):
    """(summary rows per target with a uniform start, the same with a pattern start)."""
    uniform = remembered(("comparison", runs, seed),
                         lambda progress: compare_methods(runs, seed, progress=progress),
                         L("Running the three search methods...", "กำลังรันวิธีค้นหาทั้งสาม..."))
    guided = remembered(("guided", runs, seed),
                        lambda progress: compare_methods(runs, seed, progress=progress,
                                                         sampler=pattern_configs, stage=5),
                        L("Running the guided search...", "กำลังรันการค้นหาที่ใช้โครงสร้างช่วยนำทาง..."))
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
    st.markdown(L("The first configurations are drawn with the layer patterns 3-4-1 and 4-4 instead "
                  "of uniformly at random. Everything else in the three searches stays the same.",
                  "รูปแบบเริ่มต้นถูกสุ่มให้มีโครงสร้าง 3-4-1 และ 4-4 แทนการสุ่มทั่วไป "
                  "ส่วนอื่นของวิธีค้นหาทั้งสามเหมือนเดิม"))
    samples = np.random.default_rng([seed, 7])
    show(fig_gallery([*random_configs(samples, 5), *pattern_configs(samples, 5)],
                     [L("Uniform start", "เริ่มแบบสุ่ม")] * 5
                     + [L("Pattern start", "เริ่มจากโครงสร้าง")] * 5))
    runs = st.select_slider(L("Independent runs for each method, target and start", "จำนวนรอบอิสระต่อวิธี เป้าหมาย และจุดเริ่มต้น"),
                            options=[10, 20, 50, 100, 200], value=50, key="guided_runs")
    rows = guided_results(seed, runs)
    cost = {side: {target: {row["method"]: min(row[side], BUDGET) for row in rows
                            if row["target"] == target} for target in TARGETS}
            for side in ("before", "after")}
    show(fig_guided(cost["before"], cost["after"]))
    st.dataframe(pd.DataFrame([{
        L("Target", "เป้าหมาย"): row["target"].capitalize(), L("Method", "วิธี"): say(METHOD_LABEL[row["method"]]),
        L("Uniform start", "เริ่มแบบสุ่ม"): number_text(row["before"]), L("Pattern start", "เริ่มจากโครงสร้าง"): number_text(row["after"]),
        L("Order types, uniform", "Order type (สุ่ม)"): row["types_before"], L("Order types, pattern", "Order type (โครงสร้าง)"): row["types_after"],
        L("p-value", "ค่า p"): f"{row['p']:.2g}"} for row in rows]), hide_index=True)
    st.caption(L("Median evaluations until the first valid configuration. The runs that produced the "
                 "dataset, from which the patterns were learned, are not counted.",
                 "มัธยฐานจำนวนรูปแบบที่ตรวจจนพบรูปแบบแรกที่ผ่านเงื่อนไข "
                 "ไม่นับรอบที่ใช้สร้างชุดข้อมูลซึ่งเป็นที่มาของโครงสร้าง"))
    return rows


# --------------------------------------------------------------------------
# Conclusion 2. Discussion
# --------------------------------------------------------------------------

def part_discussion(seed, rows):
    heading("discussion")
    _, configs, _ = collection(st.session_state.get("collection_runs", 500), seed)
    random_rows = cached_random_dataset(st.session_state.get("random_size", 200), seed)
    labelled = [(row["layers"], True) for row in configs] + [
        (row["layers"], False) for row in random_rows if row["n_convex_pentagons"]]
    rule_correct = sum((int(layers[0]) <= 4 and layers[2:3] == "4") == valid
                       for layers, valid in labelled)
    with st.spinner(L("Checking the patterns on random configurations...",
                      "กำลังตรวจโครงสร้างกับรูปแบบสุ่ม...")):
        check = cached_pattern_check(seed=seed)
    ga = {row["target"]: [number_text(row[side]) for side in ("before", "after")]
          for row in rows if row["method"] == "ga"}
    basic, robust = ga["basic"], ga["robust"]
    share_valid = check["valid_in_pattern"] / (
        check["valid_in_pattern"] + check["share_in_pattern"] * (check["n"] - check["n_valid"]))
    st.markdown(L(f"""
**Watcharapol** built the search and collected {len(configs)} configurations without a convex
pentagon. **Thanawat** analysed the 129 found at Random seed = 1 and showed that all have one of two
structures: 4-4 (a quadrilateral inside a quadrilateral) or 3-4-1 (triangle, quadrilateral, one point).

**Together:** starting the genetic algorithm from these two structures cut the typical number of
configurations checked from {basic[0]} to {basic[1]} on the basic target and from {robust[0]} to
{robust[1]} on the robust target.

**Limits**
- The structure is needed in everything we found, but it is not enough: only about {share_valid:.1%}
  of random configurations with it have no convex pentagon.
- The classifier is accurate mainly because of the structure. Counting the points on the first two
  layers already gets {rule_correct} of {len(labelled)} configurations right.

**Conjecture:** every 8 points without a convex pentagon (no three collinear) are 4-4 or 3-4-1.
This is supported by experiments, not proved. Sixteen points without a convex hexagon were not tested.
""", f"""
**Watcharapol** สร้างวิธีค้นหาและรวบรวมรูปแบบที่ไม่มีห้าเหลี่ยมนูนได้ {len(configs)} รูปแบบ
**Thanawat** นำชุดข้อมูลที่ Random seed = 1 (129 รูปแบบ) ไปวิเคราะห์และพบว่าทั้งหมดมีโครงสร้างเพียง 2 แบบ คือ
4-4 (สี่เหลี่ยมซ้อนสี่เหลี่ยม) หรือ 3-4-1 (สามเหลี่ยม-สี่เหลี่ยม-จุดศูนย์กลาง)

**เมื่อรวมกัน:** ให้ Genetic Algorithm เริ่มจากโครงสร้างทั้งสอง จำนวนรูปแบบที่ต้องตรวจโดยทั่วไปเปลี่ยนจาก
{basic[0]} เป็น {basic[1]} ในเป้าหมาย Basic และจาก {robust[0]} เป็น {robust[1]} ในเป้าหมาย Robust

**ข้อจำกัด**
- ทุกรูปแบบที่พบมีโครงสร้างนี้ แต่มีโครงสร้างอย่างเดียวยังไม่พอ
  รูปแบบสุ่มที่มีโครงสร้างนี้ไม่มีห้าเหลี่ยมนูนเพียงราว {share_valid:.1%}
- ตัวจำแนกแม่นยำเพราะโครงสร้างเป็นหลัก แค่นับจุดบนเปลือกนูนสองชั้นแรกก็ถูก
  {rule_correct} จาก {len(labelled)} รูปแบบแล้ว

**ข้อคาดเดา:** จุด 8 จุดที่ไม่มีสามจุดใดอยู่บนเส้นตรงเดียวกันและไม่มีห้าเหลี่ยมนูน จะเป็น 4-4 หรือ 3-4-1 เสมอ
ข้อนี้มีผลการทดลองสนับสนุนแต่ยังไม่ได้พิสูจน์ ส่วนกรณี 16 จุดที่ไม่มีหกเหลี่ยมนูนยังไม่ได้ทดสอบ
"""))


# --------------------------------------------------------------------------
# Page layout
# --------------------------------------------------------------------------

def switch_language():
    st.session_state["lang"] = "th" if english() else "en"
    st.query_params["lang"] = st.session_state["lang"]


def main():
    st.set_page_config(page_title="Erdős–Szekeres project")
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en" if st.query_params.get("lang") == "en" else "th"
    bars = "".join(
        f'<a class="menu-bar menu-person" href="#{person}" target="_self">{say(name)}</a>'
        + "".join(f'<a class="menu-bar" href="#{part}" target="_self">{say(PARTS[part])}</a>'
                  for part in parts)
        for person, (name, _, parts) in SECTIONS.items())
    st.sidebar.markdown(MENU_STYLE + bars, unsafe_allow_html=True)
    seed = int(st.sidebar.number_input(L("Random seed", "ค่าเริ่มต้นการสุ่ม (Random seed)"), min_value=0, max_value=999_999,
                                       value=SEED, step=1, key="seed"))

    title, language = st.columns([4, 1], vertical_alignment="center")
    title.title(L("Erdős–Szekeres project", "โครงงาน Erdős–Szekeres"))
    language.button(L("ภาษาไทย", "English"), key="language", on_click=switch_language,
                    width="stretch")
    section("watcharapol")
    part_source_code(seed)
    part_collection(seed)
    part_visualizations(seed)
    part_comparison(seed)

    section("thanawat")
    part_analysis_code()
    part_clustering()
    part_patterns()
    part_interpretation()

    section("conclusion")
    rows = part_guided_search(seed)
    part_discussion(seed, rows)


if __name__ == "__main__":
    main()
