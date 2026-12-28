"""Geometry-only ETG ablations and frozen replay for the cross-modal migration experiment."""

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csr_matrix, hstack, vstack
from threadpoolctl import threadpool_limits

from crossmodal_coverage import (COVERAGE, GALLERIES_PER_QUERY, QUERY_BUDGET, RAW, ROBUST, SEED, SPACES,
    SYMMETRIC, UNIFORM, archive_design, balanced_support, evaluate_geometry, greedy_partition, load_pools,
    replay_dataset, same_similarity_pair, summarize, weighted_gallery)
from gallery_coverage import geometry_metrics, hard_neighbors, pair_rows, role_probabilities
from gallery_frontier import edge_means, library, percentile_geometry, similarity_ceiling
from gallery_protocols import GalleryDesign
from gallery_tail_design import FIELDS, REGRET, distribution
from heldout_gallery_comparison import complete_support, mix
from neurodisc_benchmark import sha256, write_json


OLD = "Coverage-maximin (original)"
ARCHIVE = "crossmodal_coverage_v3"
FEATURES = "crossmodal_audit_20261126"
DATASETS = ("coco", "flickr30k", "flickr8k_audio")
EPS = 3e-7


def read_design(path):
    with np.load(path, allow_pickle=False) as z:
        protocols = {}
        for i, name in enumerate(z["protocol_names"]):
            groups = z[f"groups_{i}"]
            mass = z[f"probability_{i}"]
            uniform = float(z[f"uniform_{i}"])
            protocols[str(name)] = weighted_gallery(groups, mass, groups.shape[1], uniform)
        return z["ids"], protocols


def original_support(edges, raw, required, width, seed):
    n = len(edges[0])
    rng = np.random.default_rng(seed)
    mean = edges.mean(axis=0)
    needed = np.any(required | required.transpose(0, 2, 1), axis=0)
    primary = greedy_partition(raw[0], width, rng.permutation(n))
    robust = greedy_partition(mean, width, rng.permutation(n))
    cover = balanced_support(needed, width, seed, mean)
    extras = [greedy_partition(a, width, rng.permutation(n))
              for a in [*edges, mean, raw[0]] for _ in range(4)]
    return [*cover, primary, robust, *extras], needed


def swap_refine(partition, affinity, rng, rounds):
    """Improve a partition by disjoint pairwise vertex swaps."""
    groups = partition.copy()
    width = groups.shape[1]
    for _ in range(rounds):
        pairs = rng.permutation(len(groups))[:2*(len(groups)//2)].reshape(-1, 2)
        left, right = pairs.T
        i, j = rng.integers(width, size=(2, len(pairs)))
        a, b = groups[left, i], groups[right, j]
        change = (affinity[b[:, None], groups[left]] - affinity[a[:, None], groups[left]]
                + affinity[a[:, None], groups[right]] - affinity[b[:, None], groups[right]]).sum(axis=1)
        change -= 2*affinity[a, b] - affinity[a, a] - affinity[b, b]
        take = change > 1e-10
        groups[left[take], i[take]], groups[right[take], j[take]] = b[take], a[take]
    return np.sort(groups, axis=1)


def add_support(edges, required, original, reference, width, seed, count, passes):
    stat = geometry_metrics(edges, reference[0], required, reference[1], spaces=SPACES)
    hardness = np.array([stat["target_hardness_by_space"][x] for x in SPACES])
    rng = np.random.default_rng(seed + 981)
    vulnerable = np.maximum(0., np.quantile(hardness, .25, axis=1)[:, None] - hardness)
    focus = vulnerable.max(axis=0)
    focus /= max(focus.max(), 1e-9)
    mean = edges.mean(axis=0)
    candidates = list(original)
    for i in range(count):
        space = i % (len(edges) + 2)
        affinity = [*edges, mean, edges.min(axis=0)][space]
        weight = 1 + (1 + (i//5) % 4) * (focus[:, None] + focus)
        # Give historically easy targets first choice in a subset of the partitions.
        order = np.argsort(-focus + rng.uniform(0., .25 + .25*(i % 4), len(focus)))
        start = greedy_partition(affinity, width, order)
        candidates.append(swap_refine(start, affinity * weight, rng, passes))
    needed = np.any(required | required.transpose(0, 2, 1), axis=0)
    candidates.extend(balanced_support(needed, width, seed+112, mean*(1+focus[:, None]+focus)))
    for j in range(min(count//3, len(original))):
        candidates.append(swap_refine(original[-1-j], mean, rng, passes*2))
    unique = {}
    n = len(mean)
    for part in candidates:
        np.testing.assert_array_equal(np.sort(part.ravel()), np.arange(n))
        order = np.argsort(part[:, 0]); part = part[order]
        unique[part.tobytes()] = part
    return list(unique.values())


@dataclass
class Portfolio:
    """Shape depends on whether weights are placed on partitions or individual galleries."""
    groups: np.ndarray
    width: int
    eq: csr_matrix
    rhs: np.ndarray
    ub: csr_matrix
    limits: np.ndarray
    hardness: list
    partitions: int | None = None
    mixtures: tuple = ()

    @property
    def n_weights(self):
        return self.eq.shape[1]

    def decode(self, weights):
        n_mixtures = len(self.mixtures)
        explicit = weights[:len(weights)-1-n_mixtures]
        if self.partitions is not None:
            explicit = np.repeat(explicit/self.partitions, self.partitions)
        uniform = float(weights[-1])
        if not self.mixtures:
            return weighted_gallery(self.groups, explicit, self.width, uniform)
        groups, masses = [self.groups], [explicit]
        for fraction,(design,portion) in zip(weights[len(weights)-1-n_mixtures:-1],self.mixtures,strict=True):
            groups.append(design.groups)
            masses.append(design.probabilities*fraction)
            uniform += float(fraction)*portion
        return weighted_gallery(np.vstack(groups),np.concatenate(masses),self.width,uniform)


def portfolio(edges, required, width, partitions=None, groups=None):
    if partitions is None:
        eq, rhs, ub, limits, hardness, _ = distribution(edges, width, required, groups)
        return Portfolio(groups, width, eq.tocsr(), rhs, ub.tocsr(), limits, [h.tocsr() for h in hardness])
    n = len(edges[0])
    count = len(partitions[0])
    groups = np.vstack(partitions)
    p = len(partitions)
    expansion = csr_matrix((np.ones(len(groups)), (np.arange(len(groups)), np.repeat(np.arange(p), count))),
                           (len(groups), p))
    hard = []
    for edge in edges:
        weights = edge_means(edge, groups).reshape(p, n)
        order = np.argsort(groups.reshape(p, n), axis=1)
        target = np.take_along_axis(weights, order, axis=1)
        hard.append(csr_matrix(np.column_stack((target.T, edge.sum(axis=1)/(n-1)))))
    needed = np.any(required | required.transpose(0, 2, 1), axis=0)
    pairs = (pair_rows(groups, n, needed) @ expansion).tocsr()
    floor = (width-1)/(n-1)
    ub = -hstack([pairs, csr_matrix(np.full((pairs.shape[0], 1), floor))], format="csr")
    eq = csr_matrix(np.ones((1, p+1)))
    return Portfolio(groups, width, eq, np.ones(1), ub, np.full(ub.shape[0], -floor), hard, count)


def exact_marginals(protocol, n):
    """Repair rounded LP reference marginals before reusing them as LP columns."""
    design,uniform=protocol
    width=design.groups.shape[1]
    original_mass=design.probabilities.sum()+uniform
    weights=design.probabilities/original_mass
    uniform/=original_mass
    q=np.bincount(design.groups.ravel(),np.repeat(weights,width),minlength=n)+uniform*width/n
    if np.allclose(q,width/n,rtol=0,atol=1e-13):
        return weighted_gallery(design.groups,weights,width,uniform),0.
    # Scale the original distribution to leave a residual with valid inclusion
    # probabilities. Systematic sampling gives its exact weighted K-sets.
    target=width/n
    repair=max(float((1-target/np.maximum(q,1e-20)).max()),
               float(((target-q)/np.maximum(1-q,1e-20)).max()),0.)+1e-8
    if repair>1e-3:
        raise ValueError(f"Reference marginal repair exceeds numerical tolerance: {repair}")
    inclusion=(target-(1-repair)*q)/repair
    assert np.all(inclusion>=0.) and np.all(inclusion<=1.)
    limits=np.r_[0.,np.cumsum(inclusion)]
    np.testing.assert_allclose(limits[-1],width,rtol=0,atol=1e-6)
    limits[-1]=width
    endpoints=np.unique(np.r_[0.,1.,np.mod(limits,1.)])
    interval=np.diff(endpoints)
    offsets=(endpoints[:-1]+endpoints[1:])/2
    groups=np.searchsorted(limits[1:],offsets[:,None]+np.arange(width),side="right")
    assert np.all(np.diff(groups,axis=1)>0)
    corrected=weighted_gallery(np.vstack([design.groups,groups]),
                               np.r_[(1-repair)*weights,repair*interval],width,(1-repair)*uniform)
    return corrected,repair


def extend_portfolio(support, edges, required, mixture_columns):
    """Add fixed uniform-marginal protocols as linear probability components."""
    width=support.width
    n=len(edges[0]); floor=(width-1)/(n-1)
    needed=np.any(required|required.transpose(0,2,1),axis=0)
    left,right=np.nonzero(np.triu(needed,1))
    cover,hardness=[],[]
    for design,uniform in mixture_columns:
        rates=n*role_probabilities(design,n)
        rates += uniform*floor*(1-np.eye(n))
        np.testing.assert_allclose(rates.sum(axis=1),width-1,rtol=0,atol=1e-7)
        cover.append(-rates[left,right])
        hardness.append((edges*rates).sum(axis=2)/(width-1))
    column=lambda matrix, data: hstack((matrix[:,:-1],csr_matrix(np.column_stack(data)),matrix[:,-1]),format="csr")
    return Portfolio(support.groups,width,csr_matrix(np.ones((1,support.n_weights+len(mixture_columns)))),
        support.rhs,column(support.ub,cover),support.limits,
        [column(h,[x[i] for x in hardness]) for i,h in enumerate(support.hardness)],support.partitions,tuple(mixture_columns))


class GeometryLP:
    """An exact row-generation formulation of the original D and ETG metrics."""

    def __init__(self, support):
        self.support = support
        self.w = support.n_weights
        self.s, self.d, self.e, self.t, self.r = range(self.w, self.w+5)
        self.nvars = self.w + 5
        self.means = [csr_matrix(space.mean(axis=0)) for space in support.hardness]
        self.cover = hstack((support.ub, csr_matrix((support.ub.shape[0], 5))), format="csr")
        self.eq = hstack((support.eq, csr_matrix((support.eq.shape[0], 5))), format="csr")
        self.rows = [self.row(-mean, self.s, 1) for mean in self.means]
        self.terms = [("S", index, None) for index in range(len(self.means))]
        self.used = set()
        self.tail_count = support.hardness[0].shape[0] // 10
        if self.tail_count*10 != support.hardness[0].shape[0]:
            raise ValueError("ETG cutting planes require an integer 10% tail")

    def warm_from(self, earlier):
        for kind,index,ids in earlier.terms:
            space = self.support.hardness[index]
            if kind == "D":
                self.rows.append(self.row(space[ids[0]]-space[ids[1]],self.d,-1))
            elif kind == "E":
                vector = csr_matrix(space[list(ids)].mean(axis=0))
                self.rows.append(self.row(self.means[index]-vector,self.e,-1))
            elif kind == "T":
                vector = csr_matrix(space[list(ids)].mean(axis=0))
                self.rows.append(self.row(-vector,self.t,1))
            else:
                continue
            self.terms.append((kind,index,ids))
        self.used.update(earlier.used)

    def row(self, weights, index, value):
        return hstack((weights, csr_matrix(([value], ([0], [index-self.w])), shape=(1, 5))), format="csr")

    def cost(self, *terms):
        c = np.zeros(self.nvars)
        for index, value in terms:
            c[index] = value
        return c

    def separate(self, x):
        added = 0
        for index, (space, mean) in enumerate(zip(self.support.hardness, self.means, strict=True)):
            h = space @ x[:self.w]
            order = np.argsort(h, kind="stable")
            low, high = order[0], order[-1]
            if h[high]-h[low] > x[self.d]+EPS:
                for a in order[-3:]:
                    for b in order[:3]:
                        tag = ("D", index, int(a), int(b))
                        if tag not in self.used:
                            self.used.add(tag)
                            self.rows.append(self.row(space[int(a)]-space[int(b)], self.d, -1))
                            self.terms.append(("D",index,(int(a),int(b))))
                            added += 1
            bottom = order[:self.tail_count]
            tail = float(h[bottom].mean())
            if h.mean()-tail > x[self.e]+EPS or tail < x[self.t]-EPS:
                variant = tuple(sorted(bottom.tolist()))
                tag = ("tail", index, variant)
                if tag not in self.used:
                    self.used.add(tag)
                    vector = csr_matrix(space[bottom].mean(axis=0))
                    self.rows.append(self.row(mean-vector, self.e, -1))
                    self.rows.append(self.row(-vector, self.t, 1))
                    self.terms.extend([("E",index,variant),("T",index,variant)])
                    added += 2
        return added

    def solve(self, c, *, seconds, floor=None, cap=None, max_etg=None, goals=None, weights=None,
              regret=None, exact_space=None):
        started = perf_counter()
        self.optimal = None
        bounds = [(0., 1.)] * self.nvars
        if floor is not None:
            bounds[self.s] = (float(floor)-EPS, 1.)
        if cap is not None:
            bounds[self.d] = (0., float(cap)+EPS)
        if max_etg is not None:
            bounds[self.e] = (0., float(max_etg)+EPS)
        if regret is not None:
            bounds[self.r] = (0., regret+EPS)
        goal_rows, limits = [], []
        if goals is not None:
            for metric, sign, goal, weight in zip((self.s,self.d,self.e), REGRET, goals, weights, strict=True):
                goal_rows.append(csr_matrix(self.cost((metric, sign*weight), (self.r, -1.))))
                limits.append(float(sign*goal*weight))
        if exact_space is not None:
            goal_rows.append(self.row(self.means[exact_space],self.s,0.))
            limits.append(float(floor)+EPS)
        bound = None
        for step in range(1, 501):
            remain = seconds - (perf_counter()-started)
            if remain <= 0:
                break
            ub = vstack([self.cover, *self.rows, *goal_rows], format="csc")
            rights = np.r_[self.support.limits, np.zeros(len(self.rows)), limits]
            result = linprog(c, A_eq=self.eq, b_eq=self.support.rhs, A_ub=ub, b_ub=rights, bounds=bounds,
                method="highs-ds", options={"threads":1,"time_limit":remain,
                    "primal_feasibility_tolerance":1e-8, "dual_feasibility_tolerance":1e-8})
            if result.status == 2:
                return None, dict(status="infeasible_on_support", seconds=perf_counter()-started,
                                  iterations=step, lower_bound=bound)
            if not result.success:
                if result.status != 1:
                    raise RuntimeError(result.message)
                break
            bound = float(result.fun)
            if self.separate(result.x) == 0:
                self.optimal = result
                return result.x, dict(status="optimal_on_support", iterations=step, lower_bound=bound,
                                      seconds=perf_counter()-started, cuts=len(self.rows))
        return None, dict(status="time_or_iteration_limit", iterations=step, lower_bound=bound,
                          seconds=perf_counter()-started, cuts=len(self.rows))


def exposure_gram(support):
    load = support.partitions
    if load is None:
        raise ValueError("Exposure smoothing uses complete partitions")
    n, width = load*support.width, support.width
    groups = support.groups
    slots = list(combinations(range(width),2))
    p = len(groups)//load
    mapping = csr_matrix((np.ones(len(groups)*len(slots)),
        (np.concatenate([groups[:,i]*n+groups[:,j] for i,j in slots]),
         np.tile(np.repeat(np.arange(p), load), len(slots)))), (n*n,p))
    components, scale = [mapping], [*np.ones(p)]
    for design,uniform in support.mixtures:
        local=design.groups
        rows=np.concatenate([local[:,i]*n+local[:,j] for i,j in slots])
        values=np.tile(design.probabilities*n/width,len(slots))
        components.append(csr_matrix((values,(rows,np.zeros(len(rows),dtype=int))),(n*n,1)))
        scale.append(1-uniform)
    mapping=hstack(components,format="csr")
    gram = np.zeros((support.n_weights,support.n_weights))
    floor = (width-1)/(n-1)
    gram[:-1,:-1] = (mapping.T @ mapping).toarray() - (n*(n-1)/2)*floor*floor*np.outer(scale,scale)
    return gram


def swap_best(groups, affinity, rng, rounds):
    """Try all slot exchanges for disjoint pairs of galleries."""
    groups = groups.copy()
    width = groups.shape[1]
    for _ in range(rounds):
        left,right = rng.permutation(len(groups))[:2*(len(groups)//2)].reshape(-1,2).T
        a,b = groups[left], groups[right]
        cross = affinity[a[:,:,None],b[:,None,:]]
        first = cross.sum(axis=2) - affinity[a[:,:,None],a[:,None,:]].sum(axis=2)
        second = cross.sum(axis=1) - affinity[b[:,:,None],b[:,None,:]].sum(axis=2)
        delta = first[:,:,None]+second[:,None,:]-2*cross
        slot = delta.reshape(len(left),-1).argmax(axis=1)
        i,j = np.divmod(slot,width)
        take = delta[np.arange(len(i)),i,j] > 1e-10
        groups[left[take],i[take]],groups[right[take],j[take]] = b[take,j[take]],a[take,i[take]]
    return np.sort(groups,axis=1)


def price_partitions(lp, edges, required, partitions, rng, proposals):
    """Use LP dual prices to add geometry-only, negative-reduced-cost partitions."""
    fit=lp.optimal
    width=lp.support.width
    n=len(edges[0])
    cover=lp.cover.shape[0]
    marginal=fit.ineqlin.marginals
    left,right=np.nonzero(np.triu(np.any(required|required.transpose(0,2,1),axis=0),1))
    affinity=np.zeros((n,n))
    affinity[left,right]=affinity[right,left]=-marginal[:cover]
    price=np.zeros((len(edges),n))
    for (kind,index,ids),value in zip(lp.terms,marginal[cover:cover+len(lp.terms)],strict=True):
        if kind in ("S","E"):
            price[index] += (-1 if kind=="S" else 1)*value/n
        if kind=="D":
            price[index,ids[0]] += value
            price[index,ids[1]] -= value
        if kind in ("E","T"):
            price[index,list(ids)] -= value/lp.tail_count
    for edge, row in zip(edges,price,strict=True):
        affinity += edge*(row[:,None]+row)/(width-1)
    equality=float(fit.eqlin.marginals[0])
    current=np.asarray(partitions)
    i,j=np.triu_indices(width,1)
    def value(groups):
        return float(affinity[groups[:,i],groups[:,j]].sum())
    known={part.tobytes() for part in partitions}
    values=np.array([value(p) for p in current])
    expected=-equality-values
    observed=(fit.lower.marginals+fit.upper.marginals)[:lp.w-1]
    np.testing.assert_allclose(expected,observed,rtol=0.,atol=2e-7)
    local=affinity.copy();np.fill_diagonal(local,-np.inf)
    best_each=np.partition(local,-(width-1),axis=1)[:,-(width-1):]
    upper_bound=.5*float(best_each.sum())
    global_lower=float(fit.fun)-max(0.,equality+upper_bound)
    priority=best_each.sum(axis=1)
    spread=max(float(np.std(priority)),1e-12)
    extra=[]
    largest=float(values.max())
    for k in range(proposals):
        if k%4 == 3:
            start=current[np.argsort(-values)[(k//4)%min(8,len(values))]]
        else:
            order=np.argsort(-priority+rng.normal(0,spread*(.15+.35*(k%3)),n))
            start=greedy_partition(affinity,width,order)
        found=swap_best(start,affinity,rng,80)
        found=found[np.argsort(found[:,0])]
        gain=value(found)
        largest=max(largest,gain)
        if equality+gain > 1e-7 and found.tobytes() not in known:
            extra.append(found)
            known.add(found.tobytes())
    return extra,dict(found=len(extra),best_price=float(equality+largest),
                      relaxed_upper_price=float(equality+upper_bound),
                      globally_valid_objective_lower_bound=max(0.,global_lower))


def smooth(lp, x, seconds, constraints):
    started = perf_counter(); trace = []
    gram = exposure_gram(lp.support)
    before = .5*float(x[:lp.w] @ gram @ x[:lp.w])
    for _ in range(4):
        c = np.r_[gram @ x[:lp.w], np.zeros(5)]
        y, info = lp.solve(c, seconds=max(0., seconds-(perf_counter()-started)), **constraints)
        trace.append(info)
        if y is None:
            break
        step = y-x
        gain = -float(c @ step)
        if gain < 1e-8:
            break
        fraction = np.clip(gain/max(1e-20, step[:lp.w] @ gram @ step[:lp.w]),0.,1.)
        x = x + fraction*step
    return x, dict(status="smoothing_completed", seconds=perf_counter()-started,
                   cost_before=before, cost_after=.5*float(x[:lp.w] @ gram @ x[:lp.w]), trace=trace)


def metrics_at(edges, req, protocol, stat, target, uniform):
    if stat[FIELDS[0]] <= target+EPS:
        return stat
    fraction = (target-uniform)/(stat[FIELDS[0]]-uniform)
    return evaluate_geometry(edges, req, mix(*protocol,float(fraction)))


def make_config(path):
    defaults = dict(base_seconds=4., expanded_seconds=12., long_seconds=50., full_seconds=40.,
                    extra_partitions=40, swap_passes=32, etg_tolerance=1e-5,
                    weighted_etg=[1,2,5,10], weighted_d=[1,2], pareto_steps=[0., .33, .66, .95],
                    pricing_rounds=4, pricing_candidates=15, pricing_seconds=35., total_seconds=60.)
    return defaults if path is None else {**defaults, **json.loads(path.read_text(encoding="utf-8"))}


def optimize_pool(edges, raw, width, seed, archived, config):
    started = perf_counter()
    req = hard_neighbors(edges, width)
    original_metrics = {name: evaluate_geometry(edges, req, value) for name,value in archived.items()}
    old = original_metrics[COVERAGE]
    floor, original_cap = (old[k] for k in FIELDS[:2])
    sh = original_metrics[f"{SYMMETRIC} matched / {SYMMETRIC}"]
    strong = original_metrics[f"{ROBUST} matched / {ROBUST}"]
    target_d = min(original_cap, sh[FIELDS[1]], strong[FIELDS[1]])
    target_e = min(sh[FIELDS[2]], strong[FIELDS[2]])
    uniform = original_metrics[UNIFORM][FIELDS[0]]
    n = len(edges[0]); photos = np.arange(n)
    scores = raw[0].copy(); np.fill_diagonal(scores,-np.inf)
    anchor = np.sort(np.column_stack((photos,np.argsort(-scores,axis=1,kind="stable")[:,:width-1])),axis=1)
    anchor = GalleryDesign(anchor,np.full(n,1/n),anchor==photos[:,None])
    anchor_metrics = evaluate_geometry(edges,req,(anchor,0.))
    legacy_goals = tuple(func(anchor_metrics[f],original_metrics[UNIFORM][f])
                         for f,func in zip(FIELDS,(max,min,min),strict=True))
    baselines_goals = (floor,target_d,target_e)
    base, required = original_support(edges, raw, req, width, seed)
    base_support = portfolio(edges,req,width,partitions=base)
    seconds_base = perf_counter()-started
    expanded = add_support(edges,req,base,archived[COVERAGE],width,seed,
                           config["extra_partitions"],config["swap_passes"])
    more_support = portfolio(edges,req,width,partitions=expanded)
    seconds_expanded = perf_counter()-started-seconds_base
    attempts, eligible = {}, {"original": (archived[COVERAGE],old)}

    def record(name, solution, state, lp):
        attempts[name] = state
        if solution is None:
            return None
        protocol = lp.support.decode(solution[:lp.w])
        stat = evaluate_geometry(edges,req,protocol)
        if stat["hard_coverage"] != 1. or stat["frequency_bias"] >= 1e-7 or stat["leakage"] >= 1e-7:
            raise ValueError((name,"core constraint",stat))
        if stat[FIELDS[0]] < solution[lp.s]-1e-6 or stat[FIELDS[1]] > solution[lp.d]+1e-6 or stat[FIELDS[2]] > solution[lp.e]+1e-6:
            raise ValueError((name,"row-generation residual",stat,solution[-5:].tolist()))
        state.update(metrics=stat, at_old_similarity=metrics_at(edges,req,protocol,stat,floor,uniform),
                     weights_sha256=__import__("hashlib").sha256(solution[:lp.w].tobytes()).hexdigest())
        if stat[FIELDS[0]] >= floor-1e-6 and stat[FIELDS[1]] <= original_cap+1e-6:
            eligible[name] = (protocol,stat)
        return protocol

    def solve(name, lp, objective, seconds, **constraints):
        x, state = lp.solve(objective,seconds=seconds,**constraints)
        state.update(constraints=constraints, weights=len(lp.support.groups),n_decision_weights=lp.w)
        record(name,x,state,lp)
        return x,state

    initial = GeometryLP(base_support)
    revised = GeometryLP(more_support)
    primary_solves = (("original_support",initial,config["base_seconds"]),("expanded",revised,config["expanded_seconds"]))
    for tag,lp,seconds in primary_solves:
        ecost, scost, tcost = (lp.cost((metric,sign)) for metric,sign in ((lp.e,1),(lp.s,-1),(lp.t,-1)))
        solve(f"{tag}:ETG-strict",lp,ecost,seconds,floor=floor,cap=target_d)
        result,_ = solve(f"{tag}:ETG-preserve-D",lp,ecost,seconds,floor=floor,cap=original_cap)
        solve(f"{tag}:lower-tail",lp,tcost,seconds,floor=floor,cap=original_cap)
        solve(f"{tag}:S-ceiling",lp,scost,seconds,cap=original_cap)
        if result is not None and tag == "expanded":
            x,state = smooth(lp,result,seconds,{"floor":floor,"cap":original_cap,
                "max_etg":float(result[lp.e])+config["etg_tolerance"]})
            record("expanded:ETG-then-smooth",x,state,lp)

    # Compare the original geometric thresholds with thresholds taken from both SH controls.
    for label,goals in (("legacy",legacy_goals),("SH",baselines_goals)):
        for d in config["weighted_d"]:
            for e in config["weighted_etg"]:
                wt = [1,d,e]
                rcost = revised.cost((revised.r,1))
                solve(f"expanded:{label}-maximin-D{d}-E{e}",revised,rcost,config["expanded_seconds"],goals=goals,weights=wt)
    if width == 4:
        wt = [1,1,1]
        x,_ = solve("original_support:legacy-nosmooth",initial,initial.cost((initial.r,1)),config["expanded_seconds"],
                    goals=legacy_goals,weights=wt)
        if x is not None:
            x,state = smooth(initial,x,config["expanded_seconds"],{"goals":legacy_goals,"weights":wt,"regret":float(x[initial.r])})
            record("original_support:legacy-smooth",x,state,initial)

    # Revisit the main objective at a longer budget on the same support, then vary S and D.
    ecost=revised.cost((revised.e,1))
    solve("expanded:ETG-long",revised,ecost,config["long_seconds"],floor=floor,cap=original_cap)
    ceiling=attempts["expanded:S-ceiling"].get("metrics",old)[FIELDS[0]]
    for idx,fraction in enumerate(config["pareto_steps"]):
        for cap_index,cap in enumerate(sorted(set([target_d,original_cap]))):
            s=floor+max(0.,ceiling-floor)*fraction
            solve(f"expanded:Pareto-S{idx}-D{cap_index}",revised,ecost,config["expanded_seconds"],floor=s,cap=cap)

    # Permit individual gallery weights on the expanded candidate set. Incidence rows
    # retain exact target marginals. The comparison isolates the partition restriction.
    elapsed=0.
    if config["full_seconds"] > 0:
        t0=perf_counter()
        original_candidates=library(edges,width,{"Target-Hard":anchor},per_photo=4)
        groups=np.unique(np.vstack([original_candidates,*expanded]),axis=0)
        groups=complete_support(edges,groups,required,width)
        full=GeometryLP(portfolio(edges,req,width,groups=groups))
        elapsed=perf_counter()-t0
        for metric,bound in (("ETG-strict",target_d),("ETG-preserve-D",original_cap)):
            solve(f"full:{metric}",full,full.cost((full.e,1)),config["full_seconds"],floor=floor,cap=bound)

    def rank(name):
        protocol, stat = eligible[name]
        # Compare both controls at the proposal's actual S. Uses image geometry only.
        reference = {UNIFORM:archived[UNIFORM], SYMMETRIC:archived[SYMMETRIC], ROBUST:archived[ROBUST], COVERAGE:protocol}
        reference_m = {**original_metrics,COVERAGE:stat}
        gaps=[]
        for baseline in (SYMMETRIC,ROBUST):
            match,_=same_similarity_pair(reference,reference_m,baseline)
            before,after=map(lambda design:evaluate_geometry(edges,req,design),match.values())
            gaps.append(after[FIELDS[2]]-before[FIELDS[2]])
        return max(gaps),stat[FIELDS[2]],-stat[FIELDS[0]],stat[FIELDS[1]],name

    order=sorted(eligible,key=rank)
    selected=order[0]
    chosen=eligible[selected][0]
    protocols={k:archived[k] for k in (UNIFORM,SYMMETRIC,ROBUST)}
    protocols.update({OLD:archived[COVERAGE],COVERAGE:chosen})
    metrics={k:evaluate_geometry(edges,req,p) for k,p in protocols.items()}
    for baseline in (SYMMETRIC,ROBUST):
        match,common=same_similarity_pair(protocols,metrics,baseline)
        result={k:evaluate_geometry(edges,req,p) for k,p in match.items()}
        np.testing.assert_allclose([s[FIELDS[0]] for s in result.values()],common,rtol=0,atol=1e-7)
        assert result[f"{baseline} matched / {COVERAGE}"]["hard_coverage"] == 1.
        metrics.update(result)
        protocols.update(match)
    for stat in metrics.values():
        assert stat["leakage"] < 1e-7 and stat["frequency_bias"] < 1e-7
    # Store both the selected recipe and the best independently certified ETG values
    # from each support. Broader global clique optimality is not claimed.
    method_seconds=attempts.get(selected,{}).get("seconds",0.)
    fee = (elapsed if selected.startswith("full:") else 0.) + (0. if selected.startswith("original_support:") else seconds_expanded)
    elapsed_total=perf_counter()-started
    return protocols, dict(metrics=metrics,attempts=attempts,selected=selected,geometric_order=order,
        support_partitions={"original":len(base),"expanded":len(expanded)},
        constraints=dict(floor=float(floor),original_cap=float(original_cap),strict_cap=float(target_d),
            stronger_etg=float(target_e),legacy_goals=legacy_goals,sh_goals=baselines_goals),
        original_reference=original_metrics,global_s_upper_bound=similarity_ceiling(edges,width),
        shared_library_seconds=seconds_base,refinement_library_seconds=seconds_expanded+elapsed,
        selected_standalone_seconds=method_seconds+fee,exploration_seconds=elapsed_total)


def refine_pool(edges, raw, width, seed, frozen, previous, config):
    started=perf_counter()
    req=hard_neighbors(edges,width)
    floor=previous["constraints"]["floor"]
    strict=previous["constraints"]["strict_cap"]
    cap=previous["constraints"]["original_cap"]
    seconds=config["pricing_seconds"]
    base,_=original_support(edges,raw,req,width,seed)
    source_config=previous["config"]
    expanded=add_support(edges,req,base,frozen[OLD],width,seed,
                         source_config["extra_partitions"],source_config["swap_passes"])
    support_generation=perf_counter()-started
    test_candidates={"previous":frozen[COVERAGE]}
    attempts={}

    def keep(label, lp, solution, info):
        attempts[label]=info
        if solution is None:
            return
        prop=lp.support.decode(solution[:lp.w])
        stat=evaluate_geometry(edges,req,prop)
        if stat["hard_coverage"] != 1. or stat["frequency_bias"] >= 1e-7 or stat["leakage"] >= 1e-7:
            raise ValueError((label,"core constraint",stat))
        if stat[FIELDS[0]] < solution[lp.s]-1e-6 or stat[FIELDS[1]] > solution[lp.d]+1e-6 or stat[FIELDS[2]] > solution[lp.e]+1e-6:
            raise ValueError((label,"row-generation residual",stat))
        info["metrics"]=stat
        elapsed=perf_counter()-started
        info["cumulative_seconds"]=elapsed
        if stat[FIELDS[0]] >= floor-1e-6 and stat[FIELDS[1]] <= cap+1e-6:
            test_candidates[label]=prop

    rng=np.random.default_rng(seed+1832)
    incumbent_s=previous["metrics"][COVERAGE][FIELDS[0]]
    # First reduce the gap near the original S, then add columns near the improved S.
    pivot=(floor+incumbent_s)/2
    lp=GeometryLP(portfolio(edges,req,width,partitions=expanded))
    rounds=config["pricing_rounds"]
    for step in range(rounds+1 if rounds else 0):
        new=GeometryLP(portfolio(edges,req,width,partitions=expanded))
        if step:
            new.warm_from(lp)
        lp=new
        level=pivot if step%2 else floor
        x,info=lp.solve(lp.cost((lp.e,1)),seconds=seconds,floor=level,cap=strict)
        keep(f"pricing-{step}:strict",lp,x,info)
        if x is None or strict < cap-1e-7:
            x,info=lp.solve(lp.cost((lp.e,1)),seconds=seconds,floor=level,cap=cap)
            keep(f"pricing-{step}:preserve-D",lp,x,info)
        if step==rounds:
            break
        if x is None:
            # Recover a certified master at a generous budget before pricing.
            x,info=lp.solve(lp.cost((lp.e,1)),seconds=seconds*2,floor=floor,cap=cap)
            keep(f"pricing-{step}:retry",lp,x,info)
        if x is None:
            break
        columns,state=price_partitions(lp,edges,req,expanded,rng,config["pricing_candidates"])
        info["pricing"]=state
        print(f"    pricing round {step}: {len(columns)} partitions, bound={state['globally_valid_objective_lower_bound']:.4f}",flush=True)
        if not columns:
            break
        expanded.extend(columns)
    # Solve three active-space faces at exact S. S=min(mean_space) is otherwise only lower bounded.
    levels=sorted(set((floor,pivot,incumbent_s)))
    for level_number,level in enumerate(levels if rounds else []):
        for space in range(len(edges)):
            x,info=lp.solve(lp.cost((lp.e,1)),seconds=seconds,floor=level,cap=cap,exact_space=space)
            keep(f"exact-S-{level_number}-space-{space}",lp,x,info)
    for label,d in (("strict",strict),("preserve",cap)) if rounds else ():
        x,info=lp.solve(lp.cost((lp.e,1)),seconds=seconds,floor=floor,cap=d)
        keep(f"priced-minETG-{label}",lp,x,info)
        if x is not None and label=="preserve":
            smoothed,info=smooth(lp,x,seconds,dict(floor=floor,cap=d,max_etg=float(x[lp.e])+config["etg_tolerance"]))
            keep("priced-ETG-then-smooth",lp,smoothed,info)

    # The controls are themselves uniform-marginal designs, so they can serve
    # as geometry-only columns. Required pair constraints still apply to the mixture.
    components={name:exact_marginals(frozen[name],len(edges[0]))
                for name in (ROBUST,SYMMETRIC,OLD,COVERAGE)}
    hybrid=GeometryLP(extend_portfolio(lp.support,edges,req,[value[0] for value in components.values()]))
    hybrid.warm_from(lp)
    ecost=hybrid.cost((hybrid.e,1))
    for num,level in enumerate(levels):
        for name,d in (("strict",strict),("preserve",cap)):
            x,info=hybrid.solve(ecost,seconds=seconds,floor=level,cap=d)
            keep(f"hybrid-ETG-S{num}-{name}",hybrid,x,info)
        if num==0:
            for space in range(len(edges)):
                x,info=hybrid.solve(ecost,seconds=seconds,floor=level,cap=cap,exact_space=space)
                keep(f"hybrid-exact-S-space-{space}",hybrid,x,info)
    threshold=previous["constraints"]["stronger_etg"]
    x,info=hybrid.solve(hybrid.cost((hybrid.s,-1)),seconds=seconds,floor=floor,cap=cap,max_etg=threshold)
    keep("hybrid-max-S-with-strong-ETG",hybrid,x,info)

    protocols={k:frozen[k] for k in (UNIFORM,SYMMETRIC,ROBUST,OLD)}
    reference={k:evaluate_geometry(edges,req,g) for k,g in protocols.items()}
    scores={}
    for label,candidate in test_candidates.items():
        score=evaluate_geometry(edges,req,candidate)
        comparisons=[]
        for baseline in (SYMMETRIC,ROBUST):
            match,_=same_similarity_pair({**protocols,COVERAGE:candidate},{**reference,COVERAGE:score},baseline)
            before,after=[evaluate_geometry(edges,req,p) for p in match.values()]
            comparisons.append(after[FIELDS[2]]-before[FIELDS[2]])
        scores[label]=(max(comparisons),score[FIELDS[2]],-score[FIELDS[0]],score[FIELDS[1]],label)
    selected=min(scores,key=scores.__getitem__)
    protocols[COVERAGE]=test_candidates[selected]
    metrics={**reference,COVERAGE:evaluate_geometry(edges,req,protocols[COVERAGE])}
    for baseline in (SYMMETRIC,ROBUST):
        match,common=same_similarity_pair(protocols,metrics,baseline)
        result={k:evaluate_geometry(edges,req,p) for k,p in match.items()}
        np.testing.assert_allclose([s[FIELDS[0]] for s in result.values()],common,rtol=0,atol=1e-7)
        assert result[f"{baseline} matched / {COVERAGE}"]["hard_coverage"] == 1.
        metrics.update(result)
        protocols.update(match)
    for name,stat in metrics.items():
        assert stat["leakage"] < 1e-7 and stat["frequency_bias"] < 1e-7,name
    cumulative=attempts.get(selected,{}).get("cumulative_seconds",0.)
    record={**previous,"metrics":metrics,"refinement_attempts":attempts,"refinement_selected":selected,
            "post_pricing_partitions":len(expanded),"geometry_scores":scores,"refinement_config":config,
            "mixture_marginal_repair_mass":{name:value[1] for name,value in components.items()},
            "refinement_support_seconds":support_generation,"refinement_exploration_seconds":perf_counter()-started,
            "revised_standalone_seconds":previous["selected_standalone_seconds"]+cumulative}
    return protocols,record


def refine(features, source, output, dataset, widths, config, indices=None):
    output.mkdir(parents=True,exist_ok=True)
    ids,geometry,pools=load_pools(features,dataset)
    for index,photos in enumerate(pools):
        if indices is not None and index+1 not in indices:
            continue
        views=[x[photos] for x in geometry]
        edges,raw=map(np.stack,zip(*(percentile_geometry(z) for z in views),strict=True))
        for width in widths:
            stem=f"pool-{index+1:02d}-k{width}"
            if (output/f"{stem}.json").exists():
                continue
            record=json.loads((source/f"{stem}.json").read_text(encoding="utf-8"))
            old_path=source/record["file"]
            digest=sha256(old_path)
            if digest!=record["sha256"]:
                raise ValueError(f"Unverified geometry at {old_path}")
            source_ids,previous=read_design(old_path)
            np.testing.assert_array_equal(source_ids,ids[photos])
            print(f"{dataset} pool={index+1} K={width}: dual-guided expansion",flush=True)
            protocols,result=refine_pool(edges,raw,width,SEED+index,previous,record,config)
            path=output/f"{stem}.npz"
            archive_design(path,ids[photos],protocols)
            result.update(file=path.name,sha256=sha256(path),previous_sha256=digest)
            write_json(output/f"{stem}.json",result)
            print(f"{dataset} pool={index+1} K={width}: {result['refinement_selected']}, "
                  f"ETG={result['metrics'][COVERAGE][FIELDS[2]]:.4f}",flush=True)


def budget_pool(edges,raw,width,seed,archived,config):
    """Try a fixed-budget construction directly from the archived references."""
    started=perf_counter()
    deadline=started+config["total_seconds"]
    req=hard_neighbors(edges,width)
    old_metrics={k:evaluate_geometry(edges,req,v) for k,v in archived.items()}
    old=old_metrics[COVERAGE]
    floor,cap=(old[k] for k in FIELDS[:2])
    strong=old_metrics[f"{ROBUST} matched / {ROBUST}"]
    weak=old_metrics[f"{SYMMETRIC} matched / {SYMMETRIC}"]
    strict=min(cap,weak[FIELDS[1]],strong[FIELDS[1]])
    goal=min(weak[FIELDS[2]],strong[FIELDS[2]])
    base,_=original_support(edges,raw,req,width,seed)
    expanded=add_support(edges,req,base,archived[COVERAGE],width,seed,
                         config["extra_partitions"],config["swap_passes"])
    columns=[exact_marginals(archived[key],len(edges[0])) for key in (SYMMETRIC,ROBUST,COVERAGE)]
    lp=GeometryLP(extend_portfolio(portfolio(edges,req,width,partitions=expanded),edges,req,
                                  [item[0] for item in columns]))
    build_seconds=perf_counter()-started
    top=min(old_metrics[k][FIELDS[0]] for k in (SYMMETRIC,ROBUST))
    design_grid=[("ETG-preserve",lp.e,1,dict(floor=floor,cap=cap)),
        ("ETG-strict",lp.e,1,dict(floor=floor,cap=strict)),
        ("ETG-mid-S",lp.e,1,dict(floor=(floor+top)/2,cap=cap)),
        ("S-with-ETG-cap",lp.s,-1,dict(floor=floor,cap=cap,max_etg=goal)),
        ("ETG-refine",lp.e,1,dict(floor=floor,cap=cap))]
    protocols={k:archived[k] for k in (UNIFORM,SYMMETRIC,ROBUST)}
    protocols[OLD]=archived[COVERAGE]
    control_metrics={k:old_metrics[k] for k in (UNIFORM,SYMMETRIC,ROBUST)}
    control_metrics[OLD]=old
    attempts={}
    variants={"original":(archived[COVERAGE],old)}
    for i,(label,metric,sign,constraints) in enumerate(design_grid):
        remaining=deadline-perf_counter()
        if remaining<=0:
            break
        x,state=lp.solve(lp.cost((metric,sign)),seconds=remaining/(len(design_grid)-i),**constraints)
        attempts[label]={**state,"constraints":constraints}
        if x is None:
            continue
        candidate=lp.support.decode(x[:lp.w])
        values=evaluate_geometry(edges,req,candidate)
        if values["hard_coverage"]!=1. or values["frequency_bias"]>=1e-7 or values["leakage"]>=1e-7:
            raise ValueError((label,"core constraints invalid",values))
        if values[FIELDS[2]]>x[lp.e]+1e-6 or values[FIELDS[1]]>x[lp.d]+1e-6:
            raise ValueError((label,"uncertified geometry",values))
        variants[label]=candidate,values
        attempts[label]["metrics"]=values

    def quality(name):
        design,values=variants[name]
        ds={**protocols,COVERAGE:design}; ms={**control_metrics,COVERAGE:values}
        excess=[]
        for k in (SYMMETRIC,ROBUST):
            pair,_=same_similarity_pair(ds,ms,k)
            a,b=[evaluate_geometry(edges,req,p) for p in pair.values()]
            excess.append(b[FIELDS[2]]-a[FIELDS[2]])
        return max(excess),values[FIELDS[2]],-values[FIELDS[0]],values[FIELDS[1]]

    best=min(variants,key=quality)
    protocols[COVERAGE],new=variants[best]
    metrics={**control_metrics,COVERAGE:new}
    for baseline in (SYMMETRIC,ROBUST):
        designs,shared=same_similarity_pair(protocols,metrics,baseline)
        protocols.update(designs)
        values={name:evaluate_geometry(edges,req,g) for name,g in designs.items()}
        np.testing.assert_allclose([x[FIELDS[0]] for x in values.values()],shared,rtol=0.,atol=1e-7)
        assert values[f"{baseline} matched / {COVERAGE}"]["hard_coverage"]==1.
        metrics.update(values)
    elapsed=perf_counter()-started
    return protocols,dict(metrics=metrics,attempts=attempts,selected=best,
        constraints=dict(floor=float(floor),original_cap=float(cap),strict_cap=float(strict),stronger_etg=float(goal)),
        exploration_seconds=elapsed,solver_wall_budget=config["total_seconds"],shared_library_seconds=build_seconds,
        selected_standalone_seconds=elapsed,marginal_repair_mass=[x[1] for x in columns])


def prepare(features, archived_dir, output, dataset, widths, config, indices=None, budget=False):
    output.mkdir(parents=True,exist_ok=True)
    ids, geometry, pools=load_pools(features,dataset)
    published=json.loads((archived_dir/"geometry.json").read_text(encoding="utf-8"))
    for index,photos in enumerate(pools):
        if indices is not None and index+1 not in indices:
            continue
        views=[x[photos] for x in geometry]
        edges,raw=map(np.stack,zip(*(percentile_geometry(z) for z in views),strict=True))
        for width in widths:
            stem=f"pool-{index+1:02d}-k{width}"
            if (output/f"{stem}.json").is_file():
                continue
            old_path=archived_dir/f"{stem}.npz"
            digest=sha256(old_path)
            if digest != published["pools"][index][str(width)]["sha256"]:
                raise ValueError(f"Original design no longer matches the archived hash: {old_path}")
            old_ids,archived=read_design(old_path)
            np.testing.assert_array_equal(old_ids,ids[photos])
            print(f"{dataset} pool={index+1} K={width}: geometry-only optimization",flush=True)
            run=budget_pool if budget else optimize_pool
            protocols,record=run(edges,raw,width,SEED+index,archived,config)
            path=output/f"{stem}.npz"
            archive_design(path,ids[photos],protocols)
            record.update(file=path.name,sha256=sha256(path),source_sha256=digest,config=config,
                          source_solver=published["pools"][index][str(width)]["solver"],
                          source_library_seconds=published["pools"][index][str(width)]["shared_library_seconds"])
            write_json(output/f"{stem}.json",record)
            old,new=map(record["metrics"].__getitem__,[OLD,COVERAGE])
            print(f"{dataset} pool={index+1} K={width}: {record['selected']}, "
                  f"ETG {old[FIELDS[2]]:.4f} -> {new[FIELDS[2]]:.4f}, S {old[FIELDS[0]]:.4f} -> {new[FIELDS[0]]:.4f}",flush=True)


def replay(features, output, dataset, widths):
    ids,_,pools=load_pools(features,dataset)
    blocks=[]
    for index,photos in enumerate(pools):
        pair={}
        for width in widths:
            stem=f"pool-{index+1:02d}-k{width}"
            record=json.loads((output/f"{stem}.json").read_text(encoding="utf-8"))
            path=output/record["file"]
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Frozen gallery changed before score replay: {path}")
            archived_ids,protocols=read_design(path)
            np.testing.assert_array_equal(archived_ids,ids[photos])
            pair[width]=protocols,record
        blocks.append((photos,pair))
    models=replay_dataset(features,ids,blocks,dataset)
    records=[{str(k): r[1] for k,r in part.items()} for _,part in blocks]
    write_json(output/"results.json",dict(dataset=dataset,photos=len(ids),pools=records,models=models,
        spaces=SPACES, query_budget=QUERY_BUDGET, galleries_per_budget_query=GALLERIES_PER_QUERY,
        summary={str(width):summarize(blocks,models,width) for width in widths}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).parent/"results"
    parser.add_argument("mode",choices=("geometry","budget","refine","replay"))
    parser.add_argument("--features",type=Path,default=root/FEATURES)
    parser.add_argument("--archived",type=Path,default=root/ARCHIVE)
    parser.add_argument("--previous",type=Path,default=root/"crossmodal_coverage_etg_v1")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--datasets",nargs="+",choices=DATASETS,default=DATASETS)
    parser.add_argument("--widths",nargs="+", type=int,choices=(4,8),default=(4,8))
    parser.add_argument("--pools",nargs="+",type=int)
    parser.add_argument("--config",type=Path)
    args=parser.parse_args()
    warnings.filterwarnings("ignore",message=r"Unrecognized options detected:.*",category=OptimizeWarning)
    with threadpool_limits(limits=1):
        for dataset in args.datasets:
            output=args.out/dataset
            if args.mode in ("geometry","budget"):
                prepare(args.features,args.archived/dataset,output,dataset,args.widths,make_config(args.config),args.pools,
                        budget=args.mode=="budget")
            elif args.mode=="refine":
                refine(args.features,args.previous/dataset,output,dataset,args.widths,make_config(args.config),args.pools)
            else:
                replay(args.features,output,dataset,args.widths)


if __name__=="__main__":
    main()
