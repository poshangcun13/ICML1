"""Recompute the ORHA-4 geometric trade-off in Fig. 8(d) without query scores.

The numerical kernels below are local copies from audit_gallery_prior, gallery_frontier,
gallery_coverage and gallery_tail_design. Keeping only the pure numerical functions
allows figure builds with NumPy/SciPy and no EEG loader, GPU or training dependencies.
"""
from pathlib import Path
from itertools import combinations
from dataclasses import dataclass
import hashlib, json, argparse
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, hstack, vstack
from scipy.stats import rankdata


FIELDS=('robust_mean_similarity','difficulty_gap','easy_target_gap')


def normalized(vectors):
    return vectors / np.linalg.norm(vectors,axis=1,keepdims=True).clip(1e-9)


def percentile_geometry(visual):
    upper = np.triu_indices(len(visual), 1)
    vectors = normalized(np.asarray(visual, dtype=np.float64))
    cosine = vectors @ vectors.T
    out = np.zeros_like(cosine)
    edges = cosine[upper]
    out[upper] = (rankdata(edges) - 1) / max(len(edges)-1, 1)
    return out + out.T, cosine


def edge_means(edges, groups):
    """One mean distractor similarity for each target in each gallery."""
    return edges[groups[:, :, None], groups[:, None, :]].sum(axis=-1) / (groups.shape[1]-1)


def hard_neighbors(edges, width):
    """Directed top K-1 neighbor sets, with exact ties at the cutoff retained."""
    ranks = edges.copy()
    diagonal = np.arange(ranks.shape[1])
    ranks[:, diagonal, diagonal] = -np.inf
    boundary = np.sort(ranks, axis=-1)[:, :, -width+1]
    return ranks >= boundary[:, :, None]


def pair_rows(groups, n, required):
    left, right = np.nonzero(np.triu(required, 1))
    lookup = np.full((n, n), -1, dtype=int)
    lookup[left, right] = np.arange(len(left))
    pair_index = np.stack([lookup[groups[:, a], groups[:, b]]
                           for a, b in combinations(range(groups.shape[1]), 2)], axis=1)
    columns, slots = np.nonzero(pair_index >= 0)
    return csr_matrix((np.ones(len(columns)), (pair_index[columns, slots], columns)),
                      shape=(len(left), len(groups)))


@dataclass
class System:
    eq: csr_matrix
    rhs: np.ndarray
    inequalities: csr_matrix
    limits: np.ndarray
    bounds: list
    metrics: tuple


def distribution(edges, width, required, groups=None):
    """Return hard constraints and linear per-target hardness in each space."""
    n = edges.shape[1]
    baseline = (width-1)/(n-1)
    symmetric = np.any(required | required.transpose(0, 2, 1), axis=0)
    if groups is None:
        i, j = np.triu_indices(n, 1)
        count = len(i)
        keys = np.r_[i, j], np.tile(np.arange(count), 2)
        eq = csr_matrix((np.ones(2*count), keys), (n, count))
        hard = [csr_matrix((np.tile(e[i, j]/(width-1), 2), keys), (n, count)) for e in edges]
        bounds = [(baseline if flag else 0., 1.) for flag in symmetric[i, j]]
        return eq, np.full(n, width-1), None, None, hard, bounds
    count = len(groups)
    keys = groups.ravel(), np.repeat(np.arange(count), width)
    explicit_eq = csr_matrix((np.ones(groups.size), keys), (n, count))
    eq = hstack([explicit_eq, csr_matrix(np.full((n, 1), width/n))])
    pairs = pair_rows(groups, n, symmetric)
    block = hstack([-pairs*n/width, csr_matrix(np.full((pairs.shape[0], 1), -baseline))])
    hard = []
    for edge in edges:
        scores = edge_means(edge, groups)
        coeff = csr_matrix((scores.ravel()*n/width, keys), (n, count))
        hard.append(hstack([coeff, csr_matrix((edge.sum(axis=1)/(n-1))[:, None])]))
    return eq, np.full(n, width/n), block, np.full(pairs.shape[0], -baseline), hard, [(0., 1.)]*(count+1)


def geometry_system(edges, width, required, groups=None):
    """Add mean hardness, range and lower-tail CVaR constraints to the distribution LP."""
    eq, rhs, pair, limits, values, bounds = distribution(edges, width, required, groups)
    n, rank = eq.shape
    # S, D, E precede each space's minimum, CVaR cutoff and n positive shortfalls.
    aux = 3+len(values)*(2+n)
    equations = hstack([eq, csr_matrix((n, aux))], format="csr")
    blocks = [] if pair is None else [hstack([pair, csr_matrix((pair.shape[0], aux))])]
    rights = [] if limits is None else [limits]
    row_number = np.arange(n)
    ones = np.ones(n)
    for space, h in enumerate(values):
        floor, cutoff = (3+space*(2+n), 4+space*(2+n))
        mean = csr_matrix(h.mean(axis=0))
        comp = np.zeros((2, aux))
        comp[0, 0] = 1
        comp[1, 2], comp[1, cutoff] = -1, -1
        comp[1, cutoff+1:cutoff+1+n] = 1/(.10*n)
        blocks.extend([hstack([-mean, csr_matrix(comp[:1])]), hstack([mean, csr_matrix(comp[1:])])])
        rights.append(np.zeros(2))
        lower = csr_matrix((ones, (row_number, np.full(n, floor))), (n, aux))
        span = csr_matrix((ones, (row_number, np.ones(n, dtype=int))), (n, aux))
        shortfall = csr_matrix((np.tile([1., -1.], n),
                                  (np.repeat(row_number, 2), np.column_stack((np.full(n, cutoff),
                                                                             row_number+cutoff+1)).ravel())), (n, aux))
        blocks.extend([hstack([-h, lower]), hstack([h, -lower-span]), hstack([-h, shortfall])])
        rights.append(np.zeros(3*n))
    return System(equations, rhs, vstack(blocks, format="csr"), np.concatenate(rights),
                  bounds+[(0., 1.)]*aux, tuple(range(rank, rank+3)))

def solve(root):
    # Same model as gallery_four_way.solve_fairness. We need the objective value,
    # not a tie-broken gallery, so we omit the secondary optimization.
    inputs = {}
    def source(rel):
        name = root / rel
        inputs[rel] = hashlib.sha256(name.read_bytes()).hexdigest()
        return name
    def record(rel):
        return json.loads(source(rel).read_text('utf-8-sig'))
    first = record('gallery_tail_external_orha_4/design.json')
    second = record('gallery_four_fairness_orha_v1/design.json')
    goals = np.array([dict(first['external_targets'])[k] for k in FIELDS])
    photos = record('orha_photo_gallery_replay_v1/design.json')['splits']
    views = [np.load(source('orha_photo_gallery_replay_v1/dreamsim.npy')),
             np.load(source('orha_dino_base_features_v1/dino_base.npy')),
             np.load(source('gallery_external_views_orha_v2/views.npz'))['clip']]
    groups = np.asarray(list(combinations(range(16),4)))
    assert len(groups)==1820 and len(photos)==4
    np.testing.assert_array_equal(np.sort(np.concatenate([a['fine'] for a in photos])),np.arange(64))
    systems = []
    for fold in photos:
        edges = np.stack([percentile_geometry(v[fold['fine']])[0] for v in views])
        systems.append(geometry_system(edges,4,hard_neighbors(edges,4),groups))
    dims = [len(x.bounds) for x in systems]
    identity = block_diag([s.eq for s in systems],format='csc')
    constraints = block_diag([s.inequalities for s in systems],format='csc')
    totals = np.zeros((3,sum(dims)))
    for offset,system in zip(np.r_[0,np.cumsum(dims)[:-1]],systems):
        totals[np.arange(3),offset+np.asarray(system.metrics)] = 1/len(systems)
    a = vstack([constraints,csr_matrix(totals[1:])],format='csc')
    fixed = np.concatenate([s.limits for s in systems])
    rhs = np.concatenate([s.rhs for s in systems])
    bounds = [v for s in systems for v in s.bounds]
    ceilings = np.array([y for x,y in bounds])
    rho = first['regret']
    rows = []
    for slack in sorted([i/1000 for i in range(21)]+[rho]):
        b = np.r_[fixed,goals[1:]+slack]
        fit = linprog(-totals[0],A_eq=identity,b_eq=rhs,A_ub=a,b_ub=b,bounds=bounds,
                      method='highs-ipm',options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
        if not fit.success:
            raise ValueError(fit.message)
        dual = -(fit.eqlin.marginals @ rhs+fit.ineqlin.marginals @ b+fit.upper.marginals @ ceilings)
        err = max(abs(dual+fit.fun), np.max(a@fit.x-b), np.max(abs(identity@fit.x-rhs)))
        assert err<2e-7
        loss = goals[0]-dual
        if slack==0:
            np.testing.assert_allclose(dual,second['similarity_upper_bound'],atol=2e-7,rtol=0)
        elif slack==rho:
            np.testing.assert_allclose(loss,slack,atol=2e-7,rtol=0)
        rows.append(dict(tolerance=slack,similarity_ceiling=float(dual),shortfall=float(loss),
                         max_primal_dual_error=float(err)))
        print('%0.7f  %0.7f  %0.7f' % (slack,dual,loss),flush=True)
    assert max(np.diff([v['shortfall'] for v in rows]))<2e-7
    return dict(study='ORHA',K=4,galleries_per_fold=len(groups),folds=4,
                rule='D <= D_ref + t, ETG <= ETG_ref + t; y = S_ref - max S',
                inputs=inputs,reference=dict(first['external_targets']),points=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[2]/'research/rsvp_benchmark/results')
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[2]/'outputs/orha4_boundary.json')
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(solve(args.results),indent=2)+'\n',encoding='utf8')
