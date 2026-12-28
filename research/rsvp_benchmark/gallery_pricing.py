"""Price candidate columns by maximum-weight fixed-cardinality clique search."""

from itertools import combinations

import numpy as np


def value(weights, group):
    return float(sum(weights[a, b] for a, b in combinations(group, 2)))


def improve(weights, seed, anchored):
    selected = seed.copy()
    for _ in range(len(selected)*2):
        edges = weights[:, selected]
        strength = edges.sum(axis=1)[:, None]-edges
        strength -= weights[np.ix_(selected, selected)].sum(axis=1)
        strength[selected] = -np.inf
        if anchored:
            strength[:, 0] = -np.inf
        new, old = np.unravel_index(np.argmax(strength), strength.shape)
        if strength[new, old] <= 1e-9:
            break
        selected[old] = int(new)
    return tuple(sorted(selected))


def greedy_columns(weights, width):
    n = len(weights)
    hint = np.partition(weights, -(width-1), axis=1)[:, -(width-1):].mean(axis=1)
    groups = set()
    ids = np.arange(n)
    for start in ids:
        selected = [start]
        for step in range(1, width):
            score = weights[:, selected].sum(axis=1) + .25*(width-step-1)*hint
            score[selected] = -np.inf
            selected.append(int(np.argmax(score)))
        groups.add(tuple(sorted(selected)))
        # Keep the starting photo in a second local search so each region of the
        # graph can contribute columns even when the same global clique dominates.
        groups.add(improve(weights, selected, anchored=True))
        groups.add(improve(weights, selected, anchored=False))
    return groups


def neighboring_columns(weights, group, cutoff=5e-8, limit=256):
    """Batch improving columns in the one-photo neighborhood of a priced clique."""
    selected = np.asarray(group)
    edges = weights[:, selected]
    delta = edges.sum(axis=1)[:, None]-edges
    delta -= weights[np.ix_(selected, selected)].sum(axis=1)
    delta[selected] = -np.inf
    scores = delta.ravel()+value(weights, group)
    eligible = np.flatnonzero(scores > cutoff)
    candidates = eligible[np.argsort(-scores[eligible], kind="stable")[:limit]]
    result = set()
    for index in candidates:
        new, old = np.unravel_index(index, delta.shape)
        candidate = selected.copy()
        candidate[old] = new
        result.add(tuple(sorted(candidate)))
    return result


def maximum_clique(weights, width, incumbent, node_limit=24000, tolerance=1e-8):
    """Return an incumbent and whether the bound exhausted every remaining branch."""
    pivot = np.partition(weights, -(width-1), axis=1)[:, -(width-1):].sum(axis=1)
    ordered = np.argsort(-pivot, kind="stable")
    best = tuple(incumbent)
    score = value(weights, best)
    nodes = 0
    complete = True

    def search(candidates, bonus, remaining, chosen, current):
        nonlocal nodes, complete, score, best
        nodes += 1
        if nodes > node_limit:
            complete = False
            return
        if len(candidates) < remaining:
            return
        if len(candidates) == remaining:
            total = current+bonus.sum()+value(weights, candidates)
            if total > score:
                score = float(total)
                best = tuple(sorted((*chosen, *map(int, candidates))))
            return
        if remaining == 2:
            pair = weights[np.ix_(candidates, candidates)] + bonus[:, None]+bonus[None, :]
            np.fill_diagonal(pair, -np.inf)
            a, b = np.unravel_index(np.argmax(pair), pair.shape)
            if current+pair[a, b] > score:
                score = float(current+pair[a, b])
                best = tuple(sorted((*chosen, int(candidates[a]), int(candidates[b]))))
            return
        while len(candidates) >= remaining:
            inside = weights[np.ix_(candidates, candidates)].copy()
            np.fill_diagonal(inside, -np.inf)
            star = np.partition(inside, -(remaining-1), axis=1)[:, -(remaining-1):].sum(axis=1)/2
            potential = bonus+star
            best_rows = np.argpartition(potential, -remaining)[-remaining:]
            ceiling = current+potential[best_rows].sum()
            if ceiling <= score+tolerance:
                return
            # For each row, bound all cliques forced to contain that vertex.
            containing = ceiling-potential[best_rows].min()+potential
            containing[best_rows] = ceiling
            active = containing > score+tolerance
            if active.all():
                break
            candidates, bonus = candidates[active], bonus[active]
        for pos in range(len(candidates)-remaining+1):
            other = candidates[pos+1:]
            node = candidates[pos]
            search(other, bonus[pos+1:]+weights[node, other], remaining-1,
                   (*chosen, int(node)), current+bonus[pos])
            if not complete:
                return

    search(ordered, np.zeros(len(ordered)), width, (), 0.)
    return best, score, complete, nodes
