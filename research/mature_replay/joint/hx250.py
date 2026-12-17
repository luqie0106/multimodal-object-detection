"""A2. Exact nonnegative weighted matching increments; Python integers for ties.

Each observation survives the .001 input gate, so even a binary64 score is
an integer multiple of 2^-62. Stream weights are integral. The heap never
uses rounded U differences, epsilons, confidence ranks or stale tie keys.
"""
import heapq


def solve(edges, values, cap=100, exclude=None, audit=None, kind=None):
    """edges[x]: graph ID -> sorted adjacent observation IDs.

    Left IDs already follow the full secondary order. 'exclude' implements
    One3 by occupying all original clusters incident to a chosen left ID.
    Returns the terminal unused value even for blocked One3 proposals.
    """
    owner = [{} for _ in range(250)]  # graph -> right -> left
    mate = [{} for _ in range(250)]   # graph -> left -> right
    seen_clusters = set()
    selected, terms, gains, cross_kind_equal = [], [], [], []
    n = len(edges)
    initial = [sum(values[nb[0]] for nb in row.values()) for row in edges]
    heap = [(-v, i) for i, v in enumerate(initial) if v > 0]
    heapq.heapify(heap)
    reroutes = visits = 0

    closes = [0] * n
    ranks = {}

    def marginal(root, terminal=False):
        nonlocal visits
        visits += 1
        total, paths = 0, []
        for graph, near in edges[root].items():
            taken = owner[graph]
            # No occupied neighbor: no alternating walk can leave root.
            if all(y not in taken for y in near):
                best, path = near[0], None
            else:
                # Every reached matched left has a single outgoing matched
                # predecessor right. Remember its predecessor left, once.
                todo = [root]
                prev = {root: -1}
                best = end = -1
                for x in todo:
                    for y in edges[x][graph]:
                        old = taken.get(y)
                        if old is None:
                            if best == -1 or values[y] > values[best] or (
                                values[y] == values[best] and y < best
                            ):
                                best, end = y, x
                        elif old not in prev:
                            prev[old] = x
                            todo.append(old)
                if best == -1:
                    if terminal:
                        # The retained matched left vertices are a prefix-greedy
                        # transversal basis: a flip never evicts an old left.
                        # The alternating reach set minus root is exactly its
                        # fundamental circuit support. The latest such seat
                        # is the first prefix at which this graph is saturated.
                        closes[root] = max(closes[root], max(ranks[u] for u in todo[1:]))
                    continue
                path = (end, prev)
            total += values[best]
            paths.append((graph, best, path))
        return total, paths

    while heap and len(selected) < cap:
        old, x = heapq.heappop(heap)
        if exclude is not None and not seen_clusters.isdisjoint(exclude[x]):
            continue
        gain, paths = marginal(x)
        assert 0 <= gain <= -old
        if not gain:
            continue
        # Every other cached key upper-bounds its true priority by
        # submodularity. Equal upper bounds use the same exact tie order.
        if heap and (-gain, x) > heap[0]:
            heapq.heappush(heap, (-gain, x))
            continue
        # Pure diagnostic. Remaining old heap keys bound their true gains,
        # so only old keys at this exact gain can tie the actual winner.
        cross_kind_equal.append(sum(
            kind[j] != kind[x] and marginal(j)[0] == gain
            for neg, j in heap if -neg == gain
        ) if kind is not None and heap and heap[0][0] == -gain else 0)
        if audit is not None:
            audit(x, gain, paths, selected, owner, mate, seen_clusters)
        if gains:
            assert gain <= gains[-1]
        selected.append(x)
        gains.append(gain)
        if exclude is not None:
            seen_clusters.update(exclude[x])
        entered = [-1] * 250
        for graph, y, path in paths:
            entered[graph] = y
            right, left = owner[graph], mate[graph]
            z = x if path is None else path[0]
            assert y not in right
            while z != x:
                right[y] = z
                left[z], y = y, left[z]
                z = path[1][z]
                reroutes += 1
            assert x not in left
            right[y] = x
            left[x] = y
        terms.append(entered)

    # A4: terminal price is not the last heap bound. All non-selected
    # proposals are repriced, including One3-ineligible proposals (flagged).
    final = [0] * n
    blocked = [False] * n
    chosen = set(selected)
    ranks = {u:k+1 for k,u in enumerate(selected)}
    for i in range(n):
        if i not in chosen:
            final[i], _ = marginal(i, terminal=True)
            if final[i]: closes[i] = len(selected) + 1
            blocked[i] = exclude is not None and not seen_clusters.isdisjoint(exclude[i])
            assert final[i] <= initial[i]
            assert blocked[i] or final[i] <= (gains[-1] if len(selected) == cap else 0)
    assert sum(gains) == sum(values[y] for r in owner for y in r)
    return selected, gains, initial, final, blocked, terms, reroutes, visits, closes, cross_kind_equal
