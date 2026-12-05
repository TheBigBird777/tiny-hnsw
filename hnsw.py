#!/usr/bin/env python3
"""tiny-hnsw: the HNSW approximate nearest-neighbour index in one file of pure Python.

HNSW (Hierarchical Navigable Small World, Malkov and Yashunin) is the graph index inside
most vector databases. It answers "which stored vectors are closest to this one?" by
walking a layered graph instead of comparing against everything.

    index = HNSW(metric="cosine")
    index.add([0.1, 0.9, 0.0], key="doc-1")
    index.search([0.2, 0.8, 0.1], k=5)          # [(key, distance), ...] nearest first

Standard library only. Built to be read and tested, not to be fast.
"""
import heapq
import json
import math
import random

__all__ = ["HNSW", "brute_force"]


def _l2(a, b):
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def _cosine(a, b):                              # both already unit length
    return 1.0 - sum(x * y for x, y in zip(a, b))


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    if n == 0:
        raise ValueError("cosine distance is not defined for the zero vector")
    return [x / n for x in v]


class HNSW:
    """Approximate nearest-neighbour index.

    M                each node keeps up to M links per upper layer and 2M on layer 0
    ef_construction  size of the candidate list while inserting (higher: better graph, slower build)
    metric           "l2" (squared Euclidean distance) or "cosine" (1 - cosine similarity)
    seed             makes the random layer assignment repeatable
    """

    def __init__(self, M=16, ef_construction=100, metric="l2", seed=0):
        if metric not in ("l2", "cosine"):
            raise ValueError("metric must be 'l2' or 'cosine'")
        if M < 2 or ef_construction < 1:
            raise ValueError("need M >= 2 and ef_construction >= 1")
        self.M, self.ef_construction, self.metric, self.seed = M, ef_construction, metric, seed
        self._dist = _l2 if metric == "l2" else _cosine
        self._rng = random.Random(seed)
        self._ml = 1.0 / math.log(M)
        self.dim = None
        self.vectors, self.keys = [], []
        self.links = []                         # links[node][layer] = list of neighbour ids
        self.entry = None
        self.distance_count = 0                 # how many distances have been computed, for measuring work

    def __len__(self):
        return len(self.vectors)

    @property
    def top_layer(self):
        return -1 if self.entry is None else len(self.links[self.entry]) - 1

    # -- helpers -------------------------------------------------------------------

    def _prepare(self, vector):
        v = [float(x) for x in vector]
        if not v or any(math.isnan(x) or math.isinf(x) for x in v):
            raise ValueError("vectors must be non-empty and finite")
        if self.dim is not None and len(v) != self.dim:
            raise ValueError(f"expected {self.dim} dimensions, got {len(v)}")
        return _unit(v) if self.metric == "cosine" else v

    def _d(self, q, node):
        self.distance_count += 1
        return self._dist(q, self.vectors[node])

    def _search_layer(self, q, entry_points, ef, layer):
        """Algorithm 2 of the paper: best-first search on one layer. Returns [(distance, node)] sorted."""
        visited = set(entry_points)
        candidates = [(self._d(q, p), p) for p in entry_points]        # min-heap: closest first
        heapq.heapify(candidates)
        best = [(-d, p) for d, p in candidates]                         # max-heap: furthest of the kept on top
        heapq.heapify(best)
        while candidates:
            d, c = heapq.heappop(candidates)
            if d > -best[0][0] and len(best) >= ef:
                break                                                   # nothing closer is reachable
            for nb in self.links[c][layer]:
                if nb not in visited:
                    visited.add(nb)
                    dn = self._d(q, nb)
                    if len(best) < ef or dn < -best[0][0]:
                        heapq.heappush(candidates, (dn, nb))
                        heapq.heappush(best, (-dn, nb))
                        if len(best) > ef:
                            heapq.heappop(best)
        return sorted((-d, p) for d, p in best)

    def _select(self, candidates, m):
        """Algorithm 4 of the paper: keep a candidate only if it is closer to the new point than
        to every neighbour already kept. This spreads links in different directions, which is
        what keeps clustered data connected. Leftover slots are filled with the closest rejects."""
        kept, rejected = [], []
        for d, c in candidates:                                         # candidates are sorted, closest first
            if len(kept) >= m:
                break
            if all(self._dist(self.vectors[c], self.vectors[k]) > d for _, k in kept):
                kept.append((d, c))
            else:
                rejected.append((d, c))
        kept += rejected[:m - len(kept)]
        return [c for _, c in kept]

    # -- public API ----------------------------------------------------------------

    def add(self, vector, key=None):
        """Insert a vector (Algorithm 1). Returns its integer id. `key` is any JSON-friendly label."""
        v = self._prepare(vector)
        if self.dim is None:
            self.dim = len(v)
        node = len(self.vectors)
        level = int(-math.log(1.0 - self._rng.random()) * self._ml)
        self.vectors.append(v)
        self.keys.append(node if key is None else key)
        self.links.append([[] for _ in range(level + 1)])
        if self.entry is None:
            self.entry = node
            return node
        top = self.top_layer
        eps = [self.entry]
        for layer in range(top, level, -1):                             # greedy descent through upper layers
            eps = [self._search_layer(v, eps, 1, layer)[0][1]]
        for layer in range(min(top, level), -1, -1):
            found = self._search_layer(v, eps, self.ef_construction, layer)
            limit = self.M if layer else 2 * self.M
            neighbours = self._select(found, self.M)
            self.links[node][layer] = neighbours
            for nb in neighbours:                                       # link back, then trim the neighbour if over
                back = self.links[nb][layer]
                back.append(node)
                if len(back) > limit:
                    ranked = sorted((self._dist(self.vectors[nb], self.vectors[x]), x) for x in back)
                    self.links[nb][layer] = self._select(ranked, limit)
            eps = [p for _, p in found]
        if level > top:
            self.entry = node
        return node

    def search(self, query, k=10, ef=None):
        """Return up to k (key, distance) pairs, nearest first. `ef` (default max(k, 50)) trades
        speed for accuracy: the search keeps the ef best candidates while it walks layer 0."""
        if k < 1:
            raise ValueError("k must be at least 1")
        q = self._prepare(query)
        if self.entry is None:
            return []
        ef = max(k, 50) if ef is None else ef
        if ef < k:
            raise ValueError("ef must be at least k")
        eps = [self.entry]
        for layer in range(self.top_layer, 0, -1):
            eps = [self._search_layer(q, eps, 1, layer)[0][1]]
        found = self._search_layer(q, eps, ef, 0)
        return [(self.keys[p], d) for d, p in found[:k]]

    def to_dict(self):
        return {"format": "tiny-hnsw-1", "M": self.M, "ef_construction": self.ef_construction, "metric": self.metric,
                "seed": self.seed, "dim": self.dim, "entry": self.entry, "vectors": self.vectors,
                "keys": self.keys, "links": self.links}

    @classmethod
    def from_dict(cls, d):
        if d.get("format") != "tiny-hnsw-1":
            raise ValueError("not a tiny-hnsw index")
        index = cls(d["M"], d["ef_construction"], d["metric"], d["seed"])
        index.dim, index.entry = d["dim"], d["entry"]
        index.vectors, index.keys, index.links = d["vectors"], d["keys"], d["links"]
        n = len(index.vectors)
        if not (len(index.keys) == len(index.links) == n) or (n and not 0 <= index.entry < n) \
                or any(not 0 <= nb < n for node in index.links for layer in node for nb in layer):
            raise ValueError("index file is inconsistent")
        index._rng.setstate(random.Random(f"{d['seed']}:{n}").getstate())   # keep later inserts repeatable
        return index

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))


def brute_force(vectors, query, k=10, metric="l2"):
    """Exact answer by comparing against everything: [(position, distance)], nearest first."""
    if metric == "cosine":
        vectors, query, dist = [_unit(v) for v in vectors], _unit(query), _cosine
    else:
        dist = _l2
    return heapq.nsmallest(k, ((i, dist(query, v)) for i, v in enumerate(vectors)), key=lambda t: (t[1], t[0]))


def _demo():
    import time
    rng = random.Random(1)
    n, dim, k = 3000, 24, 10
    data = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]
    queries = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(100)]
    index = HNSW(M=16, ef_construction=100)
    t = time.time()
    for v in data:
        index.add(v)
    print(f"built an index of {n:,} vectors, {dim} dimensions, in {time.time() - t:.1f} s")
    truth = [{i for i, _ in brute_force(data, q, k)} for q in queries]
    print(f"{'ef':>5} {'recall@10':>10} {'distances per query':>20} {'share of brute force':>21}")
    for ef in (10, 20, 50, 100, 200):
        index.distance_count = 0
        hits = sum(len(truth[j] & {i for i, _ in index.search(q, k, ef)}) for j, q in enumerate(queries))
        per = index.distance_count / len(queries)
        print(f"{ef:>5} {hits / (k * len(queries)):>10.3f} {per:>20,.0f} {per / n:>20.1%}")


if __name__ == "__main__":
    _demo()
