"""Tests for tiny-hnsw. Standard library only; runs offline.

    python3 -m unittest discover -s tests -v

An approximate index is only as good as its measured recall, so the main tests compare
every answer with an exact brute-force search over the same data.
"""
import math
import os
import random
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from hnsw import HNSW, brute_force  # noqa: E402


def build(vectors, **kw):
    index = HNSW(**kw)
    for v in vectors:
        index.add(v)
    return index


def recall(index, data, queries, k, ef, metric="l2"):
    hits = 0
    for q in queries:
        truth = {i for i, _ in brute_force(data, q, k, metric)}
        hits += len(truth & {key for key, _ in index.search(q, k, ef)})
    return hits / (k * len(queries))


def reachable(index, layer=0):
    seen, stack = {index.entry}, [index.entry]
    while stack:
        for nb in index.links[stack.pop()][layer]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return seen


class Recall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = random.Random(42)
        cls.data = [[r.random() for _ in range(16)] for _ in range(1200)]
        cls.queries = [[r.random() for _ in range(16)] for _ in range(60)]
        cls.index = build(cls.data, M=12, ef_construction=64)

    def test_recall_at_10_is_high(self):
        self.assertGreaterEqual(recall(self.index, self.data, self.queries, 10, 64), 0.95)

    def test_recall_grows_with_ef(self):
        low, mid, high = (recall(self.index, self.data, self.queries, 10, ef) for ef in (10, 40, 300))
        self.assertLess(low, mid + 1e-9)
        self.assertLessEqual(mid, high + 1e-9)
        self.assertGreaterEqual(high, 0.995)
        self.assertLess(low, 0.97)                       # a small ef really is approximate

    def test_results_are_sorted_with_true_distances(self):
        for q in self.queries[:20]:
            out = self.index.search(q, 10, 64)
            self.assertEqual(len(out), 10)
            self.assertEqual(len({k for k, _ in out}), 10)
            dists = [d for _, d in out]
            self.assertEqual(dists, sorted(dists))
            for key, d in out:
                self.assertAlmostEqual(d, sum((a - b) ** 2 for a, b in zip(q, self.data[key])), places=12)

    def test_a_stored_vector_finds_itself(self):
        found = sum(self.index.search(self.data[i], 1, 50)[0][0] == i for i in range(0, 1200, 12))
        self.assertGreaterEqual(found, 99)               # of 100

    def test_search_does_far_less_work_than_brute_force(self):
        small = build(self.data[:300], M=12, ef_construction=64)
        work = {}
        for name, index in (("small", small), ("big", self.index)):
            index.distance_count = 0
            for q in self.queries:
                index.search(q, 10, 30)
            work[name] = index.distance_count / len(self.queries)
        self.assertLess(work["big"], 0.5 * 1200)         # under half of a full scan
        self.assertLess(work["big"], 2.5 * work["small"])   # 4x the data, well under 4x the work


class Structure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = random.Random(7)
        cls.index = build([[r.gauss(0, 1) for _ in range(8)] for _ in range(1500)], M=8, ef_construction=40)

    def test_degree_limits_and_link_targets(self):
        ix = self.index
        for node, layers in enumerate(ix.links):
            for layer, nbs in enumerate(layers):
                self.assertLessEqual(len(nbs), 8 if layer else 16)
                self.assertEqual(len(nbs), len(set(nbs)))
                self.assertNotIn(node, nbs)
                for nb in nbs:
                    self.assertGreater(len(ix.links[nb]), layer)        # neighbour exists on this layer

    def test_every_node_is_reachable_on_the_bottom_layer(self):
        self.assertEqual(len(reachable(self.index)), 1500)

    def test_entry_point_sits_on_the_top_layer(self):
        ix = self.index
        self.assertEqual(len(ix.links[ix.entry]) - 1, max(len(layers) for layers in ix.links) - 1)
        self.assertEqual(ix.top_layer, len(ix.links[ix.entry]) - 1)

    def test_layers_thin_out_geometrically(self):
        counts = [sum(len(layers) > layer for layers in self.index.links) for layer in range(4)]
        self.assertEqual(counts[0], 1500)
        self.assertTrue(120 < counts[1] < 260, counts)                  # about 1500 / 8
        self.assertTrue(counts[2] < counts[1] / 3, counts)


class Hierarchy(unittest.TestCase):
    def test_upper_layers_shortcut_the_walk(self):
        # In two dimensions the layers matter most. A greedy search (ef=1) that starts by
        # descending the upper layers needs about 50 distance computations among 3,000 points.
        # Starting cold on the bottom layer needs well over 100.
        r = random.Random(5)
        data = [[r.random(), r.random()] for _ in range(3000)]
        index = build(data, M=6, ef_construction=40)
        queries = [[r.random(), r.random()] for _ in range(100)]
        index.distance_count = 0
        hits = sum(index.search(q, 1, 1)[0][0] == brute_force(data, q, 1)[0][0] for q in queries)
        self.assertGreaterEqual(hits, 95)
        self.assertLess(index.distance_count / len(queries), 85)
        self.assertGreaterEqual(index.top_layer, 3)

    def test_entry_point_tracks_the_top_layer_after_every_insert(self):
        r = random.Random(3)
        index = HNSW(M=2, ef_construction=10)                           # M=2 makes many layers quickly
        tops = set()
        for _ in range(400):
            index.add([r.random(), r.random()])
            self.assertEqual(len(index.links[index.entry]), max(len(layers) for layers in index.links))
            tops.add(index.top_layer)
        self.assertGreaterEqual(len(tops), 5)                           # the top layer rose several times


class ClusteredData(unittest.TestCase):
    def test_tight_far_apart_clusters_stay_connected_and_searchable(self):
        r = random.Random(11)
        centers = [[r.uniform(-100, 100) for _ in range(6)] for _ in range(20)]
        data = [[c + r.gauss(0, 0.1) for c in centers[i % 20]] for i in range(1000)]
        r.shuffle(data)
        index = build(data, M=8, ef_construction=60)
        self.assertEqual(len(reachable(index)), 1000)
        queries = [[c + r.gauss(0, 0.1) for c in centers[j]] for j in range(20)]
        self.assertGreaterEqual(recall(index, data, queries, 10, 80), 0.95)


class Cosine(unittest.TestCase):
    def test_matches_brute_force_and_ignores_length(self):
        r = random.Random(13)
        data = [[r.gauss(0, 1) * (1 + i % 5) for _ in range(12)] for i in range(600)]
        index = build(data, M=12, ef_construction=64, metric="cosine")
        queries = [[r.gauss(0, 1) for _ in range(12)] for _ in range(30)]
        self.assertGreaterEqual(recall(index, data, queries, 5, 100, "cosine"), 0.97)
        q = queries[0]
        self.assertEqual([k for k, _ in index.search(q, 5)], [k for k, _ in index.search([7 * x for x in q], 5)])
        key, d = index.search(data[3], 1)[0]
        self.assertEqual(key, 3)
        self.assertAlmostEqual(d, 0.0, places=9)

    def test_zero_vector_is_rejected(self):
        index = HNSW(metric="cosine")
        with self.assertRaises(ValueError):
            index.add([0.0, 0.0])
        index.add([1.0, 0.0])
        with self.assertRaises(ValueError):
            index.search([0.0, 0.0])


class SmallAndOdd(unittest.TestCase):
    def test_empty_single_and_k_larger_than_the_index(self):
        index = HNSW()
        self.assertEqual(index.search([1.0, 2.0]), [])
        self.assertEqual(index.top_layer, -1)
        index.add([1.0, 2.0], key="only")
        self.assertEqual(index.search([0.0, 0.0], k=5), [("only", 5.0)])
        self.assertEqual(len(index), 1)

    def test_small_indexes_are_exact(self):
        r = random.Random(17)
        for n in (2, 5, 17, 40):
            data = [[r.random() for _ in range(4)] for _ in range(n)]
            index = build(data, M=4, ef_construction=50)
            for _ in range(10):
                q = [r.random() for _ in range(4)]
                self.assertEqual([k for k, _ in index.search(q, n, ef=max(n, 50))], [i for i, _ in brute_force(data, q, n)])

    def test_duplicates(self):
        r = random.Random(19)
        data = [[1.0, 1.0, 1.0]] * 40 + [[r.random() for _ in range(3)] for _ in range(60)]
        index = build(data, M=6, ef_construction=40)
        out = index.search([1.0, 1.0, 1.0], k=10, ef=100)
        self.assertEqual([d for _, d in out], [0.0] * 10)
        self.assertTrue(all(k < 40 for k, _ in out))

    def test_keys(self):
        index = HNSW()
        index.add([0.0, 0.0], key="origin")
        index.add([5.0, 5.0], key={"id": 7})
        index.add([1.0, 0.0])
        self.assertEqual([k for k, _ in index.search([0.9, 0.0], k=3)], [2, "origin", {"id": 7}])


class Persistence(unittest.TestCase):
    def test_save_load_round_trip_and_keep_adding(self):
        r = random.Random(23)
        data = [[r.random() for _ in range(5)] for _ in range(300)]
        index = build(data, M=8, ef_construction=40)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "index.json")
            index.save(path)
            again = HNSW.load(path)
        self.assertEqual(again.links, index.links)
        for _ in range(20):
            q = [r.random() for _ in range(5)]
            self.assertEqual(again.search(q, 5), index.search(q, 5))
        again.add([0.5] * 5, key="new")
        self.assertEqual(again.search([0.5] * 5, 1)[0], ("new", 0.0))
        self.assertEqual(len(reachable(again)), 301)

    def test_bad_files_are_rejected(self):
        good = build([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]).to_dict()
        for change in ({"format": "other"}, {"entry": 9}, {"keys": [0]}, {"links": [[[5]], [[0]], [[0]]]}):
            with self.assertRaises(ValueError):
                HNSW.from_dict({**good, **change})


class Determinism(unittest.TestCase):
    def test_same_seed_same_graph(self):
        r = random.Random(29)
        data = [[r.random() for _ in range(6)] for _ in range(400)]
        a, b, c = build(data, seed=5), build(data, seed=5), build(data, seed=6)
        self.assertEqual(a.links, b.links)
        self.assertNotEqual(a.links, c.links)


class Errors(unittest.TestCase):
    def test_bad_arguments(self):
        for kw in ({"metric": "dot"}, {"M": 1}, {"ef_construction": 0}):
            with self.assertRaises(ValueError):
                HNSW(**kw)
        index = HNSW()
        index.add([1.0, 2.0, 3.0])
        for bad in ([1.0, 2.0], [], [1.0, float("nan"), 2.0], [1.0, float("inf"), 2.0]):
            with self.assertRaises(ValueError):
                index.add(bad)
            with self.assertRaises(ValueError):
                index.search(bad)
        with self.assertRaises(ValueError):
            index.search([1.0, 2.0, 3.0], k=0)
        with self.assertRaises(ValueError):
            index.search([1.0, 2.0, 3.0], k=5, ef=2)
        self.assertEqual(len(index), 1)                 # failed adds left nothing behind

    def test_brute_force_reference(self):
        data = [[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]]
        out = brute_force(data, [0.9, 0.0], 2)
        self.assertEqual([i for i, _ in out], [2, 0])
        self.assertAlmostEqual(out[0][1], 0.01, places=12)
        self.assertAlmostEqual(out[1][1], 0.81, places=12)
        self.assertEqual([i for i, _ in brute_force(data[1:], [6.0, 8.0], 2, "cosine")], [0, 1])
        self.assertTrue(math.isclose(brute_force(data[1:], [6.0, 8.0], 1, "cosine")[0][1], 0.0, abs_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
