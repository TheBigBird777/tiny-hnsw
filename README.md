# tiny-hnsw

HNSW, the graph index inside most vector databases, in one file of pure Python you can read in an evening.

When a RAG system asks "which stored chunks are closest to this question?", something has to answer without comparing against every chunk. That something is usually HNSW (Hierarchical Navigable Small World). This is the algorithm from the paper, with the tests to show it works.

Standard library only. Python 3.10 or newer.

```python
from hnsw import HNSW

index = HNSW(metric="cosine")
index.add([0.1, 0.9, 0.0], key="doc-1")
index.add([0.8, 0.1, 0.1], key="doc-2")
index.add([0.2, 0.7, 0.1], key="doc-3")

index.search([0.15, 0.8, 0.05], k=2)       # [('doc-1', 0.0047...), ('doc-3', 0.0071...)]
```

## Measured, not claimed

Run `python3 hnsw.py` to reproduce the first table. Gaussian vectors in 24 dimensions, M = 16, ef_construction = 100, recall checked against an exact search.

**Accuracy against effort, 3,000 vectors.** `ef` is the one dial at query time.

| ef | recall@10 | Distance computations per query | Share of a full scan |
|---:|---:|---:|---:|
| 10 | 0.809 | 329 | 11.0% |
| 20 | 0.932 | 488 | 16.3% |
| 50 | 0.991 | 889 | 29.6% |
| 100 | 0.999 | 1,359 | 45.3% |
| 200 | 1.000 | 1,938 | 64.6% |

**Growth, ef = 50.** Each row doubles the data.

| Vectors | recall@10 | Distance computations per query | Share of a full scan | Query time | Exact search time |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 1.000 | 623 | 62.3% | 0.9 ms | 1.2 ms |
| 2,000 | 0.998 | 803 | 40.1% | 1.2 ms | 2.5 ms |
| 4,000 | 0.998 | 949 | 23.7% | 1.7 ms | 5.1 ms |
| 8,000 | 0.990 | 1,065 | 13.3% | 2.0 ms | 10.7 ms |

The data grows 8 times; the work per query grows 1.7 times. That curve is the whole point of the algorithm. On a few thousand vectors it barely pays for itself. On millions it is the difference between a search and a scan.

## How it works

- **Layers.** Every vector lives on layer 0. Each one is also promoted to higher layers with geometrically falling odds, so the top layers hold a few long-range "express" nodes. (`add`, Algorithm 1 of the paper)
- **Search.** Start at the top, walk greedily toward the query, drop a layer, repeat. On layer 0, keep the best `ef` candidates while exploring. (`_search_layer`, Algorithm 2)
- **Choosing links.** A new node does not simply link to its M nearest neighbours. A candidate is kept only if it is closer to the new node than to any link already chosen. That spreads links in different directions and keeps tight clusters connected to each other. (`_select`, Algorithm 4)

## API

| Call | Notes |
|---|---|
| `HNSW(M=16, ef_construction=100, metric="l2", seed=0)` | `metric` is `"l2"` (squared Euclidean) or `"cosine"` (1 - cosine similarity) |
| `index.add(vector, key=None)` | returns the integer id; `key` defaults to that id |
| `index.search(query, k=10, ef=None)` | `[(key, distance), ...]`, nearest first. `ef` defaults to `max(k, 50)` |
| `index.save(path)`, `HNSW.load(path)` | JSON |
| `index.distance_count` | running count of distance computations, for measuring work |
| `brute_force(vectors, query, k, metric)` | the exact answer, for checking recall on your own data |

Tuning: raise `ef` for accuracy at query time. Raise `M` (and memory) for high-dimensional data. Raise `ef_construction` for a better graph at build time.

## Tests

```
python3 -m unittest discover -s tests -v
```

23 tests in about 6 seconds, offline.

- **Recall against exact search**: at least 0.95 recall@10 on 1,200 uniform vectors, rising with `ef` to at least 0.995; results sorted, distinct, with true distances; stored vectors find themselves.
- **Work**: under half a full scan, and 4 times the data costs well under 4 times the work.
- **The hierarchy earns its keep**: in two dimensions a greedy search over 3,000 points uses under 85 distance computations. Without the upper layers it needs over 120.
- **Graph structure**: degree limits on every layer, no self-links or duplicate links, every node reachable on layer 0, the entry point on the top layer after every insert, layers thinning out at the expected rate.
- **Clustered data**: 20 tight clusters far apart stay connected, with recall at least 0.95.
- **Cosine**: matches exact cosine search, ignores vector length, rejects the zero vector.
- **Small and odd cases**: empty index, one vector, `k` larger than the index, exact answers on tiny indexes, 40 identical vectors, arbitrary keys.
- **Persistence and repeatability**: save and load give identical answers and accept new inserts; damaged files are rejected; the same seed gives the same graph.
- **Errors**: wrong dimension, NaN, infinity, bad `k`, bad `ef`, bad parameters.

Seven bugs were planted on purpose during development (never filling the result list, loose degree trimming, plain nearest-neighbour link selection, one-way links, no descent through the upper layers, no normalization for cosine, a stale entry point). The first run caught five. The two that slipped through (the missing descent and the stale entry point) each got a new test, and now all seven are caught.

## Honest limits

- **Slow.** Pure Python: about 45 seconds to index 8,000 vectors of 24 dimensions. hnswlib or FAISS do that in well under a second. Use this to learn the algorithm or for a few thousand vectors.
- **No deletes or updates.** Add only.
- **Not thread-safe.**
- **Approximate.** Recall depends on your data. Measure it with `brute_force` before trusting it. Very high-dimensional data needs a larger `M` and `ef`.
- **JSON storage** is simple and large. An index of 8,000 vectors of 24 dimensions is about 5 MB.
- Two metrics only. Inner product is left out because it is not a distance and needs different handling.

## Reference

Y. Malkov and D. Yashunin, [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320)

## License

MIT. See LICENSE.

## Support

If this project saved you time, you can support its development on Ko-fi: https://ko-fi.com/shirebound
