"""Model behaviour on a tiny synthetic world where the right answer is obvious."""
import numpy as np
import scipy.sparse as sp

from cineiq.data import recency_weights
from cineiq.hybrid import mmr, select_top
from cineiq.models.base import History, mask_seen, top_k
from cineiq.models.collab import EASE, ItemKNN, Popularity, UserKNN, gram_matrix

# 6 items. Items 0-1-2 are a "franchise" always watched together; 3-4 another pair; 5 is rare.
ROWS = [[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1], [3, 4], [3, 4], [3, 4, 5], [0, 1, 2, 3]]


def matrix(rows, n=6):
    r = [u for u, items in enumerate(rows) for _ in items]
    c = [i for items in rows for i in items]
    return sp.csr_matrix((np.ones(len(c), np.float32), (r, c)), shape=(len(rows), n))


def history(items, n=6):
    R = matrix([items], n) * 5.0
    return History(R.tocsr(), (R >= 4).astype(np.float32).tocsr(), (R > 0).astype(np.float32).tocsr(),
                   np.array([-1]), np.array([0.0]))


def test_gram_matrix_counts_co_occurrence():
    G = gram_matrix(matrix(ROWS), chunk=3)
    assert G[0, 1] == 5 and G[0, 3] == 1 and G[3, 3] == 4


def test_ease_completes_the_franchise():
    model = EASE.fit(gram_matrix(matrix(ROWS)), lam=1.0)
    h = history([0, 1])
    best = top_k(mask_seen(model.score(h), h), 1)[0, 0]
    assert best == 2


def test_itemknn_and_userknn_agree_on_the_obvious():
    X = matrix(ROWS)
    knn = ItemKNN.fit(gram_matrix(X), k=3, shrink=0.0)
    h = history([3])
    assert top_k(mask_seen(knn.score(h), h), 1)[0, 0] == 4
    uknn = UserKNN(X, X, k=2)
    assert top_k(mask_seen(uknn.score(h), h), 1)[0, 0] == 4


def test_mask_seen_never_recommends_history():
    h = history([0, 1, 2])
    s = mask_seen(Popularity(matrix(ROWS)).score(h), h)
    assert set(top_k(s, 3)[0]).isdisjoint({0, 1, 2})


def test_top_k_is_sorted():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert top_k(s, 3)[0].tolist() == [1, 3, 2]


def test_recency_weights_halve_at_halflife():
    T = sp.csr_matrix(np.array([[10.0, 30.0, 20.0, 0.0]]))
    W = recency_weights(T, halflife=1.0).toarray()[0]
    assert W[1] == 1.0 and W[2] == 0.5 and W[0] == 0.25 and W[3] == 0.0


def test_mmr_spreads_near_duplicates():
    rel = np.array([1.0, 0.99, 0.98, 0.5])
    V = sp.csr_matrix(np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float32))
    assert mmr(rel, V, k=2, lam=0.0).tolist() == [0, 1]       # pure relevance
    assert mmr(rel, V, k=2, lam=0.7).tolist() == [0, 3]       # diversity pulls in the different item


def test_select_top_groups_by_user():
    pairs = np.array([[0, 5], [0, 6], [1, 7], [1, 8]])
    s = np.array([0.1, 0.9, 0.8, 0.2])
    assert select_top(pairs, s, 2, 1).tolist() == [[6], [7]]
