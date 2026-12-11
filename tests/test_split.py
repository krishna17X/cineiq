"""The evaluation protocol must not leak the future into training."""
import pytest

from cineiq.config import PROCESSED

pytestmark = pytest.mark.skipif(not (PROCESSED / "meta.json").exists(), reason="run scripts/build_data.py first")


@pytest.fixture(scope="module")
def split():
    from cineiq.data import load_split
    return load_split()


def test_holdout_not_in_train(split):
    hu = set(split.holdout["u"])
    sub = split.train[split.train["u"].isin(hu)]
    pairs = set(zip(sub["u"], sub["i"]))
    assert not pairs & set(zip(split.holdout["u"], split.holdout["i"]))


def test_holdout_is_each_users_latest(split):
    sub = split.train[split.train["u"].isin(set(split.holdout["u"]))]
    last_train = sub.groupby("u")["ts"].max()
    first_hold = split.holdout.groupby("u")["ts"].min()
    last = last_train.reindex(first_hold.index)
    known = last.notna()          # a handful of users have no in-catalog training ratings at all
    assert known.mean() > 0.999
    assert (first_hold[known] >= last[known]).all()


def test_val_and_test_users_disjoint(split):
    h = split.holdout
    assert not set(h[h["split"] == "val"]["u"]) & set(h[h["split"] == "test"]["u"])
