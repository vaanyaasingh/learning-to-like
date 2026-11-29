import pytest

from taste.data.splits import Fold, assign_split, check_disjoint, make_folds
from tests.fixtures import SyntheticData

TWENTY = [f"d{i:02d}" for i in range(20)]


def test_prd_fold_sizes():
    folds = make_folds(TWENTY)
    assert len(folds) == 5
    for f in folds:
        assert (len(f.test), len(f.val), len(f.train)) == (4, 3, 13)


def test_no_designer_in_two_splits_of_a_fold():
    for f in make_folds(TWENTY):
        assert set(f.train) | set(f.val) | set(f.test) == set(TWENTY)
        assert not set(f.train) & set(f.test)
        assert not set(f.val) & set(f.test)
        assert not set(f.train) & set(f.val)


def test_each_designer_is_tested_exactly_once():
    tested = [d for f in make_folds(TWENTY) for d in f.test]
    assert sorted(tested) == TWENTY


def test_folds_are_seeded():
    assert make_folds(TWENTY, seed=1) == make_folds(TWENTY, seed=1)
    assert make_folds(TWENTY, seed=1) != make_folds(TWENTY, seed=2)


def test_check_disjoint_catches_leak():
    with pytest.raises(AssertionError):
        check_disjoint(Fold(0, train=("a", "b"), val=(), test=("b",)))


def test_too_few_designers_raise():
    with pytest.raises(ValueError):
        make_folds(["a", "b", "c"], n_folds=5)
    with pytest.raises(ValueError, match="no training"):
        make_folds([f"d{i}" for i in range(6)], n_folds=5, n_val=5)


def test_assign_split_on_synthetic(synthetic: SyntheticData):
    fold = make_folds(synthetic.designers["designer_id"], n_folds=3, n_val=1)[0]
    out = assign_split(synthetic.designers, fold)
    assert out["split"].value_counts().to_dict() == {"train": 3, "test": 2, "val": 1}
