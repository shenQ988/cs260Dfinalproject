import numpy as np

from data_selection import select_indices


def test_selection_is_class_balanced_and_disjoint():
    targets = np.repeat(np.arange(10), 20)
    difficulty = np.linspace(0, 1, len(targets), dtype=np.float32)
    kept, removed = select_indices(targets, difficulty, 0.25, "hard", 0)
    assert len(removed) == 50
    assert len(kept) == 150
    assert len(np.intersect1d(kept, removed)) == 0
    for digit in range(10):
        assert int((targets[removed] == digit).sum()) == 5


def test_random_selection_is_reproducible():
    targets = np.repeat(np.arange(10), 20)
    difficulty = np.zeros(len(targets), dtype=np.float32)
    _, removed_a = select_indices(targets, difficulty, 0.10, "random", 2026)
    _, removed_b = select_indices(targets, difficulty, 0.10, "random", 2026)
    np.testing.assert_array_equal(removed_a, removed_b)

