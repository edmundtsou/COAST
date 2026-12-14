import numpy as np

from coast import _portable


def _batches():
    rng = np.random.default_rng(0)
    X = np.round(np.repeat(np.eye(3, 5) * 8, 100, axis=0) + rng.normal(size=(300, 5)), 6)
    batch = np.tile(["a", "b"], 150)
    X[batch == "b", 4] += 3
    return X, batch


def test_pca_is_exact():
    X, _ = _batches()
    U, s, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    assert np.allclose(np.abs(_portable.pca(X, 3)), np.abs(U * s)[:, :3], atol=1e-4)


def test_harmony_removes_the_batch_shift():
    X, batch = _batches()
    Z = _portable.harmony(X, batch)
    assert abs(Z[batch == "a", 4].mean() - Z[batch == "b", 4].mean()) < 0.5


def test_same_numbers_on_every_machine():
    """Fixed values: a change here changes every result computed with an earlier version."""
    X, batch = _batches()
    assert _portable._Random(0).shuffle(10).tolist() == [0, 2, 1, 5, 9, 8, 4, 7, 6, 3]
    assert _portable.harmony(X, batch)[0].tolist() == [8.1815, -0.2516, 0.66, -0.041, 0.9364]
