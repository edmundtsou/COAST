"""Steps that give the same numbers on every machine, operating system and thread count.

Seeds and package versions do not guarantee that: float32 `log1p` and BLAS differ between CPUs in the last digit, ARPACK changes with the
number of threads, and harmonypy >= 2 uses `std::shuffle`, whose result the C++ standard leaves to each standard library (the same seed gives
another order on macOS than on Linux). Leiden then turns differences of 1e-4 into other clusters. Here everything is float64, and what a
step hands to the next one is rounded far above float64 noise (about 1e-12) and far below any effect of interest."""
from __future__ import annotations

import numpy as np
import scipy.linalg
from scipy import sparse

PCA_DECIMALS = HARMONY_DECIMALS = 4
GRAPH_DECIMALS = 3
COORDINATE_DECIMALS = 7


def log_normalize(counts, target_sum: float):
    """log1p(counts per ``target_sum``) of a units x genes matrix, computed in float64, rounded to 6 decimals, float32."""
    X = sparse.csr_matrix(counts, dtype=float)
    X.sort_indices()
    total = np.asarray(X.sum(axis=1)).ravel()
    X.data = np.round(np.log1p(X.data / np.repeat(total, np.diff(X.indptr)) * target_sum), 6)
    return X.astype(np.float32)


def pca(X, n_comps: int) -> np.ndarray:
    """Exact PCA scores from the gene x gene covariance. Sign: each component's largest loading is positive."""
    X = sparse.csr_matrix(X, dtype=float)
    X.data = np.round(X.data, 6)
    n = X.shape[0]
    mean = np.asarray(X.sum(axis=0)).ravel() / n
    cov = (X.T @ X).toarray() - n * np.outer(mean, mean)
    cov = (cov + cov.T) / 2 / (n - 1)
    _, V = scipy.linalg.eigh(cov, subset_by_index=[len(cov) - n_comps, len(cov) - 1])
    V = V[:, ::-1]
    V = V * np.sign(V[np.abs(V).argmax(axis=0), np.arange(n_comps)])
    return np.round(np.asarray(X @ V) - mean @ V, PCA_DECIMALS) + 0.0


class _Random:
    """std::mt19937 with libstdc++'s uniform floats and std::shuffle written out, so every platform draws what Linux draws."""

    def __init__(self, seed: int):
        self.bits = np.random.MT19937()
        self.bits._legacy_seeding(int(seed))
        self.buffer, self.position = [], 0

    def _raw(self, n):
        return self.bits.random_raw(n).astype(np.uint32)

    def uniform(self, n: int) -> np.ndarray:
        u = self._raw(n).astype(np.float32) / np.float32(2**32)
        return np.where(u >= 1, np.nextafter(np.float32(1), np.float32(0)), u)

    def _below(self, n: int) -> int:   # Lemire's method, as uniform_int_distribution since GCC 11
        def product():
            if self.position == len(self.buffer):
                self.buffer, self.position = self._raw(4096).tolist(), 0
            self.position += 1
            return self.buffer[self.position - 1] * n

        p = product()
        if p & 0xFFFFFFFF < n:
            while p & 0xFFFFFFFF < (2**32 - n) % n:
                p = product()
        return p >> 32

    def shuffle(self, n: int) -> np.ndarray:   # two positions per draw, as std::shuffle does while n² < 2³²
        if 0xFFFFFFFF // n < n:
            raise ValueError("at most 65,535 units")
        order, i = list(range(n)), 1
        if n % 2 == 0:
            j = self._below(2)
            order[1], order[j] = order[j], order[1]
            i = 2
        while i < n:
            a, b = divmod(self._below((i + 1) * (i + 2)), i + 2)
            order[i], order[a] = order[a], order[i]
            order[i + 1], order[b] = order[b], order[i + 1]
            i += 2
        return np.array(order)


def _unit(X):
    return X / np.sqrt(np.einsum("ij,ij->i", X, X))[:, None]


def harmony(P, batch, theta: float = 6, lamb: float = 1, sigma: float = 0.1, max_iter: int = 30, max_iter_kmeans: int = 4,
            epsilon: float = 1e-2, block: float = 0.05, cutoff: float = 1e-5, seed: int = 0) -> np.ndarray:
    """Harmony for one batch variable: harmonypy 2.1.0's algorithm (a NumPy port of its C++ code, GPL-3.0; Korsunsky et al. 2019,
    Slowikowski) in float64. Given the same PCA it agrees with harmonypy's Linux build to 2e-7."""
    Z = np.asarray(P, dtype=float)
    N, d = Z.shape
    levels, b = np.unique(batch, return_inverse=True)
    B, K, rng = len(levels), int(min(round(N / 30.0), 100)), _Random(seed)
    onehot = np.eye(B)[b]
    size = onehot.sum(axis=0)
    share, X = size / N, _unit(Z)

    # start: k-means++-like seeding, then 10 Lloyd steps
    start = np.floor(rng.uniform(K) * np.float32(N) + np.float32(0.5)).astype(int)
    Y, chosen = X[np.minimum(start, N - 1)].copy(), []
    for i in range(K):
        with np.errstate(divide="ignore"):
            p = -np.log(rng.uniform(N).astype(float)) / (np.abs((1 - X @ Y[i]) * 2) + 1e-10)
        p[chosen] = p.max()
        best = int(p.argmin())
        while best in chosen:
            p[best] = p.max()
            best = int(p.argmin())
        chosen.append(best)
        Y[i] = X[best]
    for _ in range(10):
        nearest = np.round(np.einsum("ij,ij->i", Y, Y)[None] - 2 * (X @ Y.T), 10).argmin(axis=1)
        n_members = np.bincount(nearest, minlength=K)
        if not (n_members > 0).all():
            raise RuntimeError("Harmony: a k-means cluster lost all its units")
        Y = np.asarray(sparse.csr_matrix((np.ones(N), (nearest, np.arange(N))), (K, N)) @ X) / n_members[:, None]
    Y = _unit(Y)

    def softmax(logits):
        R = np.exp(logits - logits.max(axis=1, keepdims=True))
        return R / R.sum(axis=1, keepdims=True)

    def assign():
        D = 2 * (1 - X @ Y.T)
        R = softmax(-D / sigma)
        return D, R, R.T @ onehot, np.outer(R.sum(axis=0), share)

    def objective():
        with np.errstate(divide="ignore", invalid="ignore"):
            entropy = sigma * np.where(R > 0, R * np.log(R), 0).sum()
        diversity = (theta * sigma * O * np.log((O + E + 1) / (2 * E + 1))).sum()
        return 2000.0 / N * ((R * D).sum() + entropy + diversity)

    D, R, O, E = assign()
    objectives, Z_corr = [objective()], None
    n_blocks, per_block = int(np.ceil(1 / np.float32(block))), max(1, int(np.float32(N) * np.float32(block)))
    for _ in range(max_iter):
        if Z_corr is not None:
            X = _unit(Z_corr)
            D, R, O, E = assign()
        for _ in range(max_iter_kmeans):
            order = rng.shuffle(N)
            for q in range(n_blocks):
                j = order[q * per_block:N if q == n_blocks - 1 else (q + 1) * per_block]
                if not len(j):
                    break
                r, f = R[j], onehot[j]
                O -= r.T @ f
                E -= np.outer(r.sum(axis=0), share)
                penalty = theta * (np.log(2 * E + 1) - np.log(O + E + 1))
                r = softmax(-D[j] / sigma + penalty[:, b[j]].T)
                R[j] = r
                O += r.T @ f
                E += np.outer(r.sum(axis=0), share)
        objectives.append(objective())
        # correction: in each cluster, a ridge regression on the batches (unpenalised intercept)
        W, totals = np.zeros((B, K, d)), np.stack([R[b == k].sum(axis=0) for k in range(B)])
        weighted = np.stack([R[b == k].T @ Z[b == k] for k in range(B)])
        for k in range(K):
            keep = np.flatnonzero(O[k] / size > cutoff)
            if len(keep) < 2:
                continue
            o, rz = totals[keep, k], weighted[keep, k]
            diag = o + lamb
            Y[k] = (rz.sum(axis=0) - (o / diag) @ rz) / (o.sum() - (o * o / diag).sum())
            W[keep, k] = (rz - np.outer(o, Y[k])) / diag[:, None]
        Z_corr = Z.copy()
        for k in range(B):
            Z_corr[b == k] -= R[b == k] @ W[k]
        Y = _unit(Y)
        change = (objectives[-2] - objectives[-1]) / abs(objectives[-2])
        if 0 <= change < epsilon:
            break
    return np.round(Z_corr, HARMONY_DECIMALS) + 0.0
