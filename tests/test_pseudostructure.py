import anndata as ad
import numpy as np

import coast


def _arc():
    rng = np.random.default_rng(0)
    s = rng.uniform(0, np.pi, 400)
    X = np.c_[np.cos(s), np.sin(s), np.zeros_like(s)] * 5 + rng.normal(scale=0.2, size=(400, 3))
    return ad.AnnData(np.zeros((400, 1)), obsm={"X_harmony": X}), s


def test_parallel_starts_give_the_serial_curve():
    serial, s = _arc()
    parallel = serial.copy()
    coast.tl.pseudostructure(serial, n_nodes=15, n_starts=3)
    coast.tl.pseudostructure(parallel, n_nodes=15, n_starts=3, n_jobs=3)
    assert np.array_equal(serial.obs["pseudostructure"], parallel.obs["pseudostructure"])
    assert abs(np.corrcoef(serial.obs["pseudostructure"], s)[0, 1]) > 0.95
