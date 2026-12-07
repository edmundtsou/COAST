import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

sc = pytest.importorskip("scanpy")
from coast.tl import label_clusters  # noqa: E402


def _mixed():
    """Three structures A, B, C with their own marker genes; cluster '1' holds all of B and C."""
    rng = np.random.default_rng(0)
    n, genes = 150, [f"{s}{i}" for s in "ABC" for i in range(5)] + [f"bg{i}" for i in range(85)]
    X = rng.poisson(1.0, (3 * n, len(genes))).astype(float)
    for k, s in enumerate("ABC"):
        X[k * n:(k + 1) * n, [genes.index(f"{s}{i}") for i in range(5)]] += 8
    a = AnnData(np.log1p(X), obs=pd.DataFrame(index=[f"u{i}" for i in range(3 * n)]))
    a.var_names = genes
    a.obs["truth"] = np.repeat(list("ABC"), n)
    a.obs["leiden"] = pd.Categorical(np.where(a.obs.truth == "A", "0", "1"))
    sc.pp.pca(a, n_comps=10)
    sc.pp.neighbors(a, n_neighbors=15)
    return a, {s: [f"{s}{i}" for i in range(5)] for s in "ABC"}


def test_default_labels_whole_clusters():
    a, panels = _mixed()
    t = label_clusters(a, panels)
    assert set(t.label) == {"A", t.loc["1", "label"]} and t.loc["1", "margin"] < 0.5


def test_subcluster_splits_a_mixed_cluster():
    a, panels = _mixed()
    label_clusters(a, panels, min_score=0.2, subcluster_margin=0.5)
    agree = (a.obs.label.astype(str) == a.obs.truth).mean()
    assert agree > 0.95 and "leiden_sub" in a.obs


def test_subcluster_leaves_one_family_alone():
    a, panels = _mixed()
    label_clusters(a, panels, min_score=0.2, subcluster_margin=0.5, family={"B": "BC", "C": "BC"})
    assert a.obs.leiden_sub.astype(str).isin(["0", "1"]).all()
