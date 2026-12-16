import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

import coast  # noqa: E402


def _labelled(missing):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2))
    labels = pd.Categorical(["a"] * 10 + ["b"] * 10 + ([None] if missing else ["b"]) * 10, categories=["a", "b"])
    adata = ad.AnnData(np.zeros((30, 1)), obs=pd.DataFrame({"segment": labels}, index=[str(i) for i in range(30)]),
                       obsm={"X_harmony": X})
    adata.uns["coast"] = {"use_rep": "X_harmony", "nodes": X[:5]}
    adata.uns["segment_colors"] = ["#ff0000", "#0000ff"]
    return adata


def _colours(ax):
    return [tuple(c) for c in ax.collections[0].get_facecolors()]


def test_curve_draws_units_without_a_category_in_na_color():
    ax = coast.pl.curve(_labelled(missing=True), color="segment", na_color="lightgray")
    colours = _colours(ax)
    assert colours.count(to_rgba("#0000ff")) == 10            # only the "b" units, not the 10 missing ones
    assert colours.count(to_rgba("lightgray")) == 10
    assert colours[:10] == [to_rgba("lightgray")] * 10        # drawn first, beneath the labelled units
    assert "NA" in [t.get_text() for t in ax.get_legend().get_texts()]
    plt.close("all")


def test_curve_without_missing_values_is_unchanged():
    ax = coast.pl.curve(_labelled(missing=False), color="segment")
    colours = _colours(ax)
    assert colours.count(to_rgba("#0000ff")) == 20 and colours.count(to_rgba("#ff0000")) == 10
    assert "NA" not in [t.get_text() for t in ax.get_legend().get_texts()]
    plt.close("all")
