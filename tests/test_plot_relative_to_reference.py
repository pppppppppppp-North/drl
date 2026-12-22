import pandas as pd
import pytest

from scripts.plot_relative_to_reference import relative_wealth, spread


def _chained():
    rows = []
    for name, values in {"ref": [1.0, 1.1, 1.0], "a": [1.0, 1.21, 1.05]}.items():
        rows += [{"date": d, "policy": name, "value": v, "variant": name}
                 for d, v in zip(("2020-01-01", "2020-01-02", "2020-01-03"), values)]
    return pd.DataFrame(rows)


def test_relative_wealth_is_the_percent_ahead_of_the_reference():
    table = relative_wealth(_chained(), "ref", ["a"])
    assert table["a"].tolist() == pytest.approx([0.0, 10.0, 5.0])
    with pytest.raises(SystemExit, match="not in the chained"):
        relative_wealth(_chained(), "ref", ["b"])


def test_labels_keep_their_order_and_do_not_overlap():
    heights = spread([1.0, 0.9, 3.0], 0.5)
    assert heights[1] < heights[0] < heights[2]
    assert heights[0] - heights[1] >= 0.5 - 1e-6 and heights[2] == 3.0
