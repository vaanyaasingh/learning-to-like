import numpy as np
import pandas as pd
import pytest

from taste.data.schema import (
    Dataset,
    SchemaError,
    make_pair_id,
    strength_to_weight,
    validate,
)
from tests.fixtures import SyntheticData


def test_strength_maps_to_default_weights():
    np.testing.assert_allclose(strength_to_weight(np.array([1, 2, 3, 4])), [0.25, 0.5, 0.75, 1.0])


def test_strength_custom_mapping_and_unknown_level():
    np.testing.assert_allclose(strength_to_weight(pd.Series([1, 2]), {1: 1.0, 2: 2.0}), [1.0, 2.0])
    with pytest.raises(SchemaError, match="5"):
        strength_to_weight(np.array([1, 5]))


def test_pair_id_is_order_independent():
    a, b = pd.Series(["x", "y"]), pd.Series(["y", "x"])
    ids = make_pair_id(a, b)
    assert ids[0] == ids[1] == "x__y"


def test_synthetic_data_is_valid(synthetic: SyntheticData):
    validate(Dataset(synthetic.screens, synthetic.judgments, synthetic.designers))


def test_validate_reports_bad_rows(synthetic: SyntheticData):
    j = synthetic.judgments.copy()
    j.loc[0, "screen_b"] = "nope"
    j.loc[1, "choice"] = 2
    with pytest.raises(SchemaError) as err:
        validate(Dataset(synthetic.screens, j, synthetic.designers))
    assert "unknown screens" in str(err.value) and "choice" in str(err.value)


def test_validate_missing_columns(synthetic: SyntheticData):
    with pytest.raises(SchemaError, match="missing columns"):
        judgments = synthetic.judgments.drop(columns="strength")
        validate(Dataset(synthetic.screens, judgments, synthetic.designers))
