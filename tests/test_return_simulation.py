import numpy as np
import pandas as pd
import pytest

from src.return_simulation import (
    prepare_simulation_population,
    simulate_returns,
)


@pytest.fixture
def source():

    return pd.DataFrame({
        "order_id": ["A", "B", "C", "D"],
        "order_item_id": [1, 1, 1, 1],
        "price": [100, 200, 300, 400],
        "freight_value": [10, 20, 30, 40],
        "average_review_score": [
            5.0, 3.0, 2.0, np.nan
        ],
        "is_late_delivery": [0, 0, 1, 1],
    })


def test_risk_scores(source):

    population = prepare_simulation_population(
        source
    )

    assert population.return_risk_score.tolist() == [
        0, 1, 5, 3
    ]

    np.testing.assert_allclose(
        population.return_probability,
        [0.02, 0.04, 0.25, 0.12],
    )


def test_recovery_conditions(source):

    population = prepare_simulation_population(
        source
    )

    assert population.recovery_condition.tolist() == [
        "good",
        "repairable",
        "repairable",
        "low_recovery",
    ]


def test_same_seed_reproducibility(source):

    population = prepare_simulation_population(
        source
    )

    pd.testing.assert_frame_equal(
        simulate_returns(population, 42),
        simulate_returns(population, 42),
    )


def test_legacy_rng_compatibility(source):

    population = prepare_simulation_population(
        source
    )

    expected = np.random.RandomState(42).binomial(
        1,
        population.return_probability.to_numpy(),
    )

    actual = simulate_returns(population, 42)

    pd.testing.assert_frame_equal(
        actual,
        population.loc[
            expected.astype(bool)
        ].reset_index(drop=True),
    )


def test_global_rng_not_modified(source):

    population = prepare_simulation_population(
        source
    )

    before = np.random.get_state()

    simulate_returns(population, 42)

    after = np.random.get_state()

    assert before[0] == after[0]

    np.testing.assert_array_equal(
        before[1], after[1]
    )

    assert before[2:] == after[2:]


def test_input_not_modified(source):

    original = source.copy(deep=True)

    prepare_simulation_population(source)

    pd.testing.assert_frame_equal(
        source, original
    )


@pytest.mark.parametrize(
    "seed",
    [-1, 2**32, 1.5, True],
)
def test_invalid_seed(source, seed):

    population = prepare_simulation_population(
        source
    )

    with pytest.raises(ValueError):
        simulate_returns(population, seed)


def test_duplicate_source_items(source):

    duplicate = pd.concat([
        source, source.head(1)
    ])

    with pytest.raises(ValueError):
        prepare_simulation_population(duplicate)


def test_invalid_delivery_indicator(source):

    source.loc[0, "is_late_delivery"] = 2

    with pytest.raises(ValueError):
        prepare_simulation_population(source)


def test_probability_boundaries(source):

    population = prepare_simulation_population(
        source
    )

    population["return_probability"] = [
        0.0, 1.0, 0.0, 1.0
    ]

    result = simulate_returns(population, 42)

    assert result.order_id.tolist() == ["B", "D"]


def test_invalid_probability(source):

    population = prepare_simulation_population(
        source
    )

    population.loc[0, "return_probability"] = 1.5

    with pytest.raises(ValueError):
        simulate_returns(population, 42)
