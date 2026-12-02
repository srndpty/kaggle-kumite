import numpy as np
import pytest
from evaluation import NO_CALL, assess_sites, decode, read_window, row_scores
from finalize import require_p4_winner
from geography import apply_prior, coordinates


def test_official_f1_averages_row_scores() -> None:
    truth = [frozenset({"a", "b"}), NO_CALL, frozenset({"b"})]
    predicted = [frozenset({"a"}), NO_CALL, NO_CALL]
    assert row_scores(truth, predicted).tolist() == pytest.approx([2 / 3, 1, 0])


def test_threshold_excludes_held_out_label() -> None:
    scores = np.array([[0.3], [0.8]])
    sites = ["COR", "SSW"]
    _, _, first = assess_sites(scores, ["a"], [NO_CALL, frozenset({"a"})], sites)
    _, _, second = assess_sites(scores, ["a"], [frozenset({"a"}), frozenset({"a"})], sites)
    assert first == (0.8, 0.95)
    assert second == (0.8, 0.3)


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_probability(value: float) -> None:
    with pytest.raises(ValueError, match="Invalid probability"):
        decode(np.array([[value]]), ["a"], 0.5)


def test_final_window_is_zero_padded() -> None:
    wave = np.arange(7, dtype=np.float32)
    assert read_window(wave, 10, 1).tolist() == [5, 6, 0, 0, 0]
    with pytest.raises(ValueError, match="after the recording"):
        read_window(wave, 15, 1)


def test_geographic_adjustment_multiplies_species_odds() -> None:
    scores = np.array([[0.5, 0], [0.5, 1]])
    adjusted = apply_prior(scores, ["COR", "SSW"], {"COR": [3, 2], "SSW": [1 / 3, 2]})
    np.testing.assert_allclose(adjusted, [[0.75, 0], [0.25, 1]])
    with pytest.raises(KeyError):
        apply_prior(scores, ["COR", "SSW"], {"COR": [1, 1]})


@pytest.mark.parametrize("pair", [[float("nan"), 1.0], [91.0, 0.0], [0.0, -181.0]])
def test_invalid_coordinates(pair: list[float]) -> None:
    with pytest.raises(ValueError, match="latitude or longitude"):
        coordinates(pair)


def test_fixed_p6_parent_rejects_different_p4_winner() -> None:
    require_p4_winner("E00")
    with pytest.raises(ValueError, match="selecting E00"):
        require_p4_winner("E01")
