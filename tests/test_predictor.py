"""
test_predictor.py
=================
Validates the win-probability model behaves sensibly — the foundation the app
relies on. Tests the model logic directly (no Streamlit needed).

Run:  python tests/test_predictor.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from predictor import train_model, FEATURES


def _state(**overrides):
    base = {f: 0 for f in FEATURES}
    base["game_minute"] = 20
    base.update(overrides)
    return base


def test_probability_in_range():
    model = train_model()
    p = model.predict_proba(_state())
    assert 0.0 <= p <= 1.0


def test_even_game_near_fifty():
    """With no leads, the prediction should be roughly a coin flip."""
    model = train_model()
    p = model.predict_proba(_state())
    assert 0.35 < p < 0.65


def test_big_lead_raises_probability():
    """A large BLUE lead should push win probability clearly above 50%."""
    model = train_model()
    p = model.predict_proba(_state(gold_diff=10000, tower_diff=6, kill_diff=10, dragon_diff=3))
    assert p > 0.7


def test_big_deficit_lowers_probability():
    model = train_model()
    p = model.predict_proba(_state(gold_diff=-10000, tower_diff=-6, kill_diff=-10, dragon_diff=-3))
    assert p < 0.3


if __name__ == "__main__":
    test_probability_in_range()
    test_even_game_near_fifty()
    test_big_lead_raises_probability()
    test_big_deficit_lowers_probability()
    print("All tests passed - win-probability model behaves sensibly.")
