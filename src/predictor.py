"""
predictor.py
============
The model behind the app. Trains a logistic-regression win-probability model on
synthetic League of Legends match snapshots, and exposes a single function to
predict BLUE-side win probability from a game state.

The relationship is intentionally interpretable: gold, objectives, kills, and
form all push the probability in sensible directions, so the interactive app
behaves the way a viewer would expect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

FEATURES = ["gold_diff", "kill_diff", "tower_diff", "dragon_diff",
            "form_diff", "game_minute"]


def _synthetic_training_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    game_minute = rng.integers(8, 40, n)
    gold_diff = rng.normal(0, 3000, n)
    kill_diff = rng.integers(-15, 16, n)
    tower_diff = rng.integers(-8, 9, n)
    dragon_diff = rng.integers(-4, 5, n)
    form_diff = rng.uniform(-0.4, 0.4, n)

    advantage = (
        0.00035 * gold_diff
        + 0.12 * kill_diff
        + 0.30 * tower_diff
        + 0.22 * dragon_diff
        + 2.0 * form_diff
        + 0.01 * (gold_diff / 1000) * game_minute   # leads matter more late
    )
    prob = 1 / (1 + np.exp(-advantage / 1.4))
    blue_win = (rng.uniform(0, 1, n) < prob).astype(int)

    return pd.DataFrame({
        "gold_diff": gold_diff, "kill_diff": kill_diff, "tower_diff": tower_diff,
        "dragon_diff": dragon_diff, "form_diff": form_diff,
        "game_minute": game_minute, "blue_win": blue_win,
    })


@dataclass
class WinModel:
    pipeline: Pipeline

    def predict_proba(self, state: dict) -> float:
        """Return BLUE win probability (0-1) for a single game state dict."""
        row = pd.DataFrame([{f: state[f] for f in FEATURES}])
        return float(self.pipeline.predict_proba(row)[0, 1])


def train_model() -> WinModel:
    df = _synthetic_training_data()
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipe.fit(df[FEATURES], df["blue_win"])
    return WinModel(pipeline=pipe)
