"""
app.py
======
Interactive League of Legends win-probability dashboard.

Adjust the live game state with the sliders and watch BLUE side's predicted win
probability update in real time. Built with Streamlit on top of a logistic-
regression model (see src/predictor.py).

Run locally:
    streamlit run app.py

This is a RESEARCH / DEMO tool — not betting or gameplay advice.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from predictor import train_model


@st.cache_resource
def get_model():
    """Train once and cache for the session."""
    return train_model()


def main() -> None:
    st.set_page_config(page_title="LoL Win Predictor", page_icon="🎮", layout="centered")

    st.title("🎮 League of Legends — Live Win Predictor")
    st.caption("Adjust the game state and see BLUE side's win probability update "
               "in real time. Research/demo tool — not betting advice.")

    model = get_model()

    st.subheader("Game State")
    col1, col2 = st.columns(2)

    with col1:
        game_minute = st.slider("Game minute", 5, 45, 20)
        gold_diff = st.slider("Gold lead (BLUE − RED)", -15000, 15000, 0, step=250)
        kill_diff = st.slider("Kill lead (BLUE − RED)", -20, 20, 0)

    with col2:
        tower_diff = st.slider("Tower lead (BLUE − RED)", -10, 10, 0)
        dragon_diff = st.slider("Dragon lead (BLUE − RED)", -5, 5, 0)
        form_diff = st.slider("Pre-game form edge (BLUE − RED)", -0.4, 0.4, 0.0, step=0.05)

    state = {
        "gold_diff": gold_diff, "kill_diff": kill_diff, "tower_diff": tower_diff,
        "dragon_diff": dragon_diff, "form_diff": form_diff, "game_minute": game_minute,
    }
    prob = model.predict_proba(state)

    st.subheader("Prediction")
    st.metric("BLUE win probability", f"{prob*100:.1f}%")
    st.progress(prob)

    if prob >= 0.65:
        st.success("BLUE is firmly ahead.")
    elif prob <= 0.35:
        st.error("RED is firmly ahead.")
    else:
        st.info("Close game — could go either way.")

    with st.expander("How it works"):
        st.markdown(
            "- A logistic-regression model trained on synthetic match snapshots.\n"
            "- Features: gold / kill / tower / dragon leads, pre-game form, and "
            "game time (leads matter more late).\n"
            "- The model is interpretable: each lead pushes the probability in the "
            "direction you'd expect.\n"
            "- See `src/predictor.py` for the model and `tests/` for validation."
        )


if __name__ == "__main__":
    main()
