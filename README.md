# 🎮 League of Legends — Live Win Predictor (Streamlit App)

An **interactive web app** that predicts a team's win probability from the live
game state. Move the sliders — gold lead, objectives, kills, game time — and
watch the prediction update in real time.

This demonstrates an **end-to-end data science deliverable**: a trained model
wrapped in a deployable, interactive interface that a non-technical user can
actually use.

> ⚠️ Research / demo tool built on synthetic data — not betting or gameplay advice.

---

## ✨ What it shows

- **End-to-end ML** — from a trained model (`src/predictor.py`) to a usable
  product (`app.py`), not just a notebook.
- **Interactivity** — real-time prediction as the user adjusts game state.
- **Interpretability** — each lever (gold, towers, dragons, kills, form, time)
  moves the probability the way domain intuition expects.
- **Tested logic** — the model is unit-tested independently of the UI.

## 🖥️ Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

## ☁️ Deploy (free)

Push this repo to GitHub and deploy on **Streamlit Community Cloud**
(share.streamlit.io) — point it at `app.py` and it builds from
`requirements.txt`. You'll get a public URL to share on your CV/LinkedIn.

## 🧠 The model

A logistic-regression classifier trained on synthetic match snapshots. Features:
gold / kill / tower / dragon differentials, pre-game form edge, and game minute
(with a gold×time interaction, since leads are more decisive late). Logistic
regression keeps the app's behavior interpretable and predictable.

## ✅ Validation

```bash
python tests/test_predictor.py
```

Confirms probabilities stay in [0, 1], an even game predicts ~50%, a large lead
pushes the probability high, and a large deficit pushes it low.

## 🗂️ Project layout

```
app.py                 # Streamlit interface
src/
  predictor.py         # model training + prediction
tests/
  test_predictor.py    # model-behavior checks
requirements.txt
```

## 🔭 Roadmap
- [ ] Load the trained model from the sibling esports-win-predictor project
- [ ] Add a win-probability-over-time chart for a full match
- [ ] Connect to the Riot API for live/real match input

---
**Author:** Dennis Chen (陳雲皓) · [LinkedIn](https://linkedin.com/in/dennischen2507) · [GitHub](https://github.com/dennis20413)

*Built on my background as an esports referee and competitive coach — the feature design reflects how a game is actually read.*
