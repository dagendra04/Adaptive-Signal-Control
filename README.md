# Adaptive Traffic Control (PRML)

Setup (Windows, VS Code terminal):

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Structure:
- app.py                   Streamlit UI (Junctions, Estimation, Decision engine, Results)
- engine/simulator.py      Poisson arrivals, fixed-time and adaptive controllers
- engine/decision.py       Gamma-Poisson predictive, expected loss, pressure levels
- engine/estimation.py     MLE, MAP, Mahalanobis, skewness/kurtosis, AIC/BIC
- engine/dataset.py        CSV loader (UCI Dodgers loop, Kaggle Metro)
- ui/junction_html.py      Animated junction component (canvas)
- datasets/raw, processed  Put downloaded CSVs here
- outputs/                 Timeline CSV export

Tuned constants live in engine/decision.py (SW_PENALTY = 0.5, H = 15 s).
