"""Load real traffic CSVs (UCI Dodgers loop sensor, Kaggle Metro Interstate)."""
import numpy as np
import pandas as pd

LANES = ["N", "S", "E", "W"]
SPLIT = {"N": 0.35, "S": 0.15, "E": 0.35, "W": 0.15}   # used for a single column
NAMES = {"N": ["n", "north"], "S": ["s", "south"], "E": ["e", "east"], "W": ["w", "west"]}


def load_rates(file, peak=0.8):
    """Return (rates of shape (rows, 4), description of the columns used)."""
    df = pd.read_csv(file)
    df.columns = [c.strip().lower() for c in df.columns]

    cols = {l: next((c for c in df.columns if c in NAMES[l]), None) for l in LANES}
    if all(cols.values()):
        m = df[[cols[l] for l in LANES]].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
        return peak * m / max(m.max(), 1), "N, S, E, W columns"

    num = df.apply(pd.to_numeric, errors="coerce")
    candidates = [c for c in df.columns if num[c].notna().all()]
    col = next((c for c in candidates if any(k in c for k in ("volume", "count", "flow", "vehicle"))),
               candidates[-1] if candidates else None)
    if col is None:
        raise ValueError("CSV mein numeric traffic column nahi mila.")
    v = num[col].to_numpy(float)
    mx = max(v.max(), 1)
    rates = np.column_stack([peak * (v / mx) * 2 * SPLIT[l] for l in LANES])
    return rates, f"'{col}' (split 35/15/35/15)"
