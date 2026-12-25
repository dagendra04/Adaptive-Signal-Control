"""Adaptive Signal Control: Streamlit dashboard.

Run:  streamlit run app.py
"""
import io
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from scipy import stats

from engine.dataset import load_rates
from engine.decision import HIGH, LOW
from engine.estimation import mahalanobis, mle_map, model_comparison, moments, window_counts
from engine.simulator import LANES, PROFILES, simulate
from ui.junction_html import build_html

UPLOAD = "Uploaded dataset"
AXIS_NAME = {"NS": "North-South", "EW": "East-West"}
SAVED = "Saved: "
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "raw")

st.set_page_config(page_title="Adaptive Signal Control", layout="wide")
st.title("Adaptive signal control")
st.caption("Fixed-time plan aur Bayesian PRML controller same arrivals par, second by second.")


def clock(t):
    s = 28800 + int(t)   # simulation starts at 08:00:00
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


@st.cache_data(show_spinner="Simulating junction...")
def run(profile, duration, seed, fixed_g, min_g, max_g, csv_bytes):
    dataset = load_rates(io.BytesIO(csv_bytes))[0] if csv_bytes else None
    return simulate(profile, duration, int(seed), min_g, max_g, fixed_g, dataset)


def payload(res):
    def pack(r):
        return {k: r[k].tolist() for k in ("q", "srv", "ax", "st", "gel", "rem", "sw", "cumd", "cuma")}
    return {"T": int(res["arr"].shape[0]), "arr": res["arr"].T.tolist(),
            "fixed": pack(res["fixed"]), "adaptive": pack(res["adaptive"])}


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    os.makedirs(SAVE_DIR, exist_ok=True)
    saved = sorted(f for f in os.listdir(SAVE_DIR) if f.lower().endswith(".csv"))
    options = list(PROFILES) + [UPLOAD] + [SAVED + f for f in saved]
    if "pending" in st.session_state:          # save ke baad wahi dataset select karo
        st.session_state["profile"] = st.session_state.pop("pending")
    if st.session_state.get("profile") not in options:
        st.session_state["profile"] = options[1]
    profile = st.selectbox("Traffic profile", options, key="profile")
    up = st.file_uploader("Dataset CSV (optional)", type="csv",
                          help="N,S,E,W columns ya ek volume/count column")
    if up is not None:
        name = st.text_input("Save as", os.path.splitext(os.path.basename(up.name))[0], key=f"name_{up.name}")
        if st.button("Save dataset"):
            safe = "".join(ch for ch in name if ch.isalnum() or ch in " _-").strip()
            path = os.path.join(SAVE_DIR, f"{safe}.csv")
            try:
                load_rates(io.BytesIO(up.getvalue()))   # invalid CSV save nahi hogi
                if not safe:
                    st.error("Valid naam daalo.")
                elif os.path.exists(path):
                    st.error("Is naam ki file pehle se hai, naam badlo.")
                else:
                    with open(path, "wb") as fh:
                        fh.write(up.getvalue())
                    st.session_state["pending"] = SAVED + f"{safe}.csv"
                    st.session_state["flash"] = f"Saved: datasets/raw/{safe}.csv"
                    st.rerun()
            except ValueError as err:
                st.error(f"Dataset error: {err}")
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    duration = st.slider("Duration (s)", 300, 1800, 600, 60)
    seed = st.number_input("Random seed", 0, 99999, 42)
    fixed_g = st.slider("Fixed green (s)", 10, 60, 30)
    min_g = st.slider("Adaptive min green (s)", 5, 30, 12)
    max_g = st.slider("Adaptive max green (s)", 30, 90, 60)

csv_bytes = None
if profile == UPLOAD:
    if up is None:
        st.info("Dataset select kiya hai, lekin CSV upload nahi hui. Normal profile chal raha hai.")
        profile = "Normal"
    else:
        csv_bytes = up.getvalue()
elif profile.startswith(SAVED):
    with open(os.path.join(SAVE_DIR, profile[len(SAVED):]), "rb") as fh:
        csv_bytes = fh.read()
    profile = UPLOAD

try:
    res = run(profile, duration, seed, fixed_g, min_g, max_g, csv_bytes)
except ValueError as err:
    st.error(f"Dataset error: {err}")
    st.stop()

arr = res["arr"]
F, A = res["fixed"], res["adaptive"]
avgF = F["cumd"][-1] / max(1, F["cuma"][-1])
avgA = A["cumd"][-1] / max(1, A["cuma"][-1])
gain = (avgF - avgA) / avgF * 100 if avgF > 0 else 0.0

c = st.columns(4)
c[0].metric("Average delay, fixed", f"{avgF:.1f} s/veh")
c[1].metric("Average delay, adaptive", f"{avgA:.1f} s/veh")
c[2].metric("Delay reduction", f"{gain:+.1f} %")
c[3].metric("Phase changes (fixed / adaptive)", f"{F['switches']} / {A['switches']}")

tabs = st.tabs(["Junctions", "Estimation", "Decision engine", "Results"])

# ---------------- Junctions ----------------
with tabs[0]:
    components.html(build_html(payload(res)), height=840, scrolling=True)
    st.caption("Play, pause, speed aur Skip to end component ke andar hain. Dono signals same vehicles dekhte hain.")

# ---------------- Estimation ----------------
with tabs[1]:
    W = window_counts(arr, 5)
    st.subheader("Arrival rate estimates (veh/s per lane)")
    st.dataframe(mle_map(arr).round(3))
    st.caption("MLE = sample mean. MAP = Gamma(1, 3) prior ke saath posterior mean.")

    mc = model_comparison(arr)
    best = mc.loc[mc["BIC"].idxmin(), "Model"]
    st.subheader("Which arrival model fits best?")
    st.dataframe(mc.round(1), hide_index=True)
    st.caption(f"BIC ke hisaab se best: {best}. Gaussian ko continuous density se compare kiya gaya hai, "
               "isliye viva mein ye caveat batana.")

    st.subheader("Mahalanobis distance of the 4-lane state (5 s windows)")
    mu, S, d2 = mahalanobis(W)
    thr = stats.chi2.ppf(0.99, 4)
    fig = go.Figure(go.Scatter(x=np.arange(len(d2)) * 5, y=d2, mode="lines", name="D²"))
    fig.add_hline(y=thr, line_dash="dash", annotation_text="99% threshold")
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="time (s)", yaxis_title="D²")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{int((d2 > thr).sum())} / {len(d2)} windows baseline se unusual hain (chi-square, df = 4).")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Mean vector μ**")
        st.dataframe(pd.DataFrame([mu], columns=LANES).round(2), hide_index=True)
    with c2:
        st.markdown("**Covariance Σ**")
        st.dataframe(pd.DataFrame(S, index=LANES, columns=LANES).round(2))

    st.subheader("Skewness and kurtosis (per-second arrivals)")
    mom = moments(arr)
    fm = go.Figure([go.Bar(x=LANES, y=mom[col], name=col, text=mom[col].round(2), textposition="outside")
                    for col in mom.columns])
    fm.add_hline(y=0, line_dash="dot")
    fm.update_layout(barmode="group", height=340, margin=dict(l=0, r=0, t=30, b=0),
                     xaxis_title="lane", yaxis_title="value")
    st.plotly_chart(fm, use_container_width=True)
    st.caption("Skewness > 0: right tail lambi. Excess kurtosis > 0: normal se heavy tail.")

    st.markdown("**Arrival distribution (lane-wise)**")
    cols = st.columns(2)
    for i, lane in enumerate(LANES):
        vals, counts = np.unique(arr[:, i], return_counts=True)
        h = go.Figure(go.Bar(x=vals, y=counts))
        h.update_layout(title=f"{lane}: skew {mom.iloc[i, 0]:.2f}, kurtosis {mom.iloc[i, 1]:.2f}",
                        height=260, margin=dict(l=0, r=0, t=40, b=0),
                        xaxis_title="arrivals per second", yaxis_title="seconds")
        cols[i % 2].plotly_chart(h, use_container_width=True)

    st.dataframe(mom.round(2))

# ---------------- Decision engine ----------------
with tabs[2]:
    decs = A["decisions"]
    if not decs:
        st.info("Abhi koi decision nahi bana. Duration badhao ya min green kam karo.")
    else:
        labels = [f"{clock(d['time'])} · {AXIS_NAME[d['green']]} green {d['elapsed']}s → {d['decision'].upper()}"
                  for d in decs]
        idx = st.selectbox("Decision point", range(len(decs)), index=len(decs) - 1,
                           format_func=lambda i: labels[i])
        d = decs[idx]
        left, right = st.columns(2)
        with left:
            st.markdown("#### Extend or switch?")
            st.caption(f"Waiting side ka forecast: {d['forecast_wait']:.1f} vehicles agle 15 s mein. "
                       f"Green side par bachega: {d['green_left']:.1f} vehicles.")
            for name, key in [("Low", "p_low"), ("Medium", "p_med"), ("High", "p_high")]:
                st.progress(min(1.0, max(0.0, d[key])), text=f"{name}  {d[key] * 100:.0f}%")
            st.caption(f"Pressure: Low ≤ {LOW}, High > {HIGH} vehicles (waiting side).")
        with right:
            m1, m2 = st.columns(2)
            m1.metric("Expected loss if extend", f"{d['loss_ext']:.2f}")
            m2.metric("Expected loss if switch", f"{d['loss_sw']:.2f}")
            verdict = "Extend" if d["decision"] == "extend" else "Switch"
            st.success(f"Chosen: {verdict} (minimum expected loss)")
        st.latex(r"A^{*}=\arg\min_{A\in\{\mathrm{Extend},\mathrm{Switch}\}} E[L(A,S)]")

        st.subheader("Decision log")
        log = pd.DataFrame(decs[::-1][:25])
        log = pd.DataFrame({
            "Time": [clock(t) for t in log["time"]],
            "Green": [AXIS_NAME[g] for g in log["green"]],
            "Elapsed (s)": log["elapsed"],
            "E[loss] extend": log["loss_ext"].round(2),
            "E[loss] switch": log["loss_sw"].round(2),
            "P(High)": (log["p_high"] * 100).round(0).astype(int).astype(str) + "%",
            "Decision": log["decision"].str.capitalize(),
        })
        st.dataframe(log, hide_index=True, use_container_width=True)

# ---------------- Results ----------------
with tabs[3]:
    summary = pd.DataFrame({
        "Metric": ["Avg delay (s/veh)", "Vehicles cleared", "Phase changes", "Peak waiting (veh)"],
        "Fixed-time": [round(avgF, 2), int(F["srv"].sum()), F["switches"], int(F["q"].sum(0).max())],
        "Adaptive PRML": [round(avgA, 2), int(A["srv"].sum()), A["switches"], int(A["q"].sum(0).max())],
    })
    st.subheader("Fixed vs adaptive")
    st.dataframe(summary, hide_index=True, use_container_width=True)

    t_axis = np.arange(len(arr))
    f1 = go.Figure()
    f1.add_scatter(x=t_axis, y=F["cumd"], name="Fixed timer", line=dict(color="#8b949e"))
    f1.add_scatter(x=t_axis, y=A["cumd"], name="Adaptive PRML", line=dict(color="#2ea043"))
    f1.update_layout(title="Cumulative delay (vehicle-seconds)", height=320, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(f1, use_container_width=True)

    f2 = go.Figure()
    f2.add_scatter(x=t_axis, y=F["q"].sum(0), name="Fixed timer", line=dict(color="#8b949e"))
    f2.add_scatter(x=t_axis, y=A["q"].sum(0), name="Adaptive PRML", line=dict(color="#2ea043"))
    f2.update_layout(title="Vehicles waiting over time", height=320, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(f2, use_container_width=True)

    f3 = go.Figure(go.Bar(x=LANES, y=arr.sum(0), marker_color="#58a6ff"))
    f3.update_layout(title="Total arrivals per lane", height=280, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(f3, use_container_width=True)

    timeline = pd.DataFrame({"second": t_axis})
    for i, l in enumerate(LANES):
        timeline[f"arrivals_{l}"] = arr[:, i]
        timeline[f"fixed_queue_{l}"] = F["q"][i]
        timeline[f"adaptive_queue_{l}"] = A["q"][i]
    timeline["adaptive_green"] = np.where(A["ax"] == 0, "NS", "EW")
    timeline["adaptive_state"] = np.where(A["st"] == 1, "green", "clearing")
    csv_text = timeline.to_csv(index=False)
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/timeline.csv", "w", encoding="utf-8") as fh:
        fh.write(csv_text)
    st.download_button("Download timeline CSV", csv_text.encode(), "timeline.csv", "text/csv")