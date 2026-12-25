"""Four-lane junction simulator (1 s steps).

Fixed-time and adaptive PRML controllers run on the SAME arrivals
(common random numbers), so the comparison is fair.
"""
import numpy as np
from .decision import decide, CLEAR, EXTEND  # noqa: F401  (EXTEND kept for readers)

LANES = ["N", "S", "E", "W"]
AXES = {"NS": ["N", "S"], "EW": ["E", "W"]}
SAT = 0.5    # veh/s per lane while green
HIST = 30    # sliding window for MLE / MAP (s)
PROFILES = {
    "Light": {"N": 0.15, "S": 0.08, "E": 0.20, "W": 0.05},
    "Normal": {"N": 0.30, "S": 0.15, "E": 0.40, "W": 0.10},
    "Peak": {"N": 0.50, "S": 0.25, "E": 0.70, "W": 0.20},
}


def build_rates(T, profile, dataset=None):
    """Per-second Poisson rates per lane, shape (T, 4)."""
    if dataset is not None:
        return dataset[(np.arange(T) // 5) % len(dataset)]
    base = np.array([PROFILES[profile][l] for l in LANES])
    t = np.arange(T)
    rates = base[None, :] * (1 + 0.35 * np.sin(t / 45))[:, None]
    if profile == "Peak":
        rates[(t >= 240) & (t < 300), 2] *= 1.8   # East surge
    return rates


def generate_arrivals(rates, seed):
    return np.random.default_rng(seed).poisson(rates)


def run_controller(arr, kind, min_g=12, max_g=60, fixed_g=30):
    T = len(arr)
    q = dict.fromkeys(LANES, 0)
    credit = dict.fromkeys(LANES, 0.0)
    hist = {a: [] for a in AXES}
    waited = {a: 0 for a in AXES}
    axis, state, gel, rem, nxt = "NS", "g", 0, 0, None
    switches, delay, arrived = 0, 0.0, 0

    qrec = np.zeros((4, T), int)
    srv = np.zeros((4, T), int)
    ax = np.zeros(T, int)
    stg = np.zeros(T, int)
    gels = np.zeros(T, int)
    rems = np.zeros(T, int)
    sw = np.zeros(T, int)
    cumd = np.zeros(T)
    cuma = np.zeros(T)
    decisions = []

    for t in range(T):
        # 1) arrivals
        for i, l in enumerate(LANES):
            q[l] += int(arr[t, i])
        arrived += int(arr[t].sum())
        for a in AXES:
            hist[a].append(int(sum(arr[t, LANES.index(l)] for l in AXES[a])))
            if len(hist[a]) > HIST:
                hist[a].pop(0)

        # 2) service and signal logic
        if state == "g":
            gel += 1
            for l in AXES[axis]:
                credit[l] = min(credit[l] + SAT, 1.0)
                if q[l] > 0 and credit[l] >= 1:
                    q[l] -= 1
                    srv[LANES.index(l), t] += 1
                    credit[l] -= 1
                elif q[l] == 0:
                    credit[l] = 0.0
            other = "EW" if axis == "NS" else "NS"
            waited[axis] = 0
            waited[other] += 1

            want_switch = kind == "fixed" and gel >= fixed_g
            if kind == "adaptive" and gel >= min_g:
                qax = {a: sum(q[l] for l in AXES[a]) for a in AXES}
                d = decide(qax, hist, axis, waited, force=gel >= max_g)
                if gel % 5 == 0 or d["decision"] == "switch":
                    decisions.append({"time": t, "green": axis, "elapsed": gel, **d})
                want_switch = d["decision"] == "switch"

            if want_switch:
                state, rem, nxt = "c", CLEAR, other
                switches += 1
        else:
            rem -= 1
            if rem <= 0:
                axis, state, gel = nxt, "g", 0
                credit = dict.fromkeys(LANES, 0.0)

        # 3) record this second
        delay += sum(q.values())
        for i, l in enumerate(LANES):
            qrec[i, t] = q[l]
        ax[t] = 0 if axis == "NS" else 1
        stg[t] = 1 if state == "g" else 0
        gels[t] = gel
        rems[t] = rem if state == "c" else 0
        sw[t] = switches
        cumd[t] = delay
        cuma[t] = arrived

    return {
        "q": qrec, "srv": srv, "ax": ax, "st": stg, "gel": gels, "rem": rems,
        "sw": sw, "cumd": cumd, "cuma": cuma, "switches": switches,
        "decisions": decisions,
    }


def simulate(profile, T, seed, min_g=12, max_g=60, fixed_g=30, dataset=None):
    rates = build_rates(T, profile, dataset)
    arr = generate_arrivals(rates, seed)
    return {
        "arr": arr,
        "rates": rates,
        "fixed": run_controller(arr, "fixed", fixed_g=fixed_g),
        "adaptive": run_controller(arr, "adaptive", min_g=min_g, max_g=max_g),
    }
