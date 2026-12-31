import base64
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data.generator import make_stream
from engine.pipeline import Pipeline, WIN
from engine.stability import HYST_N

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOGO = ROOT / "assets" / "logo.png"
LOGO_BYTES = LOGO.read_bytes()
EVAL_CSV = ROOT / "tests" / "eval_results.csv"

N = 700
SEED = 7
TICK = 0.2
PLAY_STEPS = 2
START = {"Normal": N, "Planned_Shift": 250, "Spike": 300, "Stealthy": 150}
SCEN = {"Normal": "Normal", "Planned Shift": "Planned_Shift",
        "Sensor Spike Attack": "Spike", "Stealthy Drift Attack": "Stealthy"}
DET_NAMES = ["zscore", "pca", "iforest"]
DET_LABEL = {"zscore": "Z-Score", "pca": "PCA", "iforest": "Isolation Forest"}
MODE_RANK = {"A": 0, "B": 1, "C": 2}
MODE_BADGE = {"A": ("A · CHEAP", "badge-a"), "B": ("B · ESCALATED", "badge-b"),
              "C": ("C · FULL ENSEMBLE", "badge-c")}
SEN_NAMES = ["FLOW", "PRESSURE", "RPM", "TEMP"]
CYAN, WARN, BAD = "#4FB3D9", "#E8A317", "#E5484D"
INK, MUTED, LINE, ELEV = "#E1E2E7", "#8E9195", "#252C33", "#1B2127"
WARN_TINT, BAD_TINT = "rgba(232,163,23,0.30)", "rgba(229,72,77,0.30)"

PL = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="JetBrains Mono, monospace", size=11, color=MUTED),
    margin=dict(l=64, r=46, t=8, b=8), showlegend=False,
)


def load_css():
    css = (pathlib.Path(__file__).parent / "style.css").read_text()
    fdir = ROOT / "assets" / "fonts"
    files = {"__F_JBM_500__": "JetBrainsMono-Medium.woff2",
             "__F_JBM_600__": "JetBrainsMono-SemiBold.woff2",
             "__F_PLEX_400__": "IBMPlexSans-Text.woff2",
             "__F_PLEX_600__": "IBMPlexSans-SemiBold.woff2"}
    for token, name in files.items():
        b64 = base64.b64encode((fdir / name).read_bytes()).decode()
        css = css.replace(token, "data:font/woff2;base64," + b64)
    return css


@st.cache_data(ttl=10)
def read_eval():
    if not EVAL_CSV.exists():
        return None
    return pd.read_csv(EVAL_CSV)


def fresh(scen_key):
    st.session_state.pip = Pipeline(seed=SEED, budget=round(100 * st.session_state.get("budget_f", 0.5)))
    _, st.session_state.data, st.session_state.label = make_stream(N, scen_key, START[scen_key], SEED)
    st.session_state.idx = 0
    st.session_state.hist_s = []
    st.session_state.hist_sc = []
    st.session_state.hist_regime = []
    st.session_state.events = []
    st.session_state.alert_open = None
    st.session_state.alert_sc = None
    st.session_state.last_shift = None
    st.session_state.esc_note = None
    st.session_state.prev = None
    st.session_state.last = None
    st.session_state.playing = False


def log_step(s):
    ev = st.session_state.events
    prev = st.session_state.prev
    if prev:
        if s["regime"] != prev[0]:
            name = s["regime"].replace("_", " ")
            note = ", baseline updated" if s["regime"] == "Planned_Shift" else ""
            ev.append((s["t"], f"Regime: {name}{note}", s["active_mode"]))
            if s["regime"] == "Planned_Shift":
                st.session_state.last_shift = s["t"]
        if s["active_mode"] != prev[1]:
            up = MODE_RANK[s["active_mode"]] > MODE_RANK[prev[1]]
            word = "Escalated" if up else "De-escalated"
            st.session_state.esc_note = (prev[1], s["active_mode"], s["t"])
            ev.append((s["t"], f"{word} {prev[1]} to {s['active_mode']}", s["active_mode"]))
        if s["switches_prevented"] > prev[2]:
            ev.append((s["t"], "Switch blocked by hysteresis", s["active_mode"]))
        if s["false_alarms_suppressed"] > prev[3]:
            ev.append((s["t"], "False alarm suppressed (shadow check)", s["active_mode"]))
        if s["alert"] and not prev[4]:
            ev.append((s["t"], f"Alert: S_t {s['combined_score']:.1f} &gt; tau {s['threshold']:.1f}",
                       s["active_mode"]))
    st.session_state.prev = (s["regime"], s["active_mode"], s["switches_prevented"],
                             s["false_alarms_suppressed"], s["alert"])


def advance(k):
    pip = st.session_state.pip
    for _ in range(k):
        if st.session_state.idx >= N:
            st.session_state.playing = False
            return
        s = pip.step(st.session_state.data[st.session_state.idx])
        st.session_state.idx += 1
        log_step(s)
        st.session_state.hist_s.append(s["sensors"])
        st.session_state.hist_sc.append((s["combined_score"], s["alert"]))
        st.session_state.hist_regime.append(s["regime"])
        st.session_state.last = s
        if s["alert"] and st.session_state.alert_open is None:
            st.session_state.alert_open = s["t"]
            st.session_state.alert_sc = s["combined_score"]
    if st.session_state.alert_open is not None and pip.pending_since is None:
        st.session_state.alert_open = None
        st.session_state.alert_sc = None


def spans(mask):
    out, a = [], None
    for i, v in enumerate(mask):
        if v and a is None:
            a = i
        elif not v and a is not None:
            out.append((a, i - 1))
            a = None
    if a is not None:
        out.append((a, len(mask) - 1))
    return out


def card_head(title, right=""):
    l, r = st.columns([1.6, 1], vertical_alignment="center")
    l.markdown(f'<span class="mono-label">{title}</span>', unsafe_allow_html=True)
    if right:
        r.markdown(f'<div class="head-right">{right}</div>', unsafe_allow_html=True)


def topbar():
    lc, mc, rc = st.columns([3, 3, 1.4], vertical_alignment="center")
    with lc:
        ic, tx = st.columns([0.1, 0.9], vertical_alignment="center", gap="small")
        ic.image(LOGO_BYTES, width=26)
        tx.markdown('<span class="mono-label">CADR-Guard</span>'
                    '<span class="mono-dim">&nbsp;&nbsp;|&nbsp;&nbsp;SCADA // WATER-PLANT-01</span>',
                    unsafe_allow_html=True)
    with mc:
        t = st.session_state.last["t"] if st.session_state.last else 0
        mc.markdown(f'<span class="mono-dim">SCENARIO:&nbsp;</span>'
                    f'<span class="mono-label">{st.session_state.scen_cur.upper()}</span>'
                    f'<span class="mono-dim">&nbsp;&nbsp;t = {t:05d}</span>', unsafe_allow_html=True)
    with rc:
        mark = '<span class="dot dot-live"></span>LIVE' if st.session_state.playing \
            else '<span class="dot dot-off"></span>PAUSED'
        rc.markdown(f'<div class="live-wrap">{mark}</div>', unsafe_allow_html=True)


def kpis():
    last = st.session_state.last
    costs = last["detector_costs"]
    act = last["active_detectors"]
    draw = sum(costs[k] for k in act)
    full = sum(costs.values())
    badge, cls = MODE_BADGE[last["active_mode"]]
    sub2 = f"Draw {draw:.1f} / {full:.1f} cu instantaneous"
    if st.session_state.esc_note:
        o, n, t0 = st.session_state.esc_note
        sub2 = f"Escalated {o} to {n} at t={t0:05d}"
    sub3 = (f"Baseline updated at t={st.session_state.last_shift:05d}"
            if st.session_state.last_shift else "Baseline resyncs on planned shifts")
    numcls = "num-ok" if last["active_mode"] == "A" else "num-warn"
    c = st.columns(4, gap="small")
    c[0].markdown(f'<div class="tile"><div class="tile-label">Active mode</div>'
                  f'<span class="badge {cls}">{badge}</span>'
                  f'<div class="tile-sub">{len(act)} of {len(costs)} detectors active ({draw:.1f} cu)</div></div>',
                  unsafe_allow_html=True)
    c[1].markdown(f'<div class="tile"><div class="tile-label">Compute saved vs full ensemble</div>'
                  f'<div class="tile-num {numcls}">{last["cost_saved_pct"]:.0f}%</div>'
                  f'<div class="tile-sub">{sub2}</div></div>', unsafe_allow_html=True)
    c[2].markdown(f'<div class="tile"><div class="tile-label">False alarms suppressed</div>'
                  f'<div class="tile-num">{last["false_alarms_suppressed"]}</div>'
                  f'<div class="tile-sub">{sub3}</div></div>', unsafe_allow_html=True)
    c[3].markdown(f'<div class="tile"><div class="tile-label">Switches prevented</div>'
                  f'<div class="tile-num">{last["switches_prevented"]}</div>'
                  f'<div class="tile-sub">Switch after {HYST_N} consecutive windows</div></div>',
                  unsafe_allow_html=True)


def banner():
    if st.session_state.alert_open is None:
        return
    last = st.session_state.last
    sc = st.session_state.alert_sc if st.session_state.alert_sc is not None else last["combined_score"]
    st.markdown(f'<div class="banner"><span class="dot"></span>'
                f'ALERT at t={st.session_state.alert_open:05d}, combined score '
                f'{sc:.1f} &gt; tau {last["threshold"]:.1f}</div>',
                unsafe_allow_html=True)
    _, c2, c3 = st.columns([2.4, 1.1, 1.3], gap="small", vertical_alignment="center")
    if c2.button("Confirm attack", key="confirm", type="primary"):
        st.session_state.pip.resolve(1.0)
        st.session_state.events.append((st.session_state.pip.t, "Analyst confirmed attack",
                                        st.session_state.pip.mode))
        st.session_state.alert_open = None
    if c3.button("Mark false alarm", key="falsealarm"):
        st.session_state.pip.resolve(0.0)
        st.session_state.events.append((st.session_state.pip.t, "Analyst marked false alarm",
                                        st.session_state.pip.mode))
        st.session_state.alert_open = None


def sensor_card():
    h = np.array(st.session_state.hist_s) if st.session_state.hist_s else np.zeros((0, 4))
    label = st.session_state.label[: len(h)]
    regs = st.session_state.hist_regime
    card_head("Multivariate sensor stream",
              f'<span class="lg"><span class="sw sw-n"></span>Normal</span>'
              f'<span class="lg"><span class="sw sw-w"></span>Planned Shift</span>'
              f'<span class="lg"><span class="sw sw-b"></span>Suspicious Drift</span>')
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    bands = [(a, b, WARN_TINT) for a, b in spans(label == 1)]
    bands += [(a, b, BAD_TINT) for a, b in spans((label == 2) | (label == 3))]
    bands += [(a, b, BAD_TINT) for a, b in spans([r == "Suspicious_Drift" for r in regs])]
    for a, b, col in bands:
        fig.add_shape(type="rect", x0=a - 0.5, x1=b + 0.5, y0=0, y1=1,
                      xref="x", yref="paper", fillcolor=col, line_width=0, layer="below")
    for i in range(4):
        fig.add_trace(go.Scatter(y=h[:, i], mode="lines", line=dict(color=CYAN, width=1.3),
                                 hoverinfo="skip", showlegend=False), row=i + 1, col=1)
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, row=i + 1, col=1)
        if h.size:
            yr = "y" if i == 0 else f"y{i + 1}"
            top = float(h[:, i].max())
            fig.add_annotation(xref="paper", x=-0.02, xanchor="right", yref=yr, y=top * 1.25 + 0.1,
                               text=SEN_NAMES[i], showarrow=False,
                               font=dict(family="JetBrains Mono, monospace", size=10, color=CYAN))
            fig.add_annotation(xref="paper", x=-0.02, xanchor="right", yref=yr, y=top * 0.55,
                               text=f"{h[-1, i]:.1f}", showarrow=False,
                               font=dict(family="JetBrains Mono, monospace", size=13, color=INK))
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, linecolor=LINE)
    fig.update_layout(height=330, **PL)
    st.plotly_chart(fig, width="stretch", config=dict(displayModeBar=False))


def score_card():
    sc = np.array([a for a, _ in st.session_state.hist_sc])
    al = np.array([i for i, (_, f) in enumerate(st.session_state.hist_sc) if f], dtype=int)
    last = st.session_state.last
    thr = last["threshold"]
    card_head("Combined calibrated score (S_T)",
              f"S_{last['t']:05d} = {last['combined_score']:.2f} | tau = {thr:.2f}")
    fig = go.Figure(go.Scatter(y=sc, mode="lines", line=dict(color=CYAN, width=1.4),
                               hoverinfo="skip", showlegend=False))
    fig.add_hline(y=thr, line_dash="dash", line_color=WARN, line_width=1,
                  annotation_text=f"tau = {thr:.1f}", annotation_position="top right",
                  annotation_font=dict(color=WARN, size=10, family="JetBrains Mono, monospace"))
    if al.size:
        fig.add_trace(go.Scatter(x=al, y=sc[al], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(color=BAD, size=7, symbol="diamond")))
    ymax = max(5.0, float(sc.max()) * 1.15) if sc.size else 5.0
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, linecolor=LINE)
    fig.update_layout(height=215, **PL,
                      yaxis=dict(range=[0, ymax], tickvals=[0, thr, 5.0], gridcolor=LINE,
                                 gridwidth=0.5, zeroline=False,
                                 tickfont=dict(size=10)))
    st.plotly_chart(fig, width="stretch", config=dict(displayModeBar=False))


def trust_card():
    w = st.session_state.last["trust_weights"]
    names = [DET_LABEL[k] for k in DET_NAMES]
    vals = [w.get(k, 0.0) for k in DET_NAMES]
    card_head("Detector trust weights", f"sum = {sum(w.values()):.2f}")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=[1.0] * 3, orientation="h", width=0.4,
                         marker=dict(color=ELEV), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Bar(y=names, x=vals, orientation="h", width=0.4,
                         marker=dict(color=CYAN), hoverinfo="skip", showlegend=False))
    for i, k in enumerate(DET_NAMES):
        v = w.get(k)
        txt = f"{v:.2f}" if v is not None else "—"
        fig.add_annotation(x=1.02, xref="paper", y=names[i], yref="y", text=txt, showarrow=False,
                           xanchor="left", font=dict(family="JetBrains Mono, monospace", size=11,
                                                     color=INK if v is not None else MUTED))
    fig.update_layout(height=155, bargap=0.3, **PL,
                      xaxis=dict(range=[0, 1], visible=False),
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch", config=dict(displayModeBar=False))


def det_card():
    last = st.session_state.last
    costs = last["detector_costs"]
    act = last["active_detectors"]
    draw = sum(costs[k] for k in act)
    full = sum(costs.values())
    card_head("Active detectors", f"Draw: {draw:.1f} / {full:.1f} cu")
    rows = ""
    for k in DET_NAMES:
        on = k in act
        chip = '<span class="chip chip-on">ON</span>' if on else '<span class="chip chip-off">OFF</span>'
        rows += (f'<div class="det-row"><span>{DET_LABEL[k]}</span>'
                 f'<span class="mono-dim">{costs[k]} cu</span>{chip}</div>')
    st.markdown(rows, unsafe_allow_html=True)


def log_card():
    card_head("Event log", "Last 4")
    evs = st.session_state.events[-4:][::-1]
    if not evs:
        st.markdown('<div class="mono-dim">no events yet</div>', unsafe_allow_html=True)
        return
    rows = ""
    for t, txt, m in evs:
        rows += (f'<div class="log-row"><span class="log-t">t={t:05d}</span>'
                 f'<span class="log-x">{txt}</span><span class="log-m mode-{m}">{m}</span></div>')
    st.markdown(rows, unsafe_allow_html=True)


def baselines_card():
    card_head("CADR vs baselines", "tests/eval_results.csv")
    df = read_eval()
    if df is None:
        st.markdown('<div class="mono-dim">Run eval_baselines.py</div>', unsafe_allow_html=True)
        return
    disp = {"CADR": "CADR-Guard", "zscore alone": "Z-Score alone", "pca alone": "PCA alone",
            "iforest alone": "Isolation Forest alone", "always-on ensemble": "Always-on full ensemble"}
    body = ""
    for strat in disp:
        g = df[df["strategy"] == strat]
        if g.empty:
            continue
        ca = g[g["scenario"].isin(["Spike", "Stealthy"])]["attack caught"].eq("yes")
        saved = round(g["saved %"].mean())
        fas = int(g["false alarms (shift)"].sum())
        fan = int(g["false alarms (normal)"].sum())
        sw = int(g["mode switches"].sum())
        cls = ' class="hl"' if strat == "CADR" else ""
        body += (f"<tr{cls}><td>{disp[strat]}</td><td>{saved}%</td>"
                 f"<td>{int(ca.sum())}/{len(ca)}</td><td>{fas}</td><td>{fan}</td><td>{sw}</td></tr>")
    head = ("<tr><th>Method</th><th>Saved %</th><th>Attacks caught</th><th>False alarms (shift)</th>"
            "<th>False alarms (normal)</th><th>Mode switches</th></tr>")
    st.markdown(f'<table class="bt">{head}{body}</table>', unsafe_allow_html=True)


def render():
    topbar()
    kpis()
    banner()
    left, right = st.columns([1.45, 1], gap="small")
    with left:
        with st.container(border=True):
            sensor_card()
        with st.container(border=True):
            score_card()
    with right:
        with st.container(border=True):
            trust_card()
        with st.container(border=True):
            det_card()
        with st.container(border=True):
            log_card()
    with st.container(border=True):
        baselines_card()


@st.fragment(run_every=TICK)
def live():
    if st.session_state.playing:
        advance(PLAY_STEPS)
    render()


def sidebar():
    with st.sidebar:
        st.markdown('<div class="mono-label">Controls</div>', unsafe_allow_html=True)
        st.radio("Scenario", list(SCEN), key="scen")
        st.slider("Compute budget", 0.0, 1.0, 0.5, 0.05, key="budget_f", format="%.2f")
        lo, hi = st.columns(2)
        lo.markdown('<div class="mono-dim">LOW</div>', unsafe_allow_html=True)
        hi.markdown('<div class="mono-dim head-right">HIGH</div>', unsafe_allow_html=True)
        b1, b2 = st.columns(2, gap="small")
        if st.session_state.get("playing"):
            if b1.button("Pause", key="play"):
                st.session_state.playing = False
        else:
            if b1.button("Play", key="play"):
                st.session_state.playing = True
        if b2.button("Reset", key="reset"):
            fresh(SCEN[st.session_state.scen])
            st.rerun()
        st.markdown(f'<div class="side-facts mono-dim">SEED <b>{SEED}</b><br>'
                    f'CALIBRATION <b>MEDIAN / IQR</b><br>WINDOW <b>W = {WIN}</b></div>',
                    unsafe_allow_html=True)


st.set_page_config(page_title="CADR-Guard", page_icon=str(LOGO), layout="wide")
st.logo(str(LOGO))
st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)
sidebar()

if "pip" not in st.session_state or st.session_state.get("scen_cur") != st.session_state.scen:
    st.session_state.scen_cur = st.session_state.scen
    fresh(SCEN[st.session_state.scen])
    st.rerun()
if st.session_state.pip.budget != round(100 * st.session_state.budget_f):
    st.session_state.pip.budget = round(100 * st.session_state.budget_f)
if st.session_state.idx == 0:
    advance(1)
if st.session_state.get("playing"):
    advance(PLAY_STEPS)

live()
