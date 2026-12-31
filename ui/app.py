"""CADR-Guard dashboard.

One page: live sensor chart, calibrated scores, trust weights, KPI cards and
the analyst buttons. The UI only reads the step-state dicts.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import plotly.graph_objects as go
import streamlit as st

from engine.pipeline import Pipeline

SCENARIOS = {"Normal": "normal", "Planned Shift": "planned",
             "Sensor Spike": "spike", "Stealthy Drift": "stealth"}
POINTS = 240
SPEED = 0.02
BATCH = 20
TOTAL = 900

st.set_page_config(page_title="CADR-Guard", layout="wide")

if "pipe" not in st.session_state:
    st.session_state.pipe = None
    st.session_state.steps = []
    st.session_state.playing = False
    st.session_state.scenario = None
    st.session_state.budget = None
    st.session_state.step_request = False

with st.sidebar:
    st.header("Scenario")
    name = st.selectbox("Stream", list(SCENARIOS))
    budget = st.slider("Compute budget (cost units per step)", 1, 15, 15)
    seed = st.number_input("Seed", min_value=0, max_value=999, value=0)
    if st.button("Reset"):
        st.session_state.pipe = None
        st.session_state.steps = []
        st.session_state.playing = False
        st.session_state.scenario = None
    st.divider()
    if st.session_state.playing:
        if st.button("Pause"):
            st.session_state.playing = False
    else:
        if st.button("Play"):
            st.session_state.playing = True
    if st.button("Step"):
        st.session_state.playing = False
        st.session_state.step_request = True

if st.session_state.scenario != name or st.session_state.budget != budget:
    st.session_state.pipe = Pipeline(scenario=SCENARIOS[name], seed=int(seed),
                                     n=TOTAL, budget=budget)
    st.session_state.steps = []
    st.session_state.scenario = name
    st.session_state.budget = budget

pipe = st.session_state.pipe

if st.session_state.playing or st.session_state.step_request:
    st.session_state.step_request = False
    for _ in range(BATCH):
        step = pipe.step()
        if step is None:
            st.session_state.playing = False
            break
        st.session_state.steps = st.session_state.steps + [step]

steps = st.session_state.steps
last = steps[-1] if steps else None

st.title("CADR-Guard")
st.caption("Cost aware adaptive routing for industrial telemetry. "
           "Cheap detectors by default, heavy ones only when the stream asks for them.")

if last is None:
    st.info("Press Play in the sidebar to start the stream.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Active mode", last["active_mode"])
c2.metric("Compute saved", "%.0f%%" % last["cost_saved_pct"])
c3.metric("False alarms suppressed", last["false_alarms_suppressed"])
c4.metric("Switches prevented", last["switches_prevented"])

alert_now = pipe.last_alert is not None and pipe.i - pipe.last_alert["t"] < 25
if alert_now:
    st.error("Alert at t=%d, regime %s, fused score %.2f (threshold %.2f)"
             % (pipe.last_alert["t"], last["regime"],
                pipe.last_alert.get("score", last["combined_score"]),
                last["threshold"]))
    b1, b2 = st.columns(2)
    if b1.button("Confirm attack", use_container_width=True):
        pipe.apply_verdict(1)
        st.rerun()
    if b2.button("Mark false alarm", use_container_width=True):
        pipe.apply_verdict(0)
        st.rerun()
else:
    st.success("No open alert. Regime: %s" % last["regime"])

left, right = st.columns([3, 2])

with left:
    st.subheader("Sensors")
    fig = go.Figure()
    for s in range(len(last["sensors"])):
        trace = [step["sensors"][s] for step in steps[-POINTS:]]
        fig.add_trace(go.Scatter(y=trace, x=list(range(len(trace))),
                                 name="sensor %d" % (s + 1), mode="lines"))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Calibrated detector scores")
    fig2 = go.Figure()
    for det_name in sorted(last["calibrated_scores"].keys()):
        trace = [step["calibrated_scores"].get(det_name, 0.0)
                 for step in steps[-POINTS:]]
        fig2.add_trace(go.Scatter(y=trace, x=list(range(len(trace))),
                                  name=det_name, mode="lines"))
    fig2.add_hline(y=last["threshold"], line_dash="dash", line_color="firebrick")
    fig2.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10),
                       legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig2, use_container_width=True)

with right:
    st.subheader("Trust weights")
    weights = last["trust_weights"]
    top = max(weights.values()) if weights else 0.4
    fig3 = go.Figure(go.Bar(
        x=list(weights.values()),
        y=list(weights.keys()),
        orientation="h",
        marker_color="#4c8dff"))
    fig3.update_layout(height=220, margin=dict(l=10, r=10, t=30, b=10),
                       xaxis=dict(title="weight", range=[0, max(0.4, top)]))
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Run state")
    st.markdown("""
- scenario: **%s**
- samples seen: **%d** / %d
- active detectors: **%s**
- alerts raised: **%d**
""" % (SCENARIOS[name], pipe.i, TOTAL,
       ", ".join(last["active_detectors"]) or "none", len(pipe.alerts)))

if st.session_state.playing:
    time.sleep(SPEED)
    st.rerun()
