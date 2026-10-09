"""NIDAI — Live Network Intrusion Detection SOC Dashboard.

A dark, modern security-operations console wired to the REAL capture pipeline
(``src.live.controller.CaptureController`` -> scapy/Npcap -> flow engine ->
trained detector). Every number, chart and table on screen comes from traffic
that was actually captured and scored; nothing is fabricated. The only
non-live source is an explicitly-labelled DEMO pcap replay.

Run:
    streamlit run dashboard/live.py
"""
import datetime
import os
import sys
import time
from collections import Counter

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CLASS_ORDER, SEVERITY
from src.live.controller import CaptureController, interface_options
from src.live.detector import _load_scorer, DETECTOR_KEY
from src.live.flow_features import Flow
from src.live.plain import explain_lines, severity_rank
from src.pipeline import DETECTORS

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_PCAP = os.path.join(BASE, "results", "demo_live.pcap")

PROTO_NAMES = {6: "TCP", 17: "UDP", 1: "ICMP", 0: "Other"}

SEV_COLOR = {
    "SAFE": "#22c55e", "MEDIUM": "#f59e0b", "HIGH": "#f97316",
    "CRITICAL": "#ef4444", "UNKNOWN": "#64748b",
}
CLASS_COLOR = {
    "BENIGN": "#22c55e", "PortScan": "#f59e0b", "DoS": "#f97316",
    "DDoS": "#ef4444", "BruteForce": "#fb7185", "Botnet": "#e879f9",
    "WebAttack": "#a78bfa",
}

RERUN_S = 1.0


# --------------------------------------------------------------------- CSS --- #
CUSTOM_CSS = """
<style>
  .stApp { background: radial-gradient(1200px 600px at 20% -10%, #101a2e 0%, #070b14 55%, #05070d 100%); color:#e5e7eb; }
  #MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; height:0; }
  section[data-testid="stSidebar"] { background:#0a0f1c; border-right:1px solid #16213a; }
  .block-container { padding-top:1.2rem; padding-bottom:2rem; max-width:1500px; }

  .nidai-header {
      display:flex; align-items:center; gap:16px; justify-content:space-between;
      background:linear-gradient(120deg,#0d1626 0%, #0a1120 60%, #0d1626 100%);
      border:1px solid #1c2942; border-radius:16px; padding:16px 22px;
      box-shadow:0 10px 40px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.03);
  }
  .nidai-brand { display:flex; align-items:center; gap:14px; }
  .nidai-logo {
      width:44px;height:44px;border-radius:12px;display:flex;align-items:center;justify-content:center;
      background:linear-gradient(135deg,#06b6d4,#0891b2); box-shadow:0 0 22px rgba(34,211,238,.45);
      font-size:24px;
  }
  .nidai-title { font-size:22px;font-weight:800;letter-spacing:-.4px;margin:0;color:#f1f5f9; }
  .nidai-title span { color:#22d3ee; }
  .nidai-sub { font-size:12.5px;color:#7c8aa5;margin:2px 0 0 0; }

  .status-pill { display:inline-flex;align-items:center;gap:8px;padding:5px 13px;border-radius:999px;
      font-size:11.5px;font-weight:800;letter-spacing:.6px;text-transform:uppercase; }
  .status-live { background:rgba(34,197,94,.13); border:1px solid rgba(34,197,94,.45); color:#4ade80; }
  .status-idle { background:rgba(148,163,184,.10); border:1px solid rgba(148,163,184,.35); color:#94a3b8; }
  .status-err  { background:rgba(239,68,68,.12); border:1px solid rgba(239,68,68,.5); color:#f87171; }
  .dot { width:8px;height:8px;border-radius:50%;display:inline-block; }
  .dot-live { background:#22c55e; box-shadow:0 0 10px #22c55e; animation:pulse 1.6s infinite; }
  .dot-idle { background:#64748b; }
  .dot-err  { background:#ef4444; box-shadow:0 0 10px #ef4444; }
  @keyframes pulse { 0%{opacity:1} 50%{opacity:.35} 100%{opacity:1} }

  .kpi { background:linear-gradient(180deg,#0e1727,#0b1322); border:1px solid #1b2942; border-radius:14px;
      padding:14px 16px; box-shadow:0 6px 22px rgba(0,0,0,.35); position:relative; overflow:hidden; }
  .kpi:before { content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--accent); }
  .kpi-label { font-size:11.5px; text-transform:uppercase; letter-spacing:.7px; color:#7c8aa5; font-weight:700; }
  .kpi-value { font-size:30px; font-weight:800; color:#f8fafc; line-height:1.15; margin-top:4px; }
  .kpi-sub { font-size:11.5px; color:#64748b; margin-top:2px; }

  .panel { background:#0c1422; border:1px solid #1b2942; border-radius:14px; padding:14px 16px; }
  .panel-title { font-size:14px; font-weight:800; color:#cbd5e1; margin:0 0 10px 0; letter-spacing:.2px; }

  .alert-item { border-left:4px solid var(--sev); background:#0d1626; border-radius:9px;
      padding:10px 12px; margin-bottom:8px; }
  .alert-top { display:flex; justify-content:space-between; align-items:center; }
  .alert-class { font-weight:800; font-size:13.5px; color:#f1f5f9; }
  .alert-sev { font-size:10.5px; font-weight:800; letter-spacing:.5px; padding:2px 9px; border-radius:999px;
      background:color-mix(in srgb, var(--sev) 18%, transparent); color:var(--sev); border:1px solid var(--sev); }
  .alert-meta { font-size:12px; color:#8p98b0; color:#8896ad; font-family:ui-monospace,Menlo,monospace; margin-top:3px; }
  .muted { color:#64748b; }

  .empty-wrap { text-align:center; padding:38px 20px; color:#7c8aa5; }
  .empty-icon { font-size:46px; margin-bottom:8px; }
</style>
"""


# ------------------------------------------------------------- data helpers --- #
def _fmt_duration(sec):
    sec = int(max(sec, 0))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return "%dh %02dm %02ds" % (h, m, s)
    if m:
        return "%dm %02ds" % (m, s)
    return "%ds" % s


def _fmt_bytes(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return "%.0f %s" % (n, unit) if unit == "B" else "%.1f %s" % (n, unit)
        n /= 1024


def _fmt_count(n):
    return "{:,}".format(int(n))


def _proto_name(p):
    return PROTO_NAMES.get(int(p or 0), "IP")


@st.cache_resource(show_spinner="Loading detection model & explanation layer...")
def get_scorer(detector_key):
    return _load_scorer(detector_key, with_explain=True)


def get_controller(detector_key, flow_timeout_s, min_bwd_packets):
    """Return a persistent controller, rebuilding it if settings changed."""
    sig = (detector_key, flow_timeout_s, min_bwd_packets)
    ctrl = st.session_state.get("controller")
    if ctrl is None or st.session_state.get("controller_sig") != sig:
        if ctrl is not None and ctrl.is_running():
            return ctrl  # don't yank settings while capturing
        scorer = get_scorer(detector_key)
        ctrl = CaptureController(scorer, flow_timeout_s=flow_timeout_s,
                                 min_bwd_packets=min_bwd_packets)
        st.session_state.controller = ctrl
        st.session_state.controller_sig = sig
    return ctrl


def _alerts_frame(alerts):
    rows = []
    for a in alerts:
        f = a.get("features", {})
        rows.append({
            "_id": a.get("num"),
            "Time": datetime.datetime.fromtimestamp(
                a.get("timestamp", time.time())).strftime("%H:%M:%S"),
            "Source": "%s:%s" % (a.get("src", "?"), a.get("sport", "?")),
            "Destination": "%s:%s" % (a.get("dst", "?"), a.get("dport", "?")),
            "Protocol": _proto_name(a.get("proto")),
            "Duration": f.get("Flow Duration", 0.0) / 1e6,
            "Pkts": int(f.get("Total Fwd Packets", 0) +
                        f.get("Total Backward Packets", 0)),
            "Bytes": int(f.get("Total Length of Fwd Packets", 0) +
                         f.get("Total Length of Bwd Packets", 0)),
            "Prediction": a.get("predicted_class"),
            "Confidence": float(a.get("confidence", 0.0)) * 100.0,
            "Severity": a.get("severity"),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ header --- #
def render_header(ctrl, iface_name):
    snap = ctrl.snapshot()
    status = snap["status"]
    if status == "running":
        pill_cls, dot, label = "status-live", "dot-live", "Live Capture Active"
    elif status == "error":
        pill_cls, dot, label = "status-err", "dot-err", "Capture Error"
    else:
        pill_cls, dot, label = "status-idle", "dot-idle", status.title()
    mode = snap.get("mode")
    mode_txt = "REPLAY" if mode == "pcap" else ("LIVE" if mode == "live" else "—")
    st.markdown(f"""
    <div class="nidai-header">
      <div class="nidai-brand">
        <div class="nidai-logo">&#128737;</div>
        <div>
          <p class="nidai-title">NID<span>AI</span> &nbsp;<span style="color:#7c8aa5;font-size:13px;font-weight:600;">Network Intrusion Detection</span></p>
          <p class="nidai-sub">Live packet capture &middot; 69-feature flow analysis &middot; multi-class ML detection &middot; attack attribution</p>
        </div>
      </div>
      <div style="text-align:right;">
        <span class="status-pill {pill_cls}"><span class="dot {dot}"></span> {label}</span>
        <p class="nidai-sub" style="margin-top:6px;">Interface: <b style="color:#cbd5e1;">{iface_name or '—'}</b> &middot; {mode_txt}</p>
      </div>
    </div>
    """, unsafe_allow_html=True)


# -------------------------------------------------------------- KPI cards --- #
def render_kpis(snap):
    classes = snap["class_counts"]
    sev = snap["severity_counts"]
    suspicious = sum(v for k, v in classes.items() if k != "BENIGN")
    critical = sev.get("CRITICAL", 0) + sev.get("HIGH", 0)
    cards = [
        ("Packets Captured", _fmt_count(snap["n_packets"]),
         "%s skipped" % _fmt_count(snap["n_parse_skipped"]) if snap["n_parse_skipped"] else "all parsed", "#22d3ee"),
        ("Active Flows", _fmt_count(snap["n_active_flows"]),
         "%s finalized" % _fmt_count(snap["n_flows"]), "#38bdf8"),
        ("Total Predictions", _fmt_count(sum(classes.values())),
         "%s one-way skipped" % _fmt_count(snap["n_dropped"]), "#a78bfa"),
        ("Suspicious Flows", _fmt_count(suspicious),
         "detected intrusions", "#f59e0b"),
        ("High / Critical", _fmt_count(critical),
         "priority alerts", "#ef4444"),
    ]
    cols = st.columns(len(cards))
    for col, (label, value, sub, accent) in zip(cols, cards):
        col.markdown(f"""
        <div class="kpi" style="--accent:{accent};">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)


# ----------------------------------------------------------------- charts --- #
def _rate_frame(series, name):
    if not series:
        return pd.DataFrame({"time": [], name: []})
    df = pd.DataFrame(series, columns=["t", name])
    df["time"] = pd.to_datetime(df["t"], unit="s")
    return df


def render_charts(snap):
    col1, col2, col3 = st.columns([1.5, 1, 1])

    with col1:
        st.markdown('<p class="panel-title">&#128200; Traffic Activity (last 3 min)</p>',
                    unsafe_allow_html=True)
        pkt = _rate_frame(snap["pkt_rate"], "Packets/s")
        flow = _rate_frame(snap["flow_rate"], "Flows/s")
        atk = _rate_frame(snap.get("attack_rate", []), "Attacks/s")
        merged = pkt.merge(flow, on="time", how="outer").merge(atk, on="time", how="outer").fillna(0)
        merged = merged.set_index("time")
        if len(merged) == 0 or merged.sum(numeric_only=True).sum() == 0:
            st.markdown('<div class="muted" style="padding:36px 0;text-align:center;">'
                        'No traffic in the current window.</div>', unsafe_allow_html=True)
        else:
            long = merged.reset_index().melt("time", var_name="Metric", value_name="Value")
            chart = alt.Chart(long).mark_area(opacity=0.55, interpolate="monotone").encode(
                x=alt.X("time:T", axis=alt.Axis(title=None, grid=False, labels=False)),
                y=alt.Y("Value:Q", stack=None, axis=alt.Axis(title=None, grid=True)),
                color=alt.Color("Metric:N", scale=alt.Scale(
                    domain=["Packets/s", "Flows/s", "Attacks/s"],
                    range=["#22d3ee", "#38bdf8", "#ef4444"]), legend=alt.Legend(orient="top")),
                tooltip=["time:T", "Metric:N", "Value:Q"],
            ).properties(height=210).configure_view(stroke=None).configure_legend(
                labelColor="#94a3b8", titleColor="#94a3b8")
            chart = chart.configure_axis(labelColor="#64748b", titleColor="#64748b",
                                         gridColor="#1b2942", domainColor="#1b2942")
            st.altair_chart(chart, width="stretch")

    with col2:
        st.markdown('<p class="panel-title">&#128268; Protocol Distribution</p>',
                    unsafe_allow_html=True)
        protos = snap["proto_counts"]
        if not protos:
            _empty_chart("No protocol data yet.")
        else:
            df = pd.DataFrame({
                "Protocol": [_proto_name(k) for k in protos],
                "Flows": [v for v in protos.values()],
            }).groupby("Protocol", as_index=False).sum()
            chart = alt.Chart(df).mark_arc(innerRadius=48, stroke="#0c1422").encode(
                theta="Flows:Q", color=alt.Color("Protocol:N", scale=alt.Scale(
                    range=["#22d3ee", "#a78bfa", "#f59e0b", "#64748b"]),
                    legend=alt.Legend(orient="bottom")),
                tooltip=["Protocol:N", "Flows:Q"],
            ).properties(height=230).configure_view(stroke=None).configure_legend(
                labelColor="#94a3b8", titleColor="#94a3b8")
            st.altair_chart(chart, width="stretch")

    with col3:
        st.markdown('<p class="panel-title">&#9888; Benign vs Intrusion</p>',
                    unsafe_allow_html=True)
        classes = snap["class_counts"]
        if not classes:
            _empty_chart("No predictions yet.")
        else:
            beneficial = classes.get("BENIGN", 0)
            malicious = sum(v for k, v in classes.items() if k != "BENIGN")
            df = pd.DataFrame({"Kind": ["BENIGN", "INTRUSION"], "Flows": [beneficial, malicious]})
            chart = alt.Chart(df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                x=alt.X("Kind:N", axis=alt.Axis(title=None, labelColor="#94a3b8")),
                y=alt.Y("Flows:Q", axis=alt.Axis(title=None, gridColor="#1b2942")),
                color=alt.Color("Kind:N", scale=alt.Scale(
                    domain=["BENIGN", "INTRUSION"], range=["#22c55e", "#ef4444"]), legend=None),
                tooltip=["Kind:N", "Flows:Q"],
            ).properties(height=230).configure_view(stroke=None)
            chart = chart.configure_axis(labelColor="#64748b", titleColor="#64748b",
                                         gridColor="#1b2942", domainColor="#1b2942")
            st.altair_chart(chart, width="stretch")


def _empty_chart(text):
    st.markdown('<div class="muted" style="padding:52px 0;text-align:center;">%s</div>'
                % text, unsafe_allow_html=True)


# --------------------------------------------------------------- alert centre --- #
def render_alerts(snap, min_sev):
    st.markdown('<p class="panel-title">&#128680; Alert Centre</p>', unsafe_allow_html=True)
    attacks = [a for a in reversed(snap["alerts"])
               if a["predicted_class"] != "BENIGN"
               and severity_rank(a["severity"]) >= severity_rank(min_sev)]
    if not attacks:
        st.markdown('<div class="muted" style="padding:14px 2px;">No intrusion alerts at or '
                    'above the selected severity. The detector reports BENIGN traffic for '
                    'everything scored so far.</div>', unsafe_allow_html=True)
        return
    sigs = {}
    for a in attacks:
        k = (a.get("src"), a.get("sport"), a.get("dst"), a.get("dport"),
             a["predicted_class"])
        if k not in sigs:
            sigs[k] = {"n": 0, "first": a, "last_ts": a.get("timestamp")}
        sigs[k]["n"] += 1
        sigs[k]["last_ts"] = a.get("timestamp")
    ordered = sorted(sigs.values(), key=lambda s: -s["last_ts"])
    for s in ordered[:25]:
        a = s["first"]
        sev = a["severity"]
        color = SEV_COLOR.get(sev, "#64748b")
        ts = datetime.datetime.fromtimestamp(s["last_ts"]).strftime("%H:%M:%S")
        count = "" if s["n"] == 1 else " &middot; <b>%d&times;</b>" % s["n"]
        st.markdown(f"""
        <div class="alert-item" style="--sev:{color};">
          <div class="alert-top">
            <span class="alert-class">{a['predicted_class']} <span class="muted" style="font-weight:500;">&mdash; {PROTO_NAMES.get(int(a.get('proto') or 0),'IP')}</span></span>
            <span class="alert-sev">{sev}</span>
          </div>
          <div class="alert-meta">{a.get('src')}:{a.get('sport')} &rarr; {a.get('dst')}:{a.get('dport')} &nbsp;|&nbsp; conf {a.get('confidence',0)*100:.1f}% &nbsp;|&nbsp; {ts}{count}</div>
        </div>""", unsafe_allow_html=True)
    st.caption("Alerts are model predictions from live flow features; they are not "
               "independently verified intrusions.")


# --------------------------------------------------------------- flow table --- #
def render_flow_table(snap, min_sev):
    st.markdown('<p class="panel-title">&#128202; Live Flow Table</p>', unsafe_allow_html=True)
    df = _alerts_frame(snap["alerts"])
    if df.empty:
        st.markdown('<div class="muted" style="padding:14px 2px;">No flows have been finalized yet. '
                    'Start capture and generate traffic, or replay the DEMO pcap.</div>',
                    unsafe_allow_html=True)
        return

    c1, c2, c3 = st.columns([2, 1.4, 1])
    query = c1.text_input("Search (IP, port, class)", "", key="flow_search",
                          placeholder="e.g. 192.168.56.101 or PortScan")
    protos = c2.multiselect("Protocol", ["TCP", "UDP", "ICMP", "IP"],
                            default=["TCP", "UDP", "ICMP", "IP"], key="flow_proto")
    preds = c3.multiselect("Prediction", list(CLASS_ORDER), default=list(CLASS_ORDER),
                           key="flow_pred")

    view = df[df["Prediction"].isin(preds) & df["Protocol"].isin(protos)]
    view = view[view["Severity"].map(severity_rank).ge(severity_rank(min_sev))]
    if query.strip():
        q = query.strip().lower()
        mask = (view["Source"].str.lower().str.contains(q, regex=False) |
                view["Destination"].str.lower().str.contains(q, regex=False) |
                view["Prediction"].str.lower().str.contains(q, regex=False))
        view = view[mask]
    view = view.sort_values("_id", ascending=False)

    if view.empty:
        st.markdown('<div class="muted" style="padding:10px 2px;">No flows match the current filters.</div>',
                    unsafe_allow_html=True)
        return

    display = view.drop(columns=["_id"]).reset_index(drop=True)
    event = st.dataframe(
        display,
        width="stretch", hide_index=True, height=320,
        on_select="rerun", selection_mode="single-row", key="flow_table",
        column_config={
            "Confidence": st.column_config.ProgressColumn(
                "Confidence", min_value=0.0, max_value=100.0, format="%.1f%%"),
            "Duration": st.column_config.NumberColumn("Duration", format="%.3f s"),
            "Bytes": st.column_config.NumberColumn("Bytes", format="%d"),
        },
    )
    rows = getattr(event, "selection", {}).get("rows", []) if event else []
    if rows:
        st.session_state.selected_flow_id = int(display.iloc[rows[0]]["_id"]) \
            if "_id" in display.columns else int(view.iloc[rows[0]]["_id"])
    return df


# ---------------------------------------------------------- flow inspection --- #
def render_inspection(snap, scorer):
    st.markdown('<p class="panel-title">&#128269; Flow Inspection</p>', unsafe_allow_html=True)
    fid = st.session_state.get("selected_flow_id")
    alerts = snap["alerts"]
    selected = next((a for a in alerts if a.get("num") == fid), None)
    if selected is None:
        st.markdown('<div class="muted" style="padding:14px 2px;">Select a row in the Live Flow '
                    'Table to inspect its extracted features, prediction and explanation.</div>',
                    unsafe_allow_html=True)
        return

    sev = selected["severity"]
    color = SEV_COLOR.get(sev, "#64748b")
    st.markdown(f"""
    <div class="alert-item" style="--sev:{color};">
      <div class="alert-top">
        <span class="alert-class">Flow #{selected.get('num')} &mdash; {selected['predicted_class']}</span>
        <span class="alert-sev">{sev}</span>
      </div>
      <div class="alert-meta">{selected.get('src')}:{selected.get('sport')} &rarr; {selected.get('dst')}:{selected.get('dport')}
        &nbsp;|&nbsp; {PROTO_NAMES.get(int(selected.get('proto') or 0),'IP')}
        &nbsp;|&nbsp; confidence {selected.get('confidence',0)*100:.2f}%</div>
    </div>""", unsafe_allow_html=True)

    # Top class probabilities
    probs = sorted(selected.get("probabilities", {}).items(), key=lambda kv: -kv[1])[:4]
    if probs:
        cols = st.columns(len(probs))
        for col, (cls, p) in zip(cols, probs):
            col.markdown(
                '<div class="kpi" style="--accent:%s;">'
                '<div class="kpi-label">%s</div>'
                '<div class="kpi-value" style="font-size:20px;">%.1f%%</div></div>'
                % (CLASS_COLOR.get(cls, "#64748b"), cls, p * 100),
                unsafe_allow_html=True)

    # Explanation (on demand: expensive)
    cache = st.session_state.setdefault("explanations", {})
    if selected["predicted_class"] != "BENIGN":
        if st.button("Explain this detection", key="explain_btn_%s" % fid):
            try:
                with st.spinner("Computing 5-technique attribution..."):
                    cache[fid] = scorer.explain(Flow.vector_from_dict(selected["features"]))
            except Exception as exc:
                st.error("Explanation failed: %s" % exc)
        if fid in cache:
            for line in explain_lines(cache[fid]):
                st.markdown("> %s" % line)
        elif not selected.get("explanation"):
            st.caption("Explanation is optional and computed on demand.")

    # Feature groups
    from src.config import FEATURE_GROUPS
    for gname, ginfo in FEATURE_GROUPS.items():
        with st.expander(gname.replace("_", " "), expanded=False):
            rows = [{"Feature": f, "Value": selected["features"].get(f)}
                    for f in ginfo["features"]]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                         height=min(240, 38 * len(rows) + 40))


# ------------------------------------------------------------ system status --- #
def render_system_status(snap, detector_key, iface_opts, iface_err):
    st.markdown('<p class="panel-title">&#129514; System Status</p>', unsafe_allow_html=True)
    model_ok = "OK" if os.path.exists(os.path.join(BASE, "models", "adapted_hgbt.joblib")) else "fallback"
    backend = "Available (%d interfaces)" % len(iface_opts) if iface_opts else "Unavailable"
    capture = {"running": "Capturing", "stopped": "Stopped",
               "idle": "Idle", "error": "ERROR"}.get(snap["status"], snap["status"])
    rows = [
        ("Capture backend (Npcap/Scapy)", "OK" if iface_opts else "Unavailable"),
        ("Interfaces detected", backend + (" — " + iface_err if iface_err else "")),
        ("Detection model", "%s (%s)" % (detector_key, model_ok)),
        ("Capture state", capture),
        ("Interface", snap.get("iface") or "—"),
        ("Mode", snap.get("mode") or "—"),
        ("Elapsed", _fmt_duration(snap.get("elapsed_s", 0))),
        ("Processing errors", snap.get("error") or "none"),
    ]
    for k, v in rows:
        st.markdown(f'<div style="display:flex;justify-content:space-between;padding:5px 0;'
                    f'border-bottom:1px solid #14203a;font-size:12.5px;">'
                    f'<span class="muted">{k}</span><b style="color:#cbd5e1;text-align:right;">{v}</b></div>',
                    unsafe_allow_html=True)
    if snap.get("error"):
        st.error(snap["error"])


# ------------------------------------------------------------------ states --- #
def render_empty_state():
    st.markdown("""
    <div class="panel empty-wrap">
      <div class="empty-icon">&#128737;</div>
      <h3 style="color:#cbd5e1;margin:0 0 6px 0;">NIDAI is ready to monitor</h3>
      <p class="muted" style="max-width:640px;margin:0 auto 4px auto;">
        Select a network interface and press <b>Start Capture</b>. NIDAI will capture live packets,
        reconstruct bidirectional flows, extract the 69 CIC features and classify each flow.
      </p>
      <p class="muted" style="max-width:640px;margin:8px auto 0 auto;font-size:12px;">
        Run Streamlit as Administrator so Npcap can open the adapter. Have no live traffic?
        Use the labelled <b>DEMO</b> replay to exercise the full pipeline.
      </p>
    </div>
    """, unsafe_allow_html=True)


# -------------------------------------------------------------------- main --- #
st.set_page_config(page_title="NIDAI — Live NIDS", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

iface_opts, iface_err = interface_options()
iface_names = [o["name"] for o in iface_opts] or ["(no interfaces)"]
default_idx = next((i for i, o in enumerate(iface_opts) if o["is_default"]), 0)
IFACE_LABEL = {o["name"]: ("%s — %s" % (o["name"], o["ip"]) if o["ip"] else o["name"])
               for o in iface_opts}

# ------- sidebar controls ------- #
st.sidebar.markdown("### ⚙️ Control Panel")
detector_key = st.sidebar.selectbox(
    "Detection Model", list(DETECTORS.keys()), index=0, key="detector_select")
flow_timeout = st.sidebar.slider("Flow idle timeout (s)", 1.0, 30.0, 5.0, 0.5,
                                 help="Idle time before a flow is finalized and scored.")
min_bwd = st.sidebar.selectbox(
    "Bidirectional gate (min reverse packets)", [1, 0], index=0,
    help="1 = only score flows with traffic in both directions (recommended, "
         "discards one-way multicast noise). 0 = score everything.")
min_sev = st.sidebar.selectbox("Minimum severity shown", ["SAFE", "MEDIUM", "HIGH", "CRITICAL"],
                               index=0)
st.sidebar.caption("Only capture networks you are authorized to inspect. "
                   "Use an isolated lab for attack validation.")

if "selected_flow_id" not in st.session_state:
    st.session_state.selected_flow_id = None

ctrl = get_controller(detector_key, flow_timeout, min_bwd)

# ------- header ------- #
snap = ctrl.snapshot()
header_iface = st.session_state.get("chosen_iface", default_idx)
render_header(ctrl, snap.get("iface") or iface_names[default_idx])

# ------- top control bar ------- #
bar = st.columns([2.2, 1.2, 0.9, 0.9, 1.4])
with bar[0]:
    chosen = st.selectbox("Network Interface", iface_names,
                          index=min(default_idx, len(iface_names) - 1),
                          key="iface_select",
                          format_func=lambda n: IFACE_LABEL.get(n, n))
    st.session_state.chosen_iface = iface_names.index(chosen) if chosen in iface_names else 0
with bar[1]:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if ctrl.is_running():
        st.markdown('<span class="status-pill status-live"><span class="dot dot-live"></span> CAPTURING</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-pill status-idle"><span class="dot dot-idle"></span> STOPPED</span>',
                    unsafe_allow_html=True)
with bar[2]:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    start_clicked = st.button("▶ Start", type="primary", width="stretch",
                              disabled=ctrl.is_running(), key="btn_start")
with bar[3]:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    stop_clicked = st.button("■ Stop", width="stretch",
                             disabled=not ctrl.is_running(), key="btn_stop")
with bar[4]:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    demo_clicked = st.button("▶ DEMO replay", width="stretch",
                             disabled=ctrl.is_running(), key="btn_demo",
                             help="Replay a labelled demo pcap through the real pipeline (DEMO DATA).")

if start_clicked:
    ok, msg = ctrl.start_live(chosen)
    st.session_state.selected_flow_id = None
    if ok:
        st.toast("Capture started on %s" % chosen)
    else:
        st.error(msg)
elif stop_clicked:
    ctrl.stop()
    st.toast("Capture stopped.")
elif demo_clicked:
    ok, msg = ctrl.start_pcap(DEMO_PCAP)
    st.session_state.selected_flow_id = None
    if not ok:
        st.error(msg)

snap = ctrl.snapshot()
if snap.get("mode") == "pcap":
    st.warning("DEMO MODE — replaying a synthetic pcap through the live pipeline. "
               "This is not live network traffic.")

# ------- live body (auto-refreshing) ------- #
@st.fragment(run_every=RERUN_S)
def live_body():
    snap = ctrl.snapshot()
    render_kpis(snap)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    if snap["status"] == "idle" and snap["n_packets"] == 0:
        render_empty_state()
    elif snap["status"] == "error":
        st.error("Capture failed: %s" % snap.get("error"))

    left, right = st.columns([2.05, 1])
    with left:
        render_charts(snap)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        render_flow_table(snap, min_sev)
    with right:
        render_alerts(snap, min_sev)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        render_inspection(snap, get_scorer(detector_key))

    with st.expander("System status & diagnostics", expanded=False):
        render_system_status(snap, detector_key, iface_opts, iface_err)


live_body()
