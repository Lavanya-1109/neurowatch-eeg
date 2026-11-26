"""Shared UI components and design tokens (see CLAUDE.md). Pages must reuse these."""

import altair as alt
import pandas as pd
import streamlit as st

TOKENS = {
    "bg": "#0b1020", "surface": "#131a2e", "border": "#27324f", "primary": "#5b8def",
    "danger": "#ff4b5c", "success": "#2ecc71", "warn": "#ffb020", "text": "#e6eaf5",
    "muted": "#8b95b3", "trace": "#8ab4ff",
    "classes": ["#ff4b5c", "#ffa94d", "#b197fc", "#2ecc71", "#4dabf7"],
}  # fmt: skip

_CSS = """
<style>
.block-container{padding-top:2rem;max-width:1300px}
[data-testid="stSidebar"] .block-container{padding-top:1rem}
.nw-hero{background:linear-gradient(120deg,#16224a 0%,#1b1440 55%,#2a1230 100%);
  border:1px solid #27324f;border-radius:18px;padding:28px 32px;margin-bottom:6px}
.nw-hero h1{margin:0 0 6px 0;font-size:2.3rem;line-height:1.15}
.nw-hero p{margin:0;color:#b8c2e0;font-size:1.05rem;max-width:760px}
.nw-pill{display:inline-block;padding:3px 12px;border-radius:999px;font-size:.8rem;
  font-weight:600;margin:10px 8px 0 0;border:1px solid}
.nw-pill.info{color:#9db8ff;border-color:#3b5bb5;background:#16224a}
.nw-pill.ok{color:#7be5a4;border-color:#1f7a47;background:#0f2a1c}
.nw-pill.bad{color:#ff8b98;border-color:#a8323f;background:#34131a}
.nw-pill.warn{color:#ffcc66;border-color:#9a6a10;background:#2e220a}
.nw-banner{padding:14px 18px;border-radius:14px;font-size:1.1rem;font-weight:600;border:1px solid}
.nw-banner.bad{background:#3d1219;border-color:#ff4b5c;color:#ffd2d7}
.nw-banner.ok{background:#0f2a1c;border-color:#2ecc71;color:#c9f7da}
.nw-banner.idle{background:#16203a;border-color:#3b4c7a;color:#c9d3ea}
.nw-step{font-size:.8rem;color:#8b95b3;text-transform:uppercase;letter-spacing:.08em}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str, icon: str = "") -> None:
    st.title(f"{icon} {title}".strip())
    st.caption(subtitle)


def section(title: str, subtitle: str | None = None) -> None:
    st.subheader(title)
    if subtitle:
        st.caption(subtitle)


def pill(text: str, tone: str = "info") -> str:
    """HTML for a small status pill (render with st.markdown(..., unsafe_allow_html=True))."""
    return f'<span class="nw-pill {tone}">{text}</span>'


def banner(kind: str, text: str):
    return st.markdown(f'<div class="nw-banner {kind}">{text}</div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple[str, str, str | None]]) -> None:
    """items: (label, value, help). One bordered metric card per item."""
    for col, (label, value, help_) in zip(st.columns(len(items)), items, strict=True):
        col.metric(label, value, help=help_, border=True)


# ------------------------------------------------------------------------------- charts
def _axis(title: str, **kw) -> alt.Axis:
    return alt.Axis(title=title, labelColor=TOKENS["muted"], titleColor=TOKENS["muted"],
                    gridColor="#1d2742", domainColor=TOKENS["border"], tickColor=TOKENS["border"], **kw)  # fmt: skip


def trace_charts(
    signal, fs, starts, p_seiz, thr, k=None, onset=None, alarm_idx=None, win=178, height=250
):
    """EEG trace with seizure-probability shading (top) and probability strip (bottom).
    `k` = number of windows revealed so far (None = all) so playback never rescales the axes."""
    n_win = len(starts) if k is None else k
    n_samp = len(signal) if k is None else int(starts[n_win - 1] + win)
    total = len(signal) / fs
    lim = float(max(abs(signal).max() * 1.05, 50))
    t = pd.DataFrame({"t": [i / fs for i in range(n_samp)], "v": signal[:n_samp]})
    wins = pd.DataFrame({"t0": starts[:n_win] / fs, "t1": (starts[:n_win] + win) / fs, "p": p_seiz[:n_win]})
    mid = pd.DataFrame({"t": (starts[:n_win] + win / 2) / fs, "p": p_seiz[:n_win]})
    xscale = alt.Scale(domain=[0, total], nice=False)
    hidden = alt.Axis(labels=False, ticks=False, title=None, domain=False, gridColor="#1d2742")

    def X(field):  # every layer of the top chart shares one (hidden) x-axis definition
        return alt.X(field, scale=xscale, axis=hidden)

    bands = alt.Chart(wins).mark_rect(color=TOKENS["danger"]).encode(
        x=X("t0:Q"), x2="t1:Q",
        opacity=alt.Opacity("p:Q", scale=alt.Scale(domain=[0, 1], range=[0, 0.38]), legend=None),
        tooltip=[alt.Tooltip("p:Q", title="P(seizure)", format=".2f")])  # fmt: skip
    line = alt.Chart(t).mark_line(color=TOKENS["trace"], strokeWidth=1).encode(
        x=X("t:Q"), y=alt.Y("v:Q", scale=alt.Scale(domain=[-lim, lim]), axis=_axis("EEG (µV)", minExtent=60)))  # fmt: skip
    layers = [bands, line]
    if onset is not None:
        d = pd.DataFrame({"t": [onset / fs], "label": ["true seizure onset"]})
        layers += [
            alt.Chart(d).mark_rule(color=TOKENS["warn"], strokeDash=[5, 4]).encode(x=X("t:Q")),
            alt.Chart(d).mark_text(color=TOKENS["warn"], align="left", dx=5, dy=-4, baseline="bottom",
                                   fontSize=11, y=0).encode(x=X("t:Q"), text="label:N"),
        ]  # fmt: skip
    if alarm_idx is not None and alarm_idx < n_win:
        a = (starts[alarm_idx] + win) / fs
        d = pd.DataFrame({"t": [a], "label": ["ALARM"]})
        layers += [
            alt.Chart(d).mark_rule(color=TOKENS["danger"], strokeWidth=2).encode(x=X("t:Q")),
            alt.Chart(d).mark_text(color=TOKENS["danger"], align="left", dx=5, fontWeight="bold",
                                   fontSize=12, baseline="top", y=0).encode(x=X("t:Q"), text="label:N"),
        ]  # fmt: skip
    top = alt.layer(*layers).properties(height=height).configure(background="transparent").configure_view(strokeWidth=0)
    area = alt.Chart(mid).mark_area(color=TOKENS["danger"], opacity=0.45, line={"color": TOKENS["danger"]}).encode(
        x=alt.X("t:Q", scale=xscale, axis=_axis("time (s)")),
        y=alt.Y("p:Q", scale=alt.Scale(domain=[0, 1]), axis=_axis("P(seizure)", values=[0, 0.5, 1], minExtent=60)))  # fmt: skip
    rule = alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color=TOKENS["warn"], strokeDash=[3, 3]).encode(y="y:Q")
    bottom = (alt.layer(area, rule).properties(height=150)  # total height incl. the x-axis
              .configure(background="transparent").configure_view(strokeWidth=0))
    return top, bottom


def show_trace(*args, **kwargs) -> None:
    """EEG trace above its probability strip. Two layered charts (they stretch to the card width
    correctly); both y-axes reserve the same width so the plots line up."""
    top, bottom = trace_charts(*args, **kwargs)
    with st.container(gap="xxsmall"):
        st.altair_chart(top, width="stretch")
        st.altair_chart(bottom, width="stretch")


def prob_bars(names: list[str], probs, height: int = 190):
    df = pd.DataFrame({"state": names, "p": [float(p) for p in probs]})
    return (alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("state:N", sort=None, axis=_axis("")),
        x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), axis=_axis("probability", format="%")),
        color=alt.Color("state:N", scale=alt.Scale(domain=names, range=TOKENS["classes"]), legend=None),
        tooltip=["state", alt.Tooltip("p:Q", format=".1%")])
        .properties(height=height).configure(background="transparent").configure_view(strokeWidth=0))  # fmt: skip


def mini_trace(signal, fs, color, height=90):
    df = pd.DataFrame({"t": [i / fs for i in range(len(signal))], "v": signal})
    return (alt.Chart(df).mark_line(color=color, strokeWidth=1.1).encode(
        x=alt.X("t:Q", axis=None), y=alt.Y("v:Q", axis=None, scale=alt.Scale(domain=[-1000, 1000])))
        .properties(height=height).configure(background="transparent").configure_view(strokeWidth=0))  # fmt: skip


def explain_chart(signal, fs, importance, target_name, height=260):
    """Signal with the regions that raised (red) or lowered (blue) the probability."""
    t = [i / fs for i in range(len(signal))]
    lim = float(max(abs(signal).max() * 1.1, 50))
    m = float(abs(importance).max()) or 1.0
    df = pd.DataFrame({"t": t, "t2": [v + 1 / fs for v in t], "v": signal, "imp": importance / m})
    xscale = alt.Scale(domain=[0, t[-1]], nice=False)
    x = alt.X("t:Q", scale=xscale, axis=_axis("time (s)"))
    bars = alt.Chart(df).mark_rect(opacity=0.35).encode(
        x=alt.X("t:Q", scale=xscale), x2="t2:Q", y=alt.value(0), y2=alt.value(height - 40),
        color=alt.Color("imp:Q", scale=alt.Scale(domain=[-1, 0, 1], range=[TOKENS["primary"], "#0b1020", TOKENS["danger"]]), legend=None))  # fmt: skip
    line = alt.Chart(df).mark_line(color=TOKENS["trace"], strokeWidth=1.3).encode(
        x=x, y=alt.Y("v:Q", scale=alt.Scale(domain=[-lim, lim]), axis=_axis("EEG (µV)")),
        tooltip=[alt.Tooltip("t:Q", format=".2f"), alt.Tooltip("imp:Q", title="importance", format=".2f")])  # fmt: skip
    return (alt.layer(bars, line).properties(height=height, title=f"Why: “{target_name}”")
            .configure(background="transparent").configure_view(strokeWidth=0)
            .configure_title(color=TOKENS["text"], fontSize=13, anchor="start"))  # fmt: skip
