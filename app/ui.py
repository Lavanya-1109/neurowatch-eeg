"""NeuroWatch UI kit: design tokens, HTML components and chart builders.

Design system = "Neural Signal Intelligence Console" (see CLAUDE.md). Pages must reuse these
components instead of writing their own styles. Colours / fonts live in app/theme.css (:root).
HTML components are rendered with st.html (no markdown parsing, so indentation is harmless).
"""

import base64
import html as _html
import re
import textwrap
from pathlib import Path
from urllib.parse import quote

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

TOKENS = {
    "bg": "#080F1B", "bg2": "#0D1827", "panel": "#142438", "line": "#263A50",
    "teal": "#54E4CF", "lime": "#C5F36A", "coral": "#FF776F",
    "text": "#ECF3FA", "muted": "#8FA3B9",
    # five brain states: seizure, tumour area, healthy area, eyes closed, eyes open
    "classes": ["#FF776F", "#F4B860", "#B8A1FF", "#C5F36A", "#6CCBFF"],
}  # fmt: skip
T = TOKENS
MONO = "IBM Plex Mono, ui-monospace, SF Mono, Menlo, monospace"
FONT = "Space Grotesk, Manrope, system-ui, sans-serif"
GRID = "#1a2b40"

_FONTS = "@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');"  # noqa: E501

# 24x24 stroke icons used as CSS masks for the navigation rail
_ICONS = {
    "overview": "<rect x='3' y='3' width='7' height='7' rx='1.6'/><rect x='14' y='3' width='7' height='7' rx='1.6'/><rect x='3' y='14' width='7' height='7' rx='1.6'/><rect x='14' y='14' width='7' height='7' rx='1.6'/>",
    "live": "<path d='M2 12h4.2l2.6-7.5 4.4 15 2.8-7.5H22'/>",
    "explorer": "<circle cx='10.5' cy='10.5' r='6.6'/><path d='M15.6 15.6 21 21'/><path d='M7 10.6h2l1-2.2 1.6 4.4 1-2.2h1.4'/>",
    "upload": "<path d='M12 16V4'/><path d='m7 8.6 5-5 5 5'/><path d='M4 16v2.6c0 .8.6 1.4 1.4 1.4h13.2c.8 0 1.4-.6 1.4-1.4V16'/>",
    "report": "<path d='M5 20V11'/><path d='M12 20V4'/><path d='M19 20v-6.5'/><path d='M3 20.5h18'/>",
}


def _icon_url(inner: str) -> str:
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>{inner}</svg>"
    return f'url("data:image/svg+xml,{quote(svg)}")'


def inject_css() -> None:
    css = (Path(__file__).parent / "theme.css").read_text()
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)  # markdown would break a <style> block at blank lines,
    css = re.sub(r"\s+", " ", css).strip()  # so ship it as one minified line
    icons = "".join(f'[class*="st-key-nav_{k}"] a{{--icon:{_icon_url(v)}}}' for k, v in _ICONS.items())
    st.markdown(f"<style>{_FONTS}</style><style>{css}{icons}</style>", unsafe_allow_html=True)


def html(s: str) -> None:
    st.html(textwrap.dedent(s).strip())


def esc(s) -> str:
    return _html.escape(str(s))


# --------------------------------------------------------------------- shell pieces
def svg_img(svg: str, alt: str, cls: str = "", style: str = "") -> str:
    """st.html strips inline <svg>, so SVGs are embedded as images (their own CSS animations still run)."""
    b64 = base64.b64encode(svg.encode()).decode()
    return f'<img class="{cls}" style="{style}" alt="{esc(alt)}" src="data:image/svg+xml;base64,{b64}">'


def brand() -> None:
    logo = """<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">
        <rect x="1" y="1" width="38" height="38" rx="11" fill="#0D1827" stroke="#263A50"/>
        <circle cx="20" cy="20" r="12.5" fill="none" stroke="#54E4CF" stroke-opacity=".35"/>
        <path d="M6 21h7l2.6-7.2 4.2 13.4 3.2-8 1.6 1.8H34" fill="none" stroke="#54E4CF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="34" cy="21" r="1.7" fill="#C5F36A"/></svg>"""
    html(f'''<div class="nw-brand">{svg_img(logo, "NeuroWatch logo", style="width:40px;height:40px")}
      <div><b>NeuroWatch</b><span>NEURAL INTELLIGENCE</span></div></div>''')


def side_section(label: str) -> None:
    html(f'<div class="nw-side-sec">{esc(label)}</div>')


def sidebar_status(model_name: str, n_models: int, threshold: float, consecutive: int, alarm_state: str) -> None:
    tone, text = {"alert": ("alert", "ALARM RAISED"), "ok": ("ok", "MONITORING")}.get(alarm_state, ("teal", "ARMED"))
    html(f"""
    <div class="nw-status">
      <div class="row"><span>MODEL</span><b>{esc(model_name)}</b></div>
      <div class="row"><span>MODELS LOADED</span><b>{n_models}</b></div>
      <div class="row"><span>ALARM RULE</span><b>≥ {threshold:.2f} · {consecutive}×</b></div>
      <div class="row"><span>ALARM</span>{chip(text, tone)}</div>
    </div>""")


def chip(text: str, tone: str = "") -> str:
    return f'<span class="nw-chip {tone}"><i></i>{esc(text)}</span>'


def page_header(kicker: str, title: str, subtitle: str, chips: str = "") -> None:
    html(f"""
    <div class="nw-pagehead nw-rise">
      <div><div class="nw-kicker teal">{esc(kicker)}</div>
      <h1 class="nw-h1">{esc(title)}</h1><p class="nw-sub">{esc(subtitle)}</p></div>
      <div>{chips}</div>
    </div>""")


def kicker(text: str, tone: str = "") -> None:
    html(f'<div class="nw-kicker {tone}">{esc(text)}</div>')


def panel_title(title: str, cap: str = "", right: str = "") -> None:
    html(f"""<div class="nw-panelhead"><div><div class="nw-h2">{esc(title)}</div>
    {f'<div class="nw-cap">{esc(cap)}</div>' if cap else ''}</div><div>{right}</div></div>""")


def panel(key: str):
    return st.container(key=f"panel_{key}")


def scope_panel(key: str):
    return st.container(key=f"scope_{key}")


def tip(label: str, text: str) -> str:
    return f'<span class="nw-tip" tabindex="0" data-tip="{esc(text)}">{esc(label)}</span>'


def readout(label: str, value: str, unit: str = "", tone: str = "", hint: str = "") -> str:
    lab = tip(label, hint) if hint else esc(label)
    return f'<div class="nw-readout {tone}"><div class="l">{lab}</div><div class="v">{esc(value)}<small>{esc(unit)}</small></div></div>'


def readouts(items: list[tuple]) -> None:
    for col, it in zip(st.columns(len(items)), items, strict=True):
        with col:
            html(readout(*it))


def gauge(value: float, threshold: float | None = None, color: str | None = None) -> str:
    style = f"--acc:{color};" if color else ""
    mark = f'<u style="left:{threshold * 100:.1f}%"></u>' if threshold is not None else ""
    return f'<div class="nw-gauge" style="{style}"><span style="width:{max(0, min(1, value)) * 100:.1f}%"></span>{mark}</div>'


def banner(kind: str, text: str, meta: str = "") -> None:
    html(f'<div class="nw-banner {kind}"><span class="dot"></span><span>{text}</span><span class="m">{meta}</span></div>')


def notice(kind: str, title: str, text: str) -> None:
    html(f'<div class="nw-notice {kind}"><div><b>{esc(title)}</b>{esc(text)}</div></div>')


# ------------------------------------------------------------------------ SVG helpers
def _path(sig, x0, x1, yc, amp, lim) -> str:
    n = len(sig)
    xs = np.linspace(x0, x1, n)
    ys = yc - np.clip(np.asarray(sig, float) / lim, -1, 1) * amp
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))


def hero_scope(healthy, seizure, fs: float) -> None:
    """Oscilloscope-style illustration of two REAL test segments on one shared µV scale."""
    lim = float(max(np.abs(seizure).max(), np.abs(healthy).max())) * 1.05
    x0, x1, w, h = 58, 626, 640, 300
    grid = "".join(f'<line class="g{" m" if i % 4 == 0 else ""}" x1="{x0 + i * 28.4:.1f}" y1="8" x2="{x0 + i * 28.4:.1f}" y2="{h - 26}"/>' for i in range(21))
    grid += "".join(f'<line class="g{" m" if j % 2 == 0 else ""}" x1="{x0}" y1="{8 + j * 53.2:.1f}" x2="{x1}" y2="{8 + j * 53.2:.1f}"/>' for j in range(6))
    ticks = "".join(f'<text x="{x0 + i * (x1 - x0) / 4:.0f}" y="{h - 9}" text-anchor="middle">{i * 0.25:.2f}s</text>' for i in range(5))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
    <style>.g{{stroke:#54E4CF;stroke-opacity:.09}}.g.m{{stroke-opacity:.18}}
    .t{{fill:none;stroke-width:1.6;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:1000;stroke-dashoffset:1000;animation:d 2.2s cubic-bezier(.22,.8,.3,1) .15s forwards}}
    .s{{fill:#54E4CF;opacity:.55;animation:sc 7s linear 2.4s infinite}}
    text{{font-family:IBM Plex Mono,Menlo,Consolas,monospace;font-size:12.5px;fill:#8FA3B9;letter-spacing:.6px}} text.hi{{fill:#ECF3FA}}
    @keyframes d{{to{{stroke-dashoffset:0}}}} @keyframes sc{{0%{{transform:translateX(0);opacity:0}}6%{{opacity:.55}}94%{{opacity:.55}}100%{{transform:translateX(568px);opacity:0}}}}
    @media (prefers-reduced-motion:reduce){{.t{{animation:none;stroke-dashoffset:0}}.s{{display:none}}}}</style>
    {grid}{ticks}
    <text class="hi" x="{x0}" y="22">A · HEALTHY · EYES OPEN</text><text class="hi" x="{x0}" y="152">B · SEIZURE</text>
    <text x="{x1}" y="22" text-anchor="end" style="fill:#54E4CF">REAL EEG</text><text x="{x1}" y="152" text-anchor="end" style="fill:#FF776F">REAL EEG</text>
    <text x="{x0 - 8}" y="44" text-anchor="end">+{lim:.0f}</text><text x="{x0 - 8}" y="116" text-anchor="end">-{lim:.0f}</text>
    <text x="{x0 - 8}" y="174" text-anchor="end">+{lim:.0f}</text><text x="{x0 - 8}" y="246" text-anchor="end">-{lim:.0f}</text>
    <path class="t" pathLength="1000" d="{_path(healthy, x0, x1, 80, 34, lim)}" stroke="#54E4CF"/>
    <path class="t" pathLength="1000" d="{_path(seizure, x0, x1, 210, 34, lim)}" stroke="#FF776F" style="animation-delay:.5s"/>
    <rect class="s" x="{x0}" y="8" width="2" height="{h - 34}"/></svg>"""
    html(f'''{svg_img(svg, "Two real EEG segments on a shared amplitude scale: healthy eyes open, and seizure", "nw-scope")}
    <div class="nw-note">Both traces are real 1-second segments from recordings the models never saw, on the same µV scale ({lim:.0f} µV full height). The moving cursor is decorative. It is not a live measurement.</div>''')


def montage(names: list[str], signals: list, colors: list[str]) -> None:
    rows = ""
    for name, sig, col in zip(names, signals, colors, strict=True):
        rms = float(np.sqrt(np.mean(np.asarray(sig, float) ** 2)))
        d = _path(sig, 0, 300, 17, 15, 1100)
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 34" width="300" height="34" preserveAspectRatio="none"><path d="{d}" fill="none" stroke="{col}" stroke-width="1.3" vector-effect="non-scaling-stroke"/></svg>'
        rows += (f'<div class="ch"><div class="n"><i style="background:{col}"></i>{esc(name)}</div>'
                 f'{svg_img(svg, name + " EEG segment", style="width:100%;height:34px;display:block")}'
                 f'<div class="a">{rms:.0f} µV</div></div>')
    html(f'<div class="nw-montage">{rows}</div><div class="nw-note">One real test segment per state on a shared scale. RMS amplitude on the right.</div>')


def spark_roc(fpr, tpr) -> str:
    pts = " ".join(f"{4 + x * 112:.1f},{50 - y * 46:.1f}" for x, y in zip(fpr, tpr, strict=True))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 54" width="240" height="108"><line x1="4" y1="50" x2="116" y2="4" stroke="#263A50" stroke-dasharray="3 3"/>'
           f'<polygon points="4,50 {pts} 116,50" fill="#54E4CF" fill-opacity=".14"/><polyline points="{pts}" fill="none" stroke="#54E4CF" stroke-width="1.6"/></svg>')
    return svg_img(svg, "ROC curve of the active model", style="width:100%;height:54px;display:block")


def class_recall_bars(confusion, names: list[str]) -> str:
    cm = np.array(confusion, float)
    rec = np.diag(cm) / cm.sum(1)
    bars = "".join(f'<span title="{esc(n)}: {r:.0%} recall" style="height:{max(r, .04) * 100:.0f}%;background:{c}"></span>' for n, r, c in zip(names, rec, T["classes"], strict=True))
    return f'<div class="nw-bars" role="img" aria-label="Per-state recall">{bars}</div>'


def metric_card(kind: str, label: str, tip_text: str, value: str, ctx: str, indicator: str, delay: float = 0) -> str:
    return (f'<div class="nw-metric {kind}" style="animation-delay:{delay}s"><div><div class="top"><span class="nw-kicker">{tip(label, tip_text)}</span></div>'
            f'<div class="val">{esc(value)}</div><div class="ctx">{esc(ctx)}</div></div>{indicator}</div>')


def leaderboard(models: dict, pretty: dict, active: str) -> None:
    rows = sorted(models.items(), key=lambda kv: -kv[1]["five_class"]["accuracy"])

    def cell(v, lo=0.9):
        w = max(0.0, (v - lo) / (1 - lo)) * 100
        return f'<div class="nw-cellbar"><b>{v:.3f}</b><span style="width:{w * 0.22:.0f}px"></span></div>'

    body = ""
    for k, v in rows:
        b = v["binary"]["at_chosen"]
        body += (f'<tr class="{"on" if k == active else ""}"><td class="name">{esc(pretty[k])}</td><td>{cell(v["binary"]["roc_auc"])}</td>'
                 f'<td>{cell(b["sensitivity"])}</td><td>{cell(b["specificity"])}</td><td>{cell(v["five_class"]["accuracy"], 0.4)}</td></tr>')
    html(f'<div style="overflow-x:auto"><table class="nw-table"><thead><tr><th>Model</th><th>Seizure ROC-AUC</th><th>Sensitivity</th><th>Specificity</th><th>5-state accuracy</th></tr></thead><tbody>{body}</tbody></table></div>')


def flow(steps: list[tuple[str, str]]) -> None:
    items = "".join(f'<div class="step"><i>{n}</i><b>{esc(t)}</b><span>{esc(b)}</span></div>' for n, (t, b) in enumerate(steps, 1))
    html(f'<div class="nw-flow">{items}</div>')


def bar_rows(rows: list[tuple[str, float, str, str]]) -> None:
    """rows: (label, value 0..1, colour, display text)."""
    body = "".join(f'<div class="r"><span>{esc(l)}</span><div class="t"><span style="width:{v * 100:.1f}%;background:{c}"></span></div><b>{esc(txt)}</b></div>' for l, v, c, txt in rows)
    html(f'<div class="nw-bar2">{body}</div>')


# ------------------------------------------------------------------------------ charts
def _axis(title: str, **kw) -> alt.Axis:
    return alt.Axis(title=title, **kw)


def finish(chart):
    """Apply the design-system chart theme (dark, quiet grid, mono labels)."""
    return (chart.configure(background="transparent").configure_view(strokeWidth=0)
            .configure_axis(labelColor=T["muted"], titleColor=T["muted"], gridColor=GRID, domainColor=T["line"],
                            tickColor=T["line"], labelFont=MONO, titleFont=MONO, labelFontSize=10,
                            titleFontSize=10, titleFontWeight="normal")
            .configure_legend(labelColor=T["text"], titleColor=T["muted"], labelFont=MONO, titleFont=MONO,
                              labelFontSize=10, titleFontSize=10, symbolType="circle", orient="top", direction="horizontal")
            .configure_title(color=T["text"], font=FONT, fontSize=13, anchor="start"))  # fmt: skip


def trace_charts(signal, fs, starts, p_seiz, thr, k=None, onset=None, alarm_idx=None, win=178, height=270):
    """EEG trace (top) + seizure probability strip (bottom). `k` = windows revealed so far."""
    n_win = len(starts) if k is None else k
    n_samp = len(signal) if k is None else int(starts[n_win - 1] + win)
    total = len(signal) / fs
    lim = float(max(abs(signal).max() * 1.05, 50))
    t = pd.DataFrame({"t": np.arange(n_samp) / fs, "v": signal[:n_samp]})
    wins = pd.DataFrame({"t0": starts[:n_win] / fs, "t1": (starts[:n_win] + win) / fs, "p": p_seiz[:n_win]})
    mid = pd.DataFrame({"t": (starts[:n_win] + win / 2) / fs, "p": p_seiz[:n_win]})
    xscale = alt.Scale(domain=[0, total], nice=False)
    hidden = alt.Axis(labels=False, ticks=False, title=None, domain=False)

    def X(field):  # every layer of the top chart shares one (hidden) x-axis definition
        return alt.X(field, scale=xscale, axis=hidden)

    bands = alt.Chart(wins).mark_rect(color=T["coral"]).encode(
        x=X("t0:Q"), x2="t1:Q",
        opacity=alt.Opacity("p:Q", scale=alt.Scale(domain=[0, 1], range=[0, 0.34]), legend=None),
        tooltip=[alt.Tooltip("p:Q", title="P(seizure)", format=".2f")])  # fmt: skip
    line = alt.Chart(t).mark_line(color=T["teal"], strokeWidth=1.1).encode(
        x=X("t:Q"), y=alt.Y("v:Q", scale=alt.Scale(domain=[-lim, lim]), axis=_axis("EEG (µV)", minExtent=60)))  # fmt: skip
    layers = [bands, line]
    if onset is not None:
        d = pd.DataFrame({"t": [onset / fs], "label": ["TRUE ONSET"]})
        layers += [alt.Chart(d).mark_rule(color=T["text"], strokeDash=[5, 4], opacity=.7).encode(x=X("t:Q")),
                   alt.Chart(d).mark_text(color=T["text"], align="left", dx=5, dy=-4, baseline="bottom", fontSize=10,
                                          font=MONO, y=0).encode(x=X("t:Q"), text="label:N")]  # fmt: skip
    if alarm_idx is not None and alarm_idx < n_win:
        d = pd.DataFrame({"t": [(starts[alarm_idx] + win) / fs], "label": ["ALARM"]})
        layers += [alt.Chart(d).mark_rule(color=T["coral"], strokeWidth=2).encode(x=X("t:Q")),
                   alt.Chart(d).mark_text(color=T["coral"], align="left", dx=5, fontWeight="bold", fontSize=11,
                                          baseline="top", font=MONO, y=0).encode(x=X("t:Q"), text="label:N")]  # fmt: skip
    top = finish(alt.layer(*layers).properties(height=height))
    area = alt.Chart(mid).mark_area(color=T["coral"], opacity=0.4, line={"color": T["coral"]}).encode(
        x=alt.X("t:Q", scale=xscale, axis=_axis("time (s)")),
        y=alt.Y("p:Q", scale=alt.Scale(domain=[0, 1]), axis=_axis("P(seizure)", values=[0, 0.5, 1], minExtent=60)))  # fmt: skip
    rule = alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color=T["lime"], strokeDash=[3, 3]).encode(y="y:Q")
    bottom = finish(alt.layer(area, rule).properties(height=150))  # total height incl. the x-axis
    return top, bottom


def show_trace(*args, **kwargs) -> None:
    """EEG trace above its probability strip. Two layered charts (they stretch to the panel width
    correctly); both y-axes reserve the same width so the plots line up."""
    top, bottom = trace_charts(*args, **kwargs)
    with st.container(gap="xxsmall"):
        st.altair_chart(top, width="stretch")
        st.altair_chart(bottom, width="stretch")


def prob_bars(names: list[str], probs, height: int = 200):
    df = pd.DataFrame({"state": names, "p": [float(p) for p in probs]})
    return finish(alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("state:N", sort=None, axis=_axis("")),
        x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), axis=_axis("probability", format="%")),
        color=alt.Color("state:N", scale=alt.Scale(domain=names, range=T["classes"]), legend=None),
        tooltip=["state", alt.Tooltip("p:Q", format=".1%")]).properties(height=height))  # fmt: skip


def explain_chart(signal, fs, importance, target_name, height=290):
    """Signal with the regions that raised (coral) or lowered (blue) the probability."""
    t = np.arange(len(signal)) / fs
    lim = float(max(abs(signal).max() * 1.1, 50))
    m = float(abs(importance).max()) or 1.0
    df = pd.DataFrame({"t": t, "t2": t + 1 / fs, "v": signal, "imp": importance / m})
    xscale = alt.Scale(domain=[0, float(t[-1])], nice=False)
    bars = alt.Chart(df).mark_rect(opacity=0.4).encode(
        x=alt.X("t:Q", scale=xscale, axis=_axis("time (s)")), x2="t2:Q", y=alt.value(0), y2=alt.value(height - 42),
        color=alt.Color("imp:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#6CCBFF", T["bg2"], T["coral"]]), legend=None))  # fmt: skip
    line = alt.Chart(df).mark_line(color=T["teal"], strokeWidth=1.4).encode(
        x=alt.X("t:Q", scale=xscale), y=alt.Y("v:Q", scale=alt.Scale(domain=[-lim, lim]), axis=_axis("EEG (µV)")),
        tooltip=[alt.Tooltip("t:Q", title="t (s)", format=".3f"), alt.Tooltip("v:Q", title="µV", format=".0f"),
                 alt.Tooltip("imp:Q", title="importance", format=".2f")])  # fmt: skip
    return finish(alt.layer(bars, line).properties(height=height, title=f"Why “{target_name}”"))


def compare_chart(models: dict, pretty: dict):
    rows = []
    for k, v in models.items():
        b = v["binary"]["at_chosen"]
        for name, val in (("Seizure ROC-AUC", v["binary"]["roc_auc"]), ("Sensitivity", b["sensitivity"]),
                          ("Specificity", b["specificity"]), ("5-state accuracy", v["five_class"]["accuracy"])):
            rows.append({"model": pretty[k], "metric": name, "value": val})
    df = pd.DataFrame(rows)
    order = [pretty[k] for k in models]
    base = alt.Chart(df)
    rule = base.mark_rule(color=T["line"], strokeWidth=2).encode(
        y=alt.Y("model:N", sort=order, axis=_axis("", labelLimit=220)), x=alt.X("min(value):Q", scale=alt.Scale(domain=[0.6, 1.0])), x2="max(value):Q")
    dots = base.mark_circle(size=150, opacity=1).encode(
        y=alt.Y("model:N", sort=order), x=alt.X("value:Q", scale=alt.Scale(domain=[0.6, 1.0]), axis=_axis("score (axis starts at 0.6)", format=".2f")),
        color=alt.Color("metric:N", scale=alt.Scale(domain=["Seizure ROC-AUC", "Sensitivity", "Specificity", "5-state accuracy"],
                                                    range=[T["teal"], T["coral"], T["lime"], "#6CCBFF"]), legend=alt.Legend(title=None, columns=2, labelLimit=220)),
        tooltip=["model", "metric", alt.Tooltip("value:Q", format=".3f")])  # fmt: skip
    return finish(alt.layer(rule, dots).properties(height=230))


def curve_chart(curves: dict, xlab: str, ylab: str, diagonal: bool = False, ydom=(0, 1.02), xdom=(0, 1)):
    """curves: {name: (x, y)}."""
    df = pd.concat([pd.DataFrame({"x": x, "y": y, "model": n}) for n, (x, y) in curves.items()])
    cols = [T["teal"], T["coral"], T["lime"], "#6CCBFF", "#B8A1FF"]
    ln = alt.Chart(df).mark_line(strokeWidth=1.6, interpolate="step-after").encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=list(xdom)), axis=_axis(xlab)), y=alt.Y("y:Q", scale=alt.Scale(domain=list(ydom)), axis=_axis(ylab)),
        color=alt.Color("model:N", scale=alt.Scale(domain=list(curves), range=cols[: len(curves)]), legend=alt.Legend(title=None, columns=3, labelLimit=200)),
        tooltip=["model", alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f")])  # fmt: skip
    layers = [ln]
    if diagonal:
        layers.insert(0, alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=T["line"], strokeDash=[4, 4]).encode(x="x:Q", y="y:Q"))
    return finish(alt.layer(*layers).properties(height=300))


def confusion_chart(cm, names: list[str], title: str = ""):
    cm = np.array(cm, float)
    frac = cm / cm.sum(1, keepdims=True)
    df = pd.DataFrame([{"true": names[i], "pred": names[j], "n": int(cm[i, j]), "frac": float(frac[i, j])} for i in range(len(names)) for j in range(len(names))])
    base = alt.Chart(df).encode(x=alt.X("pred:N", sort=names, axis=_axis("predicted", labelAngle=-30)), y=alt.Y("true:N", sort=names, axis=_axis("true")))
    heat = base.mark_rect(stroke=T["bg"], strokeWidth=2, cornerRadius=3).encode(
        color=alt.Color("frac:Q", scale=alt.Scale(domain=[0, 1], range=[T["bg2"], T["teal"]]), legend=None),
        tooltip=["true", "pred", "n", alt.Tooltip("frac:Q", title="row share", format=".1%")])  # fmt: skip
    txt = base.mark_text(font=MONO, fontSize=12).encode(text="n:Q", color=alt.condition("datum.frac > 0.5", alt.value("#04201b"), alt.value(T["text"])))
    return finish(alt.layer(heat, txt).properties(height=290, title=title))


def hbar_chart(df: pd.DataFrame, x: str, y: str, color: str = None, xtitle: str = "", fmt: str = ".3f", height: int = 240, domain=None):
    sc = alt.Scale(domain=domain) if domain else alt.Undefined
    enc = {"x": alt.X(f"{x}:Q", scale=sc, axis=_axis(xtitle)), "y": alt.Y(f"{y}:N", sort=None, axis=_axis("")),
           "tooltip": [y, alt.Tooltip(f"{x}:Q", format=fmt)]}
    enc["color"] = alt.Color(f"{color}:N", scale=None, legend=None) if color else alt.value(T["teal"])
    return finish(alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(**enc).properties(height=height))
