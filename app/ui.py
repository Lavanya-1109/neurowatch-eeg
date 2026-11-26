"""NeuroWatch UI kit v3: editorial layout components and chart builders.

Design: soft charcoal, thin rules, square corners, periwinkle emphasis, muted cyan for normal/signal,
a single warm alert colour for seizure. Pages reuse these components (see CLAUDE.md).
HTML is rendered with st.html; SVG/graphics live in visuals.py.
"""

import html as _html
import re
import textwrap
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from visuals import logo_mark

TOKENS = {
    "bg": "#0F1417", "bg2": "#12181C", "surface": "#161D22", "line": "#252E35", "line2": "#323D46",
    "text": "#F1F3F2", "muted": "#8B959D", "dim": "#5F6A73",
    "peri": "#9AA2FF", "blue": "#4A4FEE", "cyan": "#7CC4D0", "alert": "#EA8472",
    # five brain states: seizure, tumour area, healthy area, eyes closed, eyes open
    "classes": ["#EA8472", "#E6B673", "#9AA2FF", "#7CC4D0", "#C9D2D6"],
}  # fmt: skip
T = TOKENS
FONT = "Inter Tight, Inter, system-ui, sans-serif"
MONO = "JetBrains Mono, ui-monospace, Menlo, monospace"
_FONTS = "@import url('https://fonts.googleapis.com/css2?family=Inter+Tight:wght@300;400;450;500;600&family=JetBrains+Mono:wght@400;500&display=swap');"  # noqa: E501


def inject_css() -> None:
    css = (Path(__file__).parent / "theme.css").read_text()
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)  # markdown would break a <style> block at blank lines,
    css = re.sub(r"\s+", " ", css).strip()  # so ship it as one minified line
    st.markdown(f"<style>{_FONTS}</style><style>{css}</style>", unsafe_allow_html=True)


def html(s: str) -> None:
    st.html(textwrap.dedent(s).strip())


def esc(s) -> str:
    return _html.escape(str(s))


# ------------------------------------------------------------------ shell / headings
def logo_html() -> str:
    return f'<div class="nw-logo">{logo_mark(40)}<b>neuro<i>watch</i></b><span>EEG seizure<br>detection</span></div>'


def page_head(kicker: str, title: str, lede: str = "", right: str = "") -> None:
    """Editorial page header. `title` may contain <span class="a"> for the periwinkle emphasis."""
    html(f"""<div class="nw-rise" style="display:flex;justify-content:space-between;align-items:flex-end;gap:2rem;flex-wrap:wrap;margin-bottom:2.6rem">
      <div><div class="nw-kicker">{esc(kicker)}</div><h1 class="nw-h1">{title}</h1>
      {f'<p class="nw-lede">{esc(lede)}</p>' if lede else ''}</div><div>{right}</div></div>""")


def eyebrow(text: str, muted: bool = False) -> None:
    html(f'<div class="nw-kicker {"muted" if muted else ""}" style="margin:3.6rem 0 1.2rem">{esc(text)}</div>')


def tip(label: str, text: str) -> str:
    return f'<span class="nw-tip" tabindex="0" data-tip="{esc(text)}">{esc(label)}</span>'


def chip(text: str, tone: str = "") -> str:
    return f'<span class="nw-chip {tone}">{esc(text)}</span>'


def spec_row(items: list[tuple], tight: bool = False) -> None:
    """Large light numerals separated by hairlines. item = (label, value, unit, caption, tone, hint)."""
    cells = ""
    for it in items:
        label, value, unit, cap, tone, hint = (list(it) + [""] * 6)[:6]
        lab = tip(label, hint) if hint else esc(label)
        cells += (f'<div><div class="l">{lab}</div><div class="v {tone}">{esc(value)}<small>{esc(unit)}</small></div>'
                  f'{f"<div class=c>{esc(cap)}</div>" if cap else ""}</div>')
    html(f'<div class="nw-spec nw-rise {"tight" if tight else ""}" style="--cols:{len(items)}">{cells}</div>')


def status_row(items: list[tuple[str, str]]) -> None:
    cells = "".join(f'<div><div class="l">{esc(k)}</div><div class="v">{v}</div></div>' for k, v in items)
    html(f'<div class="nw-status">{cells}</div>')


def line_status(kind: str, text: str, meta: str = "") -> None:
    html(f'<div class="nw-line {kind}"><span class="dot"></span><span>{text}</span><span class="m">{meta}</span></div>')


def notice(kind: str, title: str, text: str) -> None:
    html(f'<div class="nw-notice {kind}"><b>{esc(title)}</b>{esc(text)}</div>')


def stage_head(left: str, right: str = "") -> str:
    return f'<div class="nw-stagehead"><span>{left}</span><b>{right}</b></div>'


def bar_rows(rows: list[tuple[str, float, str, str]]) -> None:
    """rows: (label, value 0..1, colour, display text)."""
    body = "".join(f'<div class="r"><span>{esc(l)}</span><div class="t"><span style="width:{v * 100:.1f}%;background:{c}"></span></div><b>{esc(txt)}</b></div>' for l, v, c, txt in rows)
    html(f'<div class="nw-bar2">{body}</div>')


def leaderboard(models: dict, pretty: dict, active: str) -> None:
    rows = sorted(models.items(), key=lambda kv: -kv[1]["five_class"]["accuracy"])
    body = ""
    for k, v in rows:
        b = v["binary"]["at_chosen"]
        body += (f'<tr class="{"on" if k == active else ""}"><td class="name">{esc(pretty[k])}</td><td>{v["binary"]["roc_auc"]:.3f}</td>'
                 f'<td>{b["sensitivity"]:.3f}</td><td>{b["specificity"]:.3f}</td><td>{v["five_class"]["accuracy"]:.3f}</td></tr>')
    html(f'<div style="overflow-x:auto"><table class="nw-table"><thead><tr><th>Model</th><th>Seizure ROC-AUC</th><th>Sensitivity</th><th>Specificity</th><th>5-state accuracy</th></tr></thead><tbody>{body}</tbody></table></div>')


def state_tag(name: str, color: str) -> str:
    return f'<span style="display:inline-flex;align-items:center;gap:.55rem"><i style="width:9px;height:9px;background:{color};display:inline-block"></i>{esc(name)}</span>'


# ------------------------------------------------------------------------------ charts
def _axis(title: str, **kw) -> alt.Axis:
    return alt.Axis(title=title, **kw)


def finish(chart):
    """Apply the design-system chart theme (soft charcoal, hairline grid, restrained labels)."""
    return (chart.configure(background="transparent").configure_view(strokeWidth=0)
            .configure_axis(labelColor=T["muted"], titleColor=T["muted"], gridColor="#1b232a", domainColor=T["line2"],
                            tickColor=T["line2"], labelFont=FONT, titleFont=FONT, labelFontSize=11, titleFontSize=11,
                            titleFontWeight="normal", titlePadding=10)
            .configure_legend(labelColor=T["text"], titleColor=T["muted"], labelFont=FONT, titleFont=FONT, labelFontSize=11,
                              symbolType="square", orient="top", direction="horizontal", padding=6)
            .configure_title(color=T["text"], font=FONT, fontSize=14, fontWeight=500, anchor="start"))  # fmt: skip


def prob_bars(names: list[str], probs, height: int = 210):
    df = pd.DataFrame({"state": names, "p": [float(p) for p in probs]})
    base = alt.Chart(df).encode(y=alt.Y("state:N", sort=None, axis=_axis("", labelLimit=160)))
    bars = base.mark_bar(size=7).encode(
        x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), axis=_axis("", format="%", tickCount=5)),
        color=alt.Color("state:N", scale=alt.Scale(domain=names, range=T["classes"]), legend=None),
        tooltip=["state", alt.Tooltip("p:Q", format=".1%")])  # fmt: skip
    txt = base.mark_text(align="left", dx=6, color=T["text"], font=MONO, fontSize=11).encode(x="p:Q", text=alt.Text("p:Q", format=".0%"))
    return finish(alt.layer(bars, txt).properties(height=height))


def explain_chart(signal, fs, importance, target_name, height=300):
    """Signal with the regions that raised (alert) or lowered (periwinkle) the probability."""
    import numpy as np

    t = np.arange(len(signal)) / fs
    lim = float(max(abs(signal).max() * 1.12, 50))
    m = float(abs(importance).max()) or 1.0
    df = pd.DataFrame({"t": t, "t2": t + 1 / fs, "v": signal, "imp": importance / m})
    xscale = alt.Scale(domain=[0, float(t[-1])], nice=False)
    bars = alt.Chart(df).mark_rect(opacity=0.32).encode(
        x=alt.X("t:Q", scale=xscale, axis=_axis("time · s")), x2="t2:Q", y=alt.value(0), y2=alt.value(height - 46),
        color=alt.Color("imp:Q", scale=alt.Scale(domain=[-1, 0, 1], range=[T["peri"], T["bg"], T["alert"]]), legend=None))  # fmt: skip
    glow = alt.Chart(df).mark_line(color=T["peri"], strokeWidth=5, opacity=0.1).encode(x=alt.X("t:Q", scale=xscale), y=alt.Y("v:Q", scale=alt.Scale(domain=[-lim, lim])))
    line = alt.Chart(df).mark_line(color="#E4E7FF", strokeWidth=1.3).encode(
        x=alt.X("t:Q", scale=xscale), y=alt.Y("v:Q", scale=alt.Scale(domain=[-lim, lim]), axis=_axis("EEG · µV")),
        tooltip=[alt.Tooltip("t:Q", title="t (s)", format=".3f"), alt.Tooltip("v:Q", title="µV", format=".0f"),
                 alt.Tooltip("imp:Q", title="importance", format=".2f")])  # fmt: skip
    return finish(alt.layer(bars, glow, line).properties(height=height, title=f"What drives “{target_name}”"))


def psd_chart(f, p, height=230):
    """Power spectrum in dB with the five EEG bands shaded and labelled."""
    import numpy as np

    db = 10 * np.log10(np.maximum(np.asarray(p, float), 1e-9))
    lo, hi = float(db.min()) - 4, float(db.max()) + 6
    df = pd.DataFrame({"f": f, "db": db, "lo": lo})
    bands = pd.DataFrame({"a": [0.5, 4, 8, 13, 30], "b": [4, 8, 13, 30, 60], "name": ["δ", "θ", "α", "β", "γ"], "mid": [2.25, 6, 10.5, 21.5, 45], "lo": lo, "hi": hi})
    xs = alt.Scale(domain=[0.5, 60], nice=False)
    ys = alt.Scale(domain=[lo, hi], nice=False)
    shade = alt.Chart(bands).mark_rect(opacity=0.6).encode(
        x=alt.X("a:Q", scale=xs, axis=None), x2="b:Q", y=alt.Y("lo:Q", scale=ys, axis=None), y2="hi:Q",
        color=alt.Color("name:N", scale=alt.Scale(domain=["δ", "θ", "α", "β", "γ"], range=["#1a222a", "#141b21", "#1a222a", "#141b21", "#1a222a"]), legend=None))  # fmt: skip
    lab = alt.Chart(bands).mark_text(color=T["muted"], fontSize=12, baseline="top", dy=4).encode(x=alt.X("mid:Q", scale=xs, axis=None), y=alt.Y("hi:Q", scale=ys, axis=None), text="name:N")
    area = alt.Chart(df).mark_area(color=T["peri"], opacity=0.16).encode(x=alt.X("f:Q", scale=xs, axis=None), y=alt.Y("db:Q", scale=ys, axis=None), y2="lo:Q")
    ln = alt.Chart(df).mark_line(color=T["peri"], strokeWidth=1.7).encode(
        x=alt.X("f:Q", scale=xs, axis=_axis("frequency · Hz")), y=alt.Y("db:Q", scale=ys, axis=_axis("power · dB")),
        tooltip=[alt.Tooltip("f:Q", format=".1f", title="Hz"), alt.Tooltip("db:Q", format=".1f", title="dB")])  # fmt: skip
    return finish(alt.layer(shade, area, ln, lab).properties(height=height))


def compare_chart(models: dict, pretty: dict):
    rows = []
    for k, v in models.items():
        b = v["binary"]["at_chosen"]
        for name, val in (("Seizure ROC-AUC", v["binary"]["roc_auc"]), ("Sensitivity", b["sensitivity"]),
                          ("Specificity", b["specificity"]), ("5-state accuracy", v["five_class"]["accuracy"])):
            rows.append({"model": pretty[k], "metric": name, "value": val})
    df = pd.DataFrame(rows)
    order = [pretty[k] for k in models]
    dom = [0.6, 1.0]
    base = alt.Chart(df)
    rule = base.mark_rule(color=T["line2"], strokeWidth=1).encode(
        y=alt.Y("model:N", sort=order, axis=_axis("", labelLimit=240)), x=alt.X("min(value):Q", scale=alt.Scale(domain=dom)), x2="max(value):Q")
    dots = base.mark_point(size=130, filled=True, opacity=1).encode(
        y=alt.Y("model:N", sort=order), x=alt.X("value:Q", scale=alt.Scale(domain=dom), axis=_axis("score (axis starts at 0.6)", format=".2f")),
        color=alt.Color("metric:N", scale=alt.Scale(domain=["Seizure ROC-AUC", "Sensitivity", "Specificity", "5-state accuracy"],
                                                    range=[T["peri"], T["alert"], T["cyan"], "#C9D2D6"]), legend=alt.Legend(title=None, columns=2, labelLimit=220)),
        shape=alt.Shape("metric:N", legend=None),
        tooltip=["model", "metric", alt.Tooltip("value:Q", format=".3f")])  # fmt: skip
    return finish(alt.layer(rule, dots).properties(height=240))


def curve_chart(curves: dict, xlab: str, ylab: str, diagonal: bool = False, ydom=(0, 1.02), xdom=(0, 1)):
    """curves: {name: (x, y)}."""
    df = pd.concat([pd.DataFrame({"x": x, "y": y, "model": n}) for n, (x, y) in curves.items()])
    cols = [T["peri"], T["alert"], T["cyan"], "#C9D2D6", "#E6B673"]
    ln = alt.Chart(df).mark_line(strokeWidth=1.7, interpolate="step-after").encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=list(xdom)), axis=_axis(xlab)), y=alt.Y("y:Q", scale=alt.Scale(domain=list(ydom)), axis=_axis(ylab)),
        color=alt.Color("model:N", scale=alt.Scale(domain=list(curves), range=cols[: len(curves)]), legend=alt.Legend(title=None, columns=3, labelLimit=200)),
        tooltip=["model", alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f")])  # fmt: skip
    layers = [ln]
    if diagonal:
        layers.insert(0, alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=T["line2"], strokeDash=[4, 4]).encode(x="x:Q", y="y:Q"))
    return finish(alt.layer(*layers).properties(height=300))


def confusion_chart(cm, names: list[str], title: str = ""):
    import numpy as np

    cm = np.array(cm, float)
    frac = cm / cm.sum(1, keepdims=True)
    df = pd.DataFrame([{"true": names[i], "pred": names[j], "n": int(cm[i, j]), "frac": float(frac[i, j])} for i in range(len(names)) for j in range(len(names))])
    base = alt.Chart(df).encode(x=alt.X("pred:N", sort=names, axis=_axis("predicted", labelAngle=-30)), y=alt.Y("true:N", sort=names, axis=_axis("true")))
    heat = base.mark_rect(stroke=T["bg"], strokeWidth=2).encode(
        color=alt.Color("frac:Q", scale=alt.Scale(domain=[0, 1], range=[T["bg2"], T["peri"]]), legend=None),
        tooltip=["true", "pred", "n", alt.Tooltip("frac:Q", title="row share", format=".1%")])  # fmt: skip
    txt = base.mark_text(font=MONO, fontSize=12).encode(text="n:Q", color=alt.condition("datum.frac > 0.5", alt.value("#0b0e1f"), alt.value(T["text"])))
    return finish(alt.layer(heat, txt).properties(height=300, title=title))


def hbar_chart(df: pd.DataFrame, x: str, y: str, xtitle: str = "", fmt: str = ".3f", height: int = 260):
    return finish(alt.Chart(df).mark_bar(size=8, color=T["peri"]).encode(
        x=alt.X(f"{x}:Q", axis=_axis(xtitle)), y=alt.Y(f"{y}:N", sort=None, axis=_axis("", labelLimit=200)),
        tooltip=[y, alt.Tooltip(f"{x}:Q", format=fmt)]).properties(height=height))  # fmt: skip


def section(title: str, desc: str = "") -> None:
    html(f'<div class="nw-sec"><div class="t">{esc(title)}</div>{f"<div class=d>{esc(desc)}</div>" if desc else ""}</div>')
