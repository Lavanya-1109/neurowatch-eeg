"""NeuroWatch graphics: logo, the hero "signal field" brain, and the multi-panel EEG scope.

Honesty rule: the hero brain is an ILLUSTRATION whose contour lines are displaced by real held-out EEG
segments; it is never a prediction. The scope renders real signals, real model probabilities and a real
spectrogram of the same signal.
"""

import base64
import io
import logging

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

BG, BG2, LINE, TEXT, MUTED, DIM = "#0F1417", "#12181C", "#252E35", "#F1F3F2", "#8B959D", "#5F6A73"
PERI, BLUE, CYAN, ALERT = "#9AA2FF", "#4A4FEE", "#7CC4D0", "#EA8472"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Inter", "Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.edgecolor": LINE, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
})  # fmt: skip
SPEC_CMAP = LinearSegmentedColormap.from_list("nw_spec", [BG, "#1d2250", "#4A4FEE", "#8F98FF", CYAN, "#F1F3F2"])


def svg_img(svg: str, alt: str, cls: str = "", style: str = "") -> str:
    """st.html strips inline <svg>, so SVGs are embedded as images (their own CSS animation still runs)."""
    b64 = base64.b64encode(svg.encode()).decode()
    return f'<img class="{cls}" style="{style}" alt="{alt}" src="data:image/svg+xml;base64,{b64}">'


# ------------------------------------------------------------------------------- logo
def logo_mark(size: int = 38) -> str:
    """Original mark: a thin orbit ring crossed by an EEG pulse, with a single cyan node."""
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 60 60">
    <circle cx="30" cy="30" r="27" fill="none" stroke="#323D46"/>
    <circle cx="30" cy="30" r="20" fill="none" stroke="#252E35" stroke-dasharray="1 4"/>
    <path d="M3 31H18L22 31L26 17L31 46L36 24L39 31H57" fill="none" stroke="{PERI}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="48.5" cy="11" r="2.4" fill="{CYAN}"/></svg>"""
    return svg_img(svg, "NeuroWatch logo", style=f"width:{size}px;height:{size}px;flex:none")


# --------------------------------------------------------------------- hero: brain field
def _ell(x, y, cx, cy, a, b, rot=0.0, wob=0.0, ph=0.0):
    c, s = np.cos(rot), np.sin(rot)
    dx, dy = x - cx, y - cy
    u, v = (dx * c + dy * s) / a, (-dx * s + dy * c) / b
    th = np.arctan2(v, u)
    return u * u + v * v <= 1 + wob * np.sin(7 * th + ph) + 0.5 * wob * np.sin(13 * th + 2 * ph)


def _inside(x, y):
    return (_ell(x, y, 0.0, 0.14, 0.96, 0.62, 0.0, 0.05) | _ell(x, y, 0.3, -0.36, 0.56, 0.22, -0.2, 0.03)
            | _ell(x, y, -0.52, -0.5, 0.36, 0.22, 0.12, 0.04) | _ell(x, y, -0.06, -0.74, 0.1, 0.28, 0.35))  # fmt: skip


def brain_field(healthy, seizure, n_lines: int = 46) -> str:
    """A contour-line brain. Each line is displaced by REAL EEG samples: healthy activity on the left
    cross-fades into a seizure recording on the right. Illustration only."""
    W = H = 660
    cx, cy, sc = 330, 340, 282
    lim = float(max(np.abs(healthy).max(), np.abs(seizure).max()))
    hn, sn = np.asarray(healthy, float) / lim, np.asarray(seizure, float) / lim
    grid = np.arange(178)

    def signal(x01, row):
        idx = (x01 * 177 + row * 11) % 178
        hv, sv = np.interp(idx, grid, hn, period=178), np.interp(idx, grid, sn, period=178)
        w = np.clip((x01 - 0.38) / 0.45, 0, 1)
        w = w * w * (3 - 2 * w)
        v = (1 - w) * hv + w * sv
        return np.sign(v) * np.abs(v) ** 0.55

    paths = ""
    ys = np.linspace(-0.9, 0.82, n_lines)
    xs = np.linspace(-1.04, 1.04, 460)
    for i, y in enumerate(ys):
        m = _inside(xs, y)
        if not m.any():
            continue
        dy = 0.056 * signal((xs + 1.04) / 2.08, i)
        X, Y = cx + xs * sc, cy - (y + dy) * sc
        d, run = "", False
        for j in range(len(xs)):
            if m[j]:
                d += f'{"L" if run else "M"}{X[j]:.1f},{Y[j]:.1f}'
                run = True
            else:
                run = False
        op = 0.28 + 0.6 * (1 - abs(y) / 0.95)
        paths += f'<path class="l" d="{d}" style="opacity:{op:.2f};animation-delay:{i * 0.09:.2f}s"/>'
    rings = "".join(
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{col}" stroke-width="1" {extra}/>'
        for r, col, extra in ((300, "#323D46", ""), (262, "#323D46", 'stroke-dasharray="1 7" class="spin"'), (322, "#252E35", "")))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
    <defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="{cx - sc}" y1="0" x2="{cx + sc}" y2="0">
      <stop offset="0" stop-color="{CYAN}"/><stop offset=".55" stop-color="{PERI}"/><stop offset="1" stop-color="#F1F3F2"/></linearGradient></defs>
    <style>.l{{fill:none;stroke:url(#g);stroke-width:1.15;stroke-linejoin:round;stroke-linecap:round;animation:b 7s ease-in-out infinite alternate}}
    .spin{{transform-origin:{cx}px {cy}px;animation:s 90s linear infinite}}
    @keyframes b{{from{{stroke-opacity:.55}}to{{stroke-opacity:1}}}} @keyframes s{{to{{transform:rotate(360deg)}}}}
    text{{font-family:Helvetica Neue,Arial,sans-serif;font-size:10.5px;letter-spacing:1.6px;fill:{MUTED}}}
    @media (prefers-reduced-motion:reduce){{.l,.spin{{animation:none}}}}</style>
    {rings}{paths}
    <text x="{W - 24}" y="34" text-anchor="end">NEUROWATCH / SIGNAL FIELD</text>
    <line x1="24" y1="{H - 30}" x2="{W - 24}" y2="{H - 30}" stroke="#252E35"/>
    <text x="24" y="{H - 10}">REAL EEG · HELD-OUT RECORDINGS</text><text x="{W - 24}" y="{H - 10}" text-anchor="end">178 SAMPLES · 173.61 HZ</text></svg>"""
    return svg_img(svg, "Illustration: a brain drawn as contour lines displaced by real EEG segments", "nw-art")


# --------------------------------------------------------------------------- live scope
def _style_axis(ax, *, grid_x=True):
    ax.set_facecolor(BG)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(length=0, labelsize=8)
    if grid_x:
        ax.grid(axis="x", color=LINE, lw=0.6, alpha=0.55)


def scope_png(signal, fs, starts, p, thr, k=None, onset=None, alarm_idx=None, spec=None, win=178,
              figsize=(12.4, 6.4), dpi=104) -> bytes:  # fmt: skip
    """Three aligned panels on one time axis: EEG trace (glow), seizure probability, spectrogram.
    `k` = windows revealed so far (None = all). The true onset is only drawn once it has been reached."""
    total = len(signal) / fs
    n_win = len(starts) if k is None else k
    n_samp = len(signal) if k is None else int(starts[n_win - 1] + win)
    t = np.arange(len(signal)) / fs
    t_rev = n_samp / fs
    lim = float(np.ceil(max(np.percentile(np.abs(signal), 99.7) * 1.18, 60) / 100) * 100)

    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor=BG)
    gs = fig.add_gridspec(3, 1, height_ratios=[3.4, 1.0, 1.55], hspace=0.2, left=0.055, right=0.992, top=0.975, bottom=0.075)
    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
    step = max(2, int(np.ceil(total / 12 / 2) * 2))
    ticks = np.arange(0, total + 0.01, step)

    # --- EEG trace
    _style_axis(a1)
    if n_win <= 200:
        for i in range(n_win):
            a1.axvspan(starts[i] / fs, (starts[i] + win) / fs, color=ALERT, alpha=0.02 + 0.15 * float(p[i]), lw=0)
    else:  # long uploads: one cheap fill instead of hundreds of spans
        midw = (np.asarray(starts[:n_win]) + win / 2) / fs
        a1.fill_between(midw, -lim, lim, where=np.asarray(p[:n_win]) >= thr, color=ALERT, alpha=0.12, lw=0, step="mid")
    sig_t, sig_v = t[:n_samp], signal[:n_samp]
    a1.plot(sig_t, sig_v, color=PERI, lw=5.5, alpha=0.07, solid_capstyle="round")
    a1.plot(sig_t, sig_v, color=PERI, lw=2.4, alpha=0.14, solid_capstyle="round")
    a1.plot(sig_t, sig_v, color="#E4E7FF", lw=0.85)
    if k is not None:
        a1.plot(sig_t[-1], sig_v[-1], "o", color="#fff", ms=3.6, zorder=5)
        a1.plot(sig_t[-1], sig_v[-1], "o", color=PERI, ms=13, alpha=0.22, zorder=4)
    a1.axhline(0, color=LINE, lw=0.8)
    a1.set_xlim(0, total)
    a1.set_ylim(-lim, lim)
    a1.set_xticks(ticks, [])
    a1.set_yticks([-lim / 2, 0, lim / 2], [f"{-lim / 2:.0f}", "0", f"{lim / 2:.0f}"])
    a1.set_ylabel("EEG · µV")
    if onset is not None and t_rev * fs > onset:
        a1.axvline(onset / fs, color=MUTED, lw=1, ls=(0, (4, 4)))
        a1.text(onset / fs - 0.12, lim * 0.9, "TRUE ONSET", color=MUTED, fontsize=7.5, va="top", ha="right", fontweight="bold")
    alarm_t = None
    if alarm_idx is not None and alarm_idx < n_win:
        alarm_t = (starts[alarm_idx] + win) / fs
        for ax in (a1, a2, a3):
            ax.axvline(alarm_t, color=ALERT, lw=1.3, alpha=0.9)
        a1.text(alarm_t + 0.12, lim * 0.9, "ALARM", color=ALERT, fontsize=8, va="top", fontweight="bold")

    # --- probability
    _style_axis(a2)
    mid = (np.asarray(starts[:n_win]) + win / 2) / fs
    pv = np.asarray(p[:n_win], float)
    a2.fill_between(mid, 0, pv, color=ALERT, alpha=0.22, lw=0)
    a2.plot(mid, pv, color=ALERT, lw=1.5)
    a2.axhline(thr, color=CYAN, lw=1, ls=(0, (3, 3)))
    a2.text(total * 0.998, thr + 0.05, f"alarm threshold {thr:.2f}", color=CYAN, fontsize=7.5, ha="right", va="bottom")
    a2.set_xlim(0, total)
    a2.set_ylim(0, 1.05)
    a2.set_xticks(ticks, [])
    a2.set_yticks([0, 1], ["0", "1"])
    a2.set_ylabel("P(seizure)")

    # --- spectrogram of the same signal
    _style_axis(a3, grid_x=False)
    if spec is not None:
        f, tt, Z = spec["f"], spec["t"], spec["Z"]
        Zm = np.ma.masked_where(np.broadcast_to(tt[None, :] > t_rev, Z.shape), Z ** 1.9)
        cm = SPEC_CMAP.with_extremes(bad=BG)
        a3.imshow(Zm, origin="lower", aspect="auto", extent=[0, total, f[0], f[-1]], cmap=cm, vmin=0, vmax=1, interpolation="bilinear")
        for hz, lab in ((4, "δ"), (8, "θ"), (13, "α"), (30, "β")):
            a3.axhline(hz, color=TEXT, lw=0.5, alpha=0.18, ls=(0, (1, 3)))
            a3.text(total * 1.002, hz, lab, color=MUTED, fontsize=8, va="center")
    a3.set_xlim(0, total)
    a3.set_ylim(0, 40)
    a3.set_xticks(ticks, [f"{x:g}" for x in ticks])
    a3.set_yticks([0, 10, 20, 30, 40])
    a3.set_ylabel("Hz")
    a3.set_xlabel("time · s")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    # Palette-quantise: ~4x smaller with no visible loss on this dark, line-based figure.
    img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()


def png_img(png: bytes, alt: str) -> str:
    """Inline <img> (data URI). Playback swaps frames every few hundred ms, and Streamlit's media
    file server deletes the previous frame before the browser fetches it, so frames are inlined."""
    return f'<img alt="{alt}" style="width:100%;height:auto;display:block" src="data:image/png;base64,{base64.b64encode(png).decode()}">'
