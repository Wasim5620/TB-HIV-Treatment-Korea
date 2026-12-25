"""Figures S4–S12. Profile likelihood, OAT and PRCC by model."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
HERE = Path(__file__).resolve().parents[2]
results = HERE / "Results"
figures = HERE / "Figures"
from pathlib import Path
import math
import textwrap
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter, FuncFormatter
import numpy as np
import pandas as pd


INK, GRAY, GRID = "#162f45", "#475f72", "#dce5ea"
TEAL, BLUE, RUST = "#007369", "#255f99", "#b3471b"
OBS = dict(ls="none", marker="o", mec=INK, mfc="white", mew=1.0, ms=4.0, zorder=5)
CURVE = dict(lw=1.65, color=TEAL)
ROLL = dict(lw=1.55, color=BLUE, ls=(0, (4, 1.8)))
STYLE = {"font.family": "DejaVu Sans", "font.size": 8.3, "text.color": INK,
         "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
         "axes.edgecolor": "#afbec7", "axes.labelcolor": INK, "axes.axisbelow": True,
         "axes.labelsize": 8.0, "axes.linewidth": .8, "axes.titleweight": "bold",
         "axes.titlecolor": INK, "xtick.labelsize": 7.7, "ytick.labelsize": 7.7,
         "xtick.major.size": 2.8, "xtick.major.width": .75, "ytick.major.size": 0,
         "xtick.color": GRAY, "ytick.color": GRAY, "axes.labelpad": 4.5,
         "grid.linewidth": .72, "grid.color": GRID, "legend.frameon": False,
         "legend.fontsize": 8, "lines.solid_capstyle": "round", "hatch.linewidth": .5,
         "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42,
         "figure.facecolor": "white", "savefig.facecolor": "white"}
PROFILE_CODES = {
    "beta_T": ("TB acquisition", "per year", 1),
    "initial_untreated_tb_fraction": ("Initially untreated TB", "percent", 100),
    "reactivation_decay": ("Reactivation decline", "per year", 1),
    "hiv_beta_0": ("Initial HIV transmission", "per year", 1),
    "hiv_pressure_decay": ("HIV transmission decline", "per year", 1),
    "undiagnosed_hiv_0": ("Initially undiagnosed HIV", "people", 1),
    "phi_tb": ("TB dispersion", "size, log scale", 1),
    "phi_hiv": ("HIV dispersion", "size, log scale", 1)}


def _save(fig, path):
    """Use identical canvases and reject annotations extending beyond the page."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text() or text.get_clip_on():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -2 or box.y0 < -2 or box.x1 > width + 2 or box.y1 > height + 2:
            raise ValueError(f"{path.name} annotation outside canvas: {text.get_text()}")
    shown = path.name.replace("_", " ")
    path = figures / export_name[path.name]
    fig.savefig(path.with_suffix(".png"), dpi=600, metadata={"Title": shown})
    fig.savefig(path.with_suffix(".pdf"), metadata={"Title": shown,
                                                   "CreationDate": None})
    plt.close(fig)
    print("Verified and plotted", path.name, flush=True)


def _read(src, name, numeric, keys=()):
    frame = pd.read_csv(src / (name + ".csv"), encoding="utf-8-sig")
    if frame.empty or not np.isfinite(frame[list(numeric)].to_numpy(float)).all():
        raise ValueError(f"Empty or nonfinite input in {name}")
    if keys and frame.duplicated(list(keys)).any():
        raise ValueError(f"Duplicate {keys} in {name}")
    return frame


def _panel(ax, letter, title, size=9, pad=7):
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=size, pad=pad)
    ax.grid(axis="y")


def _key(fig, handles, y, size=8.1):
    fig.legend(handles=handles, loc="center", ncols=len(handles), bbox_to_anchor=(.5, y),
               handlelength=2.35, fontsize=size, columnspacing=1.55, handletextpad=.5)


def _line(name, **kwargs):
    return Line2D([], [], label=name, **kwargs)


def _profiles(src, path, model):
    KEYS = PROFILE_CODES.copy()
    if model == 9:
        del KEYS["reactivation_decay"]
        KEYS["beta_T"] = ("Direct TB onset", "per year", 1)
    pts = _read(src, "profiles", ["target", "LR", "estimate"])
    ranges = _read(src, "profile_ranges", ["estimate", "lower", "upper", "cutoff"],
                   ["parameter"]).set_index("parameter")
    if set(pts.parameter) != set(KEYS) or not set(KEYS).issubset(ranges.index):
        raise ValueError(f"Expected profiles for {len(KEYS)-2} mean parameters and two dispersions")
    if model == 9:
        fig, axes = plt.subplots(2, 4, figsize=(11.20, 4.26), dpi=150)
        fig.subplots_adjust(left=.055, right=.978, top=.855, bottom=.131, wspace=.25, hspace=.87)
    else:
        fig, axes = plt.subplots(3, 3, figsize=(8.4, 6.12), dpi=150)
        fig.subplots_adjust(left=.074, right=.974, top=.899, bottom=.089, wspace=.25, hspace=.87)
    bounded = False
    for i, (code, (label, unit, scale)) in enumerate(KEYS.items()):
        a, r = axes.flat[i], ranges.loc[code]
        q = pts[pts.parameter == code].sort_values("target")
        if q.LR.min() < -.001 or q.LR.min() > .001 or not r.lower <= r.estimate <= r.upper:
            raise ArithmeticError("Profile minimum or limits inconsistent for " + code)
        np.testing.assert_allclose(q.estimate, r.estimate, rtol=1e-5)
        logaxis = code.startswith("phi")
        lo, est, hi = scale * np.array([r.lower, r.estimate, r.upper])
        color = BLUE if "hiv" in code else TEAL
        _panel(a, "abcdefgh"[i], label, size=8.6, pad=18)
        if hi <= lo:
            raise ValueError(f"No profile support width for {code}")
        fmt = ",.0f" if logaxis or code == "undiagnosed_hiv_0" else ".2f" if est>1 else ".4f"
        if hi-lo < .1:
            fmt = f".{max(4, 2-math.floor(math.log10(hi-lo)))}f"
        marks = ["†" if str(r.get(side+"_bound", False)).lower() in ("true", "1", "1.0")
                 else "" for side in ("lower", "upper")]
        bounded |= any(marks)
        limits = f"{est:{fmt}}    ({lo:{fmt}}{marks[0]}–{hi:{fmt}}{marks[1]})"
        a.text(0, 1.055, limits, color=color, fontsize=8, transform=a.transAxes)
        a.set_ylim(-.34, 8.4)
        a.set_yticks([0, 2, 4, 6, 8])
        if i % axes.shape[1] == 0:
            a.set_ylabel("Likelihood ratio statistic")
        if logaxis:
            a.set_xscale("log")
            margin = (hi/lo)**.19
            left, right = lo/margin, hi*margin
            ticks = [x * 10**k for k in range(0, 6) for x in (1, 2, 5)
                     if left*1.02 < x * 10**k < right/1.02]
            if len(ticks) > 4:
                ticks = ticks[::2]
            a.minorticks_off()
            a.set_xticks(ticks)
            a.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        else:
            margin = (hi-lo)*.19
            left, right = max(0., lo-margin), hi+margin
            a.xaxis.set_major_locator(MaxNLocator(3 if hi-lo < .1 else 4))
            a.ticklabel_format(useOffset=False, axis="x", style="plain")
            if code == "undiagnosed_hiv_0":
                a.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        a.set_xlim(left, right)
        a.tick_params(axis="x", labelsize=7.4)
        a.set_xlabel(unit)
        a.axvspan(lo, hi, fc=color, alpha=.09, lw=0)
        a.axhline(r.cutoff, color=GRAY, ls=(0,(2,2)), lw=1.1)
        a.plot(q.target*scale, q.LR, lw=1.55, c=color)
        a.scatter(est, 0, s=22, ec="white", fc=color, lw=.65, zorder=5, clip_on=False)
        for mark, v in zip(marks, (lo, hi)):
            if mark:
                a.axvline(v, color=RUST, lw=1, ls=":", zorder=2)
    a = axes[-1,-1]
    a.axis("off")
    a.text(0, 1.17, "Profile likelihood", transform=a.transAxes, fontsize=9.4, weight="bold")
    a.text(0, .85, "Estimate (profile support limits)\nCurves are cropped above 8.4.",
           fontsize=8, color=GRAY, transform=a.transAxes, linespacing=1.35)
    a.legend(handles=[_line("Fitted value", color=INK, marker="o", ls="", ms=4.1),
                      _line(f"{r.cutoff:.2f} reference", color=GRAY, ls=(0,(2,2)), lw=1.1),
                      Patch(fc="#dfebeb", label="Profile support")],
             loc="upper left", bbox_to_anchor=(-.04,.79), fontsize=8, labelspacing=.7)
    note = "Initial reactivation is fixed at\n0.00175 per year."
    if model == 9:
        note = "The TB coefficient links exposure\ndirectly to active disease."
    if bounded:
        note += "\n† Limit set by a model bound."
    a.text(0, -.29, note, color=GRAY, fontsize=7.9, transform=a.transAxes, linespacing=1.3)
    _save(fig, path)

def _split(df):
    """Keep all scenarios and split overlong figures at a readable row count."""
    return np.array_split(np.arange(len(df)), math.ceil(len(df)/17))


def _compact(x, pos=None):
    """Short labels preserve the scale of extreme perturbations."""
    if abs(x)>=1000000:
        return f"{x/1e6:.2g}M"
    if abs(x)>=10000:
        return f"{x/1000:.3g}k"
    return f"{x:g}"


def _change_axis(ax, frame):
    extent = np.asarray(frame[["minus10", "plus10"]])
    left, right = min(0, extent.min()), max(0, extent.max())
    peak = max(-left, right)
    if peak <= 500:
        ax.margins(x=.085)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel("Change in outcome (%)")
        return
    # Keep the small effects legible when another parameter causes a large excursion.
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("Change (%) · symmetric log", fontsize=7.6)
    ticks = [0.]
    for sign, limit in [(-1,-left), (1,right)]:
        if limit > 0:
            ticks.extend(sign*10.**k for k in range(1, int(math.log10(limit*1.10))+1))
    ticks.sort()
    while len(ticks)>5:
        ticks = sorted(set(ticks[::2]+[0.,ticks[-1]]))
        if len(ticks)==6:
            ticks.remove(ticks[-2] if ticks[-2]!=0 else ticks[1])
    ax.set_xticks(ticks)
    ax.set_xlim(min(left*1.32,-2.),max(right*1.32,2.))
    ax.xaxis.set_major_formatter(FuncFormatter(_compact))
    ax.tick_params(axis="x", labelsize=7.2)


def _sensitivity(data, path):
    if not data.prcc.between(-1.000001, 1.000001).all():
        raise ValueError("Rank correlations outside [-1,1]")
    for group, subset in data.groupby("group", sort=False):
        inputs = subset[["parameter", "label"]].drop_duplicates()
        if inputs.parameter.duplicated().any() or not str(group).isalnum():
            raise ValueError("Unexpected sensitivity labels")
        blocks = _split(inputs)
        for j, block in enumerate(blocks):
            pars = inputs.iloc[block]
            frames = [subset[subset.outcome == field].set_index("parameter").loc[pars.parameter]
                      for field in ("TB", "HIV", "Excess")]
            n = len(pars)
            labels = [textwrap.fill(str(label), 27, break_long_words=False) for label in pars.label]
            row = max(.34, .155 * max(2, max(l.count("\n")+1 for l in labels)))
            height = 2.09 + n*row
            fig, axes = plt.subplots(1, 4, figsize=(10.6,height), dpi=135,
                                     gridspec_kw={"width_ratios":[1,1,1,1.04]})
            fig.subplots_adjust(left=.222, right=.985, top=1-.74/height, bottom=1.35/height, wspace=.19)
            y = np.arange(n)
            heading = "Fitted parameters" if group=="Fitted" else "Fixed assumptions"
            fig.text(.03, 1-.286/height, heading + " varied by ±10%", weight="bold", size=11.1)
            fig.legend(handles=[Patch(fc=BLUE, label="−10% input"),Patch(fc=RUST,label="+10% input")],
                       ncols=2, loc="center right", bbox_to_anchor=(.99, 1-.233/height), fontsize=8.8)
            for i,(a,f) in enumerate(zip(axes[:3],frames)):
                a.set_title(["TB rate, 2035 (A)", "HIV diagnoses, 2035 (A)", "Excess onsets (B − A)"][i],
                            fontsize=8.8, pad=8)
                for field, off, color in [("minus10",-.16,BLUE),("plus10",.16,RUST)]:
                    a.barh(y+off, f[field], height=.278, color=color)
                a.axvline(0, color=GRAY, lw=.85)
                a.set_ylim(n-.5,-.5)
                a.set_yticks(y, labels if i==0 else [])
                a.tick_params(axis="y", labelsize=8.4, labelcolor=INK, pad=7)
                a.set_xlabel("Change in outcome (%)")
                a.grid(axis="x")
                _change_axis(a, f)
            a = axes[-1]
            a.set_title("Partial rank correlations", fontsize=8.8, pad=8)
            a.set_yticks([])
            a.set_xticks([0,1,2], ["TB rate","HIV","Excess"])
            a.spines["bottom"].set_visible(False)
            a.tick_params(axis="x", length=0, pad=6)
            matrix = np.array([frame.prcc for frame in frames]).T
            a.imshow(matrix, cmap="RdBu", vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
            for k,frame in enumerate(frames):
                for r,rec in enumerate(frame.itertuples()):
                    warn = str(rec.warning).lower() in ("true","1","1.0")
                    value = f"{rec.prcc:+.2f}" if abs(rec.prcc)>=.005 else "0.00"
                    a.text(k,r,value.replace("-","−")+("*" if warn else ""), ha="center", va="center",
                           size=8.6, weight="bold" if warn else "normal",
                           color="white" if abs(rec.prcc)>.57 else INK)
            for i,line in enumerate([
                "Bars vary one input at a time without refitting. For the heatmap, inputs vary jointly. Blue indicates positive correlations and red negative.",
                "A is immediate care and B is delayed care. The TB rate is per 100,000. Excess counts cover 2026–2035.",
                "* The response changed direction in conditional sweeps or the correlation sign varied across batches. Interpret the sign cautiously."]):
                fig.text(.03, (.58-i*.204)/height, line, color=GRAY, fontsize=7.7)
            tail = ("_"+str(j+1)) if len(blocks)>1 else ""
            _save(fig, path.with_name(path.name+"_"+group+tail))

def draw():
    """Regenerate the nine diagnostic panels."""
    global export_name
    figures.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        for model in (9,10,11):
            src = results/f"Model{model}"
            export_name = {"Profiles": f"FigureS{4+2*(model-9)}",
                           "Sensitivity_Fitted": f"FigureS{5+2*(model-9)}",
                           "Sensitivity_Fixed": f"FigureS{10+model-9}"}
            _profiles(src, figures/"Profiles", model)
            sensitivity = _read(src, "sensitivity", ["minus10","plus10","prcc"], ["group","parameter","outcome"])
            _sensitivity(sensitivity, figures/"Sensitivity")
