"""Figures 2–4. National fits, likelihood profiles and projections."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
HERE = Path(__file__).resolve().parents[2]
results = HERE / "Results"
figures = HERE / "Figures"
from pathlib import Path
import math

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


MODELS = (9, 10, 11)
LABEL = {9: "Direct onset", 10: "One latent stage", 11: "Recent and latent"}
INK, MUTE, GRAY = "#152F47", "#41596D", "#D8E3E8"
TEAL, ORANGE, NAVY = "#007568", "#B5491C", "#224E78"
COLOR = {9: NAVY, 10: ORANGE, 11: TEAL}
# Draw the widest solid curve first so all three lines remain visible on overlap.
LINES = {11: dict(color=TEAL, lw=1.9),
         10: dict(color=ORANGE, lw=1.4, ls=(0, (4.0, 3.0))),
         9: dict(color=NAVY, lw=1.38, ls=(0, (1.05, 1.85)))}
OBS = dict(ls="none", marker="o", ms=4.1, mec=INK, mfc="white", mew=1.0)
DASH = dict(color=MUTE, lw=.95, ls=(0, (2.8, 2.4)))
STYLE = {"font.family": "DejaVu Sans", "font.size": 8.2, "mathtext.fontset": "dejavusans",
         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
         "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 9.1,
         "axes.titlepad": 7, "axes.labelsize": 8.1, "axes.labelpad": 4.4,
         "axes.spines.right": False, "axes.spines.left": False, "axes.spines.top": False,
         "axes.edgecolor": "#94A9B6", "axes.linewidth": .75, "axes.axisbelow": True,
         "xtick.labelsize": 7.55, "ytick.labelsize": 7.55, "xtick.major.pad": 3.3,
         "ytick.major.pad": 3.3, "xtick.major.size": 2.6, "ytick.major.size": 0,
         "xtick.major.width": .75, "xtick.color": MUTE, "ytick.color": MUTE,
         "grid.color": GRAY, "grid.linewidth": .64, "legend.frameon": False,
         "legend.fontsize": 8, "lines.solid_capstyle": "round", "hatch.linewidth": .45,
         "figure.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 160}


def load(model, file, numeric, unique=()):
    path = HERE / "Results" / f"Model{model}" / (file + ".csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    if df.empty or not np.isfinite(df[list(numeric)].to_numpy(float)).all():
        raise ValueError(f"Empty or nonfinite records in {path}")
    if unique and df.duplicated(list(unique)).any():
        raise ValueError(f"Duplicate observations for {unique} in {path}")
    return df


def calendar(model, file, first, last, columns):
    data = load(model, file, ["year", *columns], ["year"]).sort_values("year")
    np.testing.assert_array_equal(data.year, np.arange(first, last+1))
    return data


def fit(model):
    rows = load(model, "fit", ["extra", "beta_T"])
    if len(rows) != 1 or not rows.converged.iloc[0]:
        raise ValueError(f"Expected one converged reference fit for the {model}-compartment model")
    return rows.iloc[0]


def export(fig, number, title):
    """Check printable limits, text placement and page dimensions at output size."""
    if fig.get_figwidth() != 6.3 or fig.get_figheight() > 4.8:
        raise ValueError("Unexpected page size")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    page = fig.bbox
    boxes = []
    # Matplotlib retains tick labels just beyond the visible axis range.
    hidden = set()
    for ax in fig.axes:
        for scale in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(scale.get_view_interval())
            for tick in scale.get_major_ticks():
                if not lo <= tick.get_loc() <= hi:
                    hidden.update((tick.label1, tick.label2))
    for artist in fig.findobj(mpl.text.Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        if artist in hidden:
            continue
        bounds = artist.get_window_extent(renderer)
        if bounds.width <= 0 or bounds.height <= 0:
            continue
        label = artist.get_text()
        if any(not page.contains(x, y) for x, y in bounds.get_points()):
            raise ValueError(f"Figure {number} text outside page: {label}")
        for other, desc in boxes:
            if bounds.overlaps(other):
                raise ValueError(f"Figure {number} overlap: {label} and {desc}")
        boxes.append((bounds, label))
    dest = HERE / "Figures"
    dest.mkdir(exist_ok=True)
    base = dest / f"Figure{number}"
    fig.savefig(base.with_suffix(".pdf"), metadata={"Title": title, "CreationDate": None})
    fig.savefig(base.with_suffix(".png"), dpi=600, metadata={"Title": title})
    plt.close(fig)
    print(f"Figure {number} complete. {len(boxes)} text elements checked.", flush=True)


def line(label, **style):
    return Line2D([], [], label=label, **style)


def key(fig, handles, y, size=8, length=2.45, spacing=1.7):
    fig.legend(handles=handles, ncols=len(handles), loc="center", bbox_to_anchor=(.5, y),
               handlelength=length, columnspacing=spacing, handletextpad=.55, fontsize=size)


def axis(a, title):
    a.set_title(title, loc="left")
    a.grid(axis="y")

def figure2():
    data = {}
    observed = ["tb_obs", "hiv_obs"]
    for n in MODELS:
        hist = calendar(n, "history", 2011, 2025, ["tb", "hiv", *observed])
        roll = calendar(n, "rolling", 2020, 2025, ["tb", "hiv", "train_end", *observed])
        np.testing.assert_array_equal(roll.train_end, roll.year-1)
        np.testing.assert_array_equal(roll[observed], hist[observed].tail(6))
        if n != 9:
            np.testing.assert_array_equal(hist[observed], data[9, 0][observed])
        data[n, 0], data[n, 1] = hist, roll
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.48))
    fig.subplots_adjust(left=.125, right=.971, top=.923, bottom=.174, wspace=.355, hspace=.52)
    for i, a in enumerate(axes.flat):
        j = i % 2
        field = "tb" if i < 2 else "hiv"
        title = "One-year forecasts" if j else "Historical fit"
        axis(a, f"{'abcd'[i]}   {title}")
        for n in reversed(MODELS):
            data_n = data[n, j]
            a.plot(data_n.year, data_n[field], **LINES[n])
        a.plot(data_n.year, data_n[field+"_obs"], **OBS, zorder=8)
        a.set_xticks(data_n.year if j else [2011, 2015, 2019, 2022, 2025])
        a.set_xlim((2019.77, 2025.23) if j else (2010.42, 2025.58))
        a.yaxis.set_major_locator(MaxNLocator(5, integer=True, min_n_ticks=4))
        a.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        a.margins(y=.09)
        if not j:
            a.set_ylabel("TB notifications" if i < 2 else "HIV diagnoses")
        if i >= 2:
            a.set_xlabel("Year")
    key(fig, [line("Observed", **OBS)] + [line(LABEL[n], **LINES[n]) for n in MODELS],
        .042, size=7.9, length=2.2, spacing=1.25)
    export(fig, 2, "National TB notifications and HIV diagnoses, historical fits and one-year forecasts")


def beta_data(n):
    f = fit(n)
    p = load(n, "profiles", ["target", "LR", "estimate", "objective"])
    p = p[p.parameter == "beta_T"].sort_values("target")
    r = load(n, "profile_ranges", ["lower", "upper", "estimate", "cutoff"],
             ["parameter"]).set_index("parameter").loc["beta_T"]
    s = load(n, "beta_sweep", ["change_pct", "extra", "beta_T", "cum_A", "cum_B"],
             ["change_pct"]).sort_values("change_pct")
    if (p.empty or not p.converged.all() or abs(p.LR.min()) > 1e-4
            or not r.lower < f.beta_T < r.upper or r.upper_bound or r.lower_bound):
        raise ValueError(f"Inspect profile support for {n} compartments")
    np.testing.assert_allclose(p.LR, 2*(p.objective-f.objective), atol=1e-4)
    np.testing.assert_allclose(p.estimate, f.beta_T)
    np.testing.assert_allclose(r.estimate, f.beta_T)
    np.testing.assert_allclose(r.cutoff, 3.84146, atol=1e-5)
    np.testing.assert_allclose(s.change_pct, np.linspace(-10, 10, 81))
    np.testing.assert_allclose(s.beta_T, f.beta_T*(1+s.change_pct/100))
    np.testing.assert_allclose(s.extra, s.cum_B-s.cum_A, atol=1e-6)
    np.testing.assert_allclose(s.loc[s.change_pct == 0, "extra"], f.extra, atol=1e-6)
    return f, p, r, s


def figure3():
    profiles = [beta_data(n) for n in MODELS]
    ymax = 2*math.ceil(max(d[1].LR.max() for d in profiles)/2)
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.62))
    fig.subplots_adjust(left=.135, right=.97, top=.866, bottom=.179, wspace=.335, hspace=.83)
    for i, (n, (f, p, r, s)) in enumerate(zip(MODELS, profiles)):
        a, b = axes[:, i]
        color = COLOR[n]
        a.set_title(f"{'abc'[i]}   {LABEL[n]}", loc="left", pad=20, fontsize=8.8)
        fmt = ".4f" if n == 9 else ".2f"
        a.text(0, 1.066, f"{f.beta_T:{fmt}}  ({r.lower:{fmt}}–{r.upper:{fmt}})",
               color=color, transform=a.transAxes, fontsize=7.45)
        a.grid(axis="y")
        a.axvspan(r.lower, r.upper, color=GRAY, alpha=.6, lw=0, zorder=0)
        a.axhline(r.cutoff, **DASH)
        a.plot(p.target, p.LR, color=color, lw=1.55)
        a.plot(f.beta_T, 0, marker="o", color=color, ms=4.5, mec="white", mew=.65,
               ls="none", zorder=5, clip_on=False)
        a.set_ylim(-.5, ymax+.35)
        a.set_yticks(np.arange(0, ymax+.1, 2 if ymax<=12 else 3))
        gap = (p.target.max()-p.target.min())*.035
        a.set_xlim(p.target.min()-gap, p.target.max()+gap)
        if n == 9:
            a.set_xticks([11.763, 11.768, 11.773])
            a.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
        else:
            a.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            a.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        a.set_xlabel(r"$\beta_{\mathrm{T}}$ per year")
        if i == 0:
            a.set_ylabel("Likelihood-ratio statistic")
        b.set_title(f"{'def'[i]}   {LABEL[n]}", loc="left", fontsize=8.8)
        b.grid(axis="y")
        b.axvline(0, lw=.75, color="#93A9B6", ls=(0, (2, 2)))
        b.plot(s.change_pct, s.extra, color=color, lw=1.65)
        b.plot(0, f.extra, marker="o", color=color, ms=4.75, mec="white", mew=.7, ls="none")
        b.set_xlim(-10.7, 10.7)
        b.set_xticks([-10, -5, 0, 5, 10], ["−10", "−5", "0", "+5", "+10"])
        b.yaxis.set_major_locator(MaxNLocator(4, integer=True, min_n_ticks=4))
        b.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        b.margins(y=.076)
        b.set_xlabel(r"Change in $\beta_{\mathrm{T}}$ (%)")
        if i == 0:
            b.set_ylabel("Extra TB onsets (B − A)")
    key(fig, [line("Fitted value", marker="o", color=INK, ls="none", ms=4.5),
              line("3.84 cutoff", **DASH), Patch(fc="#E8EEF1", label="Profile support")], .046)
    export(fig, 3, "TB transmission profile likelihoods and sensitivity of extra onsets in 2026–2035")


def projection_data():
    cols = [base + suffix for base in ("A", "B", "extra") for suffix in ("", "_lo", "_hi")]
    pr = calendar(11, "projections", 2026, 2035, cols)
    boot = load(11, "annual_bootstrap", ["year", "replicate", "A", "B", "extra"],
                ["year", "replicate"])
    if not (boot.groupby("replicate").size() == 10).all():
        raise ValueError("Each bootstrap refit must supply ten years")
    for j in ("A", "B", "extra"):
        q = boot.groupby("year")[j].quantile([.025, .975]).unstack()
        np.testing.assert_array_equal(q.index, pr.year)
        np.testing.assert_allclose(q, pr[[j+"_lo", j+"_hi"]])
    f = fit(11)
    np.testing.assert_allclose(pr.extra.sum(), f.extra, atol=1e-6)
    np.testing.assert_allclose(pr[["A", "B"]].iloc[-1], [f.A35, f.B35])
    effects = {}
    for n in (10, 11):
        df = load(n, "assumptions", ["extra", "r0", "beta_T"], ["test"])
        df = df.set_index("test").loc[["low", "reference", "high"]]
        np.testing.assert_allclose(df.r0*1000, [1.40, 1.75, 2.10])
        np.testing.assert_allclose(df.loc["reference", "extra"], fit(n).extra, atol=1e-5)
        if not df.converged.all():
            raise ValueError("Check the convergence of the alternative calibrations")
        effects[n] = df.extra.to_numpy()
    return pr, effects


def figure4():
    df, effects = projection_data()
    fig = plt.figure(figsize=(6.3, 4.74))
    a, b = fig.add_axes([.099, .605, .376, .318]), fig.add_axes([.60, .605, .376, .318])
    c = fig.add_axes([.126, .117, .846, .255])
    axis(a, "a   National TB onset rates")
    axis(b, "b   Extra onsets each year")
    years = df.year.to_numpy()
    a.fill_between(years, df.A_lo, df.A_hi, color="#C2E1DA", lw=0)
    a.fill_between(years, df.B_lo, df.B_hi, facecolor="none", edgecolor="#BC8768",
                   hatch="////", lw=.45)
    a.plot(years, df.A, color=TEAL, lw=1.95)
    a.plot(years, df.B, color=ORANGE, lw=1.35, ls=(0, (3.3, 2.8)))
    a.set_ylabel("Onsets per 100,000")
    b.fill_between(years, df.extra_lo, df.extra_hi, color="#CFDFED", lw=0)
    b.plot(years, df.extra, marker="o", ms=3.9, mec="white", mew=.65, color=NAVY, lw=1.45)
    b.set_ylabel("TB onsets (B − A)")
    for ax in (a, b):
        ax.set_xticks([2026, 2029, 2032, 2035])
        ax.set_xlim(2025.63, 2035.37)
        ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=4))
        ax.margins(y=.095)
    refs = pd.read_csv(HERE / "Results" / "Assessment" / "notification_comparison.csv")
    refs = refs[refs.structure.eq("Revised 11")].set_index("year").loc[[2030, 2035]]
    np.testing.assert_allclose(refs.A, df.set_index("year").loc[[2030,2035], "A"])
    np.testing.assert_allclose(refs.B, df.set_index("year").loc[[2030,2035], "B"])
    np.testing.assert_allclose(refs.benchmark.round(2), [11.90,5.95])
    purple = "#7D418C"
    a.set_ylim(4.25,24.15)
    a.set_yticks([5,10,15,20])
    for year, ref in refs.benchmark.items():
        a.hlines(ref, 2025.65, year, color=purple, linewidth=1.1, linestyles=(0,(1.1,2.0)))
        a.plot(year, ref, marker='D', mfc=purple, mec="white", mew=.45,
               ls="none", ms=5.0, zorder=8)
        a.text(2025.96, ref+.48, f"{year}   {ref:.2f}", va='bottom', ha='left',
               color=purple, fontsize=7.2)
    if min(df.extra.min(), df.extra_lo.min()) >= 0:
        b.set_ylim(bottom=0)
    else:
        b.axhline(0, **DASH)
    key(fig, [line("Immediate (A)", color=TEAL, lw=1.95),
              line("Delayed (B)", color=ORANGE, lw=1.35, ls=(0, (3.3, 2.8))),
              line("Difference (B − A)", color=NAVY, marker="o", ms=3.9, lw=1.45),
              line("Benchmark", color=purple, marker="D", ms=3.8, lw=1, ls=":")],
        .507, size=7.65, length=1.98, spacing=1.15)
    c.set_title("c   Reactivation scenarios", loc="left", pad=7)
    c.legend(handles=[line(LABEL[10], color=ORANGE, marker="s", ls="", ms=4.5),
                      line(LABEL[11], color=TEAL, marker="o", ls="", ms=5.0)],
             loc="lower right", bbox_to_anchor=(1, 1.045), fontsize=7.7, ncols=2,
             columnspacing=.95, handlelength=1.0, handletextpad=.3, borderaxespad=0)
    c.set_yticks([0, 1, 2], ["1.40", "1.75", "2.10"])
    c.set_ylim(2.47, -.47)
    c.set_ylabel(r"$r_0$ per 1,000"+"\nperson-years", linespacing=1.05)
    c.grid(axis="x")
    c.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    c.set_xlabel("Extra TB onsets in 2026–2035 (B − A)")
    values = np.stack([effects[n] for n in (10, 11)])
    gap = np.ptp(values)*.12
    c.set_xlim(values.min()-gap, values.max()+gap)
    for i, row in enumerate(values.T):
        c.plot(row, [i, i], color="#96AAB8", lw=1.3)
        for j, n in enumerate((10, 11)):
            right = row[j] > row[1-j]
            c.plot(row[j], i, color=COLOR[n], marker="s" if n == 10 else "o", ms=5.6, mec="white", mew=.65)
            c.annotate(f"{row[j]:.1f}", xy=(row[j], i), xytext=(5 if right else -5, 0),
                       textcoords="offset points", color=COLOR[n], va="center", fontsize=7.9,
                       ha="left" if right else "right", fontweight="bold")
    export(fig, 4, "National treatment timing projections and sensitivity to initial reactivation")


def draw():
    """Regenerate Figures 2–4 in the archive's Figures directory."""
    figures.mkdir(exist_ok=True)
    with mpl.rc_context(STYLE):
        figure2()
        figure3()
        figure4()
