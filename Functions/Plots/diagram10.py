"""Render the revised 10-compartment first-episode TB/HIV model in vector and raster formats.

Run in the project root with python -B -m Functions.Plots.diagram10. The PDF embeds fonts and
the SVG keeps text editable. For local SVG editing, DejaVu Sans and STIXGeneral
are available in Matplotlib's mpl-data/fonts/ttf directory. The PNG is 600 dpi.
"""
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as VectorPath

HERE = Path(__file__).resolve().parents[2]
FIGURES = HERE / "Figures"
W = 468  # coordinates in points, origin at top left
INK = "#162F45"
LINE = "#2B4357"
TEAL = "#007369"
RUST = "#B3471B"
SUBTLE = "#405B70"
COLORS = {
    "susceptible": ("#FFF5D7", "#B58112", "#664704"),
    "hiv": ("#FDEDF0", "#C25A73", "#85334D"),
    "latent": ("#E6F0FB", "#457DB1", "#164F7C"),
    "resolved": ("#E8F4EE", "#498769", "#246346"),
    "tb": ("#F1ECFA", "#8263AE", "#523685"),
    "combined": ("#F9E9F2", "#A34C85", "#783063"),
}
SETTINGS = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "Korea-TB-HIV-structures",
    "axes.unicode_minus": True,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


class Schematic:
    def __init__(self):
        self.height = 466
        self.fig = plt.figure(figsize=(W / 72, self.height / 72), dpi=144)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(self.height, 0)
        self.ax.set_axis_off()
        self.boxes = set()
        self.group = 0

    def mark(self, artist, prefix):
        self.group += 1
        artist.set_gid(f"{prefix}-{self.group:03d}")

    def text(self, x, y, label, size=8.1, *, color=INK, bold=False, angle=0,
             align="center", kind="label"):
        t = self.ax.text(x, y, label, ha=align, va="center", rotation=angle,
                         color=color, fontsize=size, fontweight="bold" if bold else "normal",
                         zorder=6, clip_on=False)
        self.mark(t, kind)
        return t

    def box(self, cx, cy, w, h, key, caption, category, note=None):
        if key in self.boxes:
            raise ValueError(f"Duplicate compartment {key}")
        self.boxes.add(key)
        face, edge, fg = COLORS[category]
        rect = Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=face,
                         edgecolor=edge, linewidth=1.05, zorder=3)
        self.mark(self.ax.add_patch(rect), "box-" + key)
        letter, suffix = key[0], key[1:]
        name = "$" + letter + ("_{\\mathrm{" + suffix + "}}" if suffix else "") + "$"
        offset = -5.4 if note else 0
        self.text(cx, cy + offset - 6, name, 17.7, color=fg, kind="symbol-" + key)
        self.text(cx, cy + offset + 10.1, caption, 8.2, kind="description-" + key)
        if note:
            self.text(cx, cy + 15.8, note, 7.5, kind="detail-" + key, color=SUBTLE)

    def point(self, x, y):
        self.mark(self.ax.add_patch(Circle((x, y), 1.73, ec="none",
                                           fc=LINE, zorder=4)), "junction")

    def tip(self, x, y, direction, color=LINE):
        ux, uy = direction
        length = math.hypot(ux, uy)
        ux, uy = ux / length, uy / length
        def coord(u, v):
            return (x - u * ux + v * uy, y - u * uy - v * ux)
        vertices = [(x, y), coord(5.35, 2.42), coord(4.24, 0), coord(5.35, -2.42)]
        shape = Polygon(vertices, closed=True, facecolor=color, edgecolor="none", zorder=5)
        self.mark(self.ax.add_patch(shape), "arrowhead")

    def line(self, *points, arrow=True, color=LINE, dashed=False, width=1.05, rad=5):
        """Draw an orthogonal path with quadratic corners and an optional arrowhead."""
        points = list(points)
        if arrow:
            x, y = points[-1]
            x0, y0 = points[-2]
            dx, dy = x - x0, y - y0
            self.tip(x, y, (dx, dy), color)
            dist = math.hypot(dx, dy)
            points[-1] = (x - dx / dist * 3.9, y - dy / dist * 3.9)
        vertices = [points[0]]
        codes = [VectorPath.MOVETO]
        for (x0, y0), (x, y), (x1, y1) in zip(points, points[1:], points[2:]):
            d0, d1 = math.hypot(x - x0, y - y0), math.hypot(x1 - x, y1 - y)
            r = min(rad, d0 * .48, d1 * .48)
            vertices += [(x + (x0-x)*r/d0, y + (y0-y)*r/d0), (x, y),
                         (x + (x1-x)*r/d1, y + (y1-y)*r/d1)]
            codes += [VectorPath.LINETO, VectorPath.CURVE3, VectorPath.CURVE3]
        vertices.append(points[-1])
        codes.append(VectorPath.LINETO)
        path = VectorPath(vertices, codes)
        patch = PathPatch(path, linewidth=width, facecolor="none", edgecolor=color,
                          linestyle=(0, (2.5, 2.1)) if dashed else "solid",
                          capstyle="round", joinstyle="round", zorder=2)
        self.mark(self.ax.add_patch(patch), "transition")

    def hiv(self):
        # Off-ART progression applies to both diagnosis strata. Initiation
        # of ART in this row applies to those who have been diagnosed.
        for x, key, caption in ((64, "S", "Susceptible"), (178, "IH", "HIV off ART"),
                                (292, "AH", "Advanced HIV"), (406, "TH", "On ART")):
            self.box(x, 52, 83, 39, key, caption, "susceptible" if key == "S" else "hiv")
        self.line((3, 52), (21.7, 52))
        self.text(12, 43.3, "$B$", 11.5)
        self.line((64, 31.9), (64, 17), (162, 17), (162, 31.7))
        self.text(113, 8, r"HIV acquisition  $\lambda_{\mathrm{H}}$", 8.6, bold=True)
        self.line((194, 31.9), (194, 17), (406, 17), (406, 31.7))
        self.text(300, 8, "ART initiation  " + r"$a$", 8.6, bold=True)
        for x, rate in [(220, r"$\nu$"), (334, "$a$")]:
            self.line((x, 52), (x+29.7, 52))
            self.text(x+15, 44, rate, 11.4)

    def tb(self):
        # At acquisition each individual either develops active TB immediately
        # or enters the latent stage. Both paths retain HIV care group j.
        self.line((64, 72), (64, 92), (406, 92), (406, 72), arrow=False)
        for x in (64, 178, 292, 406):
            if x in (178, 292):
                self.line((x, 72), (x, 92), arrow=False)
                self.point(x, 92)
            self.tip(x, 85.5, (0, 1))
        self.text(235, 82, r"TB acquisition   $\lambda_{\mathrm{T}}$", 8.4, bold=True)
        self.point(131, 92)
        self.point(337, 92)
        self.line((131, 92), (131, 178), (234, 178), arrow=False)
        self.tip(131, 133, (0, 1))
        self.text(106, 130, r"$p_j\lambda_{\mathrm{T}}$", 11.4)
        self.text(143, 130, "Immediate progression", 8.1, align="left")
        self.box(337, 131, 128, 40, "LT", "Latent TB infection", "latent")
        self.line((337, 92), (337, 110.2))
        self.text(367, 101.5, r"$(1-p_j)\lambda_{\mathrm{T}}$", 10.8)
        self.line((337, 151.5), (337, 178), (234, 178), arrow=False)
        self.tip(214, 178, (1, 0))
        self.tip(254, 178, (-1, 0))
        self.text(291, 164.5, "Reactivation", 8.1)
        self.text(362, 164.5, r"$m_j\,r(t)$", 11.4)

    def onset(self):
        # A and B differ only in the routing of new TB during ART. The
        # untreated and treated HIV-positive states can each include ART.
        self.point(234, 178)
        self.line((234, 178), (234, 197), arrow=False)
        self.text(183, 187.5, "Active TB onset", 8.4, bold=True)
        self.line((103, 197), (389, 197), (389, 204), arrow=False)
        self.point(234, 197)
        for x, label in ((103, "No HIV"), (290, "HIV off ART")):
            self.point(x, 197)
            self.line((x, 197), (x, 211), arrow=False)
            self.text(x, 219, label, 8.1, bold=True)
            self.line((x, 227), (x, 239.2))
        self.point(389, 204)
        self.text(389, 187.5, "Already on ART", 8.4, bold=True)
        self.line((389, 204), (352, 204), (352, 211), color=RUST, dashed=True,
                  width=1.4, arrow=False)
        self.text(352, 219, "B   Delayed", 8.2, color=RUST, bold=True)
        self.line((352, 227), (352, 239.2), color=RUST, dashed=True, width=1.4)
        self.line((389, 204), (426, 204), (426, 211), color=TEAL, width=1.4, arrow=False)
        self.text(426, 219, "A   Immediate", 8.2, color=TEAL, bold=True)
        self.line((426, 227), (426, 353), (390.8, 353), color=TEAL, width=1.4)
        self.tip(426, 291, (0, 1), color=TEAL)

    def treatment(self):
        for x, keys, note, color in ((103, ("IT", "TT"), "Without HIV", "tb"),
                                     (325, ("ITH", "TTH"), "With HIV, on or off ART", "combined")):
            self.box(x, 265, 130, 50, keys[0], "Untreated active TB", color, note)
            self.box(x, 353, 130, 50, keys[1], "Receiving TB treatment", color, note)
            self.line((x-21, 290.5), (x-21, 327.2))
            self.line((x+21, 327.5), (x+21, 290.8))
            self.text(x-40, 303.3, "Start", 7.9)
            self.text(x+43, 303.3, "Failure", 7.9)
        self.text(63, 315, r"$\sigma_{\mathrm{T}}$", 10.6)
        self.text(146, 315, r"$f_{\mathrm{T}}\gamma_{\mathrm{T}}$", 10.6)
        self.text(285, 315, r"$\sigma_{\mathrm{TH}}$", 10.6)
        self.text(368, 315, r"$q_{\mathrm{F}}\gamma_{\mathrm{TH}}$", 10.6)
        for y in (265, 353):
            self.line((168.5, y), (259.3, y))
            self.text(214, y-8.5, "HIV acquisition", 7.9)
            self.text(214, y+9, r"$\lambda_{\mathrm{H}}$", 10.7)
        # Both successful routes lead to the same resolved state. Neither
        # route restarts TB susceptibility or removes the current HIV label.
        self.box(214, 409, 130, 50, "RT", "Resolved TB", "resolved", "All HIV and ART groups")
        self.line((103, 378.5), (103, 409), (148.2, 409))
        self.line((325, 378.5), (325, 409), (279.8, 409))
        self.text(95, 399, "Treatment success", 8, align="right")
        self.text(333, 399, "Treatment success", 8, align="left")
        self.text(234, 445, r"Group $j$ tracks HIV stage, diagnosis and ART. HIV acquisition within $L_{\mathrm{T}}$ or $R_{\mathrm{T}}$ preserves that TB stage.",
                  7.75, color=SUBTLE)
        self.text(234, 456, "The model tracks first TB episodes. The diagram omits deaths and changes within compartments.",
                  7.75, color=SUBTLE)

    def render(self):
        self.hiv()
        self.tb()
        self.onset()
        self.treatment()
        from ..Model10.model import STATE_NAMES, ALLOWED
        if self.boxes != {s.replace("_", "") for s in STATE_NAMES}:
            raise RuntimeError("The diagram and model.py have different compartments")
        if tuple(map(len, ALLOWED)) != (1, 2, 1, 5, 2, 5, 1, 1, 6, 6):
            raise RuntimeError("Check the HIV care labels in the diagram")
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        ext = [t.get_window_extent(renderer) for t in self.ax.texts]
        for i, bounds in enumerate(ext):
            if not all(self.fig.bbox.contains(x, y) for x, y in bounds.get_points()):
                raise RuntimeError(f"Clipped text {self.ax.texts[i].get_text()}")
            for j in range(i):
                if ext[j].overlaps(bounds):
                    raise RuntimeError(f"Label overlap {self.ax.texts[i].get_text()} / {self.ax.texts[j].get_text()}")
        FIGURES.mkdir(exist_ok=True, parents=True)
        for fmt in ("pdf", "png", "svg"):
            dest = FIGURES / ("FigureS3." + fmt)
            meta = {"Title": "TB treatment at onset during ART in the ten-compartment model"}
            if fmt == "pdf":
                meta["CreationDate"] = None
            if fmt == "svg":
                meta["Date"] = None
            self.fig.savefig(dest, dpi=600, metadata=meta)
            if fmt == "svg":
                svg = ET.parse(dest).getroot()
                assert sum(e.get("id", "").startswith("box-") for e in svg.iter()) == 10
        plt.close(self.fig)
        print("Checked all 10 compartments and 30 population counts. Exported FigureS3.pdf, .png and .svg.")


def draw():
    with matplotlib.rc_context(SETTINGS):
        Schematic().render()


if __name__ == "__main__":
    draw()
