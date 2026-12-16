"""Shared print settings and point coordinates for the single-column figures."""
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator

WIDTH = 240.25
TEXT = "#162F43"
GRAY = "#475D6E"
RULE = "#D5E0E7"
BLUE = "#1267AA"
TEAL = "#007967"
PLUM = "#88508E"
RUST = "#B84C12"
PALE = "#F1F5F8"
BLUE_MAP = LinearSegmentedColormap.from_list("water", ["#F0F5F9", "#8DC1E0", "#236EAC", "#07395E"])
TEAL_MAP = LinearSegmentedColormap.from_list("fir", ["#F0F6F5", "#8DCFC2", "#168777", "#00534B"])
ORANGE_MAP = LinearSegmentedColormap.from_list("kiln", ["#FBF5EE", "#F4BC7D", "#C55B1E", "#84320E"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": TEXT,
    "axes.labelcolor": TEXT, "axes.edgecolor": "#8396A3", "axes.linewidth": .55,
    "axes.axisbelow": True, "axes.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.unicode_minus": True,
    "xtick.labelsize": 7.3, "ytick.labelsize": 7.3, "xtick.color": GRAY,
    "ytick.color": GRAY, "xtick.major.size": 2.25, "xtick.major.width": .55,
    "ytick.major.size": 0, "xtick.major.pad": 2.2, "ytick.major.pad": 2.6,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "lines.linewidth": 1.35, "lines.markersize": 4, "pdf.fonttype": 42,
    "ps.fonttype": 42, "pdf.compression": 9, "figure.facecolor": "white",
    "savefig.facecolor": "white", "savefig.bbox": None,
})


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def select(rows, **tags):
    def matches(r):
        return all((math.isclose(float(r[k]), v, rel_tol=0, abs_tol=1e-10)
                    if isinstance(v, (int, float)) else r[k] == v) for k, v in tags.items())
    return [r for r in rows if matches(r)]


def one(rows, **tags):
    out = select(rows, **tags)
    if len(out) != 1:
        raise ValueError(f"Expected one row for {tags}, found {len(out)}")
    return out[0]


def check(a, b, what):
    if not math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError(f"{what}: {a} != {b}")


def figure(height):
    return plt.figure(figsize=(WIDTH/72, height/72), dpi=180)


def xy(fig, x, y):
    return x / WIDTH, 1 - y / (fig.get_figheight() * 72)


def axes(fig, x, top, width, height):
    ax = fig.add_axes([*xy(fig, x, top+height), width/WIDTH, height/(72*fig.get_figheight())])
    ax.grid(axis="y", color=RULE, lw=.5, zorder=0)
    return ax


def text(fig, x, y, value, size=7.6, color=TEXT, bold=False, ha="left", **kw):
    return fig.text(*xy(fig, x, y), value, transform=fig.transFigure,
                    va="center", ha=ha, fontsize=size, color=color,
                    weight="bold" if bold else "normal", **kw)


def title(fig, y, letter, value):
    text(fig, 1, y, f"({letter})", 8.5, TEXT, True)
    text(fig, 18, y, value, 8.5, TEXT, True)


def marker(fig, x, y, symbol, color, label, hollow=False, size=7.5):
    fig.add_artist(Line2D([xy(fig, x, y)[0]], [xy(fig, x, y)[1]], transform=fig.transFigure,
                          marker=symbol, markersize=4, markeredgewidth=.85,
                          markeredgecolor=color, markerfacecolor="white" if hollow else color,
                          linestyle="none", clip_on=False))
    text(fig, x+5.2, y, label, size)


def ink(bg):
    rgb = np.array(to_rgb(bg))
    lum = np.dot(np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4),
                 [.2126, .7152, .0722])
    return "white" if lum < .179 else "#071923" if lum > .22 else "black"


def box(fig, x, top, width, height, face, edge="none", lw=0, z=1):
    r = Rectangle(xy(fig, x, top+height), width/WIDTH, height/(72*fig.get_figheight()),
                  transform=fig.transFigure, facecolor=face, edgecolor=edge,
                  linewidth=lw, zorder=z, clip_on=False)
    fig.add_artist(r)
    return r


def strip(fig, x, y, width, cmap, left, right):
    """Vector color scale. Cell labels also communicate the unrounded scale."""
    n = 48
    for k in range(n):
        box(fig, x+k*width/n, y-2, width/n+.56, 4, cmap(k/(n-1)))
    text(fig, x-3, y, left, 7.1, GRAY, ha="right")
    text(fig, x+width+3, y, right, 7.1, GRAY)


def dotline(ax, x, y, color, symbol, line="-", size=4, hollow=False):
    ax.plot(x, y, color=color, linestyle=line, marker=symbol, markersize=size,
            markeredgewidth=.85 if hollow else .45, markeredgecolor=color if hollow else "white",
            markerfacecolor="white" if hollow else color, zorder=3, clip_on=False)


def endlabel(ax, x, y, label, color, offset=0):
    ax.annotate(label, (x, y), (5.5, offset), textcoords="offset points",
                color=color, fontsize=7.5, fontweight="bold", ha="left",
                va="center", annotation_clip=False)


def finish(fig, folder, name):
    fig.savefig(folder / (name+".pdf"), metadata={
        "Creator": "Matplotlib", "CreationDate": None, "ModDate": None})
    plt.close(fig)

