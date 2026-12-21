"""Rebuild all three figures and the graphical abstract from the accompanying CSVs with Matplotlib, pandas and NumPy."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

base = Path(__file__).resolve().parent
out = base / "Figures"
out.mkdir(exist_ok=True)


def load(i):
    return pd.read_csv(base / "Additional_files" / f"Additional file {i}.csv")


mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#647588",
        "axes.labelcolor": "#182d42",
        "text.color": "#182d42",
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
blue = "#21568a"
teal = "#007865"
orange = "#bb5216"
gray = "#556876"


def save(f, num):
    for ext in ["pdf", "svg", "png"]:
        f.savefig(
            out / f"Figure_{num}.{ext}", dpi=420, bbox_inches="tight", pad_inches=0.06
        )
    plt.close(f)


def grid(ax, n, ticks, labels, ref):
    ax.set_yticks(range(n), labels)
    ax.set_ylim(n - 0.55, -0.55)
    ax.set_xticks(ticks)
    ax.axvline(ref, ls="--", color=gray, lw=0.9, zorder=1)
    ax.grid(axis="x", lw=0.5, color="#d6dee4")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=3, color=gray)


def plotrows(ax, x, lo, hi, y, color, fmt):
    ax.errorbar(
        x,
        y,
        xerr=[[x - lo], [hi - x]],
        color=color,
        marker=fmt,
        ms=4.8,
        capsize=2.2,
        lw=1.3,
        linestyle="none",
    )


pc = "physchem16__"
hy = "ecfp4_" + pc
df = load(7)
fig, (ax, bb) = plt.subplots(
    1, 2, figsize=(7.05, 3.38), gridspec_kw={"width_ratios": [1.16, 1]}
)
fig.subplots_adjust(left=0.19, right=0.98, bottom=0.26, top=0.78, wspace=0.56)
for idx, (a, title, keys, labels) in enumerate(
    [
        (
            ax,
            "a   Evaluation study",
            [("ge1", k) for k in ["ALL", "Gygi2021", "Gygi2024", "CysLENS_2026"]],
            ["Combined", "Kuljanin", "Yang", "Singh"],
        ),
        (
            bb,
            "b   Training hits",
            [(k, "ALL") for k in ["exact1", "two_to_four", "ge5"]],
            ["1", "2–4", "≥5"],
        ),
    ]
):
    grid(
        a,
        len(keys),
        [-0.5, 0, 0.5, 1, 1.5, 2] if not idx else [-0.5, 0, 0.5, 1, 1.5, 2, 2.5],
        labels,
        0,
    )
    a.set_title(title, loc="left", fontweight="bold", fontsize=10, pad=10)
    for h, offset, clr, mark in [(pc, -0.12, blue, "o"), (hy, 0.12, orange, "s")]:
        for y, (co, st) in enumerate(keys):
            r = df[
                (df.cohort == co)
                & (df.study == st)
                & (df.baseline == h + "fragment")
                & (df.candidate == h + "window_esm")
            ].iloc[0]
            plotrows(
                a, 100 * r.delta, 100 * r.ci_low, 100 * r.ci_high, y + offset, clr, mark
            )
    a.set_xlim(-0.55, 2.06 if not idx else 2.54)
    a.set_xticklabels([f"{v:g}" for v in a.get_xticks()])
fig.text(
    0.55,
    0.094,
    "Change in top-five success (percentage points)",
    ha="center",
    fontsize=9.5,
)
fig.legend(
    [
        Line2D([], [], marker=m, color=c, linewidth=1.3)
        for m, c in [("o", blue), ("s", orange)]
    ],
    ["PhysChem16", "ECFP4 + PhysChem16"],
    loc="upper center",
    frameon=False,
    ncol=2,
    bbox_to_anchor=(0.55, 1.015),
)
save(fig, 1)
names = [
    "ECFP4 + W",
    "ECFP4 + D + W",
    "ECFP4 + D + W + E",
    "ECFP4 + D + W + E + A",
    "D + W",
    "D + W + E",
    "D + W + E + A",
]
arms = ["ecfp4__window"] + [
    x + y for x in [hy, pc] for y in ["window", "window_esm", "window_esm_af"]
]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.08, 3.48))
fig.subplots_adjust(left=0.286, right=0.969, top=0.8, bottom=0.19, wspace=0.17)
for i, (ax, fr, title, c) in enumerate(
    [
        (a, load(9).query('study=="ALL"'), "a   Opposing preferences", blue),
        (
            b,
            load(10).query('study=="ALL" & analysis=="stereo_ge1"'),
            "b   Stereoisomer pairs",
            teal,
        ),
    ]
):
    ax.set_title(title, fontsize=9.5, fontweight="bold", loc="left", pad=10)
    grid(
        ax,
        len(arms),
        [40, 45, 50, 55, 60, 65],
        names if not i else [""] * len(arms),
        50,
    )
    ax.set_xlim(39, 66)
    for j, k in enumerate(arms):
        v = fr[fr.arm == k].iloc[0]
        if v.ties == v.rows:
            ax.scatter(
                [50], [j], facecolor="white", edgecolor=gray, marker="D", s=20, zorder=3
            )
        else:
            plotrows(
                ax,
                100 * v.accuracy,
                100 * v.crossed_low,
                100 * v.crossed_high,
                j,
                c,
                "o",
            )
    ax.set_xlabel("Balanced accuracy (%)" if not i else "Pair-weighted accuracy (%)")
fig.text(
    0.04,
    0.967,
    "D  PhysChem16      W  Sequence window      E  ESM-2      A  AlphaFold",
    fontsize=8.6,
)
fig.text(
    0.04, 0.901, "Open diamonds indicate that every comparison was tied.", fontsize=8.6
)
save(fig, 2)
r = load(13)
models = [
    pc + "fragment",
    pc + "window_esm",
    hy + "fragment",
    hy + "window",
    hy + "window_esm",
]
titles = ["D", "D + W + E", "F + D", "F + D + W", "F + D + W + E"]
fig, ax = plt.subplots(figsize=(7.05, 4.12))
ax.set_xlim(0, 10.4)
ax.set_ylim(-0.9, 11.65)
ax.axis("off")


def label(x, y, s, align="center", color="#182d42", bold=False, size=8.6):
    ax.text(
        x,
        y,
        str(s),
        ha=align,
        va="center",
        fontsize=size,
        fontweight="bold" if bold else "normal",
        color=color,
    )


for a, t in [(0, "Cysteine"), (1.82, "Cell line")]:
    label(a, 10.95, t, "left", bold=True)
label(3.24, 10.95, "Hits", bold=True)
for j, t in enumerate(titles):
    label([4.05, 5.18, 6.4, 7.7, 9.39][j], 10.95, t, bold=True, size=8.1)
for i, v in r.iterrows():
    y = 10 - i
    if i % 2 == 0:
        ax.hlines(y + 0.5, 0, 10.36, lw=0.6, color="#cbd6df")
    accession, pos = v.site_id.split(":")
    gene = {
        "P24752": "ACAT1",
        "P78417": "GSTO1",
        "Q02252": "ALDH6A1",
        "Q86X76": "NIT1",
        "Q9NQR4": "NIT2",
    }[accession]
    label(0, y, gene + " C" + pos, "left", size=8.2)
    label(1.82, y, v.cell_line, "left")
    label(3.24, y, v.hits)
    for j, k in enumerate(models):
        x0, x1 = [3.66, 4.44, 5.92, 6.87, 8.53, 10.33][j : j + 2]
        hit = v[k] <= 5
        ax.add_patch(
            Rectangle(
                (x0 + 0.015, y - 0.445),
                x1 - x0 - 0.03,
                0.89,
                fc=teal if hit else "#edf1f5",
            )
        )
        label(
            (x0 + x1) / 2,
            y,
            v[k],
            color="white" if hit else "#182d42",
            bold=hit,
            size=9,
        )
label(
    0,
    0.06,
    "F  ECFP4     D  PhysChem16     W  Sequence window     E  ESM-2",
    "left",
    size=8.4,
)
label(
    0,
    -0.68,
    "Green cells mark a first hit at ranks 1–5. Gray cells mark later ranks.",
    "left",
    size=8.4,
)
save(fig, 3)

# Graphical abstract. Use a shared origin and separate scales for distinct endpoints.
fig = plt.figure(figsize=(9.201, 3), dpi=100, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 920)
ax.set_ylim(300, 0)
ax.axis("off")
navy = "#132e48"


def gtext(x, y, t, sz=10.5, colour=navy, bold=False, ha="left"):
    ax.text(
        x,
        y,
        t,
        va="center",
        ha=ha,
        fontsize=sz,
        color=colour,
        fontweight="bold" if bold else "normal",
    )


gtext(
    18, 21, "Does the cysteine change which five fragments to test?", 16.4, navy, True
)
gtext(18, 51, "28.6 million measurements across three screens", 10, gray)
for x, t, c in [
    (408, "Fragment + assay", blue),
    (604, "Add sequence window + ESM-2", teal),
]:
    ax.add_patch(Rectangle((x, 45), 13, 13, fc=c))
    gtext(x + 20, 51, t, 10.4, c, True)
ax.hlines(73, 18, 902, color="#c3d1dc", lw=0.9)
ax.vlines([305, 611], 91, 242, color="#d4dfe7", lw=0.9)
models = [pc + "fragment", pc + "window_esm"]
v = load(5).set_index("arm").loc[models]
w = (
    load(11)
    .query('panel=="frozen" and endpoint=="y_strict"')
    .set_index("arm")
    .loc[models]
)
for x, hd, sub, vals, bound, fmt, tag in [
    (
        18,
        "Opposite preferences",
        "23,390 fragment pair contexts",
        v.balanced_accuracy * 100,
        100,
        ".1f",
        "Direction-balanced accuracy",
    ),
    (
        326,
        "Top-five success",
        "47,032 held-out groups",
        v.fraction_ge1 * 100,
        6,
        ".3f",
        "Groups with a hit in five picks",
    ),
    (
        631,
        "External screen",
        "1,917 groups in Biggs et al.",
        w.successful_groups,
        7,
        ".0f",
        "Only 7 groups contained a strict hit",
    ),
]:
    gtext(x, 99, hd, 12.5, navy, True)
    gtext(x, 123, sub, 10, gray)
    for j, (a, c) in enumerate(zip(vals, [blue, teal])):
        y = 156 + 33 * j
        width = 181 if bound != 7 else 146
        ax.add_patch(Rectangle((x, y - 9), width, 18, fc="#e9f0f4"))
        ax.add_patch(Rectangle((x, y - 9), width * a / bound, 18, fc=c))
        gtext(
            x + width + 12,
            y,
            format(a, fmt) + ("%" if bound != 7 else f" ({100 * a / 1917:.3f}%)"),
            11.2,
            c,
            True,
        )
    gtext(x, 223, tag, 9.5, gray)
ax.hlines(248, 18, 902, color="#c3d1dc", lw=0.9)
gtext(
    460,
    273,
    "Site features changed fragment rankings. Top-five success improved only in the development data.",
    11.2,
    navy,
    True,
    "center",
)
for ext in ["svg", "png"]:
    fig.savefig(out / ("Graphical_abstract." + ext), dpi=100, facecolor="white")
plt.close(fig)
