"""Gaya gambar untuk paper (IEEE Access): ukuran kolom IEEE, font kecil, palet kategorikal tervalidasi.

Warna mengikuti model (bukan peringkat) dan dipakai sama di semua gambar. Urutan slot = palet referensi
8 warna (lolos uji CVD untuk pasangan bersebelahan pada garis/batang); setiap seri juga diberi marker/garis
berbeda sebagai pengodean kedua (aman untuk cetak hitam-putih dan buta warna).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SINGLE = 3.45      # lebar satu kolom IEEE (inci)
DOUBLE = 7.0       # lebar dua kolom
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# run -> (label, warna, marker, gaya garis)
MODELS = {
    "adaptive_patchtst": ("Proposed", PALETTE[0], "o", "-"),
    "gru": ("GRU", PALETTE[1], "s", "-"),
    "lstm": ("LSTM", PALETTE[2], "^", "-"),
    "timexer": ("TimeXer", PALETTE[3], "D", "--"),
    "patchtst": ("PatchTST", PALETTE[4], "v", "--"),
    "entrope": ("EntroPE", PALETTE[5], "P", "--"),
    "wavelet": ("Wavelet-Energy", PALETTE[6], "X", "--"),
    "timemosaic_bnrecal": ("TimeMosaic (BN re-est.)", PALETTE[7], "*", "--"),
    "timemosaic": ("TimeMosaic (official)", "#9c9c9c", "h", ":"),
    "persistence": ("Persistence (24 h)", "#666666", None, ":"),
}
C = {"proposed": PALETTE[0], "gru": PALETTE[1], "lstm": PALETTE[2]}
BAND = "#b6d5f8"


def apply() -> None:
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", "sans-serif"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "axes.labelcolor": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "legend.frameon": False, "legend.fontsize": 6.6, "legend.labelcolor": INK,
        "lines.linewidth": 1.1, "lines.markersize": 3.2,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 100,
    })


apply()


def label(run: str) -> str:
    return MODELS.get(run, (run,))[0]


def style(run: str) -> dict:
    lab, col, mk, ls = MODELS.get(run, (run, INK2, None, "-"))
    return {"label": lab, "color": col, "marker": mk, "linestyle": ls}


def panel(ax, tag: str) -> None:
    ax.text(-0.02, 1.02, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK,
            ha="right", va="bottom")


def save(fig, path_no_ext) -> None:
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_no_ext.with_suffix(".pdf"), bbox_inches="tight", dpi=300)
    fig.savefig(path_no_ext.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
