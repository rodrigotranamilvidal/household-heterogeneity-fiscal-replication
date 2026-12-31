"""Figure settings shared by the programs: one palette, PDF output with no creation metadata."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FIGURES

WIDTH = 6.5
INK, GREY, BLUE, RUST, PALE = "#222222", "#8a8a8a", "#1f5fa8", "#b5532a", "#dfe9f5"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
    return FIGURES / f"{name}.pdf"
