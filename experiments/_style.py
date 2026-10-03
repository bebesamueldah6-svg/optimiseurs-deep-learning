"""Style commun des figures : une couleur fixe par algorithme."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

COLORS = {
    "batch": "#6b6f78", "sgd": "#2a78d6", "momentum": "#eb6834", "nesterov": "#1baf7a",
    "adagrad": "#eda100", "rmsprop": "#e87ba4", "rmsprop_momentum": "#008300",
    "rmsprop_nesterov": "#4a3aa7", "adam": "#e34948",
}
NAMES = {
    "batch": "Batch GD", "sgd": "SGD", "momentum": "SGD + Momentum", "nesterov": "SGD + Nesterov",
    "adagrad": "Adagrad", "rmsprop": "RMSprop", "rmsprop_momentum": "RMSprop + Momentum",
    "rmsprop_nesterov": "RMSprop + Nesterov", "adam": "Adam",
}
DASH = {"batch": (0, (5, 3))}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 100, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e6eb", "grid.linewidth": 0.8,
    "axes.edgecolor": "#8a909c", "axes.labelcolor": "#2b303a", "xtick.color": "#5a606c",
    "ytick.color": "#5a606c", "axes.titleweight": "bold", "axes.titlesize": 11,
    "font.size": 10, "legend.frameon": False, "lines.linewidth": 1.8,
})


def save(fig, name):
    path = FIG / name
    fig.savefig(path)
    plt.close(fig)
    print("  →", path.relative_to(ROOT))
