"""Static figures for the README, drawn from reports/results.json."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import REPORTS

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b4b4b4"
LABEL = {"climatology": "Climatologie", "fwi": "Indice FWI brut", "fwi_local": "FWI + historique local", "logistic": "Régression logistique",
         "gbm": "LightGBM", "convgru": "ConvGRU", "narcast": "NarCast (mélange)"}
plt.rcParams.update({"font.family": "Segoe UI, DejaVu Sans".split(", "), "font.size": 11, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "svg.fonttype": "none"})


def comparison(res):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    names = list(LABEL)[::-1]
    for ax, key, title, factor in ((axes[0], "ap", "Précision moyenne (AP)", 1),
                                   (axes[1], "capture5", "Feux dans les 5 % de cellules les plus à risque", 100)):
        for i, n in enumerate(names):
            r = res["models"][n]
            v, (lo, hi) = r[key] * factor, [c * factor for c in r[key + "_ci"]]
            ax.barh(i, v, 0.55, color=BLUE if n == "narcast" else GRAY)
            ax.plot([lo, hi], [i, i], color=INK, lw=1.3)
            ax.text(hi, i, f"  {v:.0f} %" if factor > 1 else f"  {v:.3f}", va="center", fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.set_yticks(range(len(names)), [LABEL[n] for n in names])
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])
    fig.text(0.01, -0.03, "Années de test 2022-2025, jamais vues pendant le réglage. "
             "Trait noir : intervalle à 95 % (bootstrap par semaine).", color=SOFT, fontsize=9)
    save(fig, "comparaison")


def curves(res):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    c = res["capture_curve"]
    x = [100 * s for s in c["share"]]
    for n, color in (("narcast", BLUE), ("logistic", ORANGE), ("fwi_local", AQUA)):
        a.plot(x, [100 * v for v in c[n]], color=color, lw=2, marker="o", ms=5, label=LABEL[n])
    a.plot([0, 50], [0, 50], color=GRAY, lw=1, ls="--", label="Hasard")
    a.set(xlabel="Part du territoire surveillée chaque jour (%)", ylabel="Feux couverts (%)",
          title="Que gagne-t-on à cibler ?", ylim=(0, 102))
    a.legend(frameon=False, fontsize=9)
    p, y, _ = zip(*res["reliability"])
    top = max(*p, *y) * 1.5
    b.plot([1e-4, 1], [1e-4, 1], color=GRAY, lw=1, ls="--")
    b.plot(p, y, color=BLUE, lw=2, marker="o", ms=6)
    b.set(xscale="log", yscale="log", xlim=(3e-4, top), ylim=(3e-4, top), xlabel="Probabilité annoncée",
          ylabel="Fréquence observée", title="Les probabilités sont-elles fiables ?")
    for ax in (a, b):
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "courbes")


def save(fig, name):
    fig.savefig(REPORTS / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    r = json.loads((REPORTS / "results.json").read_text(encoding="utf-8"))
    comparison(r)
    curves(r)
