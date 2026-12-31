"""python -m bench.figure : the picture of the final test, from results/final.json."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHOWN = [
    ("Fund alone", "Fund alone"),
    ("Scaled", "Class, scaled by the fund"),
    ("Mix, 30% fund alone", "Mix of the two (rule to beat)"),
    ("Straight line on the simple forecasts", "Straight line on the simple rules"),
    ("ML, history only", "Machine learning, past redemptions only"),
    ("Machine learning", "Machine learning, all the columns"),
]
SIMPLE, LEARNED, INK, SOFT = "#257de0", "#f47230", "#1c1c1c", "#6b6b6b"


def main():
    r = json.load(open("results/final.json"))
    plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, level in zip(axes, ("0.95", "0.99")):
        methods = r[level]["methods"]
        for row, (key, label) in enumerate(reversed(SHOWN)):
            name = next(n for n in methods if n == key or (key == "Machine learning" and n.startswith("Machine learning,")))
            m = methods[name]
            color = LEARNED if "achine" in label else SIMPLE
            low, high = m["interval"]
            ax.plot([low, high], [row, row], color=color, lw=2, solid_capstyle="round")
            ax.plot(m["gain"], row, "o", ms=8, color=color, mec="white", mew=2)
            ax.text(1.0, row, "0" if low == high else f"{m['gain']:+.1f} %", transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK)
        ax.axvline(0, color=SOFT, lw=1)
        ax.axvline(3, color=SOFT, lw=1, ls=(0, (3, 3)))
        ax.annotate("3 % needed", (3, len(SHOWN) - 0.45), ha="center", va="bottom", color=SOFT, fontsize=9, annotation_clip=False)
        ax.set_title(f"{float(level):.0%} limit", loc="left", color=INK, fontsize=11, pad=16)
        ax.set_xlabel("Loss removed against the rule to beat (%)", color=SOFT)
        ax.set_xlim(-12, 13)
        ax.set_xticks([-10, -5, 0, 5])
        ax.set_yticks(range(len(SHOWN)), [label for _, label in reversed(SHOWN)])
        ax.tick_params(length=0, colors=INK)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    handles = [plt.Line2D([], [], marker="o", color=c, lw=2, ms=7, mec="white", mew=1.5) for c in (SIMPLE, LEARNED)]
    fig.legend(handles, ["Simple rule", "Machine learning"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.62, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig("results/final.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
