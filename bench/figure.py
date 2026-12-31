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


PRETRAINED = "#1baf7a"
NAMES = {"chronos-3-tiny": "Chronos-3 tiny", "chronos-3-mini": "Chronos-3 mini", "chronos-3-small": "Chronos-3 small", "chronos-2": "Chronos-2",
         "Timestral-5M": "Timestral 5M", "Timestral-28M": "Timestral 28M", "Timestral-123M": "Timestral 123M", "Timestral-209M": "Timestral 209M"}


def pretrained():
    """The pretrained models as they come, next to the methods of the main test."""
    final, zero = json.load(open("results/final.json")), json.load(open("results/zero_shot.json"))
    plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    order = sorted(NAMES, key=lambda n: zero["0.95"]["methods"][n]["gain"])
    for ax, level in zip(axes, ("0.95", "0.99")):
        main_test = final[level]["methods"]
        boosting = next(n for n in main_test if n.startswith("Machine learning,"))
        lines = [("Fund alone", main_test["Fund alone"], SIMPLE), ("Gradient boosting, past redemptions only", main_test["ML, history only"], LEARNED),
                 ("Gradient boosting, all the columns", main_test[boosting], LEARNED)] + [(NAMES[n], zero[level]["methods"][n], PRETRAINED) for n in order]
        for row, (label, m, color) in enumerate(lines):
            low, high = m["interval"]
            ax.plot([low, high], [row, row], color=color, lw=2, solid_capstyle="round")
            ax.plot(m["gain"], row, "o", ms=8, color=color, mec="white", mew=2)
            ax.text(1.0, row, f"{m['gain']:+.1f} %", transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK)
        ax.axvline(0, color=SOFT, lw=1)
        ax.set_title(f"{100 * float(level):.0f} % limit", loc="left", color=INK, fontsize=11, pad=10)
        ax.set_xlabel("Loss removed against the rule to beat (%)", color=SOFT)
        ax.set_xlim(-12, 13)
        ax.set_xticks([-10, -5, 0, 5])
        ax.set_yticks(range(len(lines)), [label for label, _, _ in lines])
        ax.tick_params(length=0, colors=INK)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    handles = [plt.Line2D([], [], marker="o", color=c, lw=2, ms=7, mec="white", mew=1.5) for c in (SIMPLE, LEARNED, PRETRAINED)]
    fig.legend(handles, ["Simple rule", "Trained on these funds", "Pretrained, not trained here"], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.6, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig("results/zero_shot.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
    pretrained()
