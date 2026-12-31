"""python -m bench.page [folder] : the leaderboard, one HTML page, from results/final.json and results/zero_shot.json."""
import html
import json
import sys
from pathlib import Path

RULE, LEARNED, PRETRAINED = "#257de0", "#f47230", "#1baf7a"
KIND = {RULE: "Simple rule", LEARNED: "Trained on these funds", PRETRAINED: "Pretrained, not trained here"}
MAIN = {
    "Class": ("Class alone", RULE, "the funds of the same class"),
    "Fund alone": ("Fund alone", RULE, "the past of the fund"),
    "Scaled": ("Class, scaled by the fund", RULE, "class, times the recent redemptions of the fund"),
    "Mix, 30% fund alone": ("Mix of the two", RULE, "the rule to beat"),
    "Straight line on the simple forecasts": ("Straight line on the simple rules", LEARNED, "quantile regression"),
    "ML, history only": ("Gradient boosting, past redemptions only", LEARNED, "LightGBM"),
    "Machine learning": ("Gradient boosting, all the columns", LEARNED, "LightGBM"),
}
MODELS = {
    "chronos-3-tiny": ("Chronos-3 tiny", "Amazon, 25M"), "chronos-3-mini": ("Chronos-3 mini", "Amazon, 46M"), "chronos-3-small": ("Chronos-3 small", "Amazon, 156M"),
    "chronos-2": ("Chronos-2", "Amazon, 120M"), "Timestral-5M": ("Timestral 5M", "Mistral AI, 5M"), "Timestral-28M": ("Timestral 28M", "Mistral AI, 28M"),
    "Timestral-123M": ("Timestral 123M", "Mistral AI, 123M"), "Timestral-209M": ("Timestral 209M", "Mistral AI, 209M"),
}
CSS = """
*{box-sizing:border-box}
body{margin:0;background:#fff;color:#1c1c1c;font:15px/1.5 "Helvetica Neue",Helvetica,Arial,sans-serif;-webkit-text-size-adjust:100%}
main{max-width:880px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:26px;line-height:1.2;margin:0 0 6px}
h2{font-size:17px;margin:34px 0 8px;padding-top:10px;border-top:1px solid #1c1c1c}
p{margin:0 0 10px}
.lead{font-size:17px;margin-bottom:4px}
.by{color:#5c5c5c;margin-bottom:18px}
a{color:#1a5fb4}
ul{margin:0 0 10px;padding-left:20px}
li{margin-bottom:4px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;border-top:2px solid #1c1c1c;border-bottom:2px solid #1c1c1c;margin:6px 0 4px}
caption{caption-side:top;text-align:left;padding:0 0 6px}
th{font-weight:600;font-size:13px;text-align:right;vertical-align:bottom;padding:6px 6px;border-bottom:1px solid #1c1c1c}
td{padding:6px 6px;text-align:right;vertical-align:top;border-bottom:1px solid #e3e3e3}
tr:last-child td{border-bottom:0}
td,th small{white-space:nowrap}
th:nth-child(2),td:nth-child(2){text-align:left;white-space:normal}
td:first-child,th:first-child{width:26px;padding-left:0;color:#5c5c5c}
small{display:block;color:#5c5c5c;font-size:12px;line-height:1.35}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.base td{background:#f4f4f4}
.plot{width:170px;padding-top:9px}
.key{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px;margin:10px 0 0}
.note{font-size:13px;color:#5c5c5c}
pre{background:#f4f4f4;padding:10px 12px;overflow-x:auto;font:13px/1.45 Menlo,Consolas,monospace;margin:0 0 10px}
@media(max-width:640px){table th:nth-child(2),table td:nth-child(2){width:50%}td,th{padding:6px 3px}.plot,th small{display:none}body{font-size:14px}td,th{padding:6px 4px}h1{font-size:22px}}
"""


def rows(level, final, zero):
    out = []
    for key, (name, color, note) in MAIN.items():
        m = next(v for n, v in final[level]["methods"].items() if n == key or (key == "Machine learning" and n.startswith("Machine learning,")))
        out.append((name, note, color, m))
    for key, m in zero[level]["methods"].items():
        short, _, corrected = key.partition(", corrected")
        if short in MODELS:
            name, maker = MODELS[short]
            out.append((name, f"{maker}, {'corrected on the last 26 dates' if _ else 'as it comes'}", PRETRAINED, m))
    return sorted(out, key=lambda r: r[3]["loss"])


def plot(m, color, low=-15.0, high=10.0):
    x = lambda v: 6 + 158 * (min(max(v, low), high) - low) / (high - low)
    a, b = m["interval"]
    return (f'<svg width="170" height="14" viewBox="0 0 170 14" role="img" aria-label="{m["gain"]:+.1f} %"><line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="0" y2="14" stroke="#9a9a9a"/>'
            f'<line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="7" y2="7" stroke="{color}" stroke-width="2.5" stroke-linecap="round"/>' + (f'<path d="M2 7l8-5v10z" fill="{color}"/>' if m["gain"] < low else f'<circle cx="{x(m["gain"]):.1f}" cy="7" r="4.5" fill="{color}" stroke="#fff" stroke-width="1.5"/>') + '</svg>')


def table(number, level, final, zero):
    target = 100 - 100 * float(level)
    body = []
    for i, (name, note, color, m) in enumerate(rows(level, final, zero), 1):
        base = name == "Mix of the two"
        gain = "0" if base else f"{m['gain']:+.1f} %<small>{m['interval'][0]:+.1f} to {m['interval'][1]:+.1f}</small>"
        body.append(f'<tr{" class=base" if base else ""}><td>{i}</td><td><span class="dot" style="background:{color}"></span>{html.escape(name)}<small>{html.escape(note)}</small></td>'
                    f'<td>{m["loss"]:.2f}</td><td>{gain}</td><td class="plot">{"" if base else plot(m, color)}</td><td>{m["above"]:.2f} %</td></tr>')
    return (f'<table><caption><b>Table {number}.</b> The {100 * float(level):.0f} % limit, 2024 to 2026. Loss is the quantile loss times 10 000, lower is better. Loss removed is counted against the rule to beat. '
            f'A good limit is broken {target:.0f} % of the time.</caption><thead><tr><th>#</th><th>Method</th><th>Loss</th><th>Loss removed<small>against the rule</small></th>'
            f'<th class="plot"></th><th>Above<small>target {target:.0f} %</small></th></tr></thead><tbody>{"".join(body)}</tbody></table>')


def main(folder="results"):
    final, zero = json.load(open("results/final.json")), json.load(open(f"{folder}/zero_shot.json"))
    n = final["0.95"]
    key = "".join(f'<span><span class="dot" style="background:{c}"></span>{t}</span>' for c, t in KIND.items())
    text = Path("bench/page.html").read_text()
    page = text.replace("{css}", CSS).replace("{key}", key).replace("{table95}", table(1, "0.95", final, zero)).replace("{table99}", table(2, "0.99", final, zero))
    page = page.replace("{forecasts}", f"{n['forecasts']:,}".replace(",", " ")).replace("{funds}", f"{n['funds']:,}".replace(",", " ")).replace("{dates}", str(n["dates"]))
    Path("leaderboard").mkdir(exist_ok=True)
    Path("leaderboard/index.html").write_text(page)


if __name__ == "__main__":
    main(*sys.argv[1:])
