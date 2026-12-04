#!/usr/bin/env python3
"""Turn git-of-theseus monthly cohorts into wall geometry data for Blender.

Writes scene_data.json: one band of rock per month and kind of file (see
kinds.py) with its colour and its surviving size at every weekly sample,
uniform columns along the time axis with the wall's final top, and the
release tags, commits, locales and the numbers for the cards.
"""
import colorsys
import json
import random
from datetime import datetime

from kinds import KINDS, NAMES

X_PER_YEAR = 3.0  # metres of canyon wall per calendar year
X_COMMITS = 40.0  # plus metres spread over all commits, by commit count
Z_PER_LINE = 1 / 4000  # metres of rock per surviving line
STEP = 0.05  # column spacing in metres
START = datetime(2014, 7, 30)

YEAR_COLOURS = {
    2014: "#5a1e1b", 2015: "#7a2f22", 2016: "#9a4a2a", 2017: "#b06a35",
    2018: "#c4873f", 2019: "#d2a35a", 2020: "#ddb878", 2021: "#e3c896",
    2022: "#e8d3a8", 2023: "#d9c7a5", 2024: "#b8ab95", 2025: "#8f8779",
    2026: "#2b2a2e",
}

TAGS = [
    ("v0.8.1", "2015-05-07"), ("v1.0.0", "2015-08-01"),
    ("v1.1.0", "2016-01-25"), ("v1.2.0", "2017-11-09"),
    ("v1.3.0", "2019-08-20"), ("v1.4.0", "2023-09-17"),
    ("v1.5.0", "2026-03-21"), ("v1.8.0", "2026-09-13"),
    ("v2.0.0-rc1", "2026-09-24"), ("v2.0.0-rc2", "2026-10-05"),
    ("v2.0.0-rc3", "2026-11-05"), ("v2.0.0-rc4", "2026-11-30"),
]


import bisect

COMMITS = sorted(int(l) for l in open("data/commit_times.txt") if l.strip())


def years(d):
    return (d - START).total_seconds() / (365.2425 * 86400)


def x_of(d):
    """Half calendar time, half commit count: busy months get room."""
    frac = bisect.bisect_right(COMMITS, d.timestamp()) / len(COMMITS)
    return years(d) * X_PER_YEAR + frac * X_COMMITS


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


# The split that counts is code against tests: the code keeps the year's
# sandstone, the tests are malachite. The other kinds of file are only a
# tint on the year's colour, a gradient inside the month's layer.
# kind: (mineral before 2026, in the volcanic months, how much of it shows)
KIND_COLOURS = {
    "forms": ("#9a6a9c", "#6a4672", 0.3),   # amethyst
    "build": ("#5b7186", "#34465a", 0.35),  # slate
    "docs": ("#e6dcc6", "#b8b2a6", 0.45),   # chalk, ash
    "tests": ("#3f8f68", "#3f6238", 0.85),  # malachite, olivine
}
BASALT = ["#2a2a2e", "#4b3530", "#5d5853", "#232529", "#6a3a2a", "#3a3836",
          "#4e4a47", "#1f2024", "#5a2f25", "#454240", "#2e2b2c", "#3b3331"]


def colour(kind, y, m, rnd):
    """A band's rock: sandstone by year (charcoal, scoria and ash in 2026),
    tinted by the kind of file."""
    r, g, b = hex_rgb(BASALT[m - 1] if y == 2026 else YEAR_COLOURS[y])
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = min(max(l * (1 + (0.09 if m % 2 else -0.07) + rnd.uniform(-0.05, 0.05)), 0), 1)
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    if kind != "source":
        old, hot, mix = KIND_COLOURS[kind]
        tint = hex_rgb(hot if y == 2026 else old)
        k = l / 0.5 if kind == "tests" else 1.0  # tests keep the year's shade
        r, g, b = (v + (min(t * (0.6 + 0.4 * k), 1) - v) * mix
                   for v, t in zip((r, g, b), tint))
    return r, g, b


def main():
    # One band per month and kind, oldest month at the bottom.
    ts, months, per_kind = None, None, {}
    for kind in NAMES:
        d = json.load(open(f"data/kinds/{kind}/cohorts.json"))
        labs = [l.rsplit(" ", 1)[1] for l in d["labels"]]  # "2014-07"
        assert ts in (None, d["ts"]) and months in (None, labs), kind
        ts, months, per_kind[kind] = d["ts"], labs, d["y"]
    ts = [datetime.fromisoformat(t) for t in ts]
    xs = [x_of(t) for t in ts]
    labels, kinds, ys = [], [], []  # [band], [band], [band][sample]
    for c, lab in enumerate(months):
        for kind in NAMES:
            if max(per_kind[kind][c]) > 0:
                labels.append(lab)
                kinds.append(kind)
                ys.append(per_kind[kind][c])
    n_c = len(labels)

    # The wall's top at every sample, then at every column.
    cum = [sum(ys[c][i] for c in range(n_c)) * Z_PER_LINE for i in range(len(ts))]
    x0, x1 = xs[0], xs[-1]
    cols = []
    j = 0
    x = x0
    while x <= x1 + 1e-9:
        while j + 1 < len(xs) - 1 and xs[j + 1] < x:
            j += 1
        j1 = min(j + 1, len(xs) - 1)
        a, b = xs[j], xs[j1]
        f = 0.0 if b == a else min(max((x - a) / (b - a), 0.0), 1.0)
        live = [c for c in range(n_c)
                if ys[c][j] * (1 - f) + ys[c][j1] * f > 0.25]
        cols.append({"x": round(x, 4),
                     "top": round(cum[j] * (1 - f) + cum[j1] * f, 5),
                     "band": live[-1] if live else 0})
        x += STEP

    rnd = random.Random(2014)
    bands = []
    for c, (lab, kind) in enumerate(zip(labels, kinds)):
        y, m = map(int, lab.split("-"))
        glow = 0.15 + 0.85 * max(m - 2, 0) / 10 if y == 2026 else 0.0
        bands.append({"label": lab, "kind": kind,
                      "rgb": list(colour(kind, y, m, rnd)), "glow": glow})

    tags = []
    for name, day in TAGS:
        x = x_of(datetime.fromisoformat(day))
        k = min(range(len(cols)), key=lambda i: abs(cols[i]["x"] - x))
        x = min(x, cols[-1]["x"])
        tags.append({"name": name, "x": x, "top": cols[k]["top"]})

    years_x = {y: x_of(datetime(y, 1, 1)) for y in range(2015, 2027)}
    xmap = []
    for y in range(2014, 2027):
        for m in range(1, 13):
            d = datetime(y, m, 1)
            xmap.append([d.timestamp(), x_of(d)])
    # For the animated wall: every cohort's size (m) at every sample, and
    # where on the wall each cohort's month begins and ends.
    ym = [[round(v * Z_PER_LINE, 5) for v in ys[c]] for c in range(n_c)]
    born_x, end_x = [], []
    for lab in labels:
        y, m = map(int, lab.split("-"))
        born_x.append(x_of(datetime(y, m, 1)))
        end_x.append(x_of(datetime(y + m // 12, m % 12 + 1, 1)))

    authors, commits = {}, []
    for line in open("data/commits.tsv", encoding="utf-8"):
        if not line.strip():
            continue
        t, name = line.rstrip("\n").split("\t", 1)
        authors[name] = authors.get(name, 0) + 1
        commits.append((int(t), name))
    order = sorted(authors, key=lambda a: -authors[a])
    index = {a: i for i, a in enumerate(order)}
    commits.sort()
    commit_xy = [[round(x_of(datetime.fromtimestamp(t)), 4), index[a]]
                 for t, a in commits]

    locales = [[round(x_of(datetime.fromisoformat(d)), 4), n]
               for d, n in json.load(open("data/locales.json"))]

    def year_count(y):
        return sum(1 for t, _ in commits if datetime.fromtimestamp(t).year == y)

    i26 = min(range(len(ts)), key=lambda i: abs(ts[i] - datetime(2026, 1, 1)))
    before = sum(ys[c][i26] for c in range(n_c))
    survive = sum(ys[c][-1] for c, l in enumerate(labels) if l < "2026")
    stats = {
        "commits": len(commits), "authors": len(authors),
        "commits_2015": year_count(2015), "commits_2026": year_count(2026),
        "share_2026": round(100 * year_count(2026) / len(commits)),
        "replaced_pct": round(100 * (1 - survive / before)),
        "lines_now": int(round(sum(ys[c][-1] for c in range(n_c)))),
        "locales": locales[-1][1],
    }
    # the legend: every kind's name, a colour from its rock, its lines now
    legend = []
    for kind, name, _, _ in KINDS:
        own = [c for c in range(n_c) if kinds[c] == kind]
        big = max(own, key=lambda c: ys[c][-1] if labels[c] < "2026" else 0)
        legend.append({"kind": kind, "name": name, "rgb": bands[big]["rgb"],
                       "lines": int(sum(ys[c][-1] for c in own))})
    print("stats", stats)

    json.dump({"cols": cols, "bands": bands, "tags": tags,
               "years_x": years_x, "xmap": xmap, "x0": x0, "x1": x1,
               "x_per_year": X_PER_YEAR,
               "ts": [t.timestamp() for t in ts], "sample_x": xs, "ym": ym,
               "born_x": born_x, "end_x": end_x,
               "authors": order, "commits": commit_xy, "locales": locales,
               "stats": stats, "legend": legend},
              open("scene_data.json", "w"))
    print(len(cols), "columns,", n_c, "bands, x", round(x0, 2), "->",
          round(x1, 2), "max top", round(max(c["top"] for c in cols), 2))


if __name__ == "__main__":
    main()
