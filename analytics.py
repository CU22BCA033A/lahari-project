"""
analytics.py
------------
HOTSPOT ANALYSIS and INSIGHTS.

The numbers are calculated here in Python (with collections.Counter and numpy).
The charts are drawn in the browser by Chart.js: each chart function returns a
small "chart config" dictionary that is sent to the web page as JSON.
"""

from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from config import LOCATIONS, TIME_SLOTS
from utils import get_time_slot

SLOT_ORDER = [s[0] for s in TIME_SLOTS]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
STATUS_ORDER = ["Reported", "Matched", "Claimed", "Returned"]

# Chart colours
BLUE = "#2563eb"          # normal bars
LIGHT_BLUE = "#93c5fd"    # bars that are not the peak
ORANGE = "#f97316"        # the peak / highlight
INK = "#0f172a"
# colour-blind safe palette (checked with a validator) + grey for "Other"
CATEGORY_PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#94a3b8"]
# one-hue sequential scale: light = few losses, dark = many losses
HEAT_STOPS = [(0.0, "#f1f5fd"), (0.15, "#dbe7fd"), (0.35, "#a8c5fa"),
              (0.6, "#5b8ff3"), (0.8, "#2a5fd8"), (1.0, "#173a8f")]


# ---------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------
def heat_color(level):
    """Colour for a value between 0 and 1 (mixes the two nearest colours of HEAT_STOPS)."""
    level = min(max(level, 0.0), 1.0)
    for (p1, c1), (p2, c2) in zip(HEAT_STOPS, HEAT_STOPS[1:]):
        if level <= p2:
            t = (level - p1) / (p2 - p1)
            rgb1 = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
            rgb2 = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
            mixed = [round(a + (b - a) * t) for a, b in zip(rgb1, rgb2)]
            return "#" + "".join(f"{v:02x}" for v in mixed)
    return HEAT_STOPS[-1][1]


def text_color(level):
    """White text on dark cells, dark text on light cells (good contrast)."""
    return "#ffffff" if level > 0.5 else INK


def highlight_colors(values):
    """Peak bar in orange, the rest in light blue -> the eye goes to the peak."""
    peak = max(values) if values else 0
    return [ORANGE if v == peak and v > 0 else LIGHT_BLUE for v in values]


def bar_chart(labels, values, colors=BLUE, horizontal=False, suffix=""):
    """Build a Chart.js bar chart config."""
    return {
        "type": "bar",
        "data": {"labels": labels,
                 "datasets": [{"data": values, "backgroundColor": colors,
                               "borderRadius": 4, "maxBarThickness": 46}]},
        "options": {"indexAxis": "y" if horizontal else "x",
                    "plugins": {"legend": {"display": False}},
                    "suffix": suffix},
    }


def lost_items(items):
    """Only lost reports, with extra time columns added."""
    result = []
    for item in items:
        if item["report_type"] == "lost":
            dt = item["date_time"]
            result.append({**item, "hour": dt.hour, "day": dt.strftime("%A"),
                           "month": dt.strftime("%Y-%m"), "time_slot": get_time_slot(dt.hour)})
    return result


# ---------------------------------------------------------------
# KPIs (key numbers)
# ---------------------------------------------------------------
def days_to_return(item):
    return (item["returned_at"] - item["date_time"]).total_seconds() / 86400


def key_numbers(items):
    lost = [i for i in items if i["report_type"] == "lost"]
    returned = [i for i in lost if i["status"] == "Returned" and i["returned_at"]]
    return {
        "total_lost": len(lost),
        "total_found": sum(i["report_type"] == "found" for i in items),
        "returned": len(returned),
        "return_rate": len(returned) / len(lost) * 100 if lost else 0,
        "avg_days_to_return": float(np.mean([days_to_return(i) for i in returned])) if returned else 0,
        "open_items": sum(i["status"] in ("Reported", "Matched") for i in items),
    }


# ---------------------------------------------------------------
# HOTSPOTS
# ---------------------------------------------------------------
def hotspot_table(items):
    """
    One row per location: number of lost items, share of all losses,
    the busiest time slot there and the most lost category there.
    """
    lost = lost_items(items)
    by_location = defaultdict(list)
    for item in lost:
        by_location[item["location"]].append(item)
    rows = []
    for location, group in by_location.items():
        rows.append({
            "location": location,
            "count": len(group),
            "share": len(group) / len(lost) * 100,
            "peak_time": Counter(i["time_slot"] for i in group).most_common(1)[0][0],
            "top_category": Counter(i["category"] for i in group).most_common(1)[0][0],
        })
    rows.sort(key=lambda r: r["count"], reverse=True)
    top = rows[0]["count"] if rows else 1
    for r in rows:
        r["bar"] = r["count"] / top * 100
    return rows


# Where each building is DRAWN on the map. Same as config.LOCATIONS, only a few
# boxes are nudged a little so that they do not overlap in the picture.
MAP_POSITIONS = dict(LOCATIONS)
MAP_POSITIONS.update({"Main Gate": (-10, 385), "Bus Stop": (50, 490), "Parking Area": (120, 280),
                      "Computer Lab": (530, 470), "Classroom Block B": (580, 320),
                      "Canteen": (680, 520), "Girls Hostel": (860, 710)})
CAMPUS_ROADS = [
    ("Main Gate", "Bus Stop"), ("Main Gate", "Parking Area"), ("Main Gate", "Admin Office"),
    ("Admin Office", "Library"), ("Library", "Classroom Block A"), ("Library", "Computer Lab"),
    ("Library", "Auditorium"), ("Classroom Block A", "Classroom Block B"),
    ("Computer Lab", "Canteen"), ("Classroom Block B", "Canteen"),
    ("Classroom Block B", "Sports Ground"), ("Canteen", "Boys Hostel"),
    ("Boys Hostel", "Girls Hostel"), ("Auditorium", "Canteen"), ("Parking Area", "Classroom Block A"),
]
MAP_LEFT, MAP_TOP = -80, 770           # map coordinates of the picture's top-left corner
BOX_W, BOX_H = 118, 74


def campus_map(items):
    """
    Data for the SVG campus map: every building is a box, darker blue = more losses.
    (SVG y goes DOWN, our map y goes UP, so we flip it.)
    """
    counts = Counter(i["location"] for i in lost_items(items))
    top = max(counts.values()) if counts else 1

    def to_svg(x, y):
        return x - MAP_LEFT, MAP_TOP - y

    buildings = []
    for name, (x, y) in MAP_POSITIONS.items():
        sx, sy = to_svg(x, y)
        level = counts.get(name, 0) / top
        words = name.split()
        lines = [" ".join(words[:1]), " ".join(words[1:])] if len(name) > 11 else [name]
        buildings.append({"name": name, "lines": [l for l in lines if l], "count": counts.get(name, 0),
                          "x": sx - BOX_W / 2, "y": sy - BOX_H / 2, "cx": sx, "cy": sy,
                          "w": BOX_W, "h": BOX_H, "fill": heat_color(level),
                          "text": text_color(level)})
    roads = []
    for a, b in CAMPUS_ROADS:
        x1, y1 = to_svg(*MAP_POSITIONS[a])
        x2, y2 = to_svg(*MAP_POSITIONS[b])
        roads.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
    legend = [heat_color(i / 5) for i in range(6)]
    return {"buildings": buildings, "roads": roads, "width": 1060, "height": 575,
            "legend": legend, "max": top}


def location_time_heatmap(items):
    """Location x time-slot counts, as rows of coloured cells for an HTML table."""
    lost = lost_items(items)
    counts = Counter((i["location"], i["time_slot"]) for i in lost)
    totals = Counter(i["location"] for i in lost)
    top = max(counts.values()) if counts else 1
    rows = []
    for location, _ in totals.most_common():
        cells = []
        for slot in SLOT_ORDER:
            value = counts.get((location, slot), 0)
            level = value / top
            cells.append({"value": value, "bg": heat_color(level), "fg": text_color(level)})
        rows.append({"label": location, "cells": cells, "total": totals[location]})
    columns = [s.replace(" (", "|(").split("|") for s in SLOT_ORDER]   # ["Lunch", "(12-14)"]
    return {"columns": columns, "rows": rows}


# ---------------------------------------------------------------
# INSIGHTS - charts
# ---------------------------------------------------------------
def peak_hours_chart(items):
    counts = Counter(i["hour"] for i in lost_items(items))
    hours = list(range(6, 24))
    values = [counts.get(h, 0) for h in hours]
    return bar_chart([f"{h}h" for h in hours], values, highlight_colors(values))


def day_of_week_chart(items):
    counts = Counter(i["day"] for i in lost_items(items))
    values = [counts.get(d, 0) for d in DAY_ORDER]
    return bar_chart([d[:3] for d in DAY_ORDER], values, highlight_colors(values))


def category_chart(items):
    counts = Counter(i["category"] for i in lost_items(items)).most_common()
    labels = [c for c, _ in counts]
    values = [n for _, n in counts]
    return bar_chart(labels, values, highlight_colors(values), horizontal=True)


def category_month_chart(items, top_n=5):
    """Stacked bars: top categories each month, the rest grouped as 'Other'."""
    lost = lost_items(items)
    top = [c for c, _ in Counter(i["category"] for i in lost).most_common(top_n)]
    months = sorted({i["month"] for i in lost})
    counts = Counter((i["month"], i["category"] if i["category"] in top else "Other") for i in lost)
    datasets = []
    for name, color in zip(top + ["Other"], CATEGORY_PALETTE):
        datasets.append({"label": name, "data": [counts.get((m, name), 0) for m in months],
                         "backgroundColor": color, "borderColor": "#ffffff", "borderWidth": 1.5})
    labels = [datetime.strptime(m, "%Y-%m").strftime("%b %Y") for m in months]
    return {"type": "bar", "data": {"labels": labels, "datasets": datasets},
            "options": {"stacked": True, "plugins": {"legend": {"display": True,
                                                                "position": "bottom"}}}}


def return_rate_rows(items):
    lost = [i for i in items if i["report_type"] == "lost"]
    groups = defaultdict(list)
    for i in lost:
        groups[i["category"]].append(i)
    rows = []
    for category, group in groups.items():
        returned = [i for i in group if i["status"] == "Returned" and i["returned_at"]]
        rows.append({"category": category, "lost": len(group), "returned": len(returned),
                     "rate": len(returned) / len(group) * 100,
                     "avg_days": float(np.mean([days_to_return(i) for i in returned])) if returned else 0})
    return sorted(rows, key=lambda r: r["rate"], reverse=True)


def time_to_return_chart(items):
    """Histogram: how many items were returned after 0-2 days, 2-4 days, ..."""
    days = [days_to_return(i) for i in items
            if i["report_type"] == "lost" and i["status"] == "Returned" and i["returned_at"]]
    edges = list(range(0, 32, 2))
    counts, _ = np.histogram(np.clip(days, 0, 29.9), bins=edges) if days else ([0] * 15, None)
    labels = [f"{a}-{a + 2}" for a in edges[:-1]]
    chart = bar_chart(labels, [int(c) for c in counts], BLUE)
    chart["options"]["xTitle"] = "Days until returned"
    return chart


def status_chart(items):
    counts = Counter(i["status"] for i in items if i["report_type"] == "lost")
    colors = ["#f59e0b", "#3b82f6", "#8b5cf6", "#16a34a"]
    return bar_chart(STATUS_ORDER, [counts.get(s, 0) for s in STATUS_ORDER], colors)


def insights(items):
    """Key facts as small cards: (icon, title, value, detail, colour)."""
    lost = lost_items(items)
    if not lost:
        return []
    top_loc = Counter(i["location"] for i in lost).most_common(1)[0]
    top_slot = Counter(i["time_slot"] for i in lost).most_common(1)[0]
    top_day = Counter(i["day"] for i in lost).most_common(1)[0]
    top_cat = Counter(i["category"] for i in lost).most_common(1)[0]
    k = key_numbers(items)
    return [
        ("📍", "Biggest hotspot", top_loc[0],
         f"{top_loc[1]} items · {top_loc[1] / len(lost) * 100:.0f}% of all losses", "#f97316"),
        ("⏰", "Riskiest time", top_slot[0], f"{top_slot[1]} items lost in this slot", "#2563eb"),
        ("📅", "Worst day", top_day[0], f"{top_day[1]} items lost on this day", "#8b5cf6"),
        ("🎒", "Most lost category", top_cat[0], f"{top_cat[1]} lost reports", "#0d9488"),
        ("✅", "Return rate", f"{k['return_rate']:.1f}%",
         f"avg. {k['avg_days_to_return']:.1f} days to get it back", "#16a34a"),
    ]
