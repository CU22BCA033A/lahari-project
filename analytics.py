"""
analytics.py
------------
HOTSPOT ANALYSIS and INSIGHTS using pandas, with charts made in plotly.
Every function takes the items DataFrame and returns a chart and/or a table.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import LOCATIONS, TIME_SLOTS
from utils import get_time_slot

SLOT_ORDER = [s[0] for s in TIME_SLOTS]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Chart colours
BLUE = "#2563eb"          # normal bars
LIGHT_BLUE = "#93c5fd"    # bars that are not the peak
ORANGE = "#f97316"        # the peak / highlight
INK = "#0f172a"
MUTED = "#475569"
GRID = "#e8edf5"
# one-hue sequential scale: light = few losses, dark = many losses
HEAT_SCALE = [[0.0, "#f1f5fd"], [0.15, "#dbe7fd"], [0.35, "#a8c5fa"],
              [0.6, "#5b8ff3"], [0.8, "#2a5fd8"], [1.0, "#173a8f"]]

# Roads between buildings on the campus map (just for drawing)
CAMPUS_ROADS = [
    ("Main Gate", "Bus Stop"), ("Main Gate", "Parking Area"), ("Main Gate", "Admin Office"),
    ("Admin Office", "Library"), ("Library", "Classroom Block A"), ("Library", "Computer Lab"),
    ("Library", "Auditorium"), ("Classroom Block A", "Classroom Block B"),
    ("Computer Lab", "Canteen"), ("Classroom Block B", "Canteen"),
    ("Classroom Block B", "Sports Ground"), ("Canteen", "Boys Hostel"),
    ("Boys Hostel", "Girls Hostel"), ("Auditorium", "Canteen"), ("Parking Area", "Classroom Block A"),
]


def style(fig, height=380, title=None):
    """Same clean look for every chart."""
    fig.update_layout(
        height=height,
        title=dict(text=f"<b>{title}</b>" if title else None, x=0.01, xanchor="left",
                   font=dict(size=16, color=INK)),
        margin=dict(l=12, r=12, t=56 if title else 16, b=12),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Inter, sans-serif", size=13, color=MUTED),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#cbd5e1",
                        font=dict(color=INK, family="Inter, sans-serif")),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd5e1", tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED))
    return fig


def add_time_columns(df):
    """Extract hour, day name, month and time slot from the date_time column."""
    df = df.copy()
    df["hour"] = df["date_time"].dt.hour
    df["day"] = df["date_time"].dt.day_name()
    df["month"] = df["date_time"].dt.to_period("M").astype(str)
    df["time_slot"] = df["hour"].apply(get_time_slot)
    return df


def lost_only(df):
    return add_time_columns(df[df["report_type"] == "lost"])


def highlight_colors(values):
    """Peak bar in orange, the rest in light blue -> the eye goes to the peak."""
    peak = max(values) if len(values) else 0
    return [ORANGE if v == peak else LIGHT_BLUE for v in values]


# ---------------------------------------------------------------
# KPIs (key numbers)
# ---------------------------------------------------------------
def key_numbers(df):
    lost = df[df["report_type"] == "lost"]
    found = df[df["report_type"] == "found"]
    returned = lost[lost["status"] == "Returned"]
    days_to_return = (returned["returned_at"] - returned["date_time"]).dt.total_seconds() / 86400
    return {
        "total_lost": len(lost),
        "total_found": len(found),
        "returned": len(returned),
        "return_rate": len(returned) / len(lost) * 100 if len(lost) else 0,
        "avg_days_to_return": days_to_return.mean() if len(returned) else 0,
        "open_items": int(df["status"].isin(["Reported", "Matched"]).sum()),
    }


# ---------------------------------------------------------------
# HOTSPOTS
# ---------------------------------------------------------------
def hotspot_table(df):
    """
    One row per location: number of lost items, share of all losses,
    the busiest time slot there and the most lost category there.
    """
    lost = lost_only(df)
    if lost.empty:
        return pd.DataFrame(columns=["Location", "Lost items", "Share (%)", "Peak time", "Top category"])
    rows = []
    for location, group in lost.groupby("location"):
        rows.append({
            "Location": location,
            "Lost items": len(group),
            "Share (%)": round(len(group) / len(lost) * 100, 1),
            "Peak time": group["time_slot"].mode().iloc[0],
            "Top category": group["category"].mode().iloc[0],
        })
    return pd.DataFrame(rows).sort_values("Lost items", ascending=False).reset_index(drop=True)


# Where each building is DRAWN on the map. Same as config.LOCATIONS, only a few
# boxes are nudged a little so that they do not overlap in the picture.
MAP_POSITIONS = dict(LOCATIONS)
MAP_POSITIONS.update({"Main Gate": (-10, 385), "Bus Stop": (50, 490), "Parking Area": (120, 280),
                      "Computer Lab": (530, 470), "Classroom Block B": (580, 320),
                      "Canteen": (680, 520), "Girls Hostel": (860, 710)})
MAP_LABELS = {"Classroom Block A": "Classroom<br>Block A", "Classroom Block B": "Classroom<br>Block B",
              "Computer Lab": "Computer<br>Lab", "Sports Ground": "Sports<br>Ground",
              "Admin Office": "Admin<br>Office", "Parking Area": "Parking<br>Area",
              "Boys Hostel": "Boys<br>Hostel", "Girls Hostel": "Girls<br>Hostel"}


def campus_map(df):
    """
    A drawn campus map: every building is a box at its position.
    Darker blue box = more items lost there. Grey lines are campus roads.
    """
    counts = lost_only(df)["location"].value_counts()
    max_count = counts.max() if not counts.empty else 1
    fig = go.Figure()

    # roads
    for a, b in CAMPUS_ROADS:
        (x1, y1), (x2, y2) = MAP_POSITIONS[a], MAP_POSITIONS[b]
        fig.add_shape(type="line", x0=x1, y0=y1, x1=x2, y1=y2, layer="below",
                      line=dict(color="#dfe5ee", width=12))

    # buildings
    width, height = 118, 78
    for name, (x, y) in MAP_POSITIONS.items():
        n = int(counts.get(name, 0))
        level = n / max_count
        fill = sample_scale(level)
        text_color = "#ffffff" if level > 0.45 else INK
        fig.add_shape(type="rect", x0=x - width / 2, x1=x + width / 2,
                      y0=y - height / 2, y1=y + height / 2, layer="above",
                      fillcolor=fill, line=dict(color="#ffffff", width=3))
        fig.add_annotation(x=x, y=y, showarrow=False, align="center",
                           text=f"<b>{MAP_LABELS.get(name, name)}</b><br>{n} lost",
                           font=dict(size=12, color=text_color))

    # invisible points for hover + the colour scale legend
    names = list(MAP_POSITIONS.keys())
    fig.add_trace(go.Scatter(
        x=[MAP_POSITIONS[n][0] for n in names], y=[MAP_POSITIONS[n][1] for n in names],
        mode="markers",
        marker=dict(size=60, symbol="square", opacity=0, color=[int(counts.get(n, 0)) for n in names],
                    colorscale=HEAT_SCALE, cmin=0, cmax=max_count, showscale=True,
                    colorbar=dict(title=dict(text="Lost items", font=dict(size=12)),
                                  thickness=12, len=0.75, outlinewidth=0)),
        customdata=[[n, int(counts.get(n, 0))] for n in names],
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} items lost<extra></extra>",
    ))
    fig.update_xaxes(visible=False, range=[-80, 940])
    fig.update_yaxes(visible=False, range=[195, 765])
    style(fig, 560, "Campus hotspot map")
    fig.update_layout(plot_bgcolor="#f8fafc")
    return fig


def sample_scale(level):
    """Pick the colour from HEAT_SCALE for a value between 0 and 1."""
    from plotly.colors import sample_colorscale
    return sample_colorscale(HEAT_SCALE, [min(max(level, 0), 1)])[0]


def hotspot_heatmap(df):
    """Location x time-slot table of counts -> heatmap."""
    lost = lost_only(df)
    table = pd.crosstab(lost["location"], lost["time_slot"])
    table = table.reindex(columns=[s for s in SLOT_ORDER if s in table.columns], fill_value=0)
    table = table.loc[table.sum(axis=1).sort_values(ascending=True).index]
    z = table.values
    top = z.max() if z.size else 1
    fig = go.Figure(go.Heatmap(
        z=z, x=[c.replace(" (", "<br>(") for c in table.columns], y=list(table.index),
        colorscale=HEAT_SCALE, xgap=3, ygap=3, showscale=False,
        hovertemplate="<b>%{y}</b><br>%{x}<br>%{z} items lost<extra></extra>"))
    # write the number in every cell, white on dark cells, dark on light cells
    for i, location in enumerate(table.index):
        for j, _ in enumerate(table.columns):
            value = int(z[i][j])
            fig.add_annotation(x=j, y=i, text=str(value) if value else "·", showarrow=False,
                               font=dict(size=12, color="#ffffff" if value / top > 0.5 else INK))
    style(fig, 560, "When & where: location × time of day")
    fig.update_layout(margin=dict(t=100))
    fig.update_xaxes(side="top", tickfont=dict(size=11))
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig, table.iloc[::-1]


def peak_hours(df):
    counts = lost_only(df)["hour"].value_counts().reindex(range(24), fill_value=0)
    counts = counts.loc[6:23]
    data = pd.DataFrame({"Hour": [f"{h}h" for h in counts.index], "Lost items": counts.values})
    fig = go.Figure(go.Bar(x=data["Hour"], y=data["Lost items"],
                           marker=dict(color=highlight_colors(data["Lost items"]),
                                       cornerradius=4),
                           hovertemplate="%{x}<br>%{y} items lost<extra></extra>"))
    peak = data.loc[data["Lost items"].idxmax()]
    fig.add_annotation(x=peak["Hour"], y=peak["Lost items"], text=f"Peak: {peak['Hour']}",
                       showarrow=False, yshift=14, font=dict(color="#c2410c", size=12))
    style(fig, 360, "Peak loss hours")
    fig.update_layout(bargap=0.25)
    fig.update_xaxes(tickangle=0, title="Hour of day")
    return fig, data


def day_of_week(df):
    counts = lost_only(df)["day"].value_counts().reindex(DAY_ORDER, fill_value=0)
    data = pd.DataFrame({"Day": [d[:3] for d in counts.index], "Lost items": counts.values})
    fig = go.Figure(go.Bar(x=data["Day"], y=data["Lost items"],
                           marker=dict(color=highlight_colors(data["Lost items"]), cornerradius=4),
                           hovertemplate="%{x}<br>%{y} items lost<extra></extra>"))
    style(fig, 360, "Losses by day of week")
    fig.update_layout(bargap=0.35)
    return fig, data


# ---------------------------------------------------------------
# INSIGHTS
# ---------------------------------------------------------------
def category_counts(df):
    counts = lost_only(df)["category"].value_counts().sort_values()
    data = counts.reset_index()
    data.columns = ["Category", "Lost items"]
    fig = go.Figure(go.Bar(x=data["Lost items"], y=data["Category"], orientation="h",
                           marker=dict(color=highlight_colors(data["Lost items"]), cornerradius=4),
                           text=data["Lost items"], textposition="outside",
                           textfont=dict(color=INK),
                           hovertemplate="%{y}<br>%{x} items lost<extra></extra>"))
    style(fig, 420, "Most commonly lost categories")
    fig.update_xaxes(showticklabels=False, range=[0, data["Lost items"].max() * 1.15 if len(data) else 1])
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    fig.update_layout(bargap=0.3)
    return fig, data.iloc[::-1]


def category_per_month(df, top_n=5):
    """Top categories each month (other categories grouped as 'Other')."""
    lost = lost_only(df)
    top = lost["category"].value_counts().head(top_n).index
    lost["Category"] = lost["category"].where(lost["category"].isin(top), "Other")
    table = lost.groupby(["month", "Category"]).size().reset_index(name="Lost items")
    order = list(top) + ["Other"]
    # colour-blind safe categorical palette (validated) + grey for "Other"
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#94a3b8"]
    fig = px.bar(table, x="month", y="Lost items", color="Category",
                 category_orders={"Category": order}, color_discrete_sequence=palette)
    fig.update_traces(marker_line_color="#ffffff", marker_line_width=1.5)
    style(fig, 420, f"Lost items per month (top {top_n} categories)")
    fig.update_layout(showlegend=True, bargap=0.35,
                      margin=dict(b=70),
                      legend=dict(orientation="h", y=-0.12, x=0, xanchor="left", yanchor="top",
                                  title=None, font=dict(color=INK)))
    fig.update_xaxes(title=None)
    pivot = table.pivot(index="month", columns="Category", values="Lost items").fillna(0).astype(int)
    return fig, pivot


def return_rate_by_category(df):
    lost = df[df["report_type"] == "lost"]
    table = lost.groupby("category").agg(
        lost=("id", "count"), returned=("status", lambda s: (s == "Returned").sum()))
    table["Return rate (%)"] = (table["returned"] / table["lost"] * 100).round(1)
    table = table.sort_values("Return rate (%)").reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[100] * len(table), y=table["category"], orientation="h",
                         marker=dict(color="#eef2f7", cornerradius=4), hoverinfo="skip"))
    fig.add_trace(go.Bar(x=table["Return rate (%)"], y=table["category"], orientation="h",
                         marker=dict(color=BLUE, cornerradius=4),
                         text=[f"{v:.0f}%" for v in table["Return rate (%)"]],
                         textposition="inside", insidetextanchor="end",
                         textfont=dict(color="#ffffff"),
                         hovertemplate="%{y}<br>%{x:.1f}% returned<extra></extra>"))
    style(fig, 420, "Return rate by category")
    fig.update_layout(barmode="overlay", bargap=0.35)
    fig.update_xaxes(range=[0, 100], showticklabels=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig, table


def time_to_return(df):
    lost = df[(df["report_type"] == "lost") & (df["status"] == "Returned")].copy()
    lost["Days to return"] = (lost["returned_at"] - lost["date_time"]).dt.total_seconds() / 86400
    table = lost.groupby("category")["Days to return"].mean().round(1).sort_values().reset_index()
    fig = go.Figure(go.Histogram(x=lost["Days to return"], xbins=dict(size=2),
                                 marker=dict(color=BLUE, line=dict(color="#ffffff", width=2)),
                                 hovertemplate="%{x} days<br>%{y} items<extra></extra>"))
    if len(lost):
        avg = lost["Days to return"].mean()
        fig.add_vline(x=avg, line=dict(color=ORANGE, width=2, dash="dash"))
        fig.add_annotation(x=avg, y=1, yref="paper", text=f"Average {avg:.1f} days",
                           showarrow=False, xanchor="left", xshift=6, font=dict(color="#c2410c"))
    style(fig, 360, "Days taken to return an item")
    fig.update_xaxes(title="Days")
    fig.update_yaxes(title="Items")
    return fig, table


def status_funnel(df):
    lost = df[df["report_type"] == "lost"]
    counts = lost["status"].value_counts()
    order = ["Reported", "Matched", "Claimed", "Returned"]
    colors = ["#f59e0b", "#3b82f6", "#8b5cf6", "#16a34a"]
    data = pd.DataFrame({"Status": order, "Lost items": [int(counts.get(s, 0)) for s in order]})
    fig = go.Figure(go.Bar(x=data["Status"], y=data["Lost items"],
                           marker=dict(color=colors, cornerradius=4),
                           text=data["Lost items"], textposition="outside", textfont=dict(color=INK),
                           hovertemplate="%{x}<br>%{y} lost reports<extra></extra>"))
    style(fig, 340, "Current status of lost reports")
    fig.update_yaxes(range=[0, data["Lost items"].max() * 1.2 if data["Lost items"].max() else 1])
    fig.update_layout(bargap=0.45)
    return fig, data


def insights(df):
    """Key facts as (icon, title, value, detail) - shown as cards in the app."""
    lost = lost_only(df)
    if lost.empty:
        return []
    top_loc = lost["location"].value_counts()
    top_slot = lost["time_slot"].value_counts()
    top_cat = lost["category"].value_counts()
    top_day = lost["day"].value_counts()
    k = key_numbers(df)
    return [
        ("📍", "Biggest hotspot", top_loc.index[0],
         f"{top_loc.iloc[0]} items · {top_loc.iloc[0] / len(lost) * 100:.0f}% of all losses"),
        ("⏰", "Riskiest time", top_slot.index[0], f"{top_slot.iloc[0]} items lost in this slot"),
        ("📅", "Worst day", top_day.index[0], f"{top_day.iloc[0]} items lost on this day"),
        ("🎒", "Most lost category", top_cat.index[0], f"{top_cat.iloc[0]} lost reports"),
        ("✅", "Return rate", f"{k['return_rate']:.1f}%",
         f"avg. {k['avg_days_to_return']:.1f} days to get it back"),
    ]
