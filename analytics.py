"""
analytics.py
------------
HOTSPOT ANALYSIS and INSIGHTS using pandas, with charts made in plotly.
Every function takes the items DataFrame and returns a table or a chart.
"""

import pandas as pd
import plotly.express as px

from config import CHART_BLUE, CHART_ORANGE, CHART_SEQUENTIAL, LOCATIONS, TIME_SLOTS
from utils import get_time_slot

SLOT_ORDER = [s[0] for s in TIME_SLOTS]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def style(fig, height=380):
    """Same clean look for every chart."""
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(size=13))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)")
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
def losses_by_location(df):
    counts = lost_only(df)["location"].value_counts().reset_index()
    counts.columns = ["Location", "Lost items"]
    fig = px.bar(counts.sort_values("Lost items"), x="Lost items", y="Location",
                 orientation="h", title="Where are items lost the most?",
                 color_discrete_sequence=[CHART_BLUE])
    return style(fig, 430), counts


def hotspot_heatmap(df):
    """Location x time-slot table of counts -> heatmap."""
    lost = lost_only(df)
    table = pd.crosstab(lost["location"], lost["time_slot"])
    table = table.reindex(columns=[s for s in SLOT_ORDER if s in table.columns], fill_value=0)
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    fig = px.imshow(table, text_auto=True, aspect="auto",
                    color_continuous_scale=CHART_SEQUENTIAL,
                    labels=dict(x="Time slot", y="Location", color="Lost items"),
                    title="Hotspot heatmap: location x time of day")
    fig.update_traces(xgap=2, ygap=2)
    return style(fig, 480), table


def day_hour_heatmap(df):
    lost = lost_only(df)
    table = pd.crosstab(lost["day"], lost["hour"]).reindex(DAY_ORDER, fill_value=0)
    fig = px.imshow(table, aspect="auto", color_continuous_scale=CHART_SEQUENTIAL,
                    labels=dict(x="Hour of day", y="Day", color="Lost items"),
                    title="When are items lost? (day of week x hour)")
    fig.update_traces(xgap=2, ygap=2)
    return style(fig, 380), table


def campus_map(df):
    """Bubble map of the campus: bigger bubble = more lost items."""
    counts = lost_only(df)["location"].value_counts()
    rows = [{"Location": loc, "x": x, "y": y, "Lost items": int(counts.get(loc, 0))}
            for loc, (x, y) in LOCATIONS.items()]
    data = pd.DataFrame(rows)
    fig = px.scatter(data, x="x", y="y", size="Lost items", text="Location",
                     size_max=55, title="Campus map of loss hotspots (bubble size = lost items)",
                     color_discrete_sequence=[CHART_BLUE], hover_data={"x": False, "y": False})
    fig.update_traces(textposition="top center", marker=dict(line=dict(width=2, color="white")))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, 480)


# ---------------------------------------------------------------
# INSIGHTS
# ---------------------------------------------------------------
def peak_hours(df):
    counts = lost_only(df)["hour"].value_counts().sort_index().reset_index()
    counts.columns = ["Hour", "Lost items"]
    fig = px.bar(counts, x="Hour", y="Lost items", title="Peak loss times (hour of day)",
                 color_discrete_sequence=[CHART_BLUE])
    fig.update_xaxes(dtick=1)
    return style(fig), counts


def category_counts(df):
    counts = lost_only(df)["category"].value_counts().reset_index()
    counts.columns = ["Category", "Lost items"]
    fig = px.bar(counts.sort_values("Lost items"), x="Lost items", y="Category",
                 orientation="h", title="Most commonly lost categories",
                 color_discrete_sequence=[CHART_BLUE])
    return style(fig, 420), counts


def category_per_month(df, top_n=5):
    """Top categories each month (other categories grouped as 'Other')."""
    lost = lost_only(df)
    top = lost["category"].value_counts().head(top_n).index
    lost["Category"] = lost["category"].where(lost["category"].isin(top), "Other")
    table = lost.groupby(["month", "Category"]).size().reset_index(name="Lost items")
    order = list(top) + ["Other"]
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9a9a9a"]
    fig = px.bar(table, x="month", y="Lost items", color="Category", barmode="group",
                 category_orders={"Category": order},
                 color_discrete_sequence=palette,
                 title=f"Lost items per month (top {top_n} categories)")
    fig.update_layout(bargap=0.25, bargroupgap=0.08)
    pivot = table.pivot(index="month", columns="Category", values="Lost items").fillna(0).astype(int)
    return style(fig, 420), pivot


def return_rate_by_category(df):
    lost = df[df["report_type"] == "lost"]
    table = lost.groupby("category").agg(
        lost=("id", "count"), returned=("status", lambda s: (s == "Returned").sum()))
    table["Return rate (%)"] = (table["returned"] / table["lost"] * 100).round(1)
    table = table.sort_values("Return rate (%)").reset_index()
    fig = px.bar(table, x="Return rate (%)", y="category", orientation="h",
                 title="Return rate by category", color_discrete_sequence=[CHART_BLUE],
                 labels={"category": "Category"})
    fig.update_xaxes(range=[0, 100])
    return style(fig, 420), table


def time_to_return(df):
    lost = df[(df["report_type"] == "lost") & (df["status"] == "Returned")].copy()
    lost["Days to return"] = (lost["returned_at"] - lost["date_time"]).dt.total_seconds() / 86400
    table = lost.groupby("category")["Days to return"].mean().round(1).sort_values().reset_index()
    fig = px.histogram(lost, x="Days to return", nbins=20,
                       title="How long does it take to get an item back?",
                       color_discrete_sequence=[CHART_ORANGE])
    fig.update_layout(bargap=0.08)
    fig.update_yaxes(title="Number of items")
    return style(fig), table


def status_funnel(df):
    lost = df[df["report_type"] == "lost"]
    counts = lost["status"].value_counts()
    order = ["Reported", "Matched", "Claimed", "Returned"]
    data = pd.DataFrame({"Status": order, "Lost items": [int(counts.get(s, 0)) for s in order]})
    fig = px.bar(data, x="Status", y="Lost items", title="Current status of lost reports",
                 color_discrete_sequence=[CHART_BLUE])
    return style(fig, 340), data


def text_insights(df):
    """A few sentences that summarise the data (auto-generated)."""
    lost = lost_only(df)
    if lost.empty:
        return []
    top_loc = lost["location"].value_counts()
    top_slot = lost["time_slot"].value_counts()
    top_cat = lost["category"].value_counts()
    top_day = lost["day"].value_counts()
    k = key_numbers(df)
    return [
        f"📍 **{top_loc.index[0]}** is the biggest hotspot with {top_loc.iloc[0]} lost items "
        f"({top_loc.iloc[0] / len(lost) * 100:.0f}% of all losses), followed by {top_loc.index[1]}.",
        f"⏰ Most items are lost during **{top_slot.index[0]}** ({top_slot.iloc[0]} items).",
        f"📅 **{top_day.index[0]}** is the worst day of the week for losing things.",
        f"🎒 **{top_cat.index[0]}** is the most commonly lost category ({top_cat.iloc[0]} items).",
        f"✅ Return rate is **{k['return_rate']:.1f}%** and it takes **{k['avg_days_to_return']:.1f} days** "
        f"on average to return an item.",
    ]
