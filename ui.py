"""
ui.py
-----
All the LOOK & FEEL of the app: colours, CSS styling and small HTML
building blocks (cards, status pills, match cards).

Keeping design in one file means app.py only contains the logic.
"""

import html

import streamlit as st

# ---------------------------------------------------------------
# Colour palette (all text colours pass WCAG AA contrast on white)
# ---------------------------------------------------------------
PRIMARY = "#2563eb"       # blue - buttons, links, highlights
PRIMARY_DARK = "#1e3a8a"  # dark blue - hero banner
NAVY = "#0f1e46"          # sidebar
INK = "#0f172a"           # main text (contrast 17:1)
MUTED = "#475569"         # secondary text (contrast 7.5:1)
BORDER = "#e2e8f0"
BG = "#f4f6fb"
ACCENT = "#f97316"        # orange - used for the "peak" highlight in charts

STATUS_STYLE = {          # background, text colour  (dark text on light tint)
    "Reported": ("#fef3c7", "#92400e"),
    "Matched": ("#dbeafe", "#1e40af"),
    "Claimed": ("#ede9fe", "#5b21b6"),
    "Returned": ("#dcfce7", "#166534"),
}
TYPE_STYLE = {"lost": ("#fee2e2", "#991b1b"), "found": ("#d1fae5", "#065f46")}

CATEGORY_ICONS = {
    "Electronics": "📱", "Books & Stationery": "📚", "ID & Cards": "🪪", "Bags": "🎒",
    "Clothing": "🧥", "Accessories": "👓", "Keys": "🔑", "Water Bottles": "🍶",
    "Wallets": "👛", "Sports Items": "🏏",
}


def esc(text):
    """Escape user text before putting it inside HTML (prevents HTML injection)."""
    return html.escape(str(text)) if text is not None else ""


# ---------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, button, input, textarea, select {{
    font-family: 'Inter', sans-serif !important;
}}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.02em; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {NAVY} 0%, #182b63 100%);
}}
section[data-testid="stSidebar"] * {{ color: #e2e8f0; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 4px; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    padding: 10px 14px; border-radius: 10px; width: 100%;
    transition: background 0.15s ease;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    background: rgba(255,255,255,0.08);
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"],
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background: {PRIMARY}; box-shadow: 0 4px 14px rgba(37,99,235,0.45);
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"] p,
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
    color: #ffffff; font-weight: 600;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {{
    display: none;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] p {{ font-size: 0.98rem; }}
section[data-testid="stSidebar"] .stButton button {{
    background: transparent; border: 1px solid rgba(255,255,255,0.35);
}}
.brand {{ display:flex; align-items:center; gap:10px; margin: 4px 0 18px 0; }}
.brand-logo {{ width:42px; height:42px; border-radius:12px; display:flex; align-items:center;
    justify-content:center; font-size:22px; background: linear-gradient(135deg,#3b82f6,#6366f1); }}
.brand-name {{ font-weight:800; font-size:1.1rem; color:#ffffff !important; line-height:1.1; }}
.brand-sub {{ font-size:0.78rem; color:#a5b4fc !important; }}

/* ---------- Hero banner ---------- */
.hero {{
    background: linear-gradient(120deg, {PRIMARY_DARK} 0%, {PRIMARY} 60%, #6366f1 100%);
    border-radius: 20px; padding: 34px 36px; color: #ffffff; margin-bottom: 22px;
    box-shadow: 0 12px 30px rgba(30,58,138,0.25); position: relative; overflow: hidden;
}}
.hero:after {{ content:""; position:absolute; right:-60px; top:-60px; width:240px; height:240px;
    border-radius:50%; background: rgba(255,255,255,0.08); }}
.hero h1 {{ color:#ffffff; margin:0 0 6px 0; font-size:2.1rem; font-weight:800; }}
.hero p {{ color:#e0e7ff; margin:0; font-size:1.05rem; max-width: 760px; }}
.hero .chip {{ display:inline-block; background: rgba(255,255,255,0.16); color:#ffffff;
    padding:4px 12px; border-radius:999px; font-size:0.8rem; margin-bottom:12px; font-weight:600; }}

/* ---------- Page header (other pages) ---------- */
.page-head {{ margin-bottom: 18px; }}
.page-head h1 {{ font-size: 1.9rem; font-weight: 800; margin: 0; }}
.page-head p {{ color: {MUTED}; margin: 4px 0 0 0; font-size: 1rem; }}

/* ---------- Cards ---------- */
.card {{ background:#ffffff; border:1px solid {BORDER}; border-radius:16px; padding:18px 20px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.06); height: 100%; }}
.stat {{ background:#ffffff; border:1px solid {BORDER}; border-radius:16px; padding:18px 20px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.06); display:flex; gap:14px; align-items:center; }}
.stat-icon {{ width:48px; height:48px; border-radius:12px; display:flex; align-items:center;
    justify-content:center; font-size:22px; flex-shrink:0; }}
.stat-label {{ color:{MUTED}; font-size:0.85rem; font-weight:500; }}
.stat-value {{ color:{INK}; font-size:1.6rem; font-weight:800; line-height:1.15; }}
.stat-note {{ color:{MUTED}; font-size:0.78rem; }}

.step {{ background:#ffffff; border:1px solid {BORDER}; border-radius:16px; padding:18px;
    height:100%; }}
.step-num {{ width:32px; height:32px; border-radius:50%; background:#dbeafe; color:#1e40af;
    font-weight:800; display:flex; align-items:center; justify-content:center; margin-bottom:10px; }}
.step b {{ color:{INK}; }}
.step p {{ color:{MUTED}; font-size:0.9rem; margin:4px 0 0 0; }}

.section-title {{ font-size:1.25rem; font-weight:700; color:{INK}; margin: 26px 0 10px 0; }}
.section-sub {{ color:{MUTED}; font-size:0.92rem; margin:-6px 0 12px 0; }}

/* ---------- Pills ---------- */
.pill {{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:0.75rem;
    font-weight:700; letter-spacing:0.01em; }}

/* ---------- Item cards ---------- */
.item-card {{ background:#ffffff; border:1px solid {BORDER}; border-radius:16px; padding:16px 18px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.06); margin-bottom: 14px; height: 100%; }}
.item-card:hover {{ box-shadow: 0 8px 22px rgba(15,23,42,0.10); border-color:#c7d2fe; }}
.item-top {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }}
.item-title {{ font-weight:700; color:{INK}; font-size:1.05rem; margin: 2px 0 4px 0; }}
.item-meta {{ color:{MUTED}; font-size:0.85rem; line-height:1.6; }}
.item-desc {{ color:#334155; font-size:0.88rem; margin-top:8px; line-height:1.45; }}
.item-id {{ color:{MUTED}; font-size:0.8rem; font-weight:600; }}

/* ---------- Match cards ---------- */
.match-card {{ background:#ffffff; border:1px solid {BORDER}; border-radius:18px; padding:18px;
    box-shadow: 0 2px 8px rgba(15,23,42,0.06); height:100%; }}
.match-best {{ border:2px solid {PRIMARY}; box-shadow: 0 10px 26px rgba(37,99,235,0.18); }}
.ring {{ width:86px; height:86px; border-radius:50%; display:flex; align-items:center;
    justify-content:center; margin: 0 auto 10px auto; }}
.ring-inner {{ width:68px; height:68px; border-radius:50%; background:#ffffff; display:flex;
    flex-direction:column; align-items:center; justify-content:center; }}
.ring-value {{ font-weight:800; font-size:1.25rem; color:{INK}; line-height:1; }}
.ring-label {{ font-size:0.65rem; color:{MUTED}; font-weight:600; }}
.factor {{ display:flex; align-items:center; gap:8px; font-size:0.78rem; color:{MUTED}; margin:3px 0; }}
.factor-name {{ width:64px; }}
.factor-bar {{ flex:1; height:7px; background:#eef2f7; border-radius:99px; overflow:hidden; }}
.factor-fill {{ height:100%; background:{PRIMARY}; border-radius:99px; }}
.factor-val {{ width:32px; text-align:right; color:{INK}; font-weight:600; }}
.best-tag {{ display:inline-block; background:{PRIMARY}; color:#fff; font-size:0.7rem; font-weight:700;
    padding:2px 8px; border-radius:99px; }}

/* ---------- Hotspot ranking ---------- */
.rank-row {{ display:flex; align-items:center; gap:14px; padding:12px 4px;
    border-bottom:1px solid #eef2f7; }}
.rank-row:last-child {{ border-bottom:none; }}
.rank-num {{ width:30px; height:30px; border-radius:9px; display:flex; align-items:center;
    justify-content:center; font-weight:800; font-size:0.9rem; flex-shrink:0; }}
.rank-body {{ flex:1; min-width:0; }}
.rank-name {{ font-weight:700; color:{INK}; font-size:0.95rem; }}
.rank-tags {{ color:{MUTED}; font-size:0.78rem; margin-top:2px; }}
.rank-bar {{ height:8px; background:#eef2f7; border-radius:99px; margin-top:6px; overflow:hidden; }}
.rank-fill {{ height:100%; border-radius:99px; }}
.rank-count {{ text-align:right; flex-shrink:0; }}
.rank-count b {{ font-size:1.15rem; color:{INK}; }}
.rank-count span {{ display:block; font-size:0.75rem; color:{MUTED}; }}

/* ---------- Insight cards ---------- */
.insight {{ background:#ffffff; border:1px solid {BORDER}; border-left:5px solid {PRIMARY};
    border-radius:12px; padding:14px 16px; height:100%; }}
.insight .ic {{ font-size:1.3rem; }}
.insight .t {{ color:{MUTED}; font-size:0.78rem; font-weight:600; text-transform:uppercase;
    letter-spacing:0.04em; margin-top:4px; }}
.insight .v {{ color:{INK}; font-size:1.05rem; font-weight:700; margin-top:2px; }}
.insight .d {{ color:{MUTED}; font-size:0.82rem; }}

/* ---------- Reveal box ---------- */
.reveal {{ background: linear-gradient(135deg,#ecfdf5,#d1fae5); border:1px solid #6ee7b7;
    border-radius:16px; padding:20px 22px; color:#064e3b; }}
.reveal h4 {{ margin:0 0 8px 0; color:#065f46; }}
.question {{ background:#eff6ff; border:1px solid #bfdbfe; border-radius:12px; padding:14px 16px;
    color:#1e3a8a; font-weight:600; margin-top:10px; }}

/* ---------- Streamlit widgets ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
    border-radius:10px; font-weight:600; padding: 0.5rem 1.1rem;
}}
.stButton > button[kind="primary"] {{ box-shadow: 0 6px 16px rgba(37,99,235,0.30); }}
div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea,
div[data-testid="stNumberInput"] input {{ border-radius:10px; }}
div[data-baseweb="select"] > div {{ border-radius:10px; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius:16px; }}
div[data-testid="stExpander"] details {{ border-radius:12px; background:#ffffff; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; background:#ffffff; padding:6px;
    border-radius:14px; border:1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ border-radius:10px; padding: 8px 16px; height:auto; }}
.stTabs [aria-selected="true"] {{ background:#dbeafe; color:#1e40af !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none; }}
div[data-testid="stMetric"] {{ background:#ffffff; border:1px solid {BORDER}; border-radius:14px;
    padding:14px 16px; }}
div[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:12px; overflow:hidden; }}
div[data-testid="stPlotlyChart"] {{ background:#ffffff; border:1px solid {BORDER};
    border-radius:16px; padding:8px 6px 2px 6px; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def html_block(markup):
    st.markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------
def sidebar_brand():
    st.sidebar.markdown(
        '<div class="brand"><div class="brand-logo">🔎</div><div>'
        '<div class="brand-name">Smart Lost &amp; Found</div>'
        '<div class="brand-sub">Campus portal</div></div></div>', unsafe_allow_html=True)


def hero(title, subtitle, chip="Data Science powered"):
    html_block(f'<div class="hero"><span class="chip">✨ {esc(chip)}</span>'
               f'<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>')


def page_header(title, subtitle=""):
    html_block(f'<div class="page-head"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>')


def section(title, subtitle=""):
    sub = f'<div class="section-sub">{esc(subtitle)}</div>' if subtitle else ""
    html_block(f'<div class="section-title">{esc(title)}</div>{sub}')


def stat_card(icon, label, value, note="", tint=("#dbeafe", "#1e40af")):
    note_html = f'<div class="stat-note">{esc(note)}</div>' if note else ""
    return (f'<div class="stat"><div class="stat-icon" style="background:{tint[0]};color:{tint[1]}">'
            f'{icon}</div><div><div class="stat-label">{esc(label)}</div>'
            f'<div class="stat-value">{esc(value)}</div>{note_html}</div></div>')


def stat_row(cards):
    """cards = list of stat_card() strings, shown side by side."""
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        col.markdown(card, unsafe_allow_html=True)


def status_pill(status):
    bg, fg = STATUS_STYLE.get(status, ("#e2e8f0", INK))
    return f'<span class="pill" style="background:{bg};color:{fg}">{esc(status)}</span>'


def type_pill(report_type):
    bg, fg = TYPE_STYLE.get(report_type, ("#e2e8f0", INK))
    return f'<span class="pill" style="background:{bg};color:{fg}">{esc(report_type.upper())}</span>'


def item_card(row, show_desc=True):
    icon = CATEGORY_ICONS.get(row["category"], "📦")
    expired = ('<span class="pill" style="background:#fee2e2;color:#991b1b">⏰ 30+ days</span>'
               if row.get("expired") else "")
    desc = f'<div class="item-desc">{esc(row["description"])}</div>' if show_desc else ""
    return (f'<div class="item-card"><div class="item-top"><span>{type_pill(row["report_type"])} '
            f'{status_pill(row["status"])} {expired}</span><span class="item-id">#{row["id"]}</span></div>'
            f'<div class="item-title">{icon} {esc(row["item_name"])}</div>'
            f'<div class="item-meta">🏷️ {esc(row["category"])} &nbsp;·&nbsp; 🎨 {esc(row["color"])}<br>'
            f'📍 {esc(row["location"])} &nbsp;·&nbsp; 🕒 {row["date_time"]:%d %b %Y, %H:%M}</div>'
            f'{desc}</div>')


def confidence_color(score):
    """Green for strong, blue for medium, amber for weak matches."""
    if score >= 0.70:
        return "#16a34a"
    if score >= 0.45:
        return PRIMARY
    return "#d97706"


def match_card(match, factors, weights, best=False):
    score = float(match["match_score"])
    color = confidence_color(score)
    deg = int(score * 360)
    bars = "".join(
        f'<div class="factor"><span class="factor-name">{f.title()}</span>'
        f'<div class="factor-bar"><div class="factor-fill" style="width:{match[f + "_score"] * 100:.0f}%"></div></div>'
        f'<span class="factor-val">{match[f + "_score"]:.2f}</span></div>' for f in factors)
    tag = '<span class="best-tag">BEST MATCH</span>' if best else "&nbsp;"
    return (f'<div class="match-card {"match-best" if best else ""}">'
            f'<div style="text-align:center;margin-bottom:6px">{tag}</div>'
            f'<div class="ring" style="background:conic-gradient({color} {deg}deg,#eef2f7 0)">'
            f'<div class="ring-inner"><span class="ring-value">{score * 100:.0f}%</span>'
            f'<span class="ring-label">MATCH</span></div></div>'
            f'<div style="text-align:center"><div class="item-title">'
            f'{CATEGORY_ICONS.get(match["category"], "📦")} {esc(match["item_name"])}</div>'
            f'<div class="item-meta">#{match["id"]} · {esc(match["color"])} · {esc(match["location"])}<br>'
            f'🕒 {match["date_time"]:%d %b %Y, %H:%M} &nbsp; {status_pill(match["status"])}</div></div>'
            f'<div class="item-desc" style="text-align:center">{esc(match["description"])}</div>'
            f'<div style="margin-top:12px">{bars}</div></div>')


def insight_card(icon, title, value, detail, color=PRIMARY):
    return (f'<div class="insight" style="border-left-color:{color}"><div class="ic">{icon}</div>'
            f'<div class="t">{esc(title)}</div><div class="v">{esc(value)}</div>'
            f'<div class="d">{esc(detail)}</div></div>')
