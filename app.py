"""
app.py
------
Smart Lost & Found Portal - Streamlit web app.

Run:  streamlit run app.py

The look & feel (colours, cards, CSS) lives in ui.py,
the charts in analytics.py, so this file is mostly logic.
"""

import os
from datetime import date, datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics
import database as db
import ui
from classifier import load_model, predict_category, train_and_evaluate, train_and_save
from config import (ADMIN_PASSWORD, AUTO_MATCH_THRESHOLD, CATEGORIES, COLORS, EXPIRY_DAYS,
                    LOCATION_NAMES, MATCH_WEIGHTS, MAX_CLAIM_ATTEMPTS, STATUSES)
from evaluate import ablation_study, evaluate_matching
from matching import FACTORS, find_top_matches, weights_table
from utils import (add_expiry_flag, check_answer, is_valid_contact, keyword_search,
                   save_photo, validate_report)

st.set_page_config(page_title="Smart Lost & Found", page_icon="🔎", layout="wide")
ui.inject_css()

# Columns that are safe to show to everyone (NO contact details, NO answers)
PUBLIC_COLUMNS = ["id", "report_type", "item_name", "category", "color", "location",
                  "date_time", "status", "description"]
STATUS_BADGE = {"Reported": "🟡 Reported", "Matched": "🔵 Matched",
                "Claimed": "🟣 Claimed", "Returned": "🟢 Returned"}


# ---------------------------------------------------------------
# First run: create data and train the model automatically
# ---------------------------------------------------------------
def first_time_setup():
    db.create_tables()
    if db.database_is_empty():
        with st.spinner("First run: generating synthetic data and training the model..."):
            import generate_data
            generate_data.main()
            train_and_save(db.get_all_items())
    elif load_model() is None:
        with st.spinner("Training the category classifier..."):
            train_and_save(db.get_all_items())


first_time_setup()

if "weights" not in st.session_state:
    st.session_state["weights"] = dict(MATCH_WEIGHTS)
if "attempts" not in st.session_state:
    st.session_state["attempts"] = {}


def load_items():
    return add_expiry_flag(db.get_all_items())


def public_view(df):
    """Hide private columns and make the table easy to read."""
    view = df[PUBLIC_COLUMNS + (["expired"] if "expired" in df else [])].copy()
    view["report_type"] = view["report_type"].str.title()
    view["status"] = view["status"].map(STATUS_BADGE)
    view["date_time"] = view["date_time"].dt.strftime("%d %b %Y, %H:%M")
    view = view.rename(columns={"id": "ID", "report_type": "Type", "item_name": "Item",
                                "category": "Category", "color": "Colour",
                                "location": "Location", "date_time": "Date & time",
                                "status": "Status", "description": "Description",
                                "expired": "30+ days open"})
    return view


def go_to_claim(item_id):
    """Button callback: jump to the claim page with this item selected."""
    st.session_state["page"] = "🙋  Claim an Item"
    st.session_state["claim_item_id"] = int(item_id)


def card_grid(rows, columns=3):
    """Show item cards in a grid."""
    rows = list(rows)
    for start in range(0, len(rows), columns):
        cols = st.columns(columns)
        for col, row in zip(cols, rows[start:start + columns]):
            col.markdown(ui.item_card(row), unsafe_allow_html=True)


# ---------------------------------------------------------------
# Re-usable display of match suggestions
# ---------------------------------------------------------------
def show_matches(report, items_df):
    weights = st.session_state["weights"]
    matches = find_top_matches(report, items_df, weights=weights)
    other = "found" if report["report_type"] == "lost" else "lost"
    ui.section(f"🤖 Top {len(matches)} smart matches",
               f"Most similar open {other} reports, ranked by the multi-factor match score.")
    if matches.empty:
        st.info(f"No open {other} reports to compare with yet. Check back later!")
        return matches

    columns = st.columns(3)
    for i, (col, (_, m)) in enumerate(zip(columns, matches.iterrows())):
        with col:
            ui.html_block(ui.match_card(m, FACTORS, weights, best=(i == 0)))
            if m["photo_path"] and os.path.exists(m["photo_path"]):
                st.image(m["photo_path"], width="stretch")
            if m["report_type"] == "found":
                st.button("🙋 This is mine — claim it", key=f"claim_{report['id']}_{m['id']}",
                          on_click=go_to_claim, args=(m["id"],), width="stretch",
                          type="primary" if i == 0 else "secondary")
    return matches


# ---------------------------------------------------------------
# PAGE: Home
# ---------------------------------------------------------------
def page_home():
    ui.hero("Lost something on campus? Let's find it.",
            "Report lost or found items in seconds. Our matching engine compares descriptions, "
            "category, location, colour and time to suggest the most likely matches automatically.")

    items = load_items()
    k = analytics.key_numbers(items)
    ui.stat_row([
        ui.stat_card("🔴", "Lost reports", k["total_lost"], tint=("#fee2e2", "#991b1b")),
        ui.stat_card("🟢", "Found reports", k["total_found"], tint=("#d1fae5", "#065f46")),
        ui.stat_card("🤝", "Items returned", k["returned"], tint=("#ede9fe", "#5b21b6")),
        ui.stat_card("📈", "Return rate", f"{k['return_rate']:.1f}%",
                     f"avg. {k['avg_days_to_return']:.1f} days", tint=("#dbeafe", "#1e40af")),
    ])

    ui.section("How it works")
    steps = [("Report", "Describe the lost or found item, where and when."),
             ("Smart match", "We show the top 3 likely matches with a confidence %."),
             ("Verify", "The owner answers a secret question set by the finder."),
             ("Collect", "Contact details are revealed only after a correct answer.")]
    cols = st.columns(4)
    for i, (col, (title, text)) in enumerate(zip(cols, steps), start=1):
        col.markdown(f'<div class="step"><div class="step-num">{i}</div><b>{title}</b>'
                     f'<p>{text}</p></div>', unsafe_allow_html=True)

    c1, c2, _ = st.columns([1, 1, 3])
    c1.button("📝 Report lost item", type="primary", width="stretch",
              on_click=lambda: st.session_state.update(page="📝  Report Lost Item"))
    c2.button("📦 Report found item", width="stretch",
              on_click=lambda: st.session_state.update(page="📦  Report Found Item"))

    ui.section("Latest reports", "The newest lost and found reports on campus.")
    latest = items.sort_values("created_at", ascending=False).head(6)
    card_grid(r for _, r in latest.iterrows())


# ---------------------------------------------------------------
# PAGE: Report lost / found (same form, small differences)
# ---------------------------------------------------------------
def page_report(report_type):
    is_found = report_type == "found"
    if is_found:
        ui.page_header("📦 Report a found item",
                       "Thank you for helping! Fields marked * are required. "
                       "Your contact details are never shown publicly.")
    else:
        ui.page_header("📝 Report a lost item",
                       "The more detail you give, the better the matches. Fields marked * are required.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**① About the item**")
            item_name = st.text_input("Item name *", placeholder="e.g. Mobile phone, Water bottle")
            description = st.text_area(
                "Description *", height=130,
                placeholder=("Describe visible marks, e.g. 'black phone with a cracked screen and "
                             "a cartoon sticker'. Do NOT write the secret answer here."
                             if is_found else
                             "e.g. 'Black Samsung phone with a cracked screen and a blue back cover'"))

            # ---- Auto-categorisation (ML) ----
            predicted, confidence = predict_category(item_name, description)
            default_index = CATEGORIES.index(predicted) if predicted in CATEGORIES else 0
            if predicted:
                ui.html_block(
                    f'<div style="background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;'
                    f'padding:10px 14px;color:#1e3a8a;margin:4px 0 12px 0;font-size:0.92rem">'
                    f'🤖 <b>AI suggestion:</b> this looks like <b>{ui.esc(predicted)}</b> '
                    f'({confidence * 100:.0f}% sure). You can change it below.</div>')
            c1, c2 = st.columns(2)
            category = c1.selectbox("Category *", CATEGORIES, index=default_index)
            color = c2.selectbox("Colour", COLORS)
            photo = st.file_uploader("Photo (optional)", type=["jpg", "jpeg", "png"])

    with right:
        with st.container(border=True):
            st.markdown(f"**② Where & when was it {'found' if is_found else 'lost'}?**")
            location = st.selectbox("Location *", LOCATION_NAMES)
            c1, c2 = st.columns(2)
            d = c1.date_input("Date *", value=date.today(), max_value=date.today())
            t = c2.time_input("Approx. time *",
                              value=datetime.now().time().replace(second=0, microsecond=0),
                              key=f"time_{report_type}")
            kept_at = question = answer = None
            if is_found:
                kept_at = st.text_input("Where is it kept now? *",
                                        placeholder="e.g. Security desk at main gate")
        if is_found:
            with st.container(border=True):
                st.markdown("**③ Secret verification question** 🔐")
                st.caption("Only the real owner should know the answer (brand, sticker, wallpaper...).")
                question = st.text_input("Question for the owner *",
                                         placeholder="e.g. What is the brand of the phone?")
                answer = st.text_input("Answer (kept secret) *", type="password")
        with st.container(border=True):
            st.markdown(f"**{'④' if is_found else '③'} Your contact** (private)")
            reporter_name = st.text_input("Your name *")
            contact = st.text_input("Phone (10 digits) or email *")

    if st.button("Submit report  →", type="primary"):
        data = {
            "report_type": report_type, "item_name": item_name.strip(), "category": category,
            "description": description.strip(), "color": color, "location": location,
            "date_time": datetime.combine(d, t), "kept_at": kept_at,
            "reporter_name": reporter_name.strip(), "contact": contact.strip(),
            "verification_question": question, "verification_answer": answer,
        }
        errors = validate_report(data, report_type)
        if errors:
            for e in errors:
                st.error(e)
            return
        data["photo_path"] = save_photo(photo)
        data["date_time"] = data["date_time"].strftime("%Y-%m-%d %H:%M:%S")
        new_id = db.insert_item(data)
        st.session_state[f"last_{report_type}_id"] = new_id
        st.balloons()

    # Show the result of the last submitted report (stays visible after reruns)
    last_id = st.session_state.get(f"last_{report_type}_id")
    if last_id:
        report = db.get_item(last_id)
        if report:
            st.success(f"Report saved! Your report ID is **#{last_id}** — keep it for claiming.",
                       icon="✅")
            items = load_items()
            report_row = items[items["id"] == last_id].iloc[0]
            matches = show_matches(report_row, items)
            # automatic status change if the best match is very strong
            if not matches.empty and matches.iloc[0]["match_score"] >= AUTO_MATCH_THRESHOLD:
                best = matches.iloc[0]
                if report["status"] == "Reported":
                    db.update_status(last_id, "Matched")
                    if best["status"] == "Reported":
                        db.update_status(best["id"], "Matched")
                    st.info(f"Best match is above {AUTO_MATCH_THRESHOLD * 100:.0f}% — "
                            "status changed to Matched.", icon="🔵")


# ---------------------------------------------------------------
# PAGE: Browse and search
# ---------------------------------------------------------------
def page_browse():
    ui.page_header("🔍 Browse & search", "Spelling mistakes are fine — try 'walet' or 'bottel'.")
    items = load_items()

    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 1, 2])
        keyword = c1.text_input("Search", placeholder="🔎  Search items, colours, places...",
                                label_visibility="collapsed")
        report_type = c2.selectbox("Type", ["All", "Lost", "Found"], label_visibility="collapsed")
        status = c3.multiselect("Status", STATUSES, default=["Reported", "Matched"],
                                label_visibility="collapsed", placeholder="Any status")
        c4, c5, c6 = st.columns(3)
        categories = c4.multiselect("Category", CATEGORIES, placeholder="All categories")
        locations = c5.multiselect("Location", LOCATION_NAMES, placeholder="All locations")
        min_date = items["date_time"].min().date() if not items.empty else date.today()
        date_range = c6.date_input("Date range", value=(min_date, date.today()))

    df = items
    if report_type != "All":
        df = df[df["report_type"] == report_type.lower()]
    if status:
        df = df[df["status"].isin(status)]
    if categories:
        df = df[df["category"].isin(categories)]
    if locations:
        df = df[df["location"].isin(locations)]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        df = df[(df["date_time"].dt.date >= start) & (df["date_time"].dt.date <= end)]
    df = keyword_search(df, keyword) if keyword else df.sort_values("date_time", ascending=False)

    c1, c2 = st.columns([3, 1])
    c1.markdown(f"**{len(df)}** reports found")
    view = c2.segmented_control("View", ["Cards", "Table"], default="Cards",
                                label_visibility="collapsed")
    if view == "Table":
        st.dataframe(public_view(df), hide_index=True, width="stretch", height=420)
    else:
        limit = st.session_state.get("browse_limit", 9)
        card_grid(r for _, r in df.head(limit).iterrows())
        if len(df) > limit and st.button(f"Show more ({len(df) - limit} left)"):
            st.session_state["browse_limit"] = limit + 9
            st.rerun()

    if df.empty:
        return
    ui.section("Report details & smart matches", "Pick a report to see the details and its best matches.")
    options = {f"#{r.id} · {r.report_type.title()} · {r.item_name} · {r.location}": r.id
               for r in df.itertuples()}
    chosen = st.selectbox("Choose a report", list(options.keys()), label_visibility="collapsed")
    row = df[df["id"] == options[chosen]].iloc[0]

    c1, c2 = st.columns([2, 1])
    with c1:
        ui.html_block(ui.item_card(row))
        if row["expired"]:
            st.warning(f"This item has been unclaimed for more than {EXPIRY_DAYS} days.", icon="⏰")
    with c2:
        if row["photo_path"] and os.path.exists(row["photo_path"]):
            st.image(row["photo_path"], width="stretch")
        if row["report_type"] == "found" and row["status"] in ("Reported", "Matched"):
            st.button("🙋 This is mine — claim it", key="browse_claim", type="primary",
                      on_click=go_to_claim, args=(row["id"],), width="stretch")
    show_matches(row, items)


# ---------------------------------------------------------------
# PAGE: Claim and verify
# ---------------------------------------------------------------
def page_claim():
    ui.page_header("🙋 Claim an item",
                   "Answer the finder's secret question. If it is correct, you will see the finder's "
                   "contact and where the item is kept.")

    items = load_items()
    open_found = items[(items["report_type"] == "found") &
                       (items["status"].isin(["Reported", "Matched"]))]
    open_found = open_found.sort_values("date_time", ascending=False)
    if open_found.empty:
        st.info("There are no unclaimed found items right now.")
        return

    labels = {f"#{r.id} · {r.item_name} · {r.color} · {r.location} · {r.date_time:%d %b}": r.id
              for r in open_found.itertuples()}
    ids = list(labels.values())
    pre = st.session_state.get("claim_item_id")
    index = ids.index(pre) if pre in ids else 0
    chosen = st.selectbox("Select the found item", list(labels.keys()), index=index)
    item_id = labels[chosen]
    item_row = open_found[open_found["id"] == item_id].iloc[0]
    item = db.get_item(item_id)

    left, right = st.columns([1, 1], gap="large")
    with left:
        ui.html_block(ui.item_card(item_row))
        if item["photo_path"] and os.path.exists(item["photo_path"]):
            st.image(item["photo_path"], width="stretch")
        ui.html_block(f'<div class="question">🔐 Verification question<br>'
                      f'<span style="font-size:1.1rem">{ui.esc(item["verification_question"])}</span></div>')

    with right:
        attempts = st.session_state["attempts"].get(item_id, 0)
        if attempts >= MAX_CLAIM_ATTEMPTS:
            st.error("Too many wrong answers for this item. Please visit the security desk.")
            return
        with st.container(border=True):
            st.markdown("**Your details**")
            name = st.text_input("Your name *")
            contact = st.text_input("Your phone or email *")
            lost_id = st.number_input("Your lost report ID (optional)", min_value=0, step=1, value=0)
            answer = st.text_input("Your answer *")
            st.caption(f"Attempts left: {MAX_CLAIM_ATTEMPTS - attempts} of {MAX_CLAIM_ATTEMPTS}")
            submitted = st.button("Verify & claim", type="primary", width="stretch")

        if submitted:
            if len(name.strip()) < 2 or not is_valid_contact(contact) or not answer.strip():
                st.error("Please enter your name, a valid phone/email and an answer.")
                return
            lost = db.get_item(lost_id) if lost_id else None
            lost_item_id = lost["id"] if lost and lost["report_type"] == "lost" else None
            correct = check_answer(answer, item["verification_answer"] or "")
            db.insert_claim(item_id, name.strip(), contact.strip(), answer.strip(), correct,
                            lost_item_id)
            if correct:
                db.update_status(item_id, "Claimed")
                if lost_item_id:
                    db.update_status(lost_item_id, "Claimed")
                st.session_state["revealed"] = item_id
            else:
                st.session_state["attempts"][item_id] = attempts + 1
                left_tries = MAX_CLAIM_ATTEMPTS - attempts - 1
                st.error(f"Wrong answer. {left_tries} attempt(s) left.", icon="❌")

    # contact is revealed ONLY after a correct answer
    revealed = st.session_state.get("revealed")
    if revealed:
        finder = db.get_item(revealed)
        ui.html_block(
            f'<div class="reveal"><h4>✅ Verified! Here is how to collect your item</h4>'
            f'👤 <b>Finder:</b> {ui.esc(finder["reporter_name"])}<br>'
            f'📞 <b>Contact:</b> {ui.esc(finder["contact"])}<br>'
            f'📦 <b>Item kept at:</b> {ui.esc(finder["kept_at"])}<br><br>'
            f'The status is now <b>Claimed</b>. The security desk will mark it Returned after handover.'
            f'</div>')


# ---------------------------------------------------------------
# PAGE: Admin dashboard
# ---------------------------------------------------------------
@st.cache_data(show_spinner="Evaluating the matching model...")
def cached_ablation(items_df, weights_tuple):
    return ablation_study(items_df, dict(weights_tuple))


@st.cache_data(show_spinner="Evaluating the classifier...")
def cached_classifier(items_df):
    results, best, n_train, n_test = train_and_evaluate(items_df)
    for r in results.values():
        r.pop("model")      # the model object is not needed for the report
    return results, best, n_train, n_test


def chart_with_table(fig, table):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with st.expander("Show data table"):
        st.dataframe(table, width="stretch")


def hotspot_ranking(table, top_n=7):
    """HTML list of the top hotspots with a bar, share and details."""
    rows = []
    top = table["Lost items"].max() if not table.empty else 1
    for i, (_, r) in enumerate(table.head(top_n).iterrows(), start=1):
        first = i == 1
        num_style = "background:#ffedd5;color:#9a3412" if first else "background:#dbeafe;color:#1e40af"
        fill = "#f97316" if first else "#2563eb"
        rows.append(
            f'<div class="rank-row"><div class="rank-num" style="{num_style}">{i}</div>'
            f'<div class="rank-body"><div class="rank-name">{ui.esc(r["Location"])}</div>'
            f'<div class="rank-tags">⏰ {ui.esc(r["Peak time"])} &nbsp;·&nbsp; '
            f'{ui.CATEGORY_ICONS.get(r["Top category"], "📦")} {ui.esc(r["Top category"])}</div>'
            f'<div class="rank-bar"><div class="rank-fill" style="width:{r["Lost items"] / top * 100:.0f}%;'
            f'background:{fill}"></div></div></div>'
            f'<div class="rank-count"><b>{r["Lost items"]}</b>'
            f'<span>{r["Share (%)"]:.0f}% of losses</span></div></div>')
    return (f'<div class="card"><div class="item-title" style="margin-bottom:6px">🔥 Top hotspots</div>'
            f'{"".join(rows)}</div>')


def admin_items(items):
    ui.section("All reports", "Admins can see contact details. Secret answers stay hidden.")
    show = items.copy()
    show["date_time"] = show["date_time"].dt.strftime("%Y-%m-%d %H:%M")
    show["status"] = show["status"].map(STATUS_BADGE)
    st.dataframe(show.drop(columns=["verification_answer", "photo_path"]),
                 hide_index=True, width="stretch", height=360)

    with st.container(border=True):
        st.markdown("**Update an item**")
        c1, c2, c3, c4 = st.columns([1, 1, 1, 1], vertical_alignment="bottom")
        item_id = c1.number_input("Item ID", min_value=1, step=1)
        new_status = c2.selectbox("New status", STATUSES)
        if c3.button("Update status", type="primary", width="stretch"):
            if db.get_item(item_id):
                db.update_status(item_id, new_status)
                st.success(f"Item #{item_id} is now {new_status}.")
                st.rerun()
            else:
                st.error("No item with that ID.")
        if c4.button("🗑️ Delete item", width="stretch"):
            db.delete_item(item_id)
            st.warning(f"Item #{item_id} deleted.")
            st.rerun()

    with st.expander("⚙️ Data & model tools"):
        if st.button("Retrain category classifier on current data"):
            _, best = train_and_save(db.get_all_items())
            st.success(f"Retrained. Best model: {best}")
        if st.button("Regenerate synthetic dataset (deletes all data!)"):
            import generate_data
            generate_data.main()
            train_and_save(db.get_all_items())
            st.cache_data.clear()
            st.success("New synthetic data generated.")
            st.rerun()


def admin_claims(items):
    claims = db.get_claims()
    ui.section("Claim requests", "Verified claims wait here until the item is handed over.")
    if claims.empty:
        st.info("No claims yet.")
        return
    names = items.set_index("id")["item_name"]
    claims["item"] = claims["found_item_id"].map(names)
    claims["answer"] = claims["is_correct"].map({1: "✅ Correct", 0: "❌ Wrong"})
    pending = claims[(claims["admin_status"] == "Pending") & (claims["is_correct"] == 1)]
    ui.stat_row([
        ui.stat_card("⏳", "Pending handover", len(pending), tint=("#fef3c7", "#92400e")),
        ui.stat_card("✅", "Correct answers", int(claims["is_correct"].sum()),
                     tint=("#dcfce7", "#166534")),
        ui.stat_card("❌", "Wrong answers", int((claims["is_correct"] == 0).sum()),
                     tint=("#fee2e2", "#991b1b")),
    ])
    st.write("")
    st.dataframe(claims[["id", "found_item_id", "item", "lost_item_id", "claimant_name",
                         "claimant_contact", "answer_given", "answer", "claimed_at",
                         "admin_status"]], hide_index=True, width="stretch", height=300)

    if pending.empty:
        st.info("No pending verified claims.")
        return
    with st.container(border=True):
        st.markdown("**Process a pending claim**")
        options = {f"Claim #{r.id} · {r.item} · by {r.claimant_name}": r for r in pending.itertuples()}
        chosen = options[st.selectbox("Pending verified claim", list(options.keys()))]
        c1, c2, _ = st.columns([1, 1, 1])
        if c1.button("✅ Handed over — mark Returned", type="primary", width="stretch"):
            db.update_claim_status(chosen.id, "Returned")
            db.update_status(chosen.found_item_id, "Returned")
            if pd.notna(chosen.lost_item_id):
                db.update_status(int(chosen.lost_item_id), "Returned")
            st.success("Marked as Returned.")
            st.rerun()
        if c2.button("❌ Reject claim", width="stretch"):
            db.update_claim_status(chosen.id, "Rejected")
            db.update_status(chosen.found_item_id, "Reported")
            if pd.notna(chosen.lost_item_id):
                db.update_status(int(chosen.lost_item_id), "Reported")
            st.warning("Claim rejected — item is open again.")
            st.rerun()


def admin_analytics(items):
    k = analytics.key_numbers(items)
    ui.stat_row([
        ui.stat_card("🔴", "Lost reports", k["total_lost"], tint=("#fee2e2", "#991b1b")),
        ui.stat_card("🟢", "Found reports", k["total_found"], tint=("#d1fae5", "#065f46")),
        ui.stat_card("📈", "Return rate", f"{k['return_rate']:.1f}%", tint=("#dbeafe", "#1e40af")),
        ui.stat_card("⏱️", "Avg. days to return", f"{k['avg_days_to_return']:.1f}",
                     tint=("#ffedd5", "#9a3412")),
        ui.stat_card("📂", "Open items", k["open_items"], tint=("#ede9fe", "#5b21b6")),
    ])

    ui.section("💡 Key insights", "Generated automatically from the data with pandas.")
    colors = ["#f97316", "#2563eb", "#8b5cf6", "#0d9488", "#16a34a"]
    cols = st.columns(5)
    for col, (icon, title, value, detail), color in zip(cols, analytics.insights(items), colors):
        col.markdown(ui.insight_card(icon, title, value, detail, color), unsafe_allow_html=True)

    ui.section("📍 Hotspot analysis", "Where on campus are items lost the most? Darker = more losses.")
    table = analytics.hotspot_table(items)
    st.plotly_chart(analytics.campus_map(items), width="stretch", config={"displayModeBar": False})
    c1, c2 = st.columns([2, 3], gap="medium")
    with c1:
        ui.html_block(hotspot_ranking(table))
        with st.expander("Show hotspot table"):
            st.dataframe(table, hide_index=True, width="stretch")
    with c2:
        chart_with_table(*analytics.hotspot_heatmap(items))

    ui.section("⏰ When are items lost?", "The orange bar is the peak.")
    c1, c2 = st.columns([3, 2])
    with c1:
        chart_with_table(*analytics.peak_hours(items))
    with c2:
        chart_with_table(*analytics.day_of_week(items))

    ui.section("🎒 What is lost?")
    c1, c2 = st.columns([2, 3])
    with c1:
        chart_with_table(*analytics.category_counts(items))
    with c2:
        chart_with_table(*analytics.category_per_month(items))

    ui.section("🤝 Getting items back")
    c1, c2 = st.columns(2)
    with c1:
        chart_with_table(*analytics.return_rate_by_category(items))
    with c2:
        chart_with_table(*analytics.time_to_return(items))
    chart_with_table(*analytics.status_funnel(items))


def admin_evaluation(items):
    ui.section("1️⃣ Smart matching accuracy",
               "Uses the synthetic true pairs: for each lost item we rank all found items "
               "and check where the true partner lands.")
    weights = st.session_state["weights"]
    ablation = cached_ablation(items, tuple(sorted(weights.items())))
    ours, baseline = ablation.iloc[0], ablation.iloc[1]
    ui.stat_row([
        ui.stat_card("🥇", "Top-1 accuracy", f"{ours['Top-1'] * 100:.1f}%",
                     f"{(ours['Top-1'] - baseline['Top-1']) * 100:+.1f} pts vs text only",
                     tint=("#dcfce7", "#166534")),
        ui.stat_card("🥉", "Top-3 accuracy", f"{ours['Top-3'] * 100:.1f}%",
                     f"{(ours['Top-3'] - baseline['Top-3']) * 100:+.1f} pts vs text only",
                     tint=("#dcfce7", "#166534")),
        ui.stat_card("📝", "Text-only Top-1", f"{baseline['Top-1'] * 100:.1f}%", "baseline",
                     tint=("#f1f5f9", "#334155")),
        ui.stat_card("📝", "Text-only Top-3", f"{baseline['Top-3'] * 100:.1f}%", "baseline",
                     tint=("#f1f5f9", "#334155")),
    ])
    st.write("")

    fig = go.Figure()
    for metric, color in (("Top-1", "#2563eb"), ("Top-3", "#f97316")):
        fig.add_trace(go.Bar(y=ablation["Setting"], x=ablation[metric] * 100, name=metric,
                             orientation="h", marker=dict(color=color, cornerradius=3),
                             hovertemplate="%{y}<br>" + metric + ": %{x:.1f}%<extra></extra>"))
    analytics.style(fig, 430, "Ablation study: accuracy (%) when each factor is removed")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, showlegend=True,
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
                      yaxis=dict(autorange="reversed", gridcolor="rgba(0,0,0,0)"),
                      xaxis=dict(range=[0, 100], showgrid=True, gridcolor=analytics.GRID))
    chart_with_table(fig, ablation)
    st.caption("If accuracy drops when a factor is removed, that factor is useful.")
    st.dataframe(weights_table(weights), hide_index=True, width="stretch")

    ui.section("2️⃣ Auto-categorisation classifier")
    results, best, n_train, n_test = cached_classifier(items)
    st.write(f"Train set: **{n_train}** reports · Test set: **{n_test}** reports (80/20 split)")
    rows = []
    for name, r in results.items():
        macro = r["report"]["macro avg"]
        rows.append({"Model": name, "Accuracy": round(r["accuracy"], 3),
                     "Precision (macro)": round(macro["precision"], 3),
                     "Recall (macro)": round(macro["recall"], 3),
                     "F1 (macro)": round(macro["f1-score"], 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.success(f"Best model: **{best}** (used in the report forms)", icon="🏆")

    c1, c2 = st.columns([3, 2])
    with c1:
        cm = results[best]["confusion"]
        top = cm.values.max() or 1
        fig = go.Figure(go.Heatmap(z=cm.values, x=list(cm.columns), y=list(cm.index),
                                   colorscale=analytics.HEAT_SCALE, xgap=2, ygap=2, showscale=False,
                                   hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{z}<extra></extra>"))
        for i in range(len(cm.index)):
            for j in range(len(cm.columns)):
                v = int(cm.values[i][j])
                if v:
                    fig.add_annotation(x=j, y=i, text=str(v), showarrow=False,
                                       font=dict(color="#ffffff" if v / top > 0.5 else analytics.INK))
        analytics.style(fig, 540, f"Confusion matrix — {best}")
        fig.update_yaxes(autorange="reversed", title="True", gridcolor="rgba(0,0,0,0)")
        fig.update_xaxes(title="Predicted", tickangle=-35)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with c2:
        report = pd.DataFrame(results[best]["report"]).T.round(2)
        st.markdown("**Per-category precision / recall**")
        st.dataframe(report, width="stretch", height=500)


def admin_tuning(items):
    ui.section("⚖️ Tune the match score weights",
               "Move the sliders and press Evaluate. Weights are normalised to add up to 1.")
    current = st.session_state["weights"]
    new = {}
    with st.container(border=True):
        cols = st.columns(5)
        for col, f in zip(cols, FACTORS):
            new[f] = col.slider(f.title(), 0.0, 1.0, float(current[f]), 0.05)
        total = sum(new.values()) or 1
        st.caption("Normalised: " + " · ".join(f"{f} = {new[f] / total:.2f}" for f in FACTORS))

    c1, c2, c3, _ = st.columns([1, 1, 1, 1])
    if c1.button("Evaluate these weights", type="primary", width="stretch"):
        test = evaluate_matching(items, new)
        default = evaluate_matching(items, MATCH_WEIGHTS)
        ui.stat_row([
            ui.stat_card("🥇", "Top-1 accuracy", f"{test['top1'] * 100:.1f}%",
                         f"{(test['top1'] - default['top1']) * 100:+.1f} pts vs default"),
            ui.stat_card("🥉", "Top-3 accuracy", f"{test['top3'] * 100:.1f}%",
                         f"{(test['top3'] - default['top3']) * 100:+.1f} pts vs default"),
        ])
    if c2.button("Use these weights in the app", width="stretch"):
        st.session_state["weights"] = new
        st.success("Weights applied for this session. To make them permanent, "
                   "edit MATCH_WEIGHTS in config.py.")
    if c3.button("Reset to default", width="stretch"):
        st.session_state["weights"] = dict(MATCH_WEIGHTS)
        st.rerun()


def admin_expired(items):
    expired = items[items["expired"]].sort_values("days_open", ascending=False)
    ui.section(f"⏰ Unclaimed for more than {EXPIRY_DAYS} days",
               f"{len(expired)} items flagged. Found items can be sent to the college store or "
               "donated; lost reports can be closed.")
    view = public_view(expired)
    view.insert(1, "Days open", expired["days_open"].values)
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button("⬇️ Download as CSV", view.to_csv(index=False), "expired_items.csv")


def page_admin():
    if not st.session_state.get("admin"):
        ui.page_header("🔐 Admin / Security desk", "Log in to manage items, claims and analytics.")
        _, mid, _ = st.columns([1, 1.2, 1])
        with mid:
            with st.container(border=True):
                password = st.text_input("Admin password", type="password")
                if st.button("Log in", type="primary", width="stretch"):
                    if password == ADMIN_PASSWORD:
                        st.session_state["admin"] = True
                        st.rerun()
                    else:
                        st.error("Wrong password.")
                st.caption("Demo password: admin123")
        return

    ui.page_header("🔐 Admin dashboard", "Manage reports, verify claims and explore the analytics.")
    if st.sidebar.button("Log out"):
        st.session_state["admin"] = False
        st.rerun()

    items = load_items()
    tabs = st.tabs(["📊 Analytics", "📋 Items", "✅ Claims", "🧪 Model evaluation",
                    "⚖️ Tune weights", "⏰ Expired"])
    with tabs[0]:
        admin_analytics(items)
    with tabs[1]:
        admin_items(items)
    with tabs[2]:
        admin_claims(items)
    with tabs[3]:
        admin_evaluation(items)
    with tabs[4]:
        admin_tuning(items)
    with tabs[5]:
        admin_expired(items)


# ---------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------
PAGES = {
    "🏠  Home": page_home,
    "📝  Report Lost Item": lambda: page_report("lost"),
    "📦  Report Found Item": lambda: page_report("found"),
    "🔍  Browse & Search": page_browse,
    "🙋  Claim an Item": page_claim,
    "🔐  Admin Dashboard": page_admin,
}
if st.session_state.get("page") not in PAGES:
    st.session_state["page"] = "🏠  Home"
ui.sidebar_brand()
st.sidebar.radio("Menu", list(PAGES.keys()), key="page", label_visibility="collapsed")
st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.sidebar.caption("Data Science mini project\n\nStreamlit · SQLite · scikit-learn")
PAGES[st.session_state["page"]]()
