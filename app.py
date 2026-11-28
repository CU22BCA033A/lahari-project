"""
app.py
------
Smart Lost & Found Portal - Streamlit web app.

Run:  streamlit run app.py
"""

import os
from datetime import date, datetime

import pandas as pd
import plotly.express as px
import streamlit as st

import analytics
import database as db
from classifier import load_model, predict_category, train_and_evaluate, train_and_save
from config import (ADMIN_PASSWORD, AUTO_MATCH_THRESHOLD, CATEGORIES, CHART_BLUE,
                    CHART_ORANGE, CHART_SEQUENTIAL, COLORS, EXPIRY_DAYS, LOCATION_NAMES,
                    MATCH_WEIGHTS, MAX_CLAIM_ATTEMPTS, STATUSES)
from evaluate import ablation_study, evaluate_matching
from matching import FACTORS, find_top_matches, weights_table
from utils import (add_expiry_flag, check_answer, is_valid_contact, keyword_search,
                   save_photo, validate_report)

st.set_page_config(page_title="Smart Lost & Found", page_icon="🔎", layout="wide")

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
                                "expired": "Expired (30+ days)"})
    return view


def go_to_claim(item_id):
    """Button callback: jump to the claim page with this item selected."""
    st.session_state["page"] = "🙋 Claim an Item"
    st.session_state["claim_item_id"] = int(item_id)


# ---------------------------------------------------------------
# Re-usable display of match suggestions
# ---------------------------------------------------------------
def show_matches(report, items_df):
    matches = find_top_matches(report, items_df, weights=st.session_state["weights"])
    other = "found" if report["report_type"] == "lost" else "lost"
    st.subheader(f"🤖 Top {len(matches)} smart match suggestions ({other} items)")
    if matches.empty:
        st.info(f"No open {other} reports to compare with yet. Check back later!")
        return matches

    columns = st.columns(len(matches))
    for col, (_, m) in zip(columns, matches.iterrows()):
        with col:
            with st.container(border=True):
                confidence = m["match_score"] * 100
                st.markdown(f"### {confidence:.0f}% match")
                st.progress(min(m["match_score"], 1.0))
                st.markdown(f"**#{m['id']} · {m['item_name']}**  \n"
                            f"{m['category']} · {m['color']}  \n"
                            f"📍 {m['location']}  \n"
                            f"🕒 {m['date_time']:%d %b %Y, %H:%M}  \n"
                            f"{STATUS_BADGE[m['status']]}")
                st.caption(m["description"])
                if m["photo_path"] and os.path.exists(m["photo_path"]):
                    st.image(m["photo_path"], width=160)
                breakdown = pd.DataFrame({
                    "Factor": FACTORS,
                    "Score": [round(m[f], 2) for f in FACTORS],
                    "Weight": [st.session_state["weights"][f] for f in FACTORS],
                })
                with st.expander("Why this match?"):
                    st.dataframe(breakdown, hide_index=True, width="stretch")
                if m["report_type"] == "found":
                    st.button("🙋 This is mine - claim it", key=f"claim_{report['id']}_{m['id']}",
                              on_click=go_to_claim, args=(m["id"],))
    return matches


# ---------------------------------------------------------------
# PAGE: Home
# ---------------------------------------------------------------
def page_home():
    st.title("🔎 Smart Lost & Found Portal")
    st.write("Lost something on campus? Found something? Report it here. "
             "Our system **automatically matches** lost items with found items using "
             "data science (TF-IDF text similarity + a multi-factor score).")

    items = load_items()
    k = analytics.key_numbers(items)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lost reports", k["total_lost"])
    c2.metric("Found reports", k["total_found"])
    c3.metric("Items returned", k["returned"])
    c4.metric("Return rate", f"{k['return_rate']:.1f}%")

    st.subheader("How it works")
    s1, s2, s3, s4 = st.columns(4)
    s1.info("**1. Report**\n\nReport a lost or found item with a description.")
    s2.info("**2. Smart match**\n\nThe system shows the top 3 likely matches with a confidence %.")
    s3.info("**3. Verify**\n\nThe owner answers a secret question set by the finder.")
    s4.info("**4. Collect**\n\nContact details are shown only after the right answer.")

    st.subheader("Latest reports")
    latest = items.sort_values("created_at", ascending=False).head(8)
    st.dataframe(public_view(latest), hide_index=True, width="stretch")


# ---------------------------------------------------------------
# PAGE: Report lost / found (same form, small differences)
# ---------------------------------------------------------------
def page_report(report_type):
    is_found = report_type == "found"
    st.title("📦 Report a Found Item" if is_found else "📝 Report a Lost Item")
    st.caption("Fields marked * are required. Your contact details are NEVER shown publicly.")

    col1, col2 = st.columns(2)
    with col1:
        item_name = st.text_input("Item name *", placeholder="e.g. Mobile phone, Water bottle")
        description = st.text_area(
            "Description *", height=120,
            placeholder=("Describe visible marks, e.g. 'black phone with a cracked screen and "
                         "a cartoon sticker'. Do NOT write the secret answer here."
                         if is_found else
                         "e.g. 'Black Samsung phone with a cracked screen and a blue back cover'"))

        # ---- Auto-categorisation (ML) ----
        predicted, confidence = predict_category(item_name, description)
        default_index = CATEGORIES.index(predicted) if predicted in CATEGORIES else 0
        if predicted:
            st.success(f"🤖 Suggested category: **{predicted}** ({confidence * 100:.0f}% sure) "
                       "- you can change it below.")
        category = st.selectbox("Category *", CATEGORIES, index=default_index)
        color = st.selectbox("Colour", COLORS)
        location = st.selectbox(f"Where was it {'found' if is_found else 'lost'}? *", LOCATION_NAMES)

    with col2:
        d = st.date_input("Date *", value=date.today(), max_value=date.today())
        t = st.time_input("Approximate time *", value=datetime.now().time().replace(second=0, microsecond=0),
                          key=f"time_{report_type}")
        photo = st.file_uploader("Photo (optional)", type=["jpg", "jpeg", "png"])
        kept_at = question = answer = None
        if is_found:
            kept_at = st.text_input("Where is the item kept now? *",
                                    placeholder="e.g. Security desk at main gate")
            question = st.text_input("Verification question for the owner *",
                                     placeholder="e.g. What is the brand of the phone?")
            answer = st.text_input("Answer to your question (kept secret) *", type="password")
        reporter_name = st.text_input("Your name *")
        contact = st.text_input("Phone (10 digits) or email *")

    if st.button("Submit report", type="primary"):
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
            st.success(f"✅ Report saved! Your report ID is **#{last_id}** - keep it for claiming.")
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
                    st.info(f"Best match is above {AUTO_MATCH_THRESHOLD * 100:.0f}% - "
                            "status changed to 🔵 Matched.")


# ---------------------------------------------------------------
# PAGE: Browse and search
# ---------------------------------------------------------------
def page_browse():
    st.title("🔍 Browse & Search")
    items = load_items()

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        keyword = c1.text_input("Search (spelling mistakes are OK, e.g. 'walet', 'bottel')")
        report_type = c2.selectbox("Type", ["All", "Lost", "Found"])
        status = c3.multiselect("Status", STATUSES, default=["Reported", "Matched"])
        c4, c5, c6 = st.columns(3)
        categories = c4.multiselect("Category", CATEGORIES)
        locations = c5.multiselect("Location", LOCATION_NAMES)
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

    st.write(f"**{len(df)} reports found**")
    st.dataframe(public_view(df), hide_index=True, width="stretch", height=380)

    st.subheader("View a report and its smart matches")
    if df.empty:
        return
    options = {f"#{r.id} · {r.report_type.title()} · {r.item_name} · {r.location}": r.id
               for r in df.itertuples()}
    chosen = st.selectbox("Choose a report", list(options.keys()))
    row = df[df["id"] == options[chosen]].iloc[0]

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(f"### {row['item_name']} ({row['report_type'].title()})")
        st.write(row["description"])
        st.markdown(f"**Category:** {row['category']} · **Colour:** {row['color']} · "
                    f"**Location:** {row['location']} · "
                    f"**When:** {row['date_time']:%d %b %Y, %H:%M} · "
                    f"**Status:** {STATUS_BADGE[row['status']]}")
        if row["expired"]:
            st.warning(f"⚠️ This item has been unclaimed for more than {EXPIRY_DAYS} days.")
    with c2:
        if row["photo_path"] and os.path.exists(row["photo_path"]):
            st.image(row["photo_path"], width=220)
        if row["report_type"] == "found" and row["status"] in ("Reported", "Matched"):
            st.button("🙋 This is mine - claim it", key="browse_claim",
                      on_click=go_to_claim, args=(row["id"],))
    show_matches(row, items)


# ---------------------------------------------------------------
# PAGE: Claim and verify
# ---------------------------------------------------------------
def page_claim():
    st.title("🙋 Claim an Item")
    st.write("Answer the finder's secret question. If your answer is correct, the finder's "
             "contact details and the place where the item is kept will be shown.")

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
    item = db.get_item(item_id)

    with st.container(border=True):
        st.markdown(f"**{item['item_name']}** · {item['category']} · {item['color']} · "
                    f"📍 {item['location']}")
        st.caption(item["description"])
        if item["photo_path"] and os.path.exists(item["photo_path"]):
            st.image(item["photo_path"], width=200)
        st.markdown(f"#### 🔐 Verification question: *{item['verification_question']}*")

    attempts = st.session_state["attempts"].get(item_id, 0)
    if attempts >= MAX_CLAIM_ATTEMPTS:
        st.error("Too many wrong answers for this item. Please visit the security desk.")
        return

    c1, c2 = st.columns(2)
    name = c1.text_input("Your name *")
    contact = c2.text_input("Your phone or email *")
    lost_id = c1.number_input("Your lost report ID (optional)", min_value=0, step=1, value=0)
    answer = c2.text_input("Your answer *")

    if st.button("Submit claim", type="primary"):
        if len(name.strip()) < 2 or not is_valid_contact(contact) or not answer.strip():
            st.error("Please enter your name, a valid phone/email and an answer.")
            return
        lost = db.get_item(lost_id) if lost_id else None
        lost_item_id = lost["id"] if lost and lost["report_type"] == "lost" else None
        correct = check_answer(answer, item["verification_answer"] or "")
        db.insert_claim(item_id, name.strip(), contact.strip(), answer.strip(), correct, lost_item_id)

        if correct:
            db.update_status(item_id, "Claimed")
            if lost_item_id:
                db.update_status(lost_item_id, "Claimed")
            st.session_state["revealed"] = item_id
        else:
            st.session_state["attempts"][item_id] = attempts + 1
            left = MAX_CLAIM_ATTEMPTS - attempts - 1
            st.error(f"❌ Wrong answer. {left} attempt(s) left.")

    # contact is revealed ONLY after a correct answer
    revealed = st.session_state.get("revealed")
    if revealed:
        finder = db.get_item(revealed)
        st.success("✅ Verified! Here are the details to collect your item:")
        st.markdown(f"- **Finder:** {finder['reporter_name']}\n"
                    f"- **Contact:** {finder['contact']}\n"
                    f"- **Item kept at:** {finder['kept_at']}\n\n"
                    "The status is now 🟣 Claimed. The admin will mark it Returned after handover.")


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
    st.plotly_chart(fig, width="stretch")
    with st.expander("Show data table"):
        st.dataframe(table, width="stretch")


def admin_items(items):
    st.subheader("All reports (admin can see contact details)")
    show = items.copy()
    show["date_time"] = show["date_time"].dt.strftime("%Y-%m-%d %H:%M")
    st.dataframe(show.drop(columns=["verification_answer", "photo_path"]),
                 hide_index=True, width="stretch", height=350)

    c1, c2, c3 = st.columns(3)
    item_id = c1.number_input("Item ID", min_value=1, step=1)
    new_status = c2.selectbox("New status", STATUSES)
    c3.write("")
    c3.write("")
    if c3.button("Update status"):
        if db.get_item(item_id):
            db.update_status(item_id, new_status)
            st.success(f"Item #{item_id} is now {new_status}.")
            st.rerun()
        else:
            st.error("No item with that ID.")
    if st.button("🗑️ Delete this item"):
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
    st.subheader("Claim requests")
    claims = db.get_claims()
    if claims.empty:
        st.info("No claims yet.")
        return
    names = items.set_index("id")["item_name"]
    claims["item"] = claims["found_item_id"].map(names)
    claims["answer"] = claims["is_correct"].map({1: "✅ Correct", 0: "❌ Wrong"})
    st.dataframe(claims[["id", "found_item_id", "item", "lost_item_id", "claimant_name",
                         "claimant_contact", "answer_given", "answer", "claimed_at",
                         "admin_status"]], hide_index=True, width="stretch", height=300)

    pending = claims[(claims["admin_status"] == "Pending") & (claims["is_correct"] == 1)]
    if pending.empty:
        st.info("No pending verified claims.")
        return
    options = {f"Claim #{r.id} · {r.item} · by {r.claimant_name}": r for r in pending.itertuples()}
    chosen = options[st.selectbox("Pending verified claim", list(options.keys()))]
    c1, c2 = st.columns(2)
    if c1.button("✅ Item handed over - mark Returned", type="primary"):
        db.update_claim_status(chosen.id, "Returned")
        db.update_status(chosen.found_item_id, "Returned")
        if pd.notna(chosen.lost_item_id):
            db.update_status(int(chosen.lost_item_id), "Returned")
        st.success("Marked as Returned.")
        st.rerun()
    if c2.button("❌ Reject claim"):
        db.update_claim_status(chosen.id, "Rejected")
        db.update_status(chosen.found_item_id, "Reported")
        if pd.notna(chosen.lost_item_id):
            db.update_status(int(chosen.lost_item_id), "Reported")
        st.warning("Claim rejected - item is open again.")
        st.rerun()


def admin_analytics(items):
    k = analytics.key_numbers(items)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Lost reports", k["total_lost"])
    c2.metric("Found reports", k["total_found"])
    c3.metric("Return rate", f"{k['return_rate']:.1f}%")
    c4.metric("Avg. days to return", f"{k['avg_days_to_return']:.1f}")
    c5.metric("Open items", k["open_items"])

    st.subheader("💡 Key insights")
    for line in analytics.text_insights(items):
        st.markdown(f"- {line}")

    st.subheader("📍 Hotspot analysis")
    st.plotly_chart(analytics.campus_map(items), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        chart_with_table(*analytics.losses_by_location(items))
    with c2:
        chart_with_table(*analytics.hotspot_heatmap(items))
    chart_with_table(*analytics.day_hour_heatmap(items))

    st.subheader("📈 Insights")
    c1, c2 = st.columns(2)
    with c1:
        chart_with_table(*analytics.peak_hours(items))
    with c2:
        chart_with_table(*analytics.category_counts(items))
    chart_with_table(*analytics.category_per_month(items))
    c1, c2 = st.columns(2)
    with c1:
        chart_with_table(*analytics.return_rate_by_category(items))
    with c2:
        fig, table = analytics.time_to_return(items)
        st.plotly_chart(fig, width="stretch")
        with st.expander("Average days to return by category"):
            st.dataframe(table, hide_index=True, width="stretch")
    chart_with_table(*analytics.status_funnel(items))


def admin_evaluation(items):
    st.subheader("1️⃣ Smart matching accuracy")
    st.write("We use the synthetic **true pairs** (same object reported as lost AND found). "
             "For each lost item we rank all found items and check where the true partner lands.")
    weights = st.session_state["weights"]
    ablation = cached_ablation(items, tuple(sorted(weights.items())))
    ours, baseline = ablation.iloc[0], ablation.iloc[1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top-1 accuracy", f"{ours['Top-1'] * 100:.1f}%",
              f"{(ours['Top-1'] - baseline['Top-1']) * 100:+.1f} vs text only")
    c2.metric("Top-3 accuracy", f"{ours['Top-3'] * 100:.1f}%",
              f"{(ours['Top-3'] - baseline['Top-3']) * 100:+.1f} vs text only")
    c3.metric("Text-only Top-1", f"{baseline['Top-1'] * 100:.1f}%")
    c4.metric("Text-only Top-3", f"{baseline['Top-3'] * 100:.1f}%")

    long = ablation.melt(id_vars="Setting", var_name="Metric", value_name="Accuracy")
    long["Accuracy"] = (long["Accuracy"] * 100).round(1)
    fig = px.bar(long, x="Accuracy", y="Setting", color="Metric", barmode="group",
                 orientation="h", color_discrete_sequence=[CHART_BLUE, CHART_ORANGE],
                 title="Ablation study: accuracy (%) when each factor is removed")
    fig.update_layout(height=420, bargap=0.25, bargroupgap=0.08,
                      yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, 100]))
    chart_with_table(fig, ablation)
    st.caption("If accuracy drops when a factor is removed, that factor is useful.")
    st.dataframe(weights_table(weights), hide_index=True, width="stretch")

    st.subheader("2️⃣ Auto-categorisation classifier")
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
    st.success(f"Best model: **{best}** (used in the report forms)")

    c1, c2 = st.columns([3, 2])
    with c1:
        cm = results[best]["confusion"]
        fig = px.imshow(cm, text_auto=True, color_continuous_scale=CHART_SEQUENTIAL,
                        labels=dict(x="Predicted", y="True", color="Count"),
                        title=f"Confusion matrix - {best}")
        fig.update_traces(xgap=2, ygap=2)
        fig.update_layout(height=520)
        st.plotly_chart(fig, width="stretch")
    with c2:
        report = pd.DataFrame(results[best]["report"]).T.round(2)
        st.write("Per-category precision / recall")
        st.dataframe(report, width="stretch", height=480)


def admin_tuning(items):
    st.subheader("⚖️ Tune the match score weights")
    st.write("Move the sliders and press **Evaluate**. The weights are normalised to add up to 1.")
    current = st.session_state["weights"]
    new = {}
    cols = st.columns(5)
    for col, f in zip(cols, FACTORS):
        new[f] = col.slider(f.title(), 0.0, 1.0, float(current[f]), 0.05)
    total = sum(new.values()) or 1
    st.write("Normalised: " + ", ".join(f"{f} = {new[f] / total:.2f}" for f in FACTORS))

    c1, c2, c3 = st.columns(3)
    if c1.button("Evaluate these weights", type="primary"):
        test = evaluate_matching(items, new)
        default = evaluate_matching(items, MATCH_WEIGHTS)
        a, b = st.columns(2)
        a.metric("Top-1 accuracy", f"{test['top1'] * 100:.1f}%",
                 f"{(test['top1'] - default['top1']) * 100:+.1f} vs default")
        b.metric("Top-3 accuracy", f"{test['top3'] * 100:.1f}%",
                 f"{(test['top3'] - default['top3']) * 100:+.1f} vs default")
    if c2.button("Use these weights in the app"):
        st.session_state["weights"] = new
        st.success("Weights applied for this session. To make them permanent, "
                   "edit MATCH_WEIGHTS in config.py.")
    if c3.button("Reset to default"):
        st.session_state["weights"] = dict(MATCH_WEIGHTS)
        st.rerun()


def admin_expired(items):
    st.subheader(f"⏰ Items unclaimed for more than {EXPIRY_DAYS} days")
    expired = items[items["expired"]].sort_values("days_open", ascending=False)
    st.write(f"**{len(expired)}** items flagged. Found items can be sent to the college store "
             "or donated; lost reports can be closed.")
    view = public_view(expired)
    view.insert(1, "Days open", expired["days_open"].values)
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button("Download as CSV", view.to_csv(index=False), "expired_items.csv")


def page_admin():
    st.title("🔐 Admin / Security Desk")
    if not st.session_state.get("admin"):
        password = st.text_input("Admin password", type="password")
        if st.button("Login"):
            if password == ADMIN_PASSWORD:
                st.session_state["admin"] = True
                st.rerun()
            else:
                st.error("Wrong password.")
        st.caption("Demo password: admin123")
        return

    if st.sidebar.button("Log out"):
        st.session_state["admin"] = False
        st.rerun()

    items = load_items()
    tabs = st.tabs(["📋 Items", "✅ Claims", "📊 Analytics", "🧪 Model Evaluation",
                    "⚖️ Tune Weights", "⏰ Expired"])
    with tabs[0]:
        admin_items(items)
    with tabs[1]:
        admin_claims(items)
    with tabs[2]:
        admin_analytics(items)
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
    "🏠 Home": page_home,
    "📝 Report Lost Item": lambda: page_report("lost"),
    "📦 Report Found Item": lambda: page_report("found"),
    "🔍 Browse & Search": page_browse,
    "🙋 Claim an Item": page_claim,
    "🔐 Admin Dashboard": page_admin,
}
st.sidebar.title("Smart Lost & Found")
st.sidebar.radio("Go to", list(PAGES.keys()), key="page")
st.sidebar.markdown("---")
st.sidebar.caption("Data Science mini project · Streamlit + SQLite + scikit-learn")
PAGES[st.session_state["page"]]()
