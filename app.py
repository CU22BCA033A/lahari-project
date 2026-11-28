"""
app.py
------
Smart Lost & Found Portal - Flask web application.

Run on your laptop:   python app.py          then open http://127.0.0.1:5000
Deploy on Vercel:     Vercel finds the variable called `app` below automatically.

Each @app.route(...) function below is one page of the website.
The HTML of each page is in the templates/ folder, the design in static/style.css.
"""

import csv
import io
from datetime import datetime
from functools import wraps

from flask import (Flask, Response, abort, flash, jsonify, redirect, render_template,
                   request, session, url_for)

import analytics
import database as db
from classifier import load_model, predict_category, train_and_evaluate, train_and_save
from config import (ADMIN_PASSWORD, AUTO_MATCH_THRESHOLD, CATEGORIES, COLORS, DATABASE_URL,
                    EXPIRY_DAYS, LOCATION_NAMES, MATCH_WEIGHTS, MAX_CLAIM_ATTEMPTS,
                    ON_VERCEL, SECRET_KEY, STATUSES)
from evaluate import ablation_study, accuracy_for_weights, prepare
from matching import FACTORS, find_top_matches, weights_table
from utils import (add_expiry_flag, check_answer, data_url_to_bytes, is_valid_contact,
                   keyword_search, parse_datetime, photo_to_data_url, validate_report)

app = Flask(__name__)       # HTML pages are in templates/, CSS and JavaScript in static/
app.secret_key = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024     # refuse uploads bigger than 3 MB

CATEGORY_ICONS = {
    "Electronics": "📱", "Books & Stationery": "📚", "ID & Cards": "🪪", "Bags": "🎒",
    "Clothing": "🧥", "Accessories": "👓", "Keys": "🔑", "Water Bottles": "🍶",
    "Wallets": "👛", "Sports Items": "🏏",
}


# ---------------------------------------------------------------
# Start-up: create the tables, fill them with synthetic data the first
# time, and train the category classifier.
# ---------------------------------------------------------------
_ready = False


@app.before_request
def ensure_ready():
    global _ready
    if _ready:
        return
    if db.database_is_empty():
        import generate_data
        generate_data.main()
    if load_model() is None:
        train_and_save(db.get_all_items())
    _ready = True


@app.context_processor
def template_globals():
    """Values that every HTML template can use."""
    return {"icons": CATEGORY_ICONS, "is_admin": session.get("admin", False),
            "factors": FACTORS, "now": datetime.now()}


def get_items():
    return add_expiry_flag(db.get_all_items())


def current_weights():
    """Weights chosen on the 'Tune weights' page (kept in the session), or the defaults."""
    return session.get("weights", MATCH_WEIGHTS)


def admin_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not session.get("admin"):
            return redirect(url_for("admin_login", next=request.path))
        return view(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------
# PUBLIC PAGES
# ---------------------------------------------------------------
@app.route("/")
def home():
    items = get_items()
    latest = sorted(items, key=lambda i: i["created_at"] or i["date_time"], reverse=True)[:6]
    return render_template("home.html", k=analytics.key_numbers(items), latest=latest)


@app.route("/report/<report_type>", methods=["GET", "POST"])
def report(report_type):
    if report_type not in ("lost", "found"):
        abort(404)
    form = request.form
    if request.method == "POST":
        data = {
            "report_type": report_type,
            "item_name": form.get("item_name", "").strip(),
            "category": form.get("category", ""),
            "description": form.get("description", "").strip(),
            "color": form.get("color", ""),
            "location": form.get("location", ""),
            "date_time": parse_datetime(form.get("date"), form.get("time")),
            "reporter_name": form.get("reporter_name", "").strip(),
            "contact": form.get("contact", "").strip(),
            "kept_at": form.get("kept_at", "").strip() or None,
            "verification_question": form.get("verification_question", "").strip() or None,
            "verification_answer": form.get("verification_answer", "").strip() or None,
        }
        errors = validate_report(data, report_type, CATEGORIES, LOCATION_NAMES, COLORS)
        photo, photo_error = photo_to_data_url(request.files.get("photo"))
        if photo_error:
            errors.append(photo_error)
        if not errors:
            data["photo"] = photo
            data["date_time"] = data["date_time"].strftime(db.DATE_FORMAT)
            if report_type == "lost":       # these fields belong to found reports only
                data["kept_at"] = data["verification_question"] = data["verification_answer"] = None
            new_id = db.insert_item(data)

            # Smart matching straight away: a very strong match -> status "Matched"
            items = get_items()
            new_item = next(i for i in items if i["id"] == new_id)
            matches = find_top_matches(new_item, items, weights=current_weights())
            if matches and matches[0]["match_score"] >= AUTO_MATCH_THRESHOLD:
                db.update_status(new_id, "Matched")
                if matches[0]["item"]["status"] == "Reported":
                    db.update_status(matches[0]["item"]["id"], "Matched")
            return redirect(url_for("item_detail", item_id=new_id, new=1))
        for e in errors:
            flash(e, "error")

    now = datetime.now()
    return render_template("report.html", report_type=report_type, form=form,
                           categories=CATEGORIES, locations=LOCATION_NAMES, colors=COLORS,
                           today=now.strftime("%Y-%m-%d"), time_now=now.strftime("%H:%M"))


@app.route("/api/predict-category", methods=["POST"])
def api_predict_category():
    """Called by JavaScript while the user types: returns the predicted category."""
    data = request.get_json(silent=True) or {}
    category, confidence = predict_category(str(data.get("item_name", ""))[:100],
                                            str(data.get("description", ""))[:600])
    return jsonify({"category": category, "confidence": round(confidence * 100)})


@app.route("/browse")
def browse():
    items = get_items()
    args = request.args
    q = args.get("q", "").strip()
    report_type = args.get("type", "all")
    statuses = args.getlist("status") or (["Reported", "Matched"] if "submitted" not in args else [])
    category = args.get("category", "")
    location = args.get("location", "")
    date_from, date_to = args.get("from", ""), args.get("to", "")

    results = items
    if report_type in ("lost", "found"):
        results = [i for i in results if i["report_type"] == report_type]
    if statuses:
        results = [i for i in results if i["status"] in statuses]
    if category:
        results = [i for i in results if i["category"] == category]
    if location:
        results = [i for i in results if i["location"] == location]
    if date_from:
        results = [i for i in results if i["date_time"].strftime("%Y-%m-%d") >= date_from]
    if date_to:
        results = [i for i in results if i["date_time"].strftime("%Y-%m-%d") <= date_to]
    if q:
        results = keyword_search(results, q)       # typo-tolerant, best results first
    else:
        results = sorted(results, key=lambda i: i["date_time"], reverse=True)

    per_page = 12
    page = max(1, args.get("page", 1, type=int))
    pages = max(1, (len(results) + per_page - 1) // per_page)
    page = min(page, pages)
    shown = results[(page - 1) * per_page: page * per_page]
    query_args = {k: args.getlist(k) for k in args if k != "page"}   # keeps all chosen statuses
    return render_template("browse.html", items=shown, total=len(results), page=page, pages=pages,
                           q=q, report_type=report_type, statuses=statuses, category=category,
                           location=location, date_from=date_from, date_to=date_to,
                           categories=CATEGORIES, locations=LOCATION_NAMES, all_statuses=STATUSES,
                           view=args.get("view", "cards"), query_args=query_args)


@app.route("/item/<int:item_id>")
def item_detail(item_id):
    item = db.get_item(item_id)
    if not item:
        abort(404)
    items = get_items()
    add_expiry_flag([item])
    matches = find_top_matches(item, items, weights=current_weights())
    return render_template("item.html", item=item, matches=matches,
                           is_new=request.args.get("new") == "1")


@app.route("/photo/<int:item_id>")
def photo(item_id):
    data_url = db.get_photo(item_id)
    if not data_url:
        abort(404)
    content, mime = data_url_to_bytes(data_url)
    return Response(content, mimetype=mime, headers={"Cache-Control": "public, max-age=86400"})


@app.route("/claim")
def claim_list():
    items = get_items()
    open_found = sorted([i for i in items if i["report_type"] == "found"
                         and i["status"] in ("Reported", "Matched")],
                        key=lambda i: i["date_time"], reverse=True)
    return render_template("claim_list.html", items=open_found)


@app.route("/claim/<int:item_id>", methods=["GET", "POST"])
def claim(item_id):
    item = db.get_item(item_id)
    if not item or item["report_type"] != "found":
        abort(404)
    add_expiry_flag([item])
    revealed = item_id in session.get("revealed", [])
    attempts = session.get("attempts", {}).get(str(item_id), 0)

    if request.method == "POST" and not revealed:
        name = request.form.get("name", "").strip()
        contact = request.form.get("contact", "").strip()
        answer = request.form.get("answer", "").strip()
        lost_id = request.form.get("lost_id", type=int)

        if item["status"] not in ("Reported", "Matched"):
            flash("This item has already been claimed.", "error")
        elif attempts >= MAX_CLAIM_ATTEMPTS or \
                (contact and db.count_wrong_claims(item_id, contact) >= MAX_CLAIM_ATTEMPTS):
            flash("Too many wrong answers for this item. Please visit the security desk.", "error")
        elif len(name) < 2 or not is_valid_contact(contact) or not answer:
            flash("Please enter your name, a valid phone/email and an answer.", "error")
        else:
            lost = db.get_item(lost_id) if lost_id else None
            lost_item_id = lost["id"] if lost and lost["report_type"] == "lost" else None
            correct = check_answer(answer, item["verification_answer"] or "")
            db.insert_claim(item_id, name, contact, answer, correct, lost_item_id)
            if correct:
                db.update_status(item_id, "Claimed")
                if lost_item_id:
                    db.update_status(lost_item_id, "Claimed")
                session["revealed"] = session.get("revealed", []) + [item_id]
                flash("Verified! Your answer is correct.", "success")
            else:
                all_attempts = session.get("attempts", {})
                all_attempts[str(item_id)] = attempts + 1
                session["attempts"] = all_attempts
                left = MAX_CLAIM_ATTEMPTS - attempts - 1
                flash(f"Wrong answer. {left} attempt(s) left.", "error")
        return redirect(url_for("claim", item_id=item_id))

    return render_template("claim.html", item=item, revealed=revealed,
                           attempts_left=MAX_CLAIM_ATTEMPTS - attempts, form=request.form)


# ---------------------------------------------------------------
# ADMIN PAGES
# ---------------------------------------------------------------
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        if request.form.get("password") == ADMIN_PASSWORD:
            session["admin"] = True
            next_page = request.args.get("next", "")
            return redirect(next_page if next_page.startswith("/admin") else url_for("admin_dashboard"))
        flash("Wrong password.", "error")
    return render_template("admin/login.html")


@app.route("/admin/logout")
def admin_logout():
    session.pop("admin", None)
    return redirect(url_for("home"))


@app.route("/admin")
@admin_required
def admin_dashboard():
    items = get_items()
    return render_template(
        "admin/analytics.html", tab="analytics",
        k=analytics.key_numbers(items), insights=analytics.insights(items),
        campus=analytics.campus_map(items), hotspots=analytics.hotspot_table(items),
        hs=analytics.hotspot_summary(items),
        heatmap=analytics.location_time_heatmap(items),
        return_rows=analytics.return_rate_rows(items),
        charts={"hours": analytics.peak_hours_chart(items),
                "days": analytics.day_of_week_chart(items),
                "categories": analytics.category_chart(items),
                "months": analytics.category_month_chart(items),
                "return_time": analytics.time_to_return_chart(items),
                "status": analytics.status_chart(items)})


@app.route("/admin/items", methods=["GET", "POST"])
@admin_required
def admin_items():
    if request.method == "POST":
        item_id = request.form.get("item_id", type=int)
        action = request.form.get("action")
        if not item_id or not db.get_item(item_id):
            flash("No item with that ID.", "error")
        elif action == "delete":
            db.delete_item(item_id)
            flash(f"Item #{item_id} deleted.", "success")
        elif request.form.get("status") in STATUSES:
            db.update_status(item_id, request.form["status"])
            flash(f"Item #{item_id} is now {request.form['status']}.", "success")
        return redirect(url_for("admin_items", **request.args))

    items = sorted(get_items(), key=lambda i: i["id"], reverse=True)
    q = request.args.get("q", "").strip().lower()
    if q:
        items = [i for i in items if q in f"{i['id']} {i['item_name']} {i['reporter_name']} "
                                           f"{i['contact']} {i['location']}".lower()]
    per_page = 25
    page = max(1, request.args.get("page", 1, type=int))
    pages = max(1, (len(items) + per_page - 1) // per_page)
    return render_template("admin/items.html", tab="items", total=len(items),
                           items=items[(page - 1) * per_page: page * per_page],
                           page=min(page, pages), pages=pages, q=q, statuses=STATUSES)


@app.route("/admin/claims", methods=["GET", "POST"])
@admin_required
def admin_claims():
    if request.method == "POST":
        claim_row = db.get_claim(request.form.get("claim_id", type=int) or 0)
        action = request.form.get("action")
        if claim_row and claim_row["admin_status"] == "Pending":
            new_item_status = "Returned" if action == "return" else "Reported"
            db.update_claim_status(claim_row["id"], "Returned" if action == "return" else "Rejected")
            db.update_status(claim_row["found_item_id"], new_item_status)
            if claim_row["lost_item_id"]:
                db.update_status(claim_row["lost_item_id"], new_item_status)
            flash("Marked as Returned." if action == "return" else "Claim rejected - item is open again.",
                  "success")
        return redirect(url_for("admin_claims"))

    names = {i["id"]: i["item_name"] for i in db.get_all_items()}
    claims = db.get_claims()
    for c in claims:
        c["item_name"] = names.get(c["found_item_id"], "(deleted)")
    pending = [c for c in claims if c["admin_status"] == "Pending" and c["is_correct"]]
    return render_template("admin/claims.html", tab="claims", claims=claims, pending=pending,
                           correct=sum(1 for c in claims if c["is_correct"]),
                           wrong=sum(1 for c in claims if not c["is_correct"]))


# Evaluation results are kept in memory until the data changes (saves time)
_evaluation_cache = {}


def evaluation_data(items):
    key = (len(items), max(i["id"] for i in items))
    if key not in _evaluation_cache:
        _evaluation_cache.clear()
        results, best, n_train, n_test = train_and_evaluate(items)
        _evaluation_cache[key] = {"prepared": prepare(items), "results": results, "best": best,
                                  "n_train": n_train, "n_test": n_test}
    return _evaluation_cache[key]


@app.route("/admin/evaluation")
@admin_required
def admin_evaluation():
    items = get_items()
    data = evaluation_data(items)
    weights = current_weights()
    ablation = ablation_study(items, weights, prepared=data["prepared"])
    chart = {
        "type": "bar",
        "data": {"labels": [r["setting"] for r in ablation],
                 "datasets": [
                     {"label": "Top-1", "data": [round(r["top1"] * 100, 1) for r in ablation],
                      "backgroundColor": "#2563eb", "borderRadius": 3},
                     {"label": "Top-3", "data": [round(r["top3"] * 100, 1) for r in ablation],
                      "backgroundColor": "#f97316", "borderRadius": 3}]},
        "options": {"indexAxis": "y", "max": 100, "suffix": "%",
                    "plugins": {"legend": {"display": True, "position": "top"}}},
    }
    results = data["results"]
    models = []
    for name, r in results.items():
        macro = r["report"]["macro avg"]
        models.append({"name": name, "accuracy": r["accuracy"], "precision": macro["precision"],
                       "recall": macro["recall"], "f1": macro["f1-score"]})
    best = results[data["best"]]
    cm = best["confusion"]
    top = max(max(row) for row in cm) or 1
    cm_rows = [{"label": label, "cells": [{"value": v, "bg": analytics.heat_color(v / top) if v else "#f8fafc",
                                           "fg": analytics.text_color(v / top)} for v in row]}
               for label, row in zip(best["labels"], cm)]
    per_class = [{"label": label, **best["report"][label]} for label in best["labels"]]
    return render_template("admin/evaluation.html", tab="evaluation", ablation=ablation,
                           ours=ablation[0], baseline=ablation[1], ablation_chart=chart,
                           weights=weights_table(weights), models=models, best=data["best"],
                           n_train=data["n_train"], n_test=data["n_test"], labels=best["labels"],
                           cm_rows=cm_rows, per_class=per_class)


@app.route("/admin/tune", methods=["GET", "POST"])
@admin_required
def admin_tune():
    if request.method == "POST":
        if request.form.get("action") == "reset":
            session.pop("weights", None)
            flash("Weights reset to the defaults from config.py.", "success")
        else:
            session["weights"] = {f: float(request.form.get(f, 0)) for f in FACTORS}
            flash("Weights applied for your session. To make them permanent, "
                  "edit MATCH_WEIGHTS in config.py.", "success")
        return redirect(url_for("admin_tune"))

    weights = {f: request.args.get(f, type=float, default=current_weights()[f]) for f in FACTORS}
    result = default = None
    if "evaluate" in request.args:
        prepared = evaluation_data(get_items())["prepared"]
        result = accuracy_for_weights(prepared, weights)
        default = accuracy_for_weights(prepared, MATCH_WEIGHTS)
    return render_template("admin/tune.html", tab="tune", weights=weights,
                           result=result, default=default)


@app.route("/admin/expired")
@admin_required
def admin_expired():
    expired = sorted([i for i in get_items() if i["expired"]], key=lambda i: i["days_open"], reverse=True)
    if request.args.get("format") == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["id", "type", "item", "category", "location", "date_time", "status", "days_open"])
        for i in expired:
            writer.writerow([i["id"], i["report_type"], i["item_name"], i["category"], i["location"],
                             i["date_time"], i["status"], i["days_open"]])
        return Response(buffer.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=expired_items.csv"})
    return render_template("admin/expired.html", tab="expired", items=expired, days=EXPIRY_DAYS)


@app.route("/admin/tools", methods=["POST"])
@admin_required
def admin_tools():
    action = request.form.get("action")
    if action == "regenerate":
        import generate_data
        generate_data.main()
        train_and_save(db.get_all_items())
        _evaluation_cache.clear()
        flash("New synthetic dataset generated and model retrained.", "success")
    elif action == "retrain":
        _, best = train_and_save(db.get_all_items())
        _evaluation_cache.clear()
        flash(f"Classifier retrained. Best model: {best}", "success")
    return redirect(url_for("admin_items"))


@app.errorhandler(404)
def not_found(_):
    return render_template("error.html", code=404, message="This page or item does not exist."), 404


@app.errorhandler(413)
def too_large(_):
    return render_template("error.html", code=413, message="The uploaded file is too large."), 413


@app.context_processor
def storage_info():
    """Tells the admin pages whether data is stored permanently."""
    return {"temporary_storage": ON_VERCEL and not DATABASE_URL}


if __name__ == "__main__":
    app.run(debug=True)
