"""
database.py
-----------
Everything that talks to the database is kept in this file.

Two kinds of database are supported, with the SAME functions:
  * SQLite     - a single file (data/lost_found.db). Used on your laptop.
  * PostgreSQL - an online database. Used when DATABASE_URL is set
                 (for example a free Neon or Supabase database on Vercel).

All functions return normal Python dictionaries, e.g.
    {"id": 5, "item_name": "Wallet", "date_time": datetime(...), ...}
"""

import os
import sqlite3
from datetime import datetime

from config import DATABASE_URL, DB_PATH

USE_POSTGRES = bool(DATABASE_URL)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

if USE_POSTGRES:
    import psycopg2
    import psycopg2.extras


# ---------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------
def get_connection():
    if USE_POSTGRES:
        return psycopg2.connect(DATABASE_URL)
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row          # rows can be read like dictionaries
    return conn


def run(sql, params=(), fetch=None):
    """
    Run one SQL statement.
    We always write '?' for parameters; for PostgreSQL it is changed to '%s'.
    fetch = None (no result), "one" (one row) or "all" (list of rows)
    """
    if USE_POSTGRES:
        sql = sql.replace("?", "%s")
    conn = get_connection()
    try:
        if USE_POSTGRES:
            cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        else:
            cur = conn.cursor()
        cur.execute(sql, params)
        result = None
        if fetch == "one":
            row = cur.fetchone()
            result = dict(row) if row else None
        elif fetch == "all":
            result = [dict(r) for r in cur.fetchall()]
        conn.commit()
        return result
    finally:
        conn.close()


def now_str():
    """Current time as text, e.g. '2026-11-28 14:05:00'."""
    return datetime.now().strftime(DATE_FORMAT)


def to_datetime(text):
    return datetime.strptime(text, DATE_FORMAT) if text else None


# ---------------------------------------------------------------
# Tables
# ---------------------------------------------------------------
def create_tables():
    """Create the two tables if they do not exist yet."""
    id_column = "SERIAL PRIMARY KEY" if USE_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"

    # One table for BOTH lost and found reports. report_type tells which one it is.
    # Dates are stored as text 'YYYY-MM-DD HH:MM:SS' (works the same in both databases).
    run(f"""
        CREATE TABLE IF NOT EXISTS items (
            id                    {id_column},
            report_type           TEXT NOT NULL,      -- 'lost' or 'found'
            item_name             TEXT NOT NULL,
            category              TEXT NOT NULL,
            description           TEXT NOT NULL,
            color                 TEXT,
            location              TEXT NOT NULL,
            date_time             TEXT NOT NULL,      -- when it was lost / found
            photo                 TEXT,               -- optional photo (base64 data URL)
            kept_at               TEXT,               -- found items only
            reporter_name         TEXT NOT NULL,
            contact               TEXT NOT NULL,      -- PRIVATE, never shown publicly
            verification_question TEXT,               -- found items only
            verification_answer   TEXT,               -- found items only, PRIVATE
            status                TEXT DEFAULT 'Reported',
            created_at            TEXT,
            returned_at           TEXT,
            pair_id               INTEGER             -- only in synthetic data, used for evaluation
        )
    """)
    run(f"""
        CREATE TABLE IF NOT EXISTS claims (
            id               {id_column},
            found_item_id    INTEGER NOT NULL,
            lost_item_id     INTEGER,
            claimant_name    TEXT NOT NULL,
            claimant_contact TEXT NOT NULL,
            answer_given     TEXT,
            is_correct       INTEGER,                 -- 1 = correct, 0 = wrong
            claimed_at       TEXT,
            admin_status     TEXT DEFAULT 'Pending'   -- Pending / Returned / Rejected
        )
    """)


def reset_database():
    """Delete all data (used by the data generator)."""
    run("DROP TABLE IF EXISTS items")
    run("DROP TABLE IF EXISTS claims")
    create_tables()


def database_is_empty():
    create_tables()
    return run("SELECT COUNT(*) AS n FROM items", fetch="one")["n"] == 0


# ---------------------------------------------------------------
# ITEMS
# ---------------------------------------------------------------
ITEM_COLUMNS = [
    "report_type", "item_name", "category", "description", "color", "location",
    "date_time", "photo", "kept_at", "reporter_name", "contact",
    "verification_question", "verification_answer", "status", "created_at",
    "returned_at", "pair_id",
]


def _clean_item(row):
    """Turn the date text columns into Python datetime objects."""
    if row:
        row["date_time"] = to_datetime(row["date_time"])
        row["returned_at"] = to_datetime(row["returned_at"])
        row["created_at"] = to_datetime(row["created_at"])
    return row


def insert_item(item):
    """Insert one report (a dictionary) and return its new id."""
    item = dict(item)
    item.setdefault("status", "Reported")
    item.setdefault("created_at", now_str())
    values = [item.get(col) for col in ITEM_COLUMNS]
    placeholders = ", ".join(["?"] * len(ITEM_COLUMNS))
    sql = f"INSERT INTO items ({', '.join(ITEM_COLUMNS)}) VALUES ({placeholders})"
    if USE_POSTGRES:
        return run(sql + " RETURNING id", values, fetch="one")["id"]
    conn = get_connection()
    cur = conn.execute(sql, values)
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def insert_many_items(items):
    """Insert a list of reports quickly (one connection). Returns the new ids."""
    conn = get_connection()
    cur = conn.cursor()
    placeholders = ", ".join(["%s" if USE_POSTGRES else "?"] * len(ITEM_COLUMNS))
    sql = f"INSERT INTO items ({', '.join(ITEM_COLUMNS)}) VALUES ({placeholders})"
    ids = []
    for item in items:
        values = [item.get(col) for col in ITEM_COLUMNS]
        if USE_POSTGRES:
            cur.execute(sql + " RETURNING id", values)
            ids.append(cur.fetchone()[0])
        else:
            cur.execute(sql, values)
            ids.append(cur.lastrowid)
    conn.commit()
    conn.close()
    return ids


def get_all_items(include_photo=False):
    """Return all reports as a list of dictionaries (photo left out to save memory)."""
    columns = "*" if include_photo else \
        "id, " + ", ".join(c for c in ITEM_COLUMNS if c != "photo") + \
        ", CASE WHEN photo IS NULL THEN 0 ELSE 1 END AS has_photo"
    rows = run(f"SELECT {columns} FROM items ORDER BY id", fetch="all")
    return [_clean_item(r) for r in rows]


def get_item(item_id):
    """Return one report as a dictionary (or None)."""
    row = run("SELECT * FROM items WHERE id = ?", (int(item_id),), fetch="one")
    if row:
        row["has_photo"] = 1 if row.get("photo") else 0
    return _clean_item(row)


def get_photo(item_id):
    row = run("SELECT photo FROM items WHERE id = ?", (int(item_id),), fetch="one")
    return row["photo"] if row else None


def update_status(item_id, status):
    """Change the status of a report. 'Returned' also saves the return time."""
    returned_at = now_str() if status == "Returned" else None
    run("UPDATE items SET status = ?, returned_at = ? WHERE id = ?",
        (status, returned_at, int(item_id)))


def delete_item(item_id):
    run("DELETE FROM items WHERE id = ?", (int(item_id),))
    run("DELETE FROM claims WHERE found_item_id = ?", (int(item_id),))


# ---------------------------------------------------------------
# CLAIMS
# ---------------------------------------------------------------
def insert_claim(found_item_id, claimant_name, claimant_contact, answer_given,
                 is_correct, lost_item_id=None, claimed_at=None, admin_status="Pending"):
    run("""INSERT INTO claims (found_item_id, lost_item_id, claimant_name, claimant_contact,
                               answer_given, is_correct, claimed_at, admin_status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (int(found_item_id), lost_item_id, claimant_name, claimant_contact,
         answer_given, int(is_correct), claimed_at or now_str(), admin_status))


def get_claims():
    return run("SELECT * FROM claims ORDER BY claimed_at DESC", fetch="all")


def get_claim(claim_id):
    return run("SELECT * FROM claims WHERE id = ?", (int(claim_id),), fetch="one")


def count_wrong_claims(found_item_id, claimant_contact):
    """How many wrong answers this person already gave for this item."""
    row = run("""SELECT COUNT(*) AS n FROM claims
                 WHERE found_item_id = ? AND claimant_contact = ? AND is_correct = 0""",
              (int(found_item_id), claimant_contact), fetch="one")
    return row["n"]


def update_claim_status(claim_id, admin_status):
    run("UPDATE claims SET admin_status = ? WHERE id = ?", (admin_status, int(claim_id)))
