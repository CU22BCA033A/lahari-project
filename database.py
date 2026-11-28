"""
database.py
-----------
Everything that talks to the SQLite database is kept in this file.
SQLite stores the whole database in a single file: data/lost_found.db
"""

import os
import sqlite3
from datetime import datetime

import pandas as pd

from config import DB_PATH


def get_connection():
    """Open a connection to the SQLite database file."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # lets us read rows like dictionaries
    return conn


def create_tables():
    """Create the two tables if they do not exist yet."""
    conn = get_connection()
    cur = conn.cursor()

    # One table for BOTH lost and found reports.
    # report_type tells us which one it is.
    cur.execute("""
        CREATE TABLE IF NOT EXISTS items (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            report_type           TEXT NOT NULL,      -- 'lost' or 'found'
            item_name             TEXT NOT NULL,
            category              TEXT NOT NULL,
            description           TEXT NOT NULL,
            color                 TEXT,
            location              TEXT NOT NULL,
            date_time             TEXT NOT NULL,      -- when it was lost / found
            photo_path            TEXT,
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

    cur.execute("""
        CREATE TABLE IF NOT EXISTS claims (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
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
    conn.commit()
    conn.close()


def reset_database():
    """Delete all data (used by the data generator)."""
    conn = get_connection()
    conn.execute("DROP TABLE IF EXISTS items")
    conn.execute("DROP TABLE IF EXISTS claims")
    conn.commit()
    conn.close()
    create_tables()


def now_str():
    """Current time as text, e.g. '2026-11-28 14:05:00'."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------
# ITEMS
# ---------------------------------------------------------------
ITEM_COLUMNS = [
    "report_type", "item_name", "category", "description", "color", "location",
    "date_time", "photo_path", "kept_at", "reporter_name", "contact",
    "verification_question", "verification_answer", "status", "created_at",
    "returned_at", "pair_id",
]


def insert_item(item):
    """Insert one report (a dictionary) and return its new id."""
    item = dict(item)
    item.setdefault("status", "Reported")
    item.setdefault("created_at", now_str())
    values = [item.get(col) for col in ITEM_COLUMNS]

    conn = get_connection()
    placeholders = ", ".join(["?"] * len(ITEM_COLUMNS))
    cur = conn.execute(
        f"INSERT INTO items ({', '.join(ITEM_COLUMNS)}) VALUES ({placeholders})",
        values,
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def get_all_items():
    """Return all reports as a pandas DataFrame."""
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM items", conn)
    conn.close()
    df["date_time"] = pd.to_datetime(df["date_time"])
    df["returned_at"] = pd.to_datetime(df["returned_at"])
    return df


def get_item(item_id):
    """Return one report as a dictionary (or None)."""
    conn = get_connection()
    row = conn.execute("SELECT * FROM items WHERE id = ?", (int(item_id),)).fetchone()
    conn.close()
    return dict(row) if row else None


def update_status(item_id, status):
    """Change the status of a report. 'Returned' also saves the return time."""
    conn = get_connection()
    if status == "Returned":
        conn.execute("UPDATE items SET status = ?, returned_at = ? WHERE id = ?",
                     (status, now_str(), int(item_id)))
    else:
        conn.execute("UPDATE items SET status = ?, returned_at = NULL WHERE id = ?",
                     (status, int(item_id)))
    conn.commit()
    conn.close()


def delete_item(item_id):
    conn = get_connection()
    conn.execute("DELETE FROM items WHERE id = ?", (int(item_id),))
    conn.execute("DELETE FROM claims WHERE found_item_id = ?", (int(item_id),))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------
# CLAIMS
# ---------------------------------------------------------------
def insert_claim(found_item_id, claimant_name, claimant_contact, answer_given,
                 is_correct, lost_item_id=None, claimed_at=None, admin_status="Pending"):
    conn = get_connection()
    conn.execute(
        """INSERT INTO claims (found_item_id, lost_item_id, claimant_name, claimant_contact,
                               answer_given, is_correct, claimed_at, admin_status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (int(found_item_id), lost_item_id, claimant_name, claimant_contact,
         answer_given, int(is_correct), claimed_at or now_str(), admin_status),
    )
    conn.commit()
    conn.close()


def get_claims():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM claims ORDER BY claimed_at DESC", conn)
    conn.close()
    return df


def update_claim_status(claim_id, admin_status):
    conn = get_connection()
    conn.execute("UPDATE claims SET admin_status = ? WHERE id = ?",
                 (admin_status, int(claim_id)))
    conn.commit()
    conn.close()


def database_is_empty():
    """True if the database file or the items table has no data."""
    if not os.path.exists(DB_PATH):
        return True
    create_tables()
    conn = get_connection()
    count = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    conn.close()
    return count == 0
