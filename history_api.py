
import os
import json
import sqlite3

from pathlib import Path
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

if os.environ.get("SENTINEL_INSTALLED") == "1":
    APPDATA = Path(os.environ.get("APPDATA", Path.home()))
    DB_PATH = (
        APPDATA
        / "SentinelAI"
        / "data"
        / "safety_history.sqlite3"
    )
else:
    DB_PATH = BASE_DIR / "data" / "safety_history.sqlite3"

DB_PATH.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Sentinel AI History API",
    description="Stores and retrieves safety analysis history.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                record_type TEXT NOT NULL,
                model_name TEXT NOT NULL,
                summary TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()


initialize_database()


# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------

class HistoryRecord(BaseModel):
    kind: str = Field(
        default="analysis",
        pattern="^(analysis|training)$"
    )

    record_type: str = Field(
        default="Analysis",
        max_length=100
    )

    model_name: str = Field(
        default="unspecified",
        max_length=150
    )

    summary: str = Field(
        default="",
        max_length=4000
    )

    details: dict[str, Any] = Field(
        default_factory=dict
    )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "application": "Sentinel AI History API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "database": str(DB_PATH),
        "storage": "SQLite"
    }


# --------------------------------------------------
# SAVE HISTORY
# --------------------------------------------------

@app.post("/history")
def add_history(record: HistoryRecord):

    created_at = datetime.now(
        timezone.utc
    ).astimezone().isoformat(timespec="seconds")

    try:
        with get_connection() as connection:

            cursor = connection.execute(
                """
                INSERT INTO history (
                    kind,
                    record_type,
                    model_name,
                    summary,
                    details_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.kind,
                    record.record_type,
                    record.model_name,
                    record.summary,
                    json.dumps(
                        record.details,
                        ensure_ascii=False,
                        default=str
                    ),
                    created_at
                )
            )

            record_id = cursor.lastrowid
            connection.commit()

        return {
            "id": record_id,
            "saved": True,
            "message": "History saved successfully",
            "created_at": created_at
        }

    except (sqlite3.Error, TypeError, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save history: {error}"
        )


# --------------------------------------------------
# GET HISTORY
# --------------------------------------------------

@app.get("/history")
def get_history(
    kind: str = Query(
        default="all",
        pattern="^(all|analysis|training)$"
    ),
    limit: int = Query(
        default=200,
        ge=1,
        le=1000
    )
):

    query = "SELECT * FROM history"
    parameters = []

    if kind != "all":
        query += " WHERE kind = ?"
        parameters.append(kind)

    query += " ORDER BY id DESC LIMIT ?"
    parameters.append(limit)

    try:
        with get_connection() as connection:
            rows = connection.execute(
                query,
                parameters
            ).fetchall()

        return [
            {
                "id": row["id"],
                "kind": row["kind"],
                "record_type": row["record_type"],
                "model_name": row["model_name"],
                "summary": row["summary"],
                "details": json.loads(
                    row["details_json"]
                ),
                "created_at": row["created_at"]
            }
            for row in rows
        ]

    except (sqlite3.Error, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve history: {error}"
        )


# --------------------------------------------------
# DELETE HISTORY
# --------------------------------------------------

@app.delete("/history")
def delete_history(
    record_id: int | None = Query(default=None, ge=1)
):

    try:
        with get_connection() as connection:

            if record_id is None:
                cursor = connection.execute(
                    "DELETE FROM history"
                )
            else:
                cursor = connection.execute(
                    "DELETE FROM history WHERE id = ?",
                    (record_id,)
                )

            connection.commit()

        return {
            "deleted": cursor.rowcount,
            "message": "History deletion completed"
        }

    except sqlite3.Error as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not delete history: {error}"
        )
