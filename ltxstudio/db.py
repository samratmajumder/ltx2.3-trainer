from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                create table if not exists datasets (
                    id integer primary key autoincrement,
                    name text not null,
                    path text not null,
                    created_at text not null
                );
                create table if not exists assets (
                    id integer primary key autoincrement,
                    dataset_id integer not null,
                    filename text not null,
                    path text not null,
                    media_type text not null,
                    caption text default '',
                    annotated integer default 0,
                    created_at text not null,
                    foreign key(dataset_id) references datasets(id)
                );
                create table if not exists jobs (
                    id integer primary key autoincrement,
                    kind text not null,
                    status text not null,
                    title text not null,
                    request_json text not null,
                    command text default '',
                    log text default '',
                    output_path text default '',
                    created_at text not null,
                    updated_at text not null
                );
                create table if not exists generation_history (
                    id integer primary key autoincrement,
                    job_id integer,
                    mode text not null,
                    prompt text not null,
                    request_json text not null,
                    output_path text default '',
                    created_at text not null
                );
                """
            )

    def create_dataset(self, name: str, path: Path) -> int:
        created = now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                "insert into datasets(name, path, created_at) values (?, ?, ?)",
                (name, str(path), created),
            )
            return int(cur.lastrowid)

    def add_asset(self, dataset_id: int, filename: str, path: Path, media_type: str, caption: str = "") -> int:
        created = now_iso()
        annotated = 1 if caption.strip() else 0
        with self.connect() as conn:
            cur = conn.execute(
                """
                insert into assets(dataset_id, filename, path, media_type, caption, annotated, created_at)
                values (?, ?, ?, ?, ?, ?, ?)
                """,
                (dataset_id, filename, str(path), media_type, caption, annotated, created),
            )
            return int(cur.lastrowid)

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                select d.*,
                       count(a.id) as asset_count,
                       sum(case when a.annotated = 1 then 1 else 0 end) as annotated_count
                from datasets d
                left join assets a on a.dataset_id = d.id
                group by d.id
                order by d.created_at desc
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def list_assets(self, dataset_id: int) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "select * from assets where dataset_id = ? order by id",
                (dataset_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def update_caption(self, asset_id: int, caption: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "update assets set caption = ?, annotated = ? where id = ?",
                (caption, 1 if caption.strip() else 0, asset_id),
            )

    def create_job(self, kind: str, title: str, request: dict[str, Any]) -> int:
        timestamp = now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                insert into jobs(kind, status, title, request_json, created_at, updated_at)
                values (?, 'queued', ?, ?, ?, ?)
                """,
                (kind, title, json.dumps(request), timestamp, timestamp),
            )
            return int(cur.lastrowid)

    def update_job(self, job_id: int, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = now_iso()
        keys = ", ".join(f"{key} = ?" for key in fields)
        values = list(fields.values())
        values.append(job_id)
        with self.connect() as conn:
            conn.execute(f"update jobs set {keys} where id = ?", values)

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("select * from jobs where id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "select * from jobs order by created_at desc limit ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def add_history(self, job_id: int, mode: str, prompt: str, request: dict[str, Any], output_path: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                """
                insert into generation_history(job_id, mode, prompt, request_json, output_path, created_at)
                values (?, ?, ?, ?, ?, ?)
                """,
                (job_id, mode, prompt, json.dumps(request), output_path, now_iso()),
            )

    def list_history(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "select * from generation_history order by created_at desc limit ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def clear_history(self) -> None:
        with self.connect() as conn:
            conn.execute("delete from generation_history")
