"""Persistent Redis + SQLite (or Postgres/Supabase) state store for /v1/responses.

Supports:
- Storing OpenAI Responses API records with `previous_response_id` linking.
- Walking chains with cycle detection and stopping cleanly at compaction checkpoints.
- Hot caching in Redis with durable backing in SQLite (default) or Postgres/Supabase via `DATABASE_URL`.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import aiosqlite

try:
    import redis.asyncio as aioredis
except ImportError:  # pragma: no cover
    aioredis = None  # type: ignore[assignment]

try:
    import asyncpg  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    asyncpg = None


@dataclass
class ResponseRecord:
    """Stored record for a /v1/responses turn."""

    id: str
    model: str
    created_at: int
    previous_response_id: str | None = None
    instructions: str | None = None
    input_items: list[dict[str, Any]] = field(default_factory=list)
    output_items: list[dict[str, Any]] = field(default_factory=list)
    compaction_items: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": "response",
            "model": self.model,
            "created_at": self.created_at,
            "previous_response_id": self.previous_response_id,
            "instructions": self.instructions,
            "input": self.input_items,
            "output": self.output_items,
            "compaction_items": self.compaction_items,
            "usage": self.usage,
            "metadata": self.metadata,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResponseRecord:
        return cls(
            id=data["id"],
            model=data.get("model", ""),
            created_at=int(data.get("created_at", time.time())),
            previous_response_id=data.get("previous_response_id"),
            instructions=data.get("instructions"),
            input_items=list(data.get("input", data.get("input_items", []))),
            output_items=list(data.get("output", data.get("output_items", []))),
            compaction_items=list(data.get("compaction_items", [])),
            usage=dict(data.get("usage", {})),
            metadata=dict(data.get("metadata", {})),
            status=data.get("status", "completed"),
        )


def new_response_id(prefix: str = "resp") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _sqlite_path_from_url(database_url: str) -> str:
    if database_url.startswith("sqlite:///"):
        return database_url[len("sqlite:///"):]
    if database_url.startswith("sqlite+aiosqlite:///"):
        return database_url[len("sqlite+aiosqlite:///"):]
    if database_url.startswith("sqlite://"):
        return database_url[len("sqlite://"):]
    parsed = urlparse(database_url)
    if parsed.scheme in {"sqlite", ""}:
        return database_url
    return "./localptc.db"


class StateStore:
    """Dual-layer state store: Redis hot cache + SQLite (or Postgres/Supabase) durable DB."""

    def __init__(
        self,
        database_url: str = "sqlite:///./localptc.db",
        redis_url: str | None = None,
        redis_ttl_sec: int = 86400,
    ) -> None:
        self.database_url = database_url
        self.redis_url = redis_url
        self.redis_ttl_sec = redis_ttl_sec
        self._is_postgres = database_url.startswith(("postgres://", "postgresql://"))
        self._sqlite_path = ":memory:" if ":memory:" in database_url else _sqlite_path_from_url(database_url)
        self._db: aiosqlite.Connection | None = None
        self._pg_pool: Any = None
        self._redis: Any = None
        self._initialized = False

    async def init(self) -> None:
        if self._initialized:
            return

        if self._is_postgres:
            if asyncpg is None:
                raise RuntimeError(
                    "DATABASE_URL is configured for Postgres/Supabase, but `asyncpg` is not installed. "
                    "Install it with `pip install asyncpg` or use SQLite (`sqlite:///./localptc.db`)."
                )
            self._pg_pool = await asyncpg.create_pool(self.database_url, min_size=1, max_size=5)
            async with self._pg_pool.acquire() as conn:
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS responses (
                        id TEXT PRIMARY KEY,
                        previous_response_id TEXT,
                        model TEXT NOT NULL,
                        created_at BIGINT NOT NULL,
                        payload_json TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_responses_prev
                        ON responses (previous_response_id);
                    """
                )
        else:
            if self._sqlite_path != ":memory:":
                Path(self._sqlite_path).parent.mkdir(parents=True, exist_ok=True)
            self._db = await aiosqlite.connect(self._sqlite_path)
            await self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    id TEXT PRIMARY KEY,
                    previous_response_id TEXT,
                    model TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            await self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_responses_prev ON responses (previous_response_id)"
            )
            await self._db.commit()

        # Connect Redis hot cache (optional; degrades cleanly to DB-only)
        if self.redis_url and aioredis is not None:
            try:
                client = aioredis.from_url(
                    self.redis_url, decode_responses=True, socket_connect_timeout=0.5
                )
                await client.ping()
                self._redis = client
            except Exception:
                self._redis = None

        self._initialized = True

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None
        if self._pg_pool is not None:
            await self._pg_pool.close()
            self._pg_pool = None
        if self._redis is not None:
            try:
                await self._redis.aclose()
            except Exception:
                pass
            self._redis = None
        self._initialized = False

    @property
    def backend_info(self) -> dict[str, Any]:
        return {
            "database": "postgres" if self._is_postgres else "sqlite",
            "database_target": "postgres" if self._is_postgres else self._sqlite_path,
            "redis_connected": self._redis is not None,
        }

    def _redis_key(self, response_id: str) -> str:
        return f"localptc:resp:{response_id}"

    async def save_response(self, record: ResponseRecord) -> ResponseRecord:
        await self.init()
        payload = json.dumps(record.to_dict(), ensure_ascii=False)

        if self._is_postgres and self._pg_pool is not None:
            async with self._pg_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO responses (id, previous_response_id, model, created_at, payload_json)
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT (id) DO UPDATE SET
                        previous_response_id = EXCLUDED.previous_response_id,
                        model = EXCLUDED.model,
                        created_at = EXCLUDED.created_at,
                        payload_json = EXCLUDED.payload_json
                    """,
                    record.id,
                    record.previous_response_id,
                    record.model,
                    record.created_at,
                    payload,
                )
        elif self._db is not None:
            await self._db.execute(
                """
                INSERT INTO responses (id, previous_response_id, model, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    previous_response_id = excluded.previous_response_id,
                    model = excluded.model,
                    created_at = excluded.created_at,
                    payload_json = excluded.payload_json
                """,
                (record.id, record.previous_response_id, record.model, record.created_at, payload),
            )
            await self._db.commit()

        if self._redis is not None:
            try:
                await self._redis.set(self._redis_key(record.id), payload, ex=self.redis_ttl_sec)
            except Exception:
                self._redis = None

        return record

    async def get_response(self, response_id: str) -> ResponseRecord | None:
        await self.init()
        if self._redis is not None:
            try:
                cached = await self._redis.get(self._redis_key(response_id))
                if cached:
                    return ResponseRecord.from_dict(json.loads(cached))
            except Exception:
                self._redis = None

        raw: str | None = None
        if self._is_postgres and self._pg_pool is not None:
            async with self._pg_pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT payload_json FROM responses WHERE id = $1", response_id
                )
                if row:
                    raw = row["payload_json"]
        elif self._db is not None:
            async with self._db.execute(
                "SELECT payload_json FROM responses WHERE id = ?", (response_id,)
            ) as cursor:
                row = await cursor.fetchone()
                if row:
                    raw = row[0]

        if not raw:
            return None

        if self._redis is not None:
            try:
                await self._redis.set(self._redis_key(response_id), raw, ex=self.redis_ttl_sec)
            except Exception:
                self._redis = None

        return ResponseRecord.from_dict(json.loads(raw))

    async def delete_response(self, response_id: str) -> bool:
        await self.init()
        deleted = False
        if self._is_postgres and self._pg_pool is not None:
            async with self._pg_pool.acquire() as conn:
                status = await conn.execute("DELETE FROM responses WHERE id = $1", response_id)
                deleted = status.endswith(" 1")
        elif self._db is not None:
            cursor = await self._db.execute("DELETE FROM responses WHERE id = ?", (response_id,))
            await self._db.commit()
            deleted = (cursor.rowcount or 0) > 0

        if self._redis is not None:
            try:
                await self._redis.delete(self._redis_key(response_id))
            except Exception:
                self._redis = None
        return deleted

    async def get_chain(self, response_id: str, max_depth: int = 100) -> list[ResponseRecord]:
        """Walk `previous_response_id` backwards and return records in chronological order.

        Stops cleanly at cycles or missing ancestors.
        """
        chain: list[ResponseRecord] = []
        seen: set[str] = set()
        current_id: str | None = response_id

        while current_id and current_id not in seen and len(chain) < max_depth:
            seen.add(current_id)
            rec = await self.get_response(current_id)
            if rec is None:
                break
            chain.append(rec)
            # If this record itself is a compaction checkpoint, earlier ancestors are already summarized
            if rec.compaction_items and any(
                item.get("type") == "compaction" for item in rec.compaction_items
            ):
                break
            current_id = rec.previous_response_id

        chain.reverse()
        return chain

    async def build_context_items(self, previous_response_id: str) -> list[dict[str, Any]]:
        """Reconstruct ordered conversation items from a response chain."""
        chain = await self.get_chain(previous_response_id)
        items: list[dict[str, Any]] = []
        for rec in chain:
            if rec.compaction_items:
                items.extend(rec.compaction_items)
                # Preserve verbatim user messages recorded after compaction checkpoint
                items.extend(rec.output_items)
            else:
                items.extend(rec.input_items)
                items.extend(rec.output_items)
        return items

    async def save_compaction_checkpoint(
        self,
        *,
        model: str,
        previous_response_id: str | None,
        compaction_item: dict[str, Any],
        preserved_user_items: list[dict[str, Any]],
        usage: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ResponseRecord:
        """Persist a compaction checkpoint response that anchors future chains."""
        record = ResponseRecord(
            id=new_response_id("resp"),
            model=model,
            created_at=int(time.time()),
            previous_response_id=previous_response_id,
            input_items=[],
            output_items=preserved_user_items,
            compaction_items=[compaction_item],
            usage=usage or {},
            metadata=metadata or {"compacted": True},
            status="completed",
        )
        return await self.save_response(record)
