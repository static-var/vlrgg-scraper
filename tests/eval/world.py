"""The pinned world an eval runs in: a scratch database, cached lists, recorded pages, and a fixed date."""

import contextlib
import gzip
import json
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from zoneinfo import ZoneInfo

import asyncpg
from sqlalchemy import Enum, insert
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app import utils
from app.agent import runner
from app.cache import cache
from app.core import connections
from app.core.config import settings
from app.db.migrations import upgrade_to_head
from app.db.models import Base
from app.services import team_rankings
from tests.eval.page_replay import MAX_LIVE_REQUESTS, Mode, PageStore, page_requests

FIXTURES = Path(__file__).parent / "fixtures"
# The TIMEZONE the pages were recorded under; record again under the same one.
RECORDING_TIMEZONE = "Asia/Kolkata"
# A server role allowed to create databases, as for the database tests.
TEST_DATABASE_URL = make_url(os.environ.get("TEST_DATABASE_URL", "postgresql:///postgres"))
_INSERT_BATCH = 1000


class FakeCache:
    """The Redis commands the app's cache helpers use, over a dictionary."""

    def __init__(self, values: dict[str, bytes]) -> None:
        self.values = values
        self.hashes: dict[str, dict] = {}

    async def get(self, key: str) -> bytes | None:
        """Read a key."""
        return self.values.get(key)

    async def mget(self, keys: list[str]) -> list[bytes | None]:
        """Read multiple keys in request order."""
        return [self.values.get(key) for key in keys]

    async def set(self, key: str, value: str | bytes, ex: int | None = None) -> None:
        """Write a key; nothing expires within one run."""
        self.values[key] = value.encode() if isinstance(value, str) else value

    async def hset(self, name: str, mapping: dict) -> int:
        """Write hash fields."""
        self.hashes.setdefault(name, {}).update(mapping)
        return len(mapping)

    async def hmget(self, name: str, keys: list[str]) -> list:
        """Read hash fields."""
        return [self.hashes.get(name, {}).get(key) for key in keys]

    async def aclose(self) -> None:
        """Keep the shared instance open."""


@dataclass
class World:
    """What a case runs against."""

    cache: FakeCache
    pages: PageStore
    today: date


def _read(name: str) -> dict:
    return json.loads(gzip.decompress((FIXTURES / name).read_bytes()))


async def _admin(statement: str) -> None:
    connection = await asyncpg.connect(TEST_DATABASE_URL.render_as_string(hide_password=False))
    try:
        await connection.execute(statement)
    finally:
        await connection.close()


async def _load_ledger(database_url: str, tables: dict[str, dict]) -> None:
    """Insert the ledger fixture into a migrated database.

    :param database_url: Scratch database.
    :param tables: Table name to columns and rows, in foreign-key order.
    :return: None.
    """
    engine = create_async_engine(database_url)
    try:
        async with engine.begin() as connection:
            for name, content in tables.items():
                table = Base.metadata.tables[name]
                converters = {}
                for column in table.columns:
                    if isinstance(column.type, Enum) and column.type.enum_class is not None:
                        converters[column.name] = column.type.enum_class
                    elif column.type.python_type in (date, datetime):
                        converters[column.name] = column.type.python_type.fromisoformat
                rows = [
                    {
                        column: converters[column](value) if value is not None and column in converters else value
                        for column, value in zip(content["columns"], row, strict=True)
                    }
                    for row in content["rows"]
                ]
                for start in range(0, len(rows), _INSERT_BATCH):
                    await connection.execute(insert(table), rows[start : start + _INSERT_BATCH])
    finally:
        await engine.dispose()


@contextlib.asynccontextmanager
async def eval_world(mode: Mode = Mode.REPLAY, max_live_requests: int = MAX_LIVE_REQUESTS) -> AsyncIterator[World]:
    """Stand up the pinned world and point the app at it for the duration of the block.

    :param mode: Whether a page the recording lacks fails (replay) or is fetched and saved (record).
    :param max_live_requests: Record mode's cap on live page requests, counted over every recording run.
    :return: The world; its database is dropped when the block ends.
    """
    ledger = _read("ledger.json.gz")
    today = date.fromisoformat(ledger["today"])
    name = f"vlrgg_eval_{uuid4().hex}"
    # template0, because template1 carries whatever the server's admin put in it.
    await _admin(f'CREATE DATABASE "{name}" TEMPLATE template0')
    database_url = TEST_DATABASE_URL.set(drivername="postgresql+asyncpg", database=name).render_as_string(
        hide_password=False
    )
    engine = None
    try:
        await upgrade_to_head(database_url)
        await _load_ledger(database_url, ledger["tables"])
        engine = create_async_engine(database_url)
        fake = FakeCache({key: json.dumps(value).encode() for key, value in _read("cache.json.gz").items()})
        pages = PageStore(mode=mode, max_live_requests=max_live_requests)
        with (
            patch.object(connections, "database_engine", engine),
            patch.object(connections, "subscription_sessions", async_sessionmaker(engine, expire_on_commit=False)),
            patch.object(connections, "http_client", None),
            # Recorded pages show times in the zone they were recorded in, which their parsers read them as.
            patch.object(settings, "TIMEZONE", RECORDING_TIMEZONE),
            patch.object(utils, "_TZ_LOCAL", ZoneInfo(RECORDING_TIMEZONE)),
            patch.object(settings, "ENABLE_CACHE", True),
            patch.object(settings, "ENABLE_ID_MAPPING", False),
            patch.object(settings, "PREDICTION_SERVICE_URL", None),
            patch.object(cache, "get_client", lambda: fake),
            # every reader of "today": the rating code and the agent's prompt
            patch.object(team_rankings, "ranking_date", lambda: today),
            patch.object(runner, "ranking_date", lambda: today),
            page_requests(pages),
        ):
            yield World(cache=fake, pages=pages, today=today)
    finally:
        if engine is not None:
            await engine.dispose()
        await _admin(f'DROP DATABASE "{name}" WITH (FORCE)')
