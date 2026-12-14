"""The company segments table on each worker: loaded in the background, read in memory.

The admin publishes the table to the Redis database route rules live in (`TREG_KV_URL`): the body,
base64 of the table bytes, under `treg:company-segments:v1:table:<sha256 of the bytes>`, then a
small JSON pointer `treg:company-segments:v1:meta` naming that digest. Each worker reads the
pointer every `company_segments_refresh_s` on a connection of its own (outside the shared pool,
so a large read never holds a pooled connection), downloads the body only when the digest moves,
checks digest and layout, and swaps the table in whole. The pointer is the only truth: a worker
follows whatever digest it names, and a successful read that finds no pointer drops the table
(a withdrawal). Every failed read keeps the last table.

`lookup` never reads Redis: before the first load lands it returns None, so `segment` records no
company fields rather than `unknown` for every call, and the call keeps its default order. With
the switch off nothing here runs.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import re

from ...config import get_settings
from ...domain.catalog.routing import company_segments as T

log = logging.getLogger("treg.company_segments")
META_KEY = "treg:company-segments:v1:meta"
TABLE_KEY = "treg:company-segments:v1:table:{}"
_META_TIMEOUT_S = 2.0
_TABLE_TIMEOUT_S = 60.0
_SHA = re.compile(r"[0-9a-f]{64}")


def _client():
    import redis.asyncio as redis

    return redis.Redis.from_url(get_settings().kv_url, decode_responses=True,
                                socket_connect_timeout=_META_TIMEOUT_S, socket_timeout=_TABLE_TIMEOUT_S)


class Reader:
    def __init__(self) -> None:
        self.table: T.Table | None = None
        self.sha: str | None = None
        self.version = 0

    async def refresh(self) -> None:
        client = None
        try:
            client = _client()
            async with asyncio.timeout(_META_TIMEOUT_S):
                raw = await client.get(META_KEY)
            if raw is None:
                # A read that succeeds with no pointer is a withdrawal (or nothing published
                # yet): drop the table so calls keep the default order, and accept whatever
                # version is published next. A failed read never gets here.
                if self.table is not None:
                    log.info("company segments withdrawn")
                self.table, self.sha, self.version = None, None, 0
                return
            meta = json.loads(raw)
            sha, version = meta["sha256"], int(meta["version"])
            if not isinstance(sha, str) or not _SHA.fullmatch(sha):
                raise ValueError("invalid meta")
            if sha == self.sha:
                return
            async with asyncio.timeout(_TABLE_TIMEOUT_S):
                text = await client.get(TABLE_KEY.format(sha))
            if text is None or len(text) > get_settings().company_segments_max_bytes * 4 // 3 + 4:
                raise ValueError("table missing or too large")
            body = base64.b64decode(text, validate=True)
            if hashlib.sha256(body).hexdigest() != sha:
                raise ValueError("table is not the one named")
            table = await asyncio.to_thread(T.decode, body)
        except asyncio.CancelledError:
            raise
        except (Exception, binascii.Error) as exc:  # noqa: BLE001 - routing keeps the last table, or none
            log.warning("company segments not loaded: %s", type(exc).__name__)
            return
        finally:
            if client is not None:
                try:
                    await client.aclose()
                except Exception:  # noqa: BLE001 - a closed socket is the goal
                    pass
        self.table, self.sha, self.version = table, sha, version
        log.info("company segments loaded: version %d, %d companies", version, len(table))


_reader = Reader()


def enabled() -> bool:
    return get_settings().company_segments_enabled


def loaded() -> bool:
    return enabled() and _reader.table is not None


def lookup(keyed_hex: str) -> dict[str, str] | None:
    """The company fields for a domain's call-event key; None when off or not loaded yet."""
    table = _reader.table if enabled() else None
    return table.lookup(keyed_hex) if table is not None else None


async def warm() -> None:
    """One load before a worker serves; a failure is logged and left to `keep_fresh`."""
    if enabled():
        await _reader.refresh()


async def keep_fresh() -> None:
    while True:
        await asyncio.sleep(get_settings().company_segments_refresh_s)
        await _reader.refresh()


def reset(table: T.Table | None = None) -> None:
    """A fresh reader (tests), holding `table` when given."""
    global _reader
    _reader = Reader()
    _reader.table = table
