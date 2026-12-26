import json
import socket
import ssl
import urllib.request
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Tuple
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings


_ORIG_GETADDRINFO = socket.getaddrinfo
_DOH_INSTALLED = False


def _doh_resolve_ipv4(host: str) -> list[str]:
    """Fallback DNS-over-HTTPS resolver when a hotspot/router DNS refuses *.neon.tech."""
    for url in (
        f"https://dns.google/resolve?name={host}&type=A",
        f"https://cloudflare-dns.com/dns-query?name={host}&type=A",
    ):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/dns-json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ips = [a["data"] for a in data.get("Answer", []) if a.get("type") == 1 and a.get("data")]
            if ips:
                return ips
        except Exception:
            continue
    return []


def _install_neon_doh_fallback() -> None:
    """Keep real TLS SNI & full X.509 cert verification intact while bypassing broken local DNS."""
    global _DOH_INSTALLED
    if _DOH_INSTALLED:
        return
    _DOH_INSTALLED = True

    def _patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        try:
            return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
        except socket.gaierror:
            host_str = host.decode() if isinstance(host, bytes) else (host or "")
            if host_str.endswith(".neon.tech"):
                ips = _doh_resolve_ipv4(host_str)
                if ips:
                    return _ORIG_GETADDRINFO(ips[0], port, socket.AF_INET, type, proto, flags)
            raise

    socket.getaddrinfo = _patched_getaddrinfo


class Base(DeclarativeBase):
    pass


def _ensure_sqlite_dir(url: str) -> None:
    if url.startswith("sqlite") and ":///" in url and ":memory:" not in url:
        file_path = url.split(":///", 1)[1]
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)


def normalize_async_url(raw_url: str) -> Tuple[str, Dict[str, Any]]:
    """Convert Neon / libpq Postgres URLs to asyncpg-compatible URL + connect_args.

    Handles:
      - `postgres://` and `postgresql://` -> `postgresql+asyncpg://`
      - `sslmode=require|verify-full|verify-ca` -> `connect_args["ssl"] = SSLContext`
      - strips `channel_binding` (unsupported keyword in asyncpg)
      - sets `statement_cache_size=0` for PgBouncer `-pooler.` hosts (Neon pooled URLs)
    """
    if raw_url.startswith("sqlite"):
        return raw_url, {"check_same_thread": False}

    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+asyncpg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://") and "+asyncpg" not in url.split("://", 1)[0]:
        url = "postgresql+asyncpg://" + url[len("postgresql://") :]

    parts = urlsplit(url)
    query = parse_qs(parts.query, keep_blank_values=False)

    sslmode = (query.pop("sslmode", [""])[0] or "").lower()
    query.pop("channel_binding", None)
    query.pop("ssl", None)

    connect_args: Dict[str, Any] = {}
    if sslmode in {"require", "verify-full", "verify-ca"} or ".neon.tech" in (parts.hostname or ""):
        connect_args["ssl"] = ssl.create_default_context()
        if ".neon.tech" in (parts.hostname or ""):
            _install_neon_doh_fallback()

    # Neon PgBouncer transaction pooling requires disabling asyncpg prepared statement cache
    if "-pooler." in (parts.hostname or ""):
        connect_args["statement_cache_size"] = 0

    clean_query = urlencode({k: v[0] for k, v in query.items() if v})
    clean_url = urlunsplit((parts.scheme, parts.netloc, parts.path, clean_query, parts.fragment))
    return clean_url, connect_args


def create_engine_from_url(raw_url: str) -> AsyncEngine:
    url, connect_args = normalize_async_url(raw_url)
    _ensure_sqlite_dir(url)
    kwargs: dict = {"echo": False, "future": True, "connect_args": connect_args}
    if not url.startswith("sqlite"):
        # Neon serverless scales to zero & resumes; pre-ping + recycle prevents stale connections
        kwargs["pool_pre_ping"] = True
        kwargs["pool_recycle"] = 300
        kwargs["pool_size"] = 5
        kwargs["max_overflow"] = 10

    eng = create_async_engine(url, **kwargs)

    if url.startswith("sqlite"):
        @event.listens_for(eng.sync_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()

    return eng


settings = get_settings()
engine = create_engine_from_url(settings.effective_database_url)
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    """Ensure tables exist (migrations should be run via Alembic against Neon Postgres)."""
    from app.models import models  # noqa: F401

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
