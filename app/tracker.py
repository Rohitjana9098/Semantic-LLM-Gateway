import sqlite3
from datetime import datetime, timezone
from app.config import SQLITE_DB_PATH


def init_db() -> None:
    """Create the SQLite metrics table if it does not already exist."""
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS request_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            prompt TEXT NOT NULL,
            cache_status TEXT NOT NULL,
            similarity REAL,
            complexity_score INTEGER,
            route_tier TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            prompt_tokens INTEGER NOT NULL,
            completion_tokens INTEGER NOT NULL,
            total_tokens INTEGER NOT NULL,
            tokens_saved INTEGER NOT NULL,
            baseline_cost_usd REAL NOT NULL,
            actual_cost_usd REAL NOT NULL,
            saved_usd REAL NOT NULL,
            saved_inr REAL NOT NULL,
            latency_ms REAL NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def log_request(
    prompt: str,
    cache_status: str,
    similarity: float | None,
    complexity_score: int | None,
    route_tier: str,
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    tokens_saved: int,
    baseline_cost_usd: float,
    actual_cost_usd: float,
    saved_usd: float,
    saved_inr: float,
    latency_ms: float,
) -> None:
    """Insert a single gateway request record into SQLite."""
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()

    timestamp = datetime.now(timezone.utc).isoformat()

    cursor.execute("""
        INSERT INTO request_logs (
            timestamp, prompt, cache_status, similarity, complexity_score,
            route_tier, provider, model, prompt_tokens, completion_tokens,
            total_tokens, tokens_saved, baseline_cost_usd, actual_cost_usd,
            saved_usd, saved_inr, latency_ms
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        timestamp,
        prompt,
        cache_status,
        similarity,
        complexity_score,
        route_tier,
        provider,
        model,
        int(prompt_tokens),
        int(completion_tokens),
        int(total_tokens),
        int(tokens_saved),
        float(baseline_cost_usd),
        float(actual_cost_usd),
        float(saved_usd),
        float(saved_inr),
        float(latency_ms),
    ))

    conn.commit()
    conn.close()


def get_summary_metrics() -> dict:
    """Return aggregate gateway statistics for the dashboard."""
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            COUNT(*) AS total_requests,
            SUM(CASE WHEN cache_status = 'HIT' THEN 1 ELSE 0 END) AS cache_hits,
            SUM(CASE WHEN route_tier = 'FAST' THEN 1 ELSE 0 END) AS fast_routes,
            SUM(CASE WHEN route_tier = 'HEAVY' THEN 1 ELSE 0 END) AS heavy_routes,
            COALESCE(SUM(total_tokens), 0) AS total_tokens_used,
            COALESCE(SUM(tokens_saved), 0) AS total_tokens_saved,
            COALESCE(SUM(baseline_cost_usd), 0.0) AS total_baseline_usd,
            COALESCE(SUM(actual_cost_usd), 0.0) AS total_actual_usd,
            COALESCE(SUM(saved_usd), 0.0) AS total_saved_usd,
            COALESCE(SUM(saved_inr), 0.0) AS total_saved_inr,
            COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
        FROM request_logs
    """)

    row = cursor.fetchone()
    conn.close()

    total_requests = row[0] or 0
    cache_hits = row[1] or 0
    hit_rate = round((cache_hits / total_requests) * 100, 2) if total_requests > 0 else 0.0

    return {
        "total_requests": total_requests,
        "cache_hits": cache_hits,
        "cache_misses": total_requests - cache_hits,
        "cache_hit_rate_pct": hit_rate,
        "fast_routes": row[2] or 0,
        "heavy_routes": row[3] or 0,
        "total_tokens_used": int(row[4]),
        "total_tokens_saved": int(row[5]),
        "total_baseline_usd": round(row[6], 6),
        "total_actual_usd": round(row[7], 6),
        "total_saved_usd": round(row[8], 6),
        "total_saved_inr": round(row[9], 4),
        "avg_latency_ms": round(row[10], 2),
    }


def get_recent_logs(limit: int = 20) -> list[dict]:
    """Fetch the most recent request logs for the dashboard table."""
    conn = sqlite3.connect(SQLITE_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM request_logs
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))

    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows
