"""Dataset loader for getting user-item interactions from Redshift."""

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from psycopg import Connection
from psycopg.rows import tuple_row

import recommender.pol_connector as pc

LOCAL_TIMEZONE = ZoneInfo("Europe/Copenhagen")


def generate_synthetic_interactions(
    n_users: int = 100, n_items: int = 50, interactions: int = 500, seed=42
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    user_ids = rng.integers(0, n_users, size=interactions)
    item_ids = rng.integers(0, n_items, size=interactions)

    return pl.DataFrame({"user_id": user_ids, "item_id": item_ids})


def get_pageview_interactions(
    start_date: str,
    end_date: str,
    *,
    filter_active: bool = False,
) -> pl.DataFrame:
    if end_date < start_date:
        raise ValueError("end_date must be >= start_date")

    churn_filter = "and is_churned = false" if filter_active else ""
    query = f"""
    with users as (
        select distinct sso_id, sso_id_hash
        from politiken_ia_prv.subscriptions_mv
        where sso_id != 'none'
        {churn_filter}
        union all
        select sso_id, sso_id_hash
        from politiken_ia_prv.internal_recommendation_users
    ), items as (
        select distinct article_id
        from politiken_ia_prv.articles_mv
    )
    select
        event_date::date as event_date,
        users.sso_id::varchar as user_id,
        listagg(pv.article_id::int, ',')    as item_ids
    from politiken_ia_prv.layer_one_sso_articles pv
    join users on pv.sso_id_hash = users.sso_id_hash
    join items on pv.article_id = items.article_id
    where event_date between '{start_date}' and '{end_date}'
    group by event_date, user_id
    """
    with pc.connect(row_factory=tuple_row) as conn:
        return (
            pl.read_database(query, conn, schema_overrides={"user_id": pl.Utf8})
            .with_columns(pl.col("item_ids").str.split(","))
            .explode("item_ids")
            .rename({"item_ids": "item_id"})
            .with_columns(pl.col("item_id").cast(pl.UInt32))
        )


def _clear_old_cache(cache_dir: Path, days_to_keep: int = 1) -> None:
    """Clear old cache files in the cache directory."""
    if not cache_dir.exists():
        return

    cutoff_date = datetime.now(LOCAL_TIMEZONE) - timedelta(days=days_to_keep)
    for file in cache_dir.iterdir():
        if (
            file.is_file()
            and file.suffix == ".parquet"
            and (
                datetime.fromtimestamp(file.stat().st_mtime, LOCAL_TIMEZONE)
                < cutoff_date
            )
        ):
            file.unlink()


def get_pageview_interactions_cached(
    start_date: str,
    end_date: str,
    *,
    filter_active: bool = False,
    days_to_keep: int = 1,
) -> pl.DataFrame:
    if end_date < start_date:
        raise ValueError("end_date must be >= start_date")

    start_date_dt = datetime.fromisoformat(start_date).date()
    end_date_dt = datetime.fromisoformat(end_date).date()

    cache_dir = Path(__file__).parent.parent / ".cache"
    _clear_old_cache(cache_dir, days_to_keep=days_to_keep)
    cache_dir.mkdir(exist_ok=True)
    cache_file = (
        cache_dir
        / f"pageview_interactions_{start_date}_{end_date}_{filter_active}.parquet"
    )

    today = datetime.now(LOCAL_TIMEZONE).date()
    yesterday = today - timedelta(days=1)
    yesterday_str = yesterday.isoformat()
    today_str = today.isoformat()

    if cache_file.exists():
        historical = pl.read_parquet(cache_file).filter(
            pl.col("event_date").is_between(pl.lit(start_date_dt), pl.lit(end_date_dt))
            & (pl.col("event_date") < pl.lit(yesterday))
        )
        recent_start = max(start_date, yesterday_str)
        recent_end = min(end_date, today_str)
        if end_date < yesterday_str or recent_start > recent_end:
            return historical
        current = get_pageview_interactions(
            recent_start,
            recent_end,
            filter_active=filter_active,
        )
        return pl.concat([historical, current])

    else:
        full_df = get_pageview_interactions(
            start_date,
            end_date,
            filter_active=filter_active,
        )
        full_df.write_parquet(cache_file)
        return full_df


def get_users(filter_active: bool = True) -> list[str]:
    active_filter = "where has_active_subscription = true" if filter_active else ""
    query = f"""
    select sso_id
    from politiken_ia_prv.accounts_mv
    {active_filter}
    union all
    select sso_id
    from politiken_ia_prv.internal_recommendation_users
    """
    with pc.connect() as conn:
        users = pl.read_database(query, conn)
    return users["sso_id"].to_list()


def list_pending_editorial_recommendations(user_type: str) -> list[tuple[str, str]]:
    if user_type not in ("anonymous", "subscribers"):
        raise ValueError(
            f"user_type must be either 'anonymous' or 'subscriber', not {user_type}"
        )
    query = """
        SELECT editorial_id, editorial_name
        FROM politiken_ia_prv.recommendation_editorials
        WHERE editorial_status in ('pending', 'active')
          and GETDATE()::timestamptz <= expire_at
          and user_type = %s
        ORDER BY created_at
    """
    with pc.connect(row_factory=tuple_row) as conn, conn.cursor() as cur:
        cur.execute(query, (user_type,))
        rows = cur.fetchall()
    return rows


def set_editorial_recommendation_status(
    conn: Connection, editorial_id: str, status: str
) -> None:
    query = """
        UPDATE politiken_ia_prv.recommendation_editorials
        SET editorial_status = %s
        WHERE editorial_id = %s
    """
    conn.execute(query, (status, editorial_id))


if __name__ == "__main__":
    import time

    start_date = "2025-12-11"
    end_date = "2026-12-11"

    _clear_old_cache(Path(__file__).parent.parent / ".cache", days_to_keep=0)

    pv_start = time.perf_counter()
    interactions = get_pageview_interactions_cached(start_date, end_date)
    pv_end = time.perf_counter()
    print(f"Pageview interactions fetched in {pv_end - pv_start:.2f} seconds")

    cached_pv_start = time.perf_counter()
    interactions_cached = get_pageview_interactions_cached(start_date, end_date)
    cached_pv_end = time.perf_counter()
    print(
        f"Cached pageview interactions fetched in {cached_pv_end - cached_pv_start:.2f} seconds"
    )

    print(interactions.head())
    print(interactions.height)

    print(interactions_cached.head())
    print(interactions_cached.height)
