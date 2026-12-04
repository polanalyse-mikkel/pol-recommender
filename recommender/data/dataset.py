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
    end_date: str | None = None,
    *,
    filter_active: bool = False,
) -> pl.DataFrame:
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
    group by user_id
    """
    with pc.connect(row_factory=tuple_row) as conn:
        return (
            pl.read_database(query, conn, schema_overrides={"user_id": pl.Utf8})
            .with_columns(pl.col("item_ids").str.split(","))
            .explode("item_ids")
            .rename({"item_ids": "item_id"})
            .with_columns(pl.col("item_id").cast(pl.UInt32))
        )


def get_pageview_interactions_cached(
    start_date: str,
    end_date: str | None = None,
    *,
    filter_active: bool = False,
) -> pl.DataFrame:
    cache_dir = Path(__file__).parent.parent / ".cache"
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
            pl.col("event_date").is_between(start_date, end_date)
            & (pl.col("event_date") < yesterday)
        )
    else:
        full_df = get_pageview_interactions(
            start_date,
            end_date,
            filter_active=filter_active,
        )
        full_df.write_parquet(cache_file)
        historical = full_df.filter(pl.col("event_date") < yesterday)

    current = get_pageview_interactions(
        yesterday_str,
        today_str,
        filter_active=filter_active,
    )
    return pl.concat([historical, current])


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
    # print(list_pending_editorial_recommendations())
    # print(get_pageview_interactions("2025-09-01"))
    start_date = "2025-06-01"
    end_date = "2026-06-01"
    interactions = get_pageview_interactions(start_date, end_date)
    print(interactions.head())
    print(interactions.height)
