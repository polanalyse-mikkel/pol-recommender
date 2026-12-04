import datetime
import random
import time
import uuid
from typing import TypedDict
from zoneinfo import ZoneInfo

import orjson

import recommender.pol_connector as pc
from recommender.data.dataset import (
    get_pageview_interactions,
    get_users,
    list_pending_editorial_recommendations,
)
from recommender.data.upload import (
    activate_editorial,
    end_active_runs_and_models,
    expire_old_editorials,
    insert_models,
    insert_recommendation_lists,
    insert_recommendation_run,
)
from recommender.models import (
    CFRecommenderFiltered,
    EditorialRecommender,
    RecommenderBase,
)
from recommender.schemas.recommendation_list import RecommendationList
from recommender.utils import candidates, s3
from recommender.utils.export import format_exo_export_payload
from recommender.utils.logging import get_run_logger
from recommender.utils.sanitizers import RecImpressionSanitizer

INTERACTION_LOOKBACK_DAYS = 365
CONTROL_GROUP_FRACTION = 0


class UserState(TypedDict):
    model_ids: list[uuid.UUID]
    model_names: list[str]


def main() -> None:
    random.seed(42)
    run_id = uuid.uuid4()
    logger = get_run_logger("recommender.generate", str(run_id))
    total_start = time.perf_counter()

    today = datetime.datetime.now(ZoneInfo("Europe/Copenhagen")).date()
    start_date = (
        today - datetime.timedelta(days=INTERACTION_LOOKBACK_DAYS)
    ).isoformat()
    end_date = today.isoformat()

    logger.info(
        "Recommender job started",
        extra={
            "event": "job_started",
            "lookback_days": INTERACTION_LOOKBACK_DAYS,
            "control_group_fraction": CONTROL_GROUP_FRACTION,
            "random_seed": 42,
            "training_start": start_date,
            "training_end": end_date,
        },
    )

    try:
        subscriber_models_with_weights: list[tuple[RecommenderBase, float]] = [
            (
                CFRecommenderFiltered(
                    iterations=30,
                    min_user_pv=25,
                    max_user_pv=5000,
                    min_item_pv=1000,
                    max_item_pv=100_000,
                ),
                1,
            ),
        ]

        anonymous_editorial_models = list_pending_editorial_recommendations("anonymous")
        logger.info(
            "Loaded pending anonymous editorials",
            extra={
                "event": "anonymous_editorials_loaded",
                "count": len(anonymous_editorial_models),
            },
        )

        if len(anonymous_editorial_models) > 1:
            logger.warning(
                "Multiple anonymous editorials exist, defaulting to the oldest",
                extra={
                    "event": "multiple_anonymous_editorials",
                    "count": len(anonymous_editorial_models),
                },
            )

        anonymous_model = (
            EditorialRecommender(anonymous_editorial_models[0][0])
            if anonymous_editorial_models
            else None
        )

        interactions_start = time.perf_counter()
        interactions = get_pageview_interactions(start_date, end_date)
        logger.info(
            "Loaded pageview interactions",
            extra={
                "event": "interactions_loaded",
                "training_start": start_date,
                "training_end": end_date,
                "num_interactions": len(interactions),
                "duration_seconds": round(time.perf_counter() - interactions_start, 3),
            },
        )

        users_start = time.perf_counter()
        users = get_users()
        logger.info(
            "Loaded users",
            extra={
                "event": "users_loaded",
                "num_users": len(users),
                "duration_seconds": round(time.perf_counter() - users_start, 3),
            },
        )

        sanitizer = RecImpressionSanitizer()

        candidates_start = time.perf_counter()
        candidate_list = candidates.get_last_month_candidates()
        logger.info(
            "Loaded candidate list",
            extra={
                "event": "candidates_loaded",
                "num_candidates": len(candidate_list),
                "duration_seconds": round(time.perf_counter() - candidates_start, 3),
            },
        )

        editorial_recommendation_ids = list_pending_editorial_recommendations(
            "subscribers"
        )
        logger.info(
            "Loaded pending subscriber editorials",
            extra={
                "event": "subscriber_editorials_loaded",
                "count": len(editorial_recommendation_ids),
            },
        )

        for edi_id, _ in editorial_recommendation_ids:
            subscriber_models_with_weights.append((EditorialRecommender(edi_id), 1.0))

        subscriber_models = [model for model, _ in subscriber_models_with_weights]

        logger.info(
            "Prepared subscriber models",
            extra={
                "event": "subscriber_models_prepared",
                "num_subscriber_models": len(subscriber_models),
                "has_anonymous_model": anonymous_model is not None,
            },
        )

        for model in subscriber_models:
            fit_start = time.perf_counter()
            logger.info(
                "Fitting model",
                extra={
                    "event": "model_fit_started",
                    "model_id": str(model.model_id),
                    "model_name": model.name,
                },
            )
            try:
                model.fit(interactions)
            except Exception:
                logger.exception(
                    "Model fit failed",
                    extra={
                        "event": "model_fit_failed",
                        "model_id": str(model.model_id),
                        "model_name": model.name,
                    },
                )
                raise

            logger.info(
                "Finished fitting model",
                extra={
                    "event": "model_fit_finished",
                    "model_id": str(model.model_id),
                    "model_name": model.name,
                    "duration_seconds": round(time.perf_counter() - fit_start, 3),
                },
            )

        if anonymous_model:
            fit_start = time.perf_counter()
            logger.info(
                "Fitting anonymous model",
                extra={
                    "event": "model_fit_started",
                    "model_id": str(anonymous_model.model_id),
                    "model_name": anonymous_model.name,
                },
            )
            try:
                anonymous_model.fit(interactions)
            except Exception:
                logger.exception(
                    "Anonymous model fit failed",
                    extra={
                        "event": "model_fit_failed",
                        "model_id": str(anonymous_model.model_id),
                        "model_name": anonymous_model.name,
                    },
                )
                raise

            logger.info(
                "Finished fitting anonymous model",
                extra={
                    "event": "model_fit_finished",
                    "model_id": str(anonymous_model.model_id),
                    "model_name": anonymous_model.name,
                    "duration_seconds": round(time.perf_counter() - fit_start, 3),
                },
            )

        sampled_users = random.sample(
            users, int(len(users) * (1 - CONTROL_GROUP_FRACTION))
        )
        sampled_users_set = set(sampled_users)
        control_group_users = {
            user_id for user_id in users if user_id not in sampled_users_set
        }

        logger.info(
            "Prepared sampled and control groups",
            extra={
                "event": "user_groups_prepared",
                "num_sampled_users": len(sampled_users),
                "num_control_group_users": len(control_group_users),
            },
        )

        subscriber_recommendations: dict[str, RecommendationList] = {}
        user_states: dict[str, UserState] = {}

        recommendation_start = time.perf_counter()
        logger.info(
            "Generating recommendations for sampled users",
            extra={
                "event": "subscriber_recommendations_started",
                "num_sampled_users": len(sampled_users),
            },
        )

        empty_sampled_lists = 0

        for user_id in sampled_users:
            eligible_models_with_weights = [
                (model, weight)
                for model, weight in subscriber_models_with_weights
                if model.can_recommend(user_id)
            ]

            if len(eligible_models_with_weights) == 0:
                subscriber_recommendations[user_id] = RecommendationList(
                    recommendations=[]
                )
                user_states[user_id] = {"model_ids": [], "model_names": []}
                empty_sampled_lists += 1
                continue

            eligible_models = [model for model, _ in eligible_models_with_weights]
            eligible_weights = [weight for _, weight in eligible_models_with_weights]

            model = random.choices(eligible_models, weights=eligible_weights, k=1)[0]

            recs = model.recommend(
                user_id,
                k=25,
                candidates=candidate_list,
                filter_already_liked_items=True,
            )
            recs = sanitizer(user_id, recs).top_k(5)
            subscriber_recommendations[user_id] = recs

            model_id_state = [model.model_id for model in eligible_models]
            model_name_state = [model.name for model in eligible_models]
            user_states[user_id] = {
                "model_ids": model_id_state,
                "model_names": model_name_state,
            }

        logger.info(
            "Finished generating recommendations for sampled users",
            extra={
                "event": "subscriber_recommendations_finished",
                "num_recommendation_lists": len(subscriber_recommendations),
                "num_empty_recommendation_lists": empty_sampled_lists,
                "duration_seconds": round(
                    time.perf_counter() - recommendation_start, 3
                ),
            },
        )

        control_start = time.perf_counter()
        for user_id in control_group_users:
            subscriber_recommendations[user_id] = RecommendationList(recommendations=[])
            eligible_models = [
                model for model in subscriber_models if model.can_recommend(user_id)
            ]
            model_id_state = [model.model_id for model in eligible_models]
            model_name_state = [model.name for model in eligible_models]
            user_states[user_id] = {
                "model_ids": model_id_state,
                "model_names": model_name_state,
            }

        logger.info(
            "Created control group entries",
            extra={
                "event": "control_group_created",
                "num_control_group_users": len(control_group_users),
                "duration_seconds": round(time.perf_counter() - control_start, 3),
                "num_total_recommendation_lists": len(subscriber_recommendations),
            },
        )

        anonymous_recommendations = (
            anonymous_model.recommend(None) if anonymous_model else None
        )
        logger.info(
            "Generated anonymous recommendations",
            extra={
                "event": "anonymous_recommendations_generated",
                "has_anonymous_model": anonymous_model is not None,
                "num_recommendations": (
                    len(anonymous_recommendations)
                    if anonymous_recommendations is not None
                    else 0
                ),
            },
        )

        payload = format_exo_export_payload(
            subscriber_recommendations=subscriber_recommendations,
            anonymous_recommendations=anonymous_recommendations,
        )
        body = orjson.dumps(payload)

        logger.info(
            "Formatted export payload",
            extra={
                "event": "payload_formatted",
                "payload_size_bytes": len(body),
            },
        )

        tmp_models = list(subscriber_models)
        if anonymous_model:
            tmp_models.append(anonymous_model)
        all_models = list({model.model_id: model for model in tmp_models}.values())

        db_start = time.perf_counter()
        with pc.connect() as conn:
            try:
                logger.info(
                    "Starting database transaction",
                    extra={"event": "db_transaction_started"},
                )

                end_active_runs_and_models(conn)

                insert_recommendation_run(
                    conn,
                    run_id,
                    training_start=start_date,
                    training_end=end_date,
                    num_interactions=len(interactions),
                    verbose=True,
                )

                insert_models(conn, all_models, run_id, verbose=True)

                insert_recommendation_lists(
                    conn,
                    subscriber_recommendations,
                    user_states,
                    control_group_users,
                    run_id,
                    verbose=True,
                )

                expire_old_editorials(conn)

                for model in subscriber_models:
                    if isinstance(model, EditorialRecommender):
                        activate_editorial(conn, model.editorial_id)
                if anonymous_model:
                    activate_editorial(conn, anonymous_model.editorial_id)

                key = f"inbox2/{run_id}.json"
                s3.upload_to_s3(key, body)
                logger.info(
                    "Uploaded payload to S3",
                    extra={
                        "event": "s3_upload_finished",
                        "s3_key": key,
                        "payload_size_bytes": len(body),
                    },
                )

                conn.commit()
                logger.info(
                    "Committed database transaction",
                    extra={
                        "event": "db_transaction_committed",
                        "num_models": len(all_models),
                        "num_recommendation_lists": len(subscriber_recommendations),
                        "duration_seconds": round(time.perf_counter() - db_start, 3),
                    },
                )

            except Exception:
                conn.rollback()
                logger.exception(
                    "Database transaction failed and was rolled back",
                    extra={
                        "event": "db_transaction_failed",
                        "duration_seconds": round(time.perf_counter() - db_start, 3),
                    },
                )
                raise

        logger.info(
            "Recommender job finished",
            extra={
                "event": "job_finished",
                "duration_seconds": round(time.perf_counter() - total_start, 3),
                "num_models": len(all_models),
                "num_recommendation_lists": len(subscriber_recommendations),
            },
        )

    except Exception:
        logger.exception(
            "Recommender job failed",
            extra={
                "event": "job_failed",
                "duration_seconds": round(time.perf_counter() - total_start, 3),
            },
        )
        raise


if __name__ == "__main__":
    main()
