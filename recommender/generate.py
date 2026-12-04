import datetime
import random
import uuid
import warnings
from typing import TypedDict

import orjson
from tqdm import tqdm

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
from recommender.models.s3recommender import S3Recommender
from recommender.schemas.recommendation_list import RecommendationList
from recommender.utils import candidates, s3
from recommender.utils.export import format_exo_export_payload
from recommender.utils.sanitizers import RecImpressionSanitizer

INTERACTION_LOOKBACK_DAYS = 365
CONTROL_GROUP_FRACTION = 0


class UserState(TypedDict):
    model_ids: list[uuid.UUID]
    model_names: list[str]


def main() -> None:
    random.seed(42)
    run_id = uuid.uuid4()

    # s3_recommender_key = "s3-recommender/pool.json"
    # s3_model = S3Recommender(s3_recommender_key, randomize_order=True)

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

    # anonymous model
    anonymous_editorial_models = list_pending_editorial_recommendations("anonymous")
    if len(anonymous_editorial_models) > 1:
        warnings.warn("Multiple anonymous editorials exist, defaulting to the oldest")
    anonymous_model = (
        EditorialRecommender(anonymous_editorial_models[0][0])
        if anonymous_editorial_models
        else None
    )

    # load pageview interactions
    start_date = (
        datetime.date.today() - datetime.timedelta(days=INTERACTION_LOOKBACK_DAYS)
    ).isoformat()
    end_date = datetime.date.today().isoformat()

    # TODO: add retry logic
    interactions = get_pageview_interactions(start_date, end_date)

    users = get_users()
    sanitizer = RecImpressionSanitizer()
    candidate_list = candidates.get_last_month_candidates()

    # init pending subscriber editorial models
    editorial_recommendation_ids = list_pending_editorial_recommendations("subscribers")
    for edi_id, _ in editorial_recommendation_ids:
        subscriber_models_with_weights.append((EditorialRecommender(edi_id), 1.0))

    subscriber_models = [model for model, _ in subscriber_models_with_weights]

    # fit models
    for model in subscriber_models:
        model.fit(interactions)

    if anonymous_model:
        anonymous_model.fit(interactions)

    sampled_users = random.sample(users, int(len(users) * (1 - CONTROL_GROUP_FRACTION)))
    sampled_users_set = set(sampled_users)
    control_group_users = {
        user_id for user_id in users if user_id not in sampled_users_set
    }

    subscriber_recommendations: dict[str, RecommendationList] = {}
    user_states: dict[str, UserState] = {}

    # Generate recommendations for sampled users
    for user_id in tqdm(
        sampled_users, desc="Generating recommendations for sampled users"
    ):
        eligible_models_with_weights = [
            (model, weight)
            for model, weight in subscriber_models_with_weights
            if model.can_recommend(user_id)
        ]

        if len(eligible_models_with_weights) == 0:
            subscriber_recommendations[user_id] = RecommendationList(recommendations=[])
            user_states[user_id] = {"model_ids": [], "model_names": []}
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

    # Create empty recommendation lists for control group users
    for user_id in tqdm(control_group_users, desc="Creating control group entries"):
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

    # Generate anonymous recommendations
    anonymous_recommendations = (
        anonymous_model.recommend(None) if anonymous_model else None
    )

    payload = format_exo_export_payload(
        subscriber_recommendations=subscriber_recommendations,
        anonymous_recommendations=anonymous_recommendations,
    )
    body = orjson.dumps(payload)

    # list of all models (deduped)
    tmp_models = list(subscriber_models)
    if anonymous_model:
        tmp_models.append(anonymous_model)
    all_models = list({model.model_id: model for model in tmp_models}.values())

    with pc.connect() as conn:
        try:
            # End active runs and their models
            end_active_runs_and_models(conn)

            # Insert new recommendation run
            insert_recommendation_run(
                conn,
                run_id,
                training_start=start_date,
                training_end=end_date,
                num_interactions=len(interactions),
                verbose=True,
            )

            # Insert new models as active
            insert_models(conn, all_models, run_id, verbose=True)

            # Insert recommendation lists
            insert_recommendation_lists(
                conn,
                subscriber_recommendations,
                user_states,
                control_group_users,
                run_id,
                verbose=True,
            )

            # Expire old editorials
            # TODO: Investigate modified_at time drift bug
            expire_old_editorials(conn)

            # Activate newly used editorials
            for model in subscriber_models:
                if isinstance(model, EditorialRecommender):
                    activate_editorial(conn, model.editorial_id)
            if anonymous_model:
                activate_editorial(conn, anonymous_model.editorial_id)

            # Upload to S3 for Steen
            key = f"inbox2/{run_id}.json"
            s3.upload_to_s3(key, body)

            # Commit transaction
            conn.commit()

        except Exception as e:
            # Rollback on error
            conn.rollback()
            raise e


if __name__ == "__main__":
    main()
