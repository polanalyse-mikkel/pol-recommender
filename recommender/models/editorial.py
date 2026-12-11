import orjson
import polars as pl
from psycopg.rows import dict_row

import recommender.pol_connector as pc
from recommender.models.nonpersonal import PoolRecommender
from recommender.utils.helpers import coerce_uuid


class EditorialRecommender(PoolRecommender):
    def __init__(self, editorial_id: str) -> None:
        self.editorial_id = coerce_uuid(editorial_id)
        self._name = self.__class__.__name__
        self.users: set[str] = set()
        self.user_type: str | None = None

        super().__init__(pool=[])

        self._store_init_params(locals())

    def fit(self, interactions: pl.DataFrame | None = None) -> "EditorialRecommender":
        editorial_query = """
            SELECT
                editorial_id,
                editorial_name,
                user_type,
                articles,
                expire_at
            FROM politiken_ia_prv.recommendation_editorials
            WHERE editorial_status in ('pending', 'active')
              AND editorial_id = %s
              AND expire_at > GETDATE()
        """

        users_query = """
            SELECT sso_id
            FROM politiken_ia_prv.recommendation_editorial_users
            WHERE editorial_id = %s
        """

        with pc.connect(row_factory=dict_row) as conn:
            row = conn.execute(editorial_query, [str(self.editorial_id)]).fetchone()

            if not row:
                raise ValueError(
                    f"No pending or active editorial recommendation found for {self.editorial_id}."
                )

            user_rows = conn.execute(users_query, [str(self.editorial_id)]).fetchall()

        self._name = row["editorial_name"]
        self.user_type = row["user_type"]
        self.users = {r["sso_id"] for r in user_rows} if user_rows else set()
        self.pool = [int(x) for x in orjson.loads(row["articles"])]
        self.expire_at = row["expire_at"]

        super().fit(interactions)
        return self

    def can_recommend(self, user_id: str | None) -> bool:
        if self.user_type == "anonymous":
            return user_id is None

        if self.user_type == "subscribers":
            return user_id is not None and user_id in self.users

        return False

    @property
    def name(self) -> str:
        return self._name

    @property
    def category(self) -> str:
        return "editorial"


if __name__ == "__main__":
    editorial_id = "cc4700dd-fdd0-49c2-be51-13ed9bd2f59f"
    model = EditorialRecommender(editorial_id)
    model.fit()
    print(model.users)
    print(model.recommend(user_id="some-user-id"))
