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
        query = """
            SELECT
                editorial_id,
                editorial_name,
                user_type,
                users,
                articles,
                expire_at
            FROM politiken_ia_prv.recommendation_editorials
            WHERE editorial_status in ('pending', 'active')
              AND editorial_id = %s
              AND expire_at > GETDATE ()
        """
        with pc.connect(row_factory=dict_row) as conn:
            row = conn.execute(query, [str(self.editorial_id)]).fetchone()

        if not row:
            raise ValueError(
                f"No pending or active editorial recommendation found for {self.editorial_id}."
            )

        self._name = row["editorial_name"]
        self.user_type = row["user_type"]
        self.users = set(orjson.loads(row["users"])) if row["users"] else set()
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
    editorial_id = "259e1ca4-9cff-4f46-a8fa-c9ceb7735172"
    model = EditorialRecommender(editorial_id)
    model.fit()
    print(model.recommend(user_id="some-user-id"))
