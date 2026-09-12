"""Read-only prediction parity check for the deployed expanded60k bundle."""
import json

import numpy as np
import pandas as pd

from sii_pipeline.catalog import CATALOG_ITEMS
from sii_pipeline.meta_model import FEATURE_NAMES, load_meta_model
from sii_pipeline.recommendation import rank_products, _rating_style_features
from scripts.train_meta_model import RATINGS_PATH, stable_bucket, category_scores
from scripts.train_expanded_meta_model import OUTPUT
from scripts.tune_ranking_policy import artifact_probability


def main():
    trained = json.loads((OUTPUT / "meta_model.json").read_text(encoding="utf-8"))
    deployed = load_meta_model()
    # La politica di ammissione può cambiare senza riaddestrare il modello.
    for field in ("model_version", "feature_names", "coefficients", "feature_means",
                  "feature_scales", "intercept", "base_artifacts"):
        assert deployed[field] == trained[field], field
    data = dict(np.load(OUTPUT / "classification.npz", allow_pickle=False))
    # Check a fixed spread of profiles, not selected based on prediction outcome.
    test_indices = np.flatnonzero(data["splits"] == "test")[::100]
    frame = pd.read_csv(RATINGS_PATH, dtype={"user_id": str, "item_id": str})
    histories = {u: dict(zip(g.item_id, g.rating)) for u, g in frame.groupby("user_id") if u in set(data["users"][test_indices])}
    catalog = {str(item["item_id"]): item for item in CATALOG_ITEMS}
    categories = {i: str(row["category"]) for i, row in catalog.items()}
    max_error = 0.
    for idx in test_indices:
        user, item_id = str(data["users"][idx]), str(data["items"][idx])
        history = {i: r for i, r in histories[user].items() if i != item_id and i in catalog}
        ordered = sorted(history, key=lambda i: stable_bucket(f"{user}:history:{i}", buckets=1_000_003))
        count = stable_bucket(f"{user}:observed-count", buckets=len(ordered) + 1)
        observed = {i: history[i] for i in ordered[:count]}
        affinities = category_scores(observed, categories, rating_center=_rating_style_features(observed)["rating_center"])
        # Deliberately no injected support/popularity: exercise deployed loaders.
        row = rank_products([catalog[item_id]], affinities, set(observed), user_ratings=observed)[0]
        actual_features = np.array([row["meta_model_features"][name] for name in FEATURE_NAMES])
        np.testing.assert_allclose(actual_features, data["x"][idx], atol=1e-10, rtol=1e-10)
        expected = artifact_probability(trained, data["x"][idx:idx+1])[0]
        error = abs(expected - row["meta_model_score"])
        max_error = max(max_error, error)
        np.testing.assert_allclose(row["meta_model_score"], expected, atol=1e-12)
        contributions = row["meta_model_feature_contributions"]
        np.testing.assert_allclose(row["meta_model_intercept"] + sum(contributions.values()), row["meta_model_logit"], atol=1e-12)
    print(json.dumps(dict(version=trained["model_version"], profiles_checked=len(test_indices),
        feature_parity=True, max_probability_error=max_error, threshold=deployed["decision_threshold"]), indent=2))


if __name__ == "__main__":
    main()
