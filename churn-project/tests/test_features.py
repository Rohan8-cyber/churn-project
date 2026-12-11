from src.features import FEATURES, load_features


def test_feature_engineering():
    df = load_features()
    assert len(df) == 7043 and df["TotalCharges"].isna().sum() == 0
    assert set(FEATURES) <= set(df.columns) and "gender" not in FEATURES
    assert df["num_addons"].between(0, 6).all()
    assert df["tenure_group"].nunique() == 4
    assert (df["avg_spend_per_service"] > 0).all()
