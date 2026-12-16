"""Pipeline tests. They need neither PostgreSQL nor a running server: run `python -m pytest`."""
import joblib
import numpy as np
import pandas as pd

import config
from ml_pipeline import ALL_FEATURES, apply_label_mapping, build_rf_pipeline, run_prediction

MOCK_ROW = {feat: 1.0 for feat in ALL_FEATURES}


def test_label_mapping_collapses_to_binary_classes():
    df = pd.DataFrame({"stress_val": ["F_Great", "Neutral", "V_Stressed"],
                       "fatigue_val": ["No", "Avg", "V_High"]})
    out = apply_label_mapping(df)
    assert out["stress_val_mapped"].tolist() == ["Not_Stressed", "Not_Stressed", "Stressed"]
    assert out["fatigue_val_mapped"].tolist() == ["Not_Fatigued", "Fatigued", "Fatigued"]


def test_prediction_falls_back_to_global_model():
    res = run_prediction(MOCK_ROW, user_id="user_without_a_model")
    assert "error" not in res, res
    assert res["model_used"] == "GLOBAL"
    assert set(res["predictions"]) == {"stress_val", "fatigue_val"}


def test_prediction_prefers_the_user_model(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path))
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, len(ALL_FEATURES))), columns=ALL_FEATURES)
    y = pd.DataFrame({"stress_val_mapped": ["Stressed", "Not_Stressed"] * 20,
                      "fatigue_val_mapped": ["Fatigued"] * 20 + ["Not_Fatigued"] * 20})
    pipe = build_rf_pipeline().fit(X, y)
    joblib.dump({"pipeline": pipe, "features": ALL_FEATURES, "targets": list(y.columns)},
                config.get_user_model_path("demo"))

    res = run_prediction(MOCK_ROW, user_id="demo")
    assert "error" not in res, res
    assert res["model_used"] == "LOCAL (demo)"
    assert res["predictions"]["stress_val"] in {"Stressed", "Not_Stressed"}
