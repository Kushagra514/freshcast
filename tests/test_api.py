from pathlib import Path

import pytest

pytest.importorskip("fastapi")
if not Path("data/artifacts/serving.json").exists():
    pytest.skip("needs pipeline artifacts (run freshcast.pipeline)", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from freshcast.api import app, state  # noqa: E402

client = TestClient(app)


def _pair():
    ids = state().panel.ids
    return int(ids["store_id"][0]), int(ids["product_id"][0])


def test_forecast_shape_and_monotone_quantiles():
    s, p = _pair()
    f = client.get(f"/forecast/{s}/{p}").json()
    assert len(f["p50"]) == 7
    assert all(a <= b + 1e-9 for a, b in zip(f["p10"], f["p90"], strict=True))


def test_whatif_discount_raises_demand_and_validates():
    s, p = _pair()
    r = client.post("/whatif", json={"store_id": s, "product_id": p, "discount": 0.7}).json()
    assert r["demand_change_pct"] > 0
    assert client.post("/whatif", json={"store_id": s, "product_id": p, "discount": 5}).status_code == 422
    assert client.get("/forecast/999999/1").status_code == 404
