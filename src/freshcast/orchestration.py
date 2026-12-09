"""Dagster asset graph: the nightly replenishment run as software-defined assets.

    uv run dagster dev -m freshcast.orchestration      # UI on :3000, materialise / schedule

raw_panel -> nightly_plan (recovery, models, calibration, orders, simulation, artifacts)
          -> drift_report (PSI + segment bias, alerts)  -> MLflow run logged by the pipeline
weekly_backtest (rolling 5-week evaluation) runs on its own weekly schedule.
"""


import json
from pathlib import Path

from dagster import (
    AssetExecutionContext,
    Definitions,
    MaterializeResult,
    MetadataValue,
    ScheduleDefinition,
    asset,
    define_asset_job,
)


@asset(description="FreshRetailNet-50K hourly panel, validated and cached as tensors")
def raw_panel(context: AssetExecutionContext) -> MaterializeResult:
    from freshcast.data import load_panel

    p = load_panel()
    p.validate()
    return MaterializeResult(
        metadata={
            "series": p.n_series,
            "days": len(p.dates),
            "last_date": str(p.dates[-1]),
            "stockout_rate_open_hours": float(p.stockout_hours_open.mean()),
        }
    )


@asset(deps=[raw_panel], description="Recover demand, fit forecasters, calibrate, tune order policy, save artifacts")
def nightly_plan(context: AssetExecutionContext) -> MaterializeResult:
    from freshcast import pipeline

    res = pipeline.main()
    t = res["test_forecast"]
    return MaterializeResult(
        metadata={
            "results": MetadataValue.path("reports/results.json"),
            "test_forecast": MetadataValue.json(t),
            "alerts": MetadataValue.json(res.get("monitoring_alerts", [])),
        }
    )


@asset(deps=[nightly_plan], description="Input drift (PSI) and forecast bias by city / category")
def drift_report(context: AssetExecutionContext) -> MaterializeResult:
    rep = json.loads(Path("reports/drift.json").read_text())
    for a in rep["alerts"]:
        context.log.warning(a)
    return MaterializeResult(
        metadata={
            "alerts": MetadataValue.json(rep["alerts"]),
            "psi": MetadataValue.json({k: round(v["psi"], 3) for k, v in rep["inputs"].items()}),
        }
    )


@asset(
    deps=[raw_panel],
    description="Rolling-origin backtest over five weeks (LightGBM, N-HiTS, Chronos-2, ensemble, MinT)",
)
def weekly_backtest(context: AssetExecutionContext) -> MaterializeResult:
    from freshcast import backtest

    res = backtest.main()
    return MaterializeResult(metadata={"mean_clean_wape": MetadataValue.json(res["summary_clean_wape"])})


nightly = define_asset_job("nightly", selection=["raw_panel", "nightly_plan", "drift_report"])
weekly = define_asset_job("weekly_backtest_job", selection=["weekly_backtest"])

defs = Definitions(
    assets=[raw_panel, nightly_plan, drift_report, weekly_backtest],
    jobs=[nightly, weekly],
    schedules=[
        ScheduleDefinition(job=nightly, cron_schedule="30 1 * * *", execution_timezone="Asia/Kolkata"),
        ScheduleDefinition(job=weekly, cron_schedule="0 3 * * 1", execution_timezone="Asia/Kolkata"),
    ],
)
