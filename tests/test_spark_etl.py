import datetime as dt
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
from intel_core.schemas import validate_records
from intel_core.storage import HumanOverrideStore, read_parquet_table

from intel_etl_spark.jobs.bronze_to_silver import get_spark_session, run_bronze_to_silver
from intel_etl_spark.jobs.silver_to_gold import _build_override_rows_and_schema, run_silver_to_gold
from intel_etl_spark.local_runner import run_local_bronze_to_silver, run_local_silver_to_gold
from scripts.generate_eu_auto_dgp import generate_eu_auto_dgp


def _spark_runtime_available() -> bool:
    if os.name == "nt" and not os.environ.get("HADOOP_HOME") and not os.environ.get("SPARK_DOCKER_TEST"):
        # Check if java exists; Windows PySpark without winutils.exe cannot write Hadoop Parquet files directly.
        return False
    return shutil.which("java") is not None


def test_eu_auto_dgp_generator_offline(tmp_path):
    outputs = generate_eu_auto_dgp(tmp_path / "dgp", num_weeks=12, seed=42)
    assert outputs["bronze_occurrences"].exists()
    assert outputs["truth_json"].exists()
    occ_df = pd.read_parquet(outputs["bronze_occurrences"])
    assert len(occ_df) > 100
    assert occ_df["phash"].isna().any()  # Null phash edge case included


def test_local_medallion_parity_and_conservation(tmp_path):
    dgp_dir = tmp_path / "dgp"
    outputs = generate_eu_auto_dgp(dgp_dir, num_weeks=10, seed=7)
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"
    overrides_dir = tmp_path / "overrides"

    res1 = run_local_bronze_to_silver(
        bronze_occurrences_path=outputs["bronze_occurrences"],
        silver_dir=silver_dir,
    )
    assert res1["status"] == "PROCESSED"
    assert res1["silver_rows"] > 0

    # Manifest skip on unchanged Bronze file
    res_skip = run_local_bronze_to_silver(
        bronze_occurrences_path=outputs["bronze_occurrences"],
        silver_dir=silver_dir,
    )
    assert res_skip["status"] == "SKIPPED_UNCHANGED"

    # Human override on rejected reseller creative (media_hash_key 9988776655443322) -> Porsche
    ov_store = HumanOverrideStore(overrides_dir)
    ov_store.write_override(
        target_key_type="media_hash_key",
        target_key_value="9988776655443322",
        field_name="matched_brand_id",
        human_value="Porsche",
        reviewer="qa_engineer",
        created_at=dt.datetime(2026, 2, 1, 12, 5, tzinfo=dt.UTC),
    )

    res2 = run_local_silver_to_gold(
        silver_dir=silver_dir,
        gold_dir=gold_dir,
        outcomes_path=outputs["outcomes"],
        overrides_dir=overrides_dir,
        dissection_path=outputs["seed_dissection"],
        themes_path=outputs["seed_themes"],
    )
    assert res2["status"] == "SUCCESS"
    assert res2["spend_conservation_diff"] < 1e-6
    assert res2["gold_mmm_rows"] > 0
    assert res2["gold_theme_rows"] > 0

    mmm_df = read_parquet_table(gold_dir / "gold_mmm_weekly_panel")
    assert "competitor_sov_pct" not in mmm_df.columns
    assert "competitor_spend_usd" in mmm_df.columns
    validate_records("gold_mmm_weekly_panel", mmm_df.head(10).to_dict(orient="records"))

    fct_df = read_parquet_table(gold_dir / "fct_ad_delivery_weekly")
    assert (fct_df["audit_status"] == "human_override").any()
    assert (fct_df["attribution_k"] == 2).any()
    validate_records("fct_ad_delivery_weekly", fct_df.head(10).to_dict(orient="records"))

    # Now verify "Unverified / Other" rejection + theme_label override preserve spend conservation
    target_row = fct_df[fct_df["brand_id"] == "BMW"].iloc[0]
    target_aid = str(target_row["asset_id"])
    t_base = dt.datetime(2026, 2, 2, 10, 0, tzinfo=dt.UTC)
    ov_store.write_override(
        target_key_type="asset_id",
        target_key_value=target_aid,
        field_name="belongs_to_brand",
        human_value="true",
        reviewer="qa",
        created_at=t_base,
    )
    ov_store.write_override(
        target_key_type="asset_id",
        target_key_value=target_aid,
        field_name="matched_brand_id",
        human_value="Unverified / Other",
        reviewer="qa",
        created_at=t_base + dt.timedelta(minutes=1),
    )
    seed_themes = pd.read_parquet(outputs["seed_themes"])
    orig_theme = str(seed_themes.loc[seed_themes["is_active_run"].astype(bool), "theme_label"].iloc[0])
    ov_store.write_override(
        target_key_type="theme_label",
        target_key_value=orig_theme,
        field_name="theme_label",
        human_value="Renamed EV Theme",
        reviewer="qa",
        created_at=t_base,
    )

    gold_dir2 = tmp_path / "gold_after_reject"
    res3 = run_local_silver_to_gold(
        silver_dir=silver_dir,
        gold_dir=gold_dir2,
        outcomes_path=outputs["outcomes"],
        overrides_dir=overrides_dir,
        dissection_path=outputs["seed_dissection"],
        themes_path=outputs["seed_themes"],
    )
    assert res3["status"] == "SUCCESS"
    assert res3["spend_conservation_diff"] < 1e-6
    fct2 = read_parquet_table(gold_dir2 / "fct_ad_delivery_weekly")
    assert target_aid not in set(fct2["asset_id"])
    thm2 = read_parquet_table(gold_dir2 / "gold_theme_spend_weekly")
    assert "Renamed EV Theme" in set(thm2["theme_label"])


@pytest.mark.skipif(
    not _spark_runtime_available(),
    reason="PySpark Parquet writes on Windows require Docker (Dockerfile) or Linux/HADOOP_HOME.",
)
def test_medallion_spark_etl_end_to_end(tmp_path):
    dgp_dir = tmp_path / "dgp"
    outputs = generate_eu_auto_dgp(dgp_dir, num_weeks=10, seed=7)
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"
    overrides_dir = tmp_path / "overrides"

    spark = get_spark_session("test-intel-etl-spark")
    try:
        res1 = run_bronze_to_silver(
            spark,
            bronze_occurrences_path=outputs["bronze_occurrences"],
            silver_dir=silver_dir,
        )
        assert res1["status"] == "PROCESSED"
        assert res1["silver_rows"] > 0

        # Idempotent manifest skip on unchanged Bronze files
        res_skip = run_bronze_to_silver(
            spark,
            bronze_occurrences_path=outputs["bronze_occurrences"],
            silver_dir=silver_dir,
        )
        assert res_skip["status"] == "SKIPPED_UNCHANGED"

        # Add an HITL override on a rejected reseller creative (media_hash_key 9988776655443322)
        ov_store = HumanOverrideStore(overrides_dir)
        ov_store.write_override(
            target_key_type="media_hash_key",
            target_key_value="9988776655443322",
            field_name="belongs_to_brand",
            human_value="true",
            reviewer="qa_engineer",
            created_at=dt.datetime(2026, 2, 1, 12, 0, tzinfo=dt.UTC),
        )
        ov_store.write_override(
            target_key_type="media_hash_key",
            target_key_value="9988776655443322",
            field_name="matched_brand_id",
            human_value="Porsche",
            reviewer="qa_engineer",
            created_at=dt.datetime(2026, 2, 1, 12, 5, tzinfo=dt.UTC),
        )

        res2 = run_silver_to_gold(
            spark,
            silver_dir=silver_dir,
            gold_dir=gold_dir,
            outcomes_path=outputs["outcomes"],
            overrides_dir=overrides_dir,
            dissection_path=outputs["seed_dissection"],
            themes_path=outputs["seed_themes"],
        )
        assert res2["status"] == "SUCCESS"
        assert res2["spend_conservation_diff"] < 1e-6
        assert res2["gold_mmm_rows"] > 0
        assert res2["gold_theme_rows"] > 0

        # Contract validation against intel-core schemas
        mmm_df = read_parquet_table(gold_dir / "gold_mmm_weekly_panel")
        assert "competitor_sov_pct" not in mmm_df.columns
        assert "competitor_spend_usd" in mmm_df.columns
        validate_records("gold_mmm_weekly_panel", mmm_df.head(10).to_dict(orient="records"))

        fct_df = read_parquet_table(gold_dir / "fct_ad_delivery_weekly")
        assert (fct_df["audit_status"] == "human_override").any()
        assert (fct_df["attribution_k"] == 2).any()
        validate_records("fct_ad_delivery_weekly", fct_df.head(10).to_dict(orient="records"))
    finally:
        spark.stop()


def test_spark_override_rows_avoid_pandas_conversion(tmp_path: Path):
    """Ensures Spark job 2 builds overrides from typed tuples without pyspark.sql.pandas (`distutils` removed in 3.12)."""
    from pyspark.sql import types as T

    ov_store = HumanOverrideStore(tmp_path / "overrides")
    ov_store.write_override(
        target_key_type="asset_id",
        target_key_value="asset_001",
        field_name="matched_brand_id",
        human_value="BMW",
        reviewer="qa",
        ai_value=None,
        created_at=dt.datetime(2026, 2, 1, 10, 0, tzinfo=dt.UTC),
    )
    ov_store.write_override(
        target_key_type="media_hash_key",
        target_key_value="hash_002",
        field_name="theme_label",
        human_value="EV Range",
        reviewer="qa",
        ai_value="Charging",
        created_at=dt.datetime(2026, 2, 1, 11, 0, tzinfo=dt.UTC),
    )

    records = ov_store.list_overrides()
    rows, schema = _build_override_rows_and_schema(records)
    assert len(rows) == 2
    assert all(isinstance(r, tuple) and len(r) == 9 for r in rows)
    assert any(r[4] is None for r in rows)
    assert len(schema.fields) == 9
    ai_field = next(f for f in schema.fields if f.name == "ai_value")
    ts_field = next(f for f in schema.fields if f.name == "created_at")
    assert ai_field.nullable is True
    assert isinstance(ts_field.dataType, T.TimestampType)

    job_src = (Path(__file__).resolve().parents[1] / "intel_etl_spark" / "jobs" / "silver_to_gold.py").read_text(
        encoding="utf-8"
    )
    assert ".to_dataframe()" not in job_src


def test_sparse_zero_spend_spine_and_modeled_flag_propagation(tmp_path: Path):
    """20-week outcomes + 12 active / 8 quiet modeled weeks -> 20 rows, NULL impressions, 0.0 spend."""
    from intel_core.schemas import compute_asset_id, records_to_arrow

    bronze_rows = []
    outcomes_rows = []
    start = dt.date(2026, 1, 5)
    asset_uri = "https://www.facebook.com/ads/library/?id=5550001"
    aid = compute_asset_id(asset_uri)

    for w in range(20):
        wk = start + dt.timedelta(weeks=w)
        for b in ("BMW", "Audi"):
            outcomes_rows.append(
                {
                    "week_start": wk,
                    "country_iso": "DE",
                    "brand_id": b,
                    "outcome_metric_name": "google_trends_index",
                    "outcome_value": 50.0 + (w % 5),
                    "outcome_source": "google_trends_proxy",
                    "promo_flag": 0,
                    "holiday_flag": 0,
                    "price_index": 1.0,
                    "macro_seasonality": 0.0,
                }
            )
        # BMW has delivery only in weeks 0..11 (12 active + 8 quiet weeks); Audi delivers all 20 weeks
        if w < 12:
            bronze_rows.append(
                {
                    "occurrence_id": f"meta_bmw_{w}",
                    "event_date": wk.isoformat(),
                    "country_raw": "DE",
                    "brand_raw": "BMW",
                    "candidate_brand_ids": ["BMW"],
                    "asset_id": aid,
                    "phash": None,
                    "media_type": "image",
                    "media_uri": f"media/{aid}.jpg",
                    "aspect_ratio": "4:5",
                    "duration_sec": None,
                    "source_connector": "meta_ad_lib_eu",
                    "channel_group": "meta_paid",
                    "publisher_name": "Facebook",
                    "campaign_id": "cmp_bmw",
                    "raw_impressions": 13500,
                    "raw_reach_est": 10000,
                    "raw_eu_total_reach": 10000,
                    "snapshot_ts": f"{wk.isoformat()}T12:00:00+00:00",
                    "is_weekly_interpolated": False,
                    "raw_spend_local": 114.75,
                    "currency": "EUR",
                    "is_spend_modeled": True,
                }
            )
        audi_uri = "https://www.facebook.com/ads/library/?id=5550002"
        audi_aid = compute_asset_id(audi_uri)
        bronze_rows.append(
            {
                "occurrence_id": f"meta_audi_{w}",
                "event_date": wk.isoformat(),
                "country_raw": "DE",
                "brand_raw": "Audi",
                "candidate_brand_ids": ["Audi"],
                "asset_id": audi_aid,
                "phash": None,
                "media_type": "image",
                "media_uri": f"media/{audi_aid}.jpg",
                "aspect_ratio": "4:5",
                "duration_sec": None,
                "source_connector": "meta_ad_lib_eu",
                "channel_group": "meta_paid",
                "publisher_name": "Facebook",
                "campaign_id": "cmp_audi",
                "raw_impressions": 10000,
                "raw_reach_est": 7400,
                "raw_eu_total_reach": 7400,
                "snapshot_ts": f"{wk.isoformat()}T12:00:00+00:00",
                "is_weekly_interpolated": False,
                "raw_spend_local": 85.0,
                "currency": "EUR",
                "is_spend_modeled": True,
            }
        )

    # Extend BMW delivery to week 19 so [min_week, max_week] spans all 20 weeks with 8 quiet weeks in between
    wk19 = start + dt.timedelta(weeks=19)
    bronze_rows.append(
        {
            "occurrence_id": "meta_bmw_19",
            "event_date": wk19.isoformat(),
            "country_raw": "DE",
            "brand_raw": "BMW",
            "candidate_brand_ids": ["BMW"],
            "asset_id": aid,
            "phash": None,
            "media_type": "image",
            "media_uri": f"media/{aid}.jpg",
            "aspect_ratio": "4:5",
            "duration_sec": None,
            "source_connector": "meta_ad_lib_eu",
            "channel_group": "meta_paid",
            "publisher_name": "Facebook",
            "campaign_id": "cmp_bmw",
            "raw_impressions": 13500,
            "raw_reach_est": 10000,
            "raw_eu_total_reach": 10000,
            "snapshot_ts": f"{wk19.isoformat()}T12:00:00+00:00",
            "is_weekly_interpolated": False,
            "raw_spend_local": 114.75,
            "currency": "EUR",
            "is_spend_modeled": True,
        }
    )

    bronze_p = tmp_path / "ad_occurrences.parquet"
    outcomes_p = tmp_path / "business_outcomes.parquet"
    pd.DataFrame(bronze_rows).to_parquet(bronze_p, index=False)
    import pyarrow.parquet as pq

    pq.write_table(records_to_arrow("fct_business_outcomes_weekly", outcomes_rows), outcomes_p)

    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"
    run_local_bronze_to_silver(bronze_occurrences_path=bronze_p, silver_dir=silver_dir)
    run_local_silver_to_gold(silver_dir=silver_dir, gold_dir=gold_dir, outcomes_path=outcomes_p)

    mmm_df = read_parquet_table(gold_dir / "gold_mmm_weekly_panel")
    bmw_rows = mmm_df[(mmm_df["brand_id"] == "BMW") & (mmm_df["country_iso"] == "DE")]
    assert len(bmw_rows) == 20
    quiet = bmw_rows[bmw_rows["own_spend_total_usd"] == 0.0]
    assert len(quiet) == 7
    assert (quiet["own_spend_meta_usd"] == 0.0).all()
    assert (quiet["is_spend_modeled"] == True).all()  # noqa: E712
    assert quiet["own_impressions_total"].isna().all()
    assert (quiet["competitor_spend_usd"] > 0.0).all()
    clean_recs = [
        {k: (None if not isinstance(v, (list, tuple)) and pd.isna(v) else v) for k, v in rec.items()}
        for rec in bmw_rows.to_dict(orient="records")
    ]
    validate_records("gold_mmm_weekly_panel", clean_recs)


def test_refresh_suite_lock_reclamation_and_dry_run(tmp_path: Path):
    import json

    from scripts.refresh_suite import acquire_refresh_lock, run_suite

    lh = tmp_path / "lh"
    dry = run_suite(dataset="real_eu_auto", lakehouse_dir=lh, dry_run=True)
    assert dry["status"] == "DRY_RUN"

    lock_file = lh / ".refresh.lock"
    assert not lock_file.exists()

    # Dead PID lock is reclaimed automatically
    lh.mkdir(parents=True, exist_ok=True)
    lock_file.write_text(
        json.dumps({"pid": 9999999, "created_at_utc": dt.datetime.now(dt.UTC).isoformat()}),
        encoding="utf-8",
    )
    with acquire_refresh_lock(lh, ttl_secs=7200) as acquired:
        assert acquired.exists()
        assert json.loads(acquired.read_text(encoding="utf-8"))["pid"] == os.getpid()
    assert not lock_file.exists()

    # Stale TTL lock is reclaimed automatically even if PID is current process
    lock_file.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "created_at_utc": (dt.datetime.now(dt.UTC) - dt.timedelta(hours=3)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    with acquire_refresh_lock(lh, ttl_secs=7200) as acquired:
        assert acquired.exists()
    assert not lock_file.exists()


def test_refresh_suite_synthetic_dgp_flag_and_bronze_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import scripts.refresh_suite as rs

    dgp_dir = tmp_path / "dgp_lh"
    real_dir = tmp_path / "real_lh"
    assert rs._resolve_bronze_paths(dgp_dir, "synthetic_dgp") == (
        dgp_dir / "bronze" / "bronze_ad_occurrences.parquet",
        dgp_dir / "bronze" / "fct_business_outcomes_weekly",
    )
    assert rs._resolve_bronze_paths(real_dir, "real_eu_auto") == (
        real_dir / "bronze" / "ad_occurrences.parquet",
        real_dir / "bronze" / "business_outcomes.parquet",
    )

    recorded_steps: list[tuple[str, list[str]]] = []

    def fake_run_uv_step(repo_name: str, args: list[str], *, workspace_root: Path = rs.WORKSPACE_ROOT) -> None:
        recorded_steps.append((repo_name, list(args)))

    seen_verify: dict[str, object] = {}

    def fake_verify(lakehouse_dir: Path, *, dataset: str = "real_eu_auto", check_mmm: bool = True) -> dict[str, object]:
        seen_verify["lakehouse_dir"] = lakehouse_dir
        seen_verify["dataset"] = dataset
        seen_verify["check_mmm"] = check_mmm
        return {"verified": True, "fct_rows": 10, "mmm_rows": 10, "apify_total_usd": 0.0}

    monkeypatch.setattr(rs, "_run_uv_step", fake_run_uv_step)
    monkeypatch.setattr(rs, "_verify_lakehouse_outputs", fake_verify)

    res = rs.run_suite(
        dataset="synthetic_dgp",
        lakehouse_dir=dgp_dir,
        dry_run=False,
        skip_gemini=True,
        skip_mmm=True,
    )
    assert res["status"] == "SUCCESS"
    assert recorded_steps[0][0] == "intel-etl-spark"
    assert "--output-dir" in recorded_steps[0][1]
    assert "--out-dir" not in recorded_steps[0][1]
    stage1_code = recorded_steps[1][1][-1]
    stage2_code = recorded_steps[3][1][-1]
    assert "bronze_ad_occurrences.parquet" in stage1_code
    assert "fct_business_outcomes_weekly" in stage2_code
    assert seen_verify["dataset"] == "synthetic_dgp"
