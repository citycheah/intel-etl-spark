"""Stdlib-only cross-repo orchestrator for Creative & Marketing Intelligence Suite (v0.2.0).

Coordinates isolated `uv --directory <repo> run --no-sync ...` subprocesses across all
6 pipeline stages without sharing one Python virtual environment.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as dt
import json
import logging
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger("refresh_suite")

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
REPOS = (
    "creative-intelligence-toolkit",
    "competitive-velocity-ml-engine",
    "creative-analytics-grouping",
    "intel-etl-spark",
    "intel-mmm",
    "brand-analytics-agent",
)


def load_dotenv_hierarchy(workspace_root: Path = WORKSPACE_ROOT) -> None:
    """Pure-stdlib `.env` loader: workspace-root `.env` first, then per-repo `.env` fallbacks."""
    candidates = [workspace_root / ".env", *(workspace_root / r / ".env" for r in REPOS)]
    for env_file in candidates:
        if not env_file.is_file():
            continue
        try:
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
        except OSError:
            continue


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) == 0:
                return False
            return int(exit_code.value) == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@contextmanager
def acquire_refresh_lock(
    lakehouse_dir: str | Path,
    *,
    ttl_secs: int = 7200,
) -> Iterator[Path]:
    """Acquires `<lakehouse>/.refresh.lock` atomically, reclaiming stale or dead-PID locks."""
    root = Path(lakehouse_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".refresh.lock"
    payload = json.dumps(
        {
            "pid": os.getpid(),
            "created_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        },
        indent=2,
    )

    for _attempt in range(3):
        try:
            with lock_path.open("x", encoding="utf-8") as fh:
                fh.write(payload)
            break
        except FileExistsError:
            stale = False
            reason = ""
            try:
                existing = json.loads(lock_path.read_text(encoding="utf-8"))
                lock_pid = int(existing.get("pid", -1))
                created_raw = existing.get("created_at_utc")
                age_secs = (
                    (dt.datetime.now(dt.UTC) - dt.datetime.fromisoformat(str(created_raw))).total_seconds()
                    if created_raw
                    else float("inf")
                )
                if age_secs > ttl_secs:
                    stale = True
                    reason = f"age {age_secs:.0f}s > {ttl_secs}s"
                elif not _is_pid_alive(lock_pid):
                    stale = True
                    reason = f"dead pid {lock_pid}"
            except Exception:
                stale = True
                reason = "corrupt lock file"

            if not stale:
                raise RuntimeError(f"Active refresh lock held at {lock_path}") from None
            logger.warning("Reclaiming stale refresh lock (%s) at %s", reason, lock_path)
            try:
                lock_path.unlink(missing_ok=True)
            except OSError as exc:
                raise RuntimeError(f"Failed to reclaim stale lock {lock_path}: {exc}") from exc
    else:
        raise RuntimeError(f"Could not acquire refresh lock at {lock_path}")

    try:
        yield lock_path
    finally:
        try:
            if lock_path.exists():
                current = json.loads(lock_path.read_text(encoding="utf-8"))
                if int(current.get("pid", -1)) == os.getpid():
                    lock_path.unlink(missing_ok=True)
        except Exception:
            lock_path.unlink(missing_ok=True)


def _run_uv_step(repo_name: str, args: list[str], *, workspace_root: Path = WORKSPACE_ROOT) -> None:
    repo_dir = workspace_root / repo_name
    cmd = ["uv", "--directory", str(repo_dir), "run", "--no-sync", *args]
    logger.info("[stage:%s] %s", repo_name, " ".join(cmd))
    subprocess.run(cmd, check=True)


def _resolve_bronze_paths(lakehouse_dir: Path, dataset: str) -> tuple[Path, Path]:
    if dataset == "synthetic_dgp":
        return (
            lakehouse_dir / "bronze" / "bronze_ad_occurrences.parquet",
            lakehouse_dir / "bronze" / "fct_business_outcomes_weekly",
        )
    return (
        lakehouse_dir / "bronze" / "ad_occurrences.parquet",
        lakehouse_dir / "bronze" / "business_outcomes.parquet",
    )


def _verify_lakehouse_outputs(
    lakehouse_dir: Path, *, dataset: str = "real_eu_auto", check_mmm: bool = True
) -> dict[str, Any]:
    import pandas as pd

    bronze_occ_path, outcomes_path = _resolve_bronze_paths(lakehouse_dir, dataset)
    required_parquets = [
        bronze_occ_path,
        outcomes_path,
        lakehouse_dir / "silver" / "silver_ad_delivery_raw",
        lakehouse_dir / "silver" / "dim_creative_asset",
        lakehouse_dir / "gold" / "fct_ad_delivery_weekly",
        lakehouse_dir / "gold" / "gold_brand_monthly",
        lakehouse_dir / "gold" / "gold_mmm_weekly_panel",
    ]
    for p in required_parquets:
        if not p.exists():
            raise AssertionError(f"Missing required lakehouse artifact: {p}")
        df = pd.read_parquet(p)
        if df.empty:
            raise AssertionError(f"Empty lakehouse table: {p}")

    fct_df = pd.read_parquet(lakehouse_dir / "gold" / "fct_ad_delivery_weekly")
    if fct_df["spend_usd"].isna().any():
        raise AssertionError("NaN spend_usd rows detected in fct_ad_delivery_weekly")

    mmm_df = pd.read_parquet(lakehouse_dir / "gold" / "gold_mmm_weekly_panel")
    if mmm_df["own_spend_total_usd"].isna().any():
        raise AssertionError("NaN own_spend_total_usd detected in gold_mmm_weekly_panel")

    ledger_path = lakehouse_dir / "apify_ledger.csv"
    apify_total = 0.0
    if ledger_path.exists():
        with ledger_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                val = row.get("actual_usd") or row.get("reserved_usd") or "0"
                apify_total += float(val)
        if apify_total > 2.00 + 1e-6:
            raise AssertionError(f"Apify ledger total ${apify_total:.4f} exceeded $2.00 cap")

    if check_mmm:
        mmm_root = lakehouse_dir / "gold" / "mmm_artifacts"
        if not mmm_root.exists() or not list(mmm_root.glob("*/response_curves.json")):
            raise AssertionError(f"No MMM response_curves.json artifacts under {mmm_root}")
        for rc_path in mmm_root.glob("*/response_curves.json"):
            rc = json.loads(rc_path.read_text(encoding="utf-8"))
            if rc.get("outcome_metric_name") == "google_trends_index" and not rc.get("roas_claim_blocked"):
                raise AssertionError(f"roas_claim_blocked must be True for proxy artifact {rc_path}")

    return {
        "verified": True,
        "fct_rows": int(len(fct_df)),
        "mmm_rows": int(len(mmm_df)),
        "apify_total_usd": round(apify_total, 4),
    }


def run_suite(
    *,
    dataset: str = "real_eu_auto",
    lakehouse_dir: str | Path | None = None,
    dry_run: bool = True,
    pilot: bool = False,
    execute_live: bool = False,
    refresh_cache: bool = False,
    skip_gemini: bool = False,
    skip_mmm: bool = False,
    draws: int = 400,
    tune: int = 400,
    chains: int = 2,
    lock_ttl_secs: int = 7200,
    workspace_root: Path = WORKSPACE_ROOT,
) -> dict[str, Any]:
    load_dotenv_hierarchy(workspace_root)
    default_dir = (
        workspace_root / "data" / "real_eu_auto_lakehouse"
        if dataset == "real_eu_auto"
        else workspace_root / "brand-analytics-agent" / "data" / "eu_auto_lakehouse"
    )
    lh_root = Path(lakehouse_dir or default_dir).resolve()

    if dataset == "real_eu_auto" and dry_run and not pilot and not execute_live:
        return {
            "status": "DRY_RUN",
            "dataset": dataset,
            "lakehouse_dir": str(lh_root),
            "stages": [
                "1. creative-intelligence-toolkit/scripts/ingest_real_eu_auto.py",
                "2. competitive-velocity-ml-engine/scripts/export_eu_auto_velocity.py",
                "3. intel-etl-spark Stage 1 (bronze_to_silver)",
                "4. creative-analytics-grouping (dissection + clustering)",
                "5. intel-etl-spark Stage 2 (silver_to_gold)",
                "6. intel-mmm/scripts/fit_all_scopes.py",
            ],
        }

    with acquire_refresh_lock(lh_root, ttl_secs=lock_ttl_secs):
        if dataset == "real_eu_auto":
            ingest_args = [
                "python",
                "scripts/ingest_real_eu_auto.py",
                "--lakehouse-dir",
                str(lh_root),
                "--pilot" if pilot else "--execute-live",
            ]
            if refresh_cache:
                ingest_args.append("--refresh-cache")
            _run_uv_step("creative-intelligence-toolkit", ingest_args, workspace_root=workspace_root)

            vel_args = [
                "python",
                "scripts/export_eu_auto_velocity.py",
                "--lakehouse-dir",
                str(lh_root),
            ]
            if pilot:
                vel_args.extend(["--brands", "BMW"])
            if refresh_cache:
                vel_args.append("--refresh-cache")
            _run_uv_step("competitive-velocity-ml-engine", vel_args, workspace_root=workspace_root)
        else:
            _run_uv_step(
                "intel-etl-spark",
                ["python", "scripts/generate_eu_auto_dgp.py", "--output-dir", str(lh_root)],
                workspace_root=workspace_root,
            )

        bronze_occ_path, outcomes_path = _resolve_bronze_paths(lh_root, dataset)

        # Stage 1: Bronze -> Silver
        _run_uv_step(
            "intel-etl-spark",
            [
                "python",
                "-c",
                (
                    "from intel_etl_spark.local_runner import run_local_bronze_to_silver; "
                    f"print(run_local_bronze_to_silver(bronze_occurrences_path={str(bronze_occ_path)!r}, "
                    f"silver_dir={str(lh_root / 'silver')!r}, force=True))"
                ),
            ],
            workspace_root=workspace_root,
        )

        # Stage 4: Dissection & Dynamic Theme Clustering
        dissect_code = (
            "from pathlib import Path; "
            "from intel_core.gemini import FinOpsGuard, GeminiMediaClient; "
            "from intel_themes import run_lakehouse_dissection, run_dynamic_competitive_pipeline; "
            f"lh = Path({str(lh_root)!r}); "
            + (
                "client = None; "
                if skip_gemini
                else "client = GeminiMediaClient(finops_guard=FinOpsGuard(max_budget_usd=1.50, ledger_path=lh / 'costs_ledger.csv')); "
            )
            + "print(run_lakehouse_dissection(lh, gemini_client=client, budget_usd=1.50)); "
            "print(run_dynamic_competitive_pipeline(lh))"
        )
        _run_uv_step("creative-analytics-grouping", ["python", "-c", dissect_code], workspace_root=workspace_root)

        # Stage 2: Silver -> Gold
        _run_uv_step(
            "intel-etl-spark",
            [
                "python",
                "-c",
                (
                    "from intel_etl_spark.local_runner import run_local_silver_to_gold; "
                    f"print(run_local_silver_to_gold(silver_dir={str(lh_root / 'silver')!r}, "
                    f"gold_dir={str(lh_root / 'gold')!r}, "
                    f"outcomes_path={str(outcomes_path)!r}, "
                    f"overrides_dir={str(lh_root / 'overrides')!r}))"
                ),
            ],
            workspace_root=workspace_root,
        )

        # Stage 6: Fit 12/12 MMM scopes
        if not skip_mmm:
            _run_uv_step(
                "intel-mmm",
                [
                    "python",
                    "scripts/fit_all_scopes.py",
                    "--lakehouse-dir",
                    str(lh_root),
                    "--draws",
                    str(draws),
                    "--tune",
                    str(tune),
                    "--chains",
                    str(chains),
                ],
                workspace_root=workspace_root,
            )

        summary = _verify_lakehouse_outputs(lh_root, dataset=dataset, check_mmm=not skip_mmm)
        return {
            "status": "SUCCESS",
            "dataset": dataset,
            "lakehouse_dir": str(lh_root),
            **summary,
        }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Orchestrate full Creative Intel Suite refresh")
    parser.add_argument("--dataset", choices=["real_eu_auto", "synthetic_dgp"], default="real_eu_auto")
    parser.add_argument("--lakehouse-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--execute-live", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--skip-gemini", action="store_true")
    parser.add_argument("--skip-mmm", action="store_true")
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--tune", type=int, default=400)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--lock-ttl-secs", type=int, default=7200)
    args = parser.parse_args()

    is_dry_run = args.dry_run or (args.dataset == "real_eu_auto" and not args.pilot and not args.execute_live)
    try:
        res = run_suite(
            dataset=args.dataset,
            lakehouse_dir=args.lakehouse_dir,
            dry_run=is_dry_run,
            pilot=args.pilot,
            execute_live=args.execute_live,
            refresh_cache=args.refresh_cache,
            skip_gemini=args.skip_gemini,
            skip_mmm=args.skip_mmm,
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            lock_ttl_secs=args.lock_ttl_secs,
        )
        print(json.dumps(res, indent=2))
    except Exception as exc:
        logger.error("Refresh failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
