"""Orchestrate correlated synthetic data generation across SNOW, JIRA, and Team Support.

Pipeline sequence:
  1. Generate ServiceNow (SNOW) records (1generate_snow_synthetic_data.py)
  2. Generate JIRA issues correlated with SNOW (3generate_jira_synthetic_data.py)
  3. Generate Team Support tickets correlated with SNOW & JIRA (2generate_team_support_tickets.py)
  4. Sync bidirectional Team Support links back into JIRA XML (3generate_jira_synthetic_data.py)
  5. Verify 100% cross-system referential integrity & contextual consistency
  6. Persist correlation manifest JSON for auditability and RAG ingestion
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
DOCS_DIR = PROJECT_ROOT / "Documentation"
SNOW_DIR = DOCS_DIR / "SNOW"
TS_DIR = DOCS_DIR / "Team Support"
JIRA_DIR = DOCS_DIR / "JIRA"
LOGS_DIR = DOCS_DIR / "logs"

SNOW_SCRIPT = SCRIPTS_DIR / "1generate_snow_synthetic_data.py"
TS_SCRIPT = SCRIPTS_DIR / "2generate_team_support_tickets.py"
JIRA_SCRIPT = SCRIPTS_DIR / "3generate_jira_synthetic_data.py"

# Shared hosted clients across Team Support and JIRA so every hosted client has real SNOW records.
HOSTED_CLIENTS = [
    "CNH Industries",
    "Toyota Leasing",
    "Nissan Asset Management",
    "BMW Group Financial Services",
    "Canadian Bank",
    "ICICI BANK",
]


class PipelineError(RuntimeError):
    """Raised when a pipeline stage or integrity check fails."""


def setup_logging(log_file: Path, level_name: str) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, level_name.upper(), logging.INFO)

    logger = logging.getLogger("synthetic_data_pipeline")
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


def run_step(
    logger: logging.Logger,
    step_name: str,
    cmd: list[str],
) -> dict[str, Any]:
    """Execute a child script sequentially and fail fast on any non-zero exit code."""
    logger.info("START | %s", step_name)
    logger.debug("Command: %s", " ".join(cmd))
    start = time.perf_counter()

    try:
        completed = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        duration = round(time.perf_counter() - start, 3)
        logger.error("FAILED | %s | OS error after %.3fs: %s", step_name, duration, exc)
        raise PipelineError(f"{step_name} failed to launch: {exc}") from exc

    duration = round(time.perf_counter() - start, 3)
    stdout_text = completed.stdout.strip()
    stderr_text = completed.stderr.strip()

    if stdout_text:
        for line in stdout_text.splitlines():
            logger.info("  [stdout] %s", line)
    if stderr_text:
        for line in stderr_text.splitlines():
            log_fn = logger.error if completed.returncode != 0 else logger.warning
            log_fn("  [stderr] %s", line)

    if completed.returncode != 0:
        logger.error(
            "FAILED | %s | Exit code %d after %.3fs",
            step_name,
            completed.returncode,
            duration,
        )
        raise PipelineError(
            f"{step_name} failed with exit code {completed.returncode}. "
            f"Stderr: {stderr_text or '(none)'}"
        )

    logger.info("SUCCESS | %s | Completed in %.3fs", step_name, duration)
    return {
        "step": step_name,
        "status": "SUCCESS",
        "exitCode": completed.returncode,
        "durationSeconds": duration,
    }


def parse_jira_xml(jira_file: Path) -> dict[str, dict[str, Any]]:
    """Parse generated JIRA XML into a dict keyed by JIRA issue key."""
    tree = ET.parse(jira_file)
    root = tree.getroot()
    channel = root.find("channel")
    if channel is None:
        raise PipelineError(f"Malformed JIRA XML (missing <channel>): {jira_file}")

    issues: dict[str, dict[str, Any]] = {}
    for item in channel.findall("item"):
        key = (item.findtext("key") or "").strip()
        client_el = item.find("client")
        linked_ts_values: list[str] = []
        linked_snow: str | None = None
        contract_ref = ""

        customfields = item.find("customfields")
        if customfields is not None:
            for cf in customfields.findall("customfield"):
                cf_id = cf.attrib.get("id", "")
                vals = [
                    (v.text or "").strip()
                    for v in cf.findall("customfieldvalues/customfieldvalue")
                    if (v.text or "").strip()
                ]
                if cf_id == "customfield_10104" and vals:
                    contract_ref = vals[0]
                elif cf_id == "customfield_10105":
                    linked_ts_values.extend(vals)
                elif cf_id == "customfield_10106" and vals:
                    linked_snow = vals[0]

        issues[key] = {
            "key": key,
            "summary": (item.findtext("summary") or "").strip(),
            "issueType": (item.findtext("type") or "").strip(),
            "status": (item.findtext("status") or "").strip(),
            "component": (item.findtext("component") or "").strip(),
            "clientName": (client_el.text or "").strip() if client_el is not None else "",
            "hosted": client_el.attrib.get("hosted", "NO") if client_el is not None else "NO",
            "environment": (item.findtext("environment") or "").strip(),
            "contractReference": contract_ref,
            "linkedTeamSupport": linked_ts_values,
            "linkedSnow": linked_snow,
        }
    return issues


def validate_cross_system_correlation(
    snow_file: Path,
    ts_file: Path,
    jira_file: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Verify referential integrity and contextual alignment across SNOW, Team Support, and JIRA."""
    logger.info("START | Cross-System Referential Integrity & Consistency Validation")

    snow_payload = json.loads(snow_file.read_text(encoding="utf-8"))
    ts_payload = json.loads(ts_file.read_text(encoding="utf-8"))
    jira_by_key = parse_jira_xml(jira_file)

    snow_by_number = {rec["number"]: rec for rec in snow_payload.get("records", [])}
    ts_tickets = ts_payload.get("tickets", [])
    ts_by_number = {t["ticketNumber"]: t for t in ts_tickets}

    errors: list[str] = []
    ts_to_snow_links: list[dict[str, Any]] = []
    ts_to_jira_links: list[dict[str, Any]] = []
    jira_to_snow_links: list[dict[str, Any]] = []
    three_way_links: list[dict[str, Any]] = []

    # 1. Validate Team Support -> SNOW & Team Support -> JIRA
    for ts in ts_tickets:
        ts_num = ts["ticketNumber"]
        hosted = ts["Hosted"]
        linked_snow = ts.get("linkedSnow", [])
        linked_jira = ts.get("linkedJira")

        if hosted == "NO" and linked_snow:
            errors.append(f"{ts_num}: Non-hosted ticket has linkedSnow records: {linked_snow}")
        if hosted == "YES" and not linked_snow:
            errors.append(f"{ts_num}: Hosted ticket ({ts['clientName']}) has no linkedSnow records")

        snow_numbers_on_ts: set[str] = set()
        for s_ref in linked_snow:
            s_num = s_ref.get("number")
            snow_numbers_on_ts.add(s_num)
            snow_rec = snow_by_number.get(s_num)
            if snow_rec is None:
                errors.append(f"{ts_num}: References non-existent SNOW record '{s_num}'")
                continue
            if snow_rec["clientName"] != ts["clientName"]:
                errors.append(
                    f"{ts_num}: Client mismatch with SNOW {s_num} "
                    f"(TS='{ts['clientName']}' vs SNOW='{snow_rec['clientName']}')"
                )
            if s_ref.get("shortDescription") != snow_rec["activity"]:
                errors.append(
                    f"{ts_num}: shortDescription mismatch with SNOW {s_num} activity"
                )
            ts_to_snow_links.append(
                {
                    "teamSupportTicket": ts_num,
                    "snowNumber": s_num,
                    "snowType": snow_rec["type"],
                    "clientName": ts["clientName"],
                    "snowActivity": snow_rec["activity"],
                }
            )

        if linked_jira is not None:
            jira_rec = jira_by_key.get(linked_jira)
            if jira_rec is None:
                errors.append(f"{ts_num}: References non-existent JIRA issue '{linked_jira}'")
            else:
                if jira_rec["clientName"] != ts["clientName"]:
                    errors.append(
                        f"{ts_num}: Client mismatch with JIRA {linked_jira} "
                        f"(TS='{ts['clientName']}' vs JIRA='{jira_rec['clientName']}')"
                    )
                if jira_rec["component"] != ts["component"]:
                    errors.append(
                        f"{ts_num}: Component mismatch with JIRA {linked_jira} "
                        f"(TS='{ts['component']}' vs JIRA='{jira_rec['component']}')"
                    )
                if jira_rec["contractReference"] and jira_rec["contractReference"] != ts["contractReference"]:
                    errors.append(
                        f"{ts_num}: Contract mismatch with JIRA {linked_jira} "
                        f"(TS='{ts['contractReference']}' vs JIRA='{jira_rec['contractReference']}')"
                    )
                if ts_num not in jira_rec["linkedTeamSupport"]:
                    errors.append(
                        f"{ts_num}: Missing reciprocal link in JIRA {linked_jira} customfield_10105"
                    )
                ts_to_jira_links.append(
                    {
                        "teamSupportTicket": ts_num,
                        "jiraKey": linked_jira,
                        "jiraType": jira_rec["issueType"],
                        "clientName": ts["clientName"],
                        "component": ts["component"],
                        "contractReference": ts["contractReference"],
                        "jiraSummary": jira_rec["summary"],
                    }
                )
                # 3-way check when hosted JIRA also links to SNOW
                if hosted == "YES" and jira_rec["linkedSnow"]:
                    if jira_rec["linkedSnow"] not in snow_numbers_on_ts:
                        errors.append(
                            f"{ts_num}: 3-way mismatch — linked JIRA {linked_jira} references "
                            f"SNOW {jira_rec['linkedSnow']} which is absent from TS linkedSnow"
                        )
                    else:
                        three_way_links.append(
                            {
                                "snowNumber": jira_rec["linkedSnow"],
                                "teamSupportTicket": ts_num,
                                "jiraKey": linked_jira,
                                "clientName": ts["clientName"],
                                "component": ts["component"],
                                "contractReference": ts["contractReference"],
                            }
                        )

    # 2. Validate JIRA -> SNOW & JIRA -> Team Support
    for j_key, jira_rec in jira_by_key.items():
        if jira_rec["linkedSnow"]:
            s_num = jira_rec["linkedSnow"]
            if jira_rec["hosted"] != "YES":
                errors.append(f"{j_key}: Non-hosted JIRA issue links to SNOW '{s_num}'")
            snow_rec = snow_by_number.get(s_num)
            if snow_rec is None:
                errors.append(f"{j_key}: References non-existent SNOW record '{s_num}'")
            else:
                if snow_rec["clientName"] != jira_rec["clientName"]:
                    errors.append(
                        f"{j_key}: Client mismatch with SNOW {s_num} "
                        f"(JIRA='{jira_rec['clientName']}' vs SNOW='{snow_rec['clientName']}')"
                    )
                jira_to_snow_links.append(
                    {
                        "jiraKey": j_key,
                        "snowNumber": s_num,
                        "snowType": snow_rec["type"],
                        "clientName": jira_rec["clientName"],
                        "snowActivity": snow_rec["activity"],
                    }
                )

        for linked_ts_num in jira_rec["linkedTeamSupport"]:
            ts_rec = ts_by_number.get(linked_ts_num)
            if ts_rec is None:
                errors.append(f"{j_key}: References non-existent Team Support ticket '{linked_ts_num}'")
            elif ts_rec.get("linkedJira") != j_key:
                errors.append(
                    f"{j_key}: Reciprocal mismatch — Team Support {linked_ts_num} "
                    f"links to '{ts_rec.get('linkedJira')}' instead of '{j_key}'"
                )

    if errors:
        logger.error("FAILED | Validation found %d referential/consistency error(s):", len(errors))
        for err in errors[:20]:
            logger.error("  - %s", err)
        raise PipelineError(f"Cross-system validation failed with {len(errors)} error(s).")

    summary = {
        "status": "PASSED",
        "counts": {
            "snowRecords": len(snow_by_number),
            "jiraIssues": len(jira_by_key),
            "teamSupportTickets": len(ts_tickets),
            "tsToSnowLinks": len(ts_to_snow_links),
            "tsToJiraLinks": len(ts_to_jira_links),
            "jiraToSnowLinks": len(jira_to_snow_links),
            "threeWayTriangles": len(three_way_links),
        },
        "relationships": {
            "teamSupportToSnow": ts_to_snow_links,
            "teamSupportToJira": ts_to_jira_links,
            "jiraToSnow": jira_to_snow_links,
            "threeWayCorrelations": three_way_links,
        },
    }

    logger.info(
        "SUCCESS | Validation PASSED | SNOW=%d, JIRA=%d, TS=%d | "
        "TS<->SNOW=%d, TS<->JIRA=%d, JIRA<->SNOW=%d, 3-Way=%d",
        summary["counts"]["snowRecords"],
        summary["counts"]["jiraIssues"],
        summary["counts"]["teamSupportTickets"],
        summary["counts"]["tsToSnowLinks"],
        summary["counts"]["tsToJiraLinks"],
        summary["counts"]["jiraToSnowLinks"],
        summary["counts"]["threeWayTriangles"],
    )
    return summary


def run_pipeline(
    snow_count: int,
    jira_count: int,
    ts_count: int,
    seed: int,
    log_level: str,
) -> Path:
    run_ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = LOGS_DIR / f"pipeline_{run_ts}.log"
    logger = setup_logging(log_file, log_level)

    snow_output = SNOW_DIR / f"snow-synthetic-data_{run_ts}.json"
    jira_output = JIRA_DIR / f"jira-synthetic-data_{run_ts}.xml"
    ts_output = TS_DIR / f"team-support-tickets_{run_ts}.json"
    manifest_output = DOCS_DIR / f"correlation-manifest_{run_ts}.json"

    for script in (SNOW_SCRIPT, TS_SCRIPT, JIRA_SCRIPT):
        if not script.is_file():
            raise PipelineError(f"Required generator script not found: {script}")

    logger.info("=" * 72)
    logger.info("Synthetic Data Correlation Pipeline | Run ID: %s", run_ts)
    logger.info(
        "Parameters | snow_count=%d | jira_count=%d | ts_count=%d | seed=%d",
        snow_count,
        jira_count,
        ts_count,
        seed,
    )
    logger.info("Log file: %s", log_file)
    logger.info("=" * 72)

    stages: list[dict[str, Any]] = []
    pipeline_start = time.perf_counter()

    try:
        # Stage 1: Generate ServiceNow records (including all hosted clients for correlation)
        stages.append(
            run_step(
                logger,
                "Stage 1/4: Generate ServiceNow (SNOW) Synthetic Data",
                [
                    sys.executable,
                    str(SNOW_SCRIPT),
                    "--count",
                    str(snow_count),
                    "--seed",
                    str(seed),
                    "--output",
                    str(snow_output),
                    "--extra-clients",
                    ",".join(HOSTED_CLIENTS),
                ],
            )
        )
        if not snow_output.is_file():
            raise PipelineError(f"Expected SNOW output file not found: {snow_output}")

        # Stage 2: Generate JIRA issues correlated with SNOW records
        stages.append(
            run_step(
                logger,
                "Stage 2/4: Generate JIRA Synthetic Data (Correlated with SNOW)",
                [
                    sys.executable,
                    str(JIRA_SCRIPT),
                    "--count",
                    str(jira_count),
                    "--seed",
                    str(seed),
                    "--output",
                    str(jira_output),
                    "--snow-file",
                    str(snow_output),
                    "--defer-ts-links",
                ],
            )
        )
        if not jira_output.is_file():
            raise PipelineError(f"Expected JIRA output file not found: {jira_output}")

        # Stage 3: Generate Team Support tickets correlated with SNOW and JIRA
        stages.append(
            run_step(
                logger,
                "Stage 3/4: Generate Team Support Tickets (Correlated with SNOW & JIRA)",
                [
                    sys.executable,
                    str(TS_SCRIPT),
                    "--count",
                    str(ts_count),
                    "--seed",
                    str(seed),
                    "--output",
                    str(ts_output),
                    "--snow-file",
                    str(snow_output),
                    "--jira-file",
                    str(jira_output),
                ],
            )
        )
        if not ts_output.is_file():
            raise PipelineError(f"Expected Team Support output file not found: {ts_output}")

        # Stage 4: Sync reciprocal Team Support references back into JIRA XML
        stages.append(
            run_step(
                logger,
                "Stage 4/4: Sync Bidirectional Team Support Links into JIRA XML",
                [
                    sys.executable,
                    str(JIRA_SCRIPT),
                    "--sync-ts-file",
                    str(ts_output),
                    "--jira-file",
                    str(jira_output),
                ],
            )
        )

        # Stage 5: Verify cross-system referential integrity and contextual alignment
        validation = validate_cross_system_correlation(
            snow_file=snow_output,
            ts_file=ts_output,
            jira_file=jira_output,
            logger=logger,
        )

        total_duration = round(time.perf_counter() - pipeline_start, 3)
        manifest = {
            "pipeline": "FIS Asset Finance Synthetic Data Correlation Pipeline",
            "runId": run_ts,
            "completedAt": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "status": "SUCCESS",
            "totalDurationSeconds": total_duration,
            "parameters": {
                "snowCount": snow_count,
                "jiraCount": jira_count,
                "teamSupportCount": ts_count,
                "seed": seed,
            },
            "artifacts": {
                "snowJson": str(snow_output),
                "jiraXml": str(jira_output),
                "teamSupportJson": str(ts_output),
                "logFile": str(log_file),
            },
            "stages": stages,
            "validation": validation,
        }
        manifest_output.parent.mkdir(parents=True, exist_ok=True)
        manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        logger.info("Manifest written to: %s", manifest_output)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY in %.3fs", total_duration)
        return manifest_output

    except Exception as exc:
        total_duration = round(time.perf_counter() - pipeline_start, 3)
        logger.error("PIPELINE ABORTED after %.3fs: %s", total_duration, exc)
        failed_manifest = {
            "pipeline": "FIS Asset Finance Synthetic Data Correlation Pipeline",
            "runId": run_ts,
            "failedAt": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "status": "FAILED",
            "error": str(exc),
            "totalDurationSeconds": total_duration,
            "stages": stages,
            "logFile": str(log_file),
        }
        manifest_output.parent.mkdir(parents=True, exist_ok=True)
        manifest_output.write_text(json.dumps(failed_manifest, indent=2), encoding="utf-8")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the correlated synthetic data generation pipeline (SNOW -> JIRA -> Team Support)."
    )
    parser.add_argument("--snow-count", type=int, default=100, help="number of SNOW records (default: 100)")
    parser.add_argument("--jira-count", type=int, default=100, help="number of JIRA issues (default: 100)")
    parser.add_argument("--ts-count", type=int, default=60, help="number of Team Support tickets (default: 60)")
    parser.add_argument("--seed", type=int, default=42, help="shared random seed (default: 42)")
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="logging verbosity (default: INFO)",
    )
    args = parser.parse_args()

    for name, val in [
        ("--snow-count", args.snow_count),
        ("--jira-count", args.jira_count),
        ("--ts-count", args.ts_count),
    ]:
        if val < 1:
            parser.error(f"{name} must be at least 1")

    try:
        run_pipeline(
            snow_count=args.snow_count,
            jira_count=args.jira_count,
            ts_count=args.ts_count,
            seed=args.seed,
            log_level=args.log_level,
        )
    except PipelineError:
        sys.exit(1)


if __name__ == "__main__":
    main()
