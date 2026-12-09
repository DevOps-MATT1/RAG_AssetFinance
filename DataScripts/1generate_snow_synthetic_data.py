"""Generate synthetic ServiceNow records for FIS Asset Finance support."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "Documentation" / "SNOW"


ENVIRONMENTS = ["UAT", "PROD", "STAGING", "GOLD"]
STATUSES = ["New", "In Progress", "On Hold", "Resolved", "Closed", "Canceled"]
ASSIGNEES = [
    "Dinesh Rajput",
    "Maria Santo",
    "Jermi Luna",
    "David Joe",
    "Arvind Singh",
    "Jules Jordan",
]
CLIENTS = [
    "Canadian Bank",
    "ICICI BANK",
    "HDFC Thailand",
    "ANZ",
    "Scania Europe",
]
SEVERITIES = ["4 - Low", "3 - Medium", "2 - High", "1 - Critical"]

ACTIVITIES = {
    "RITM": [
        "Restart Asset Finance Services",
        "Run SQL Server Script",
        "Deploy Asset Finance new version",
        "Request SQL Server user access",
        "Request latest Bankupload XML file",
        "Refresh UAT database with PROD backup",
        "Request application, server, or database logs",
    ],
    "INC": [
        "Asset Finance services down",
        "Asset Finance running slowly",
        "EOM/EOD process failed or cannot complete",
        "User unable to access or log in to Asset Finance",
        "Asset Finance REST API returning 500 Internal Server Error",
        "Required Production IIS application pool has stopped",
        "Users receiving database connection errors",
        "RabbitMQ service stopped, causing message-processing failure",
    ],
    "CHG": [
        "Request certificate renewal",
        "Request configuration change in AppSetting.xml or Web.config",
        "Windows patch update",
        "SQL Server patch update",
        "Request RabbitMQ certificate renewal",
        "Request SSL certificate renewal",
        "IIS configuration change",
        "Azure VM configuration change, such as disk space or RAM increase",
        "Load balancer or firewall rule change",
        "Environment variable change",
    ],
}

WORK_NOTE_TEMPLATES = {
    "RITM": [
        "Request reviewed for {client} in {environment}. Scope and required access "
        "were confirmed with the requester. The activity is being coordinated with "
        "the responsible support team.",
        "Validated the requested service activity for {client} ({environment}). "
        "The required details have been recorded and the requester will be updated "
        "after the task is completed.",
    ],
    "INC": [
        "Investigated the reported issue for {client} in {environment}. Reviewed "
        "the available application and service details; further monitoring is "
        "needed to confirm recovery.",
        "Initial checks for {client} ({environment}) are complete. The issue and "
        "observed impact have been documented, and the relevant support team is "
        "continuing the investigation.",
    ],
    "CHG": [
        "Change request for {client} in {environment} reviewed. Scope, affected "
        "service, and implementation considerations have been documented for "
        "the change assessment.",
        "Recorded the requested change for {client} ({environment}). The change "
        "is awaiting review and coordination before implementation.",
    ],
}


def isoformat(value: datetime) -> str:
    return value.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def generate_records(
    count: int,
    seed: int,
    extra_clients: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Create seeded records with activity timestamps relative to the current time."""
    if count < 1:
        raise ValueError("count must be at least 1")

    rng = random.Random(seed)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    records = []

    active_clients = list(dict.fromkeys(CLIENTS + extra_clients)) if extra_clients else CLIENTS
    planned_clients: list[str] | None = None
    if extra_clients:
        planned_clients = []
        while len(planned_clients) < count:
            batch = list(active_clients)
            rng.shuffle(batch)
            planned_clients.extend(batch)
        planned_clients = planned_clients[:count]

    for sequence in range(1, count + 1):
        record_type = rng.choice(list(ACTIVITIES))
        client = planned_clients[sequence - 1] if planned_clients is not None else rng.choice(CLIENTS)
        environment = rng.choice(ENVIRONMENTS)
        activity = rng.choice(ACTIVITIES[record_type])
        activity_time = now - timedelta(
            days=rng.randint(0, 365),
            hours=rng.randint(0, 23),
            minutes=rng.randint(0, 59),
        )
        records.append(
            {
                "number": f"{record_type}{sequence:08d}",
                "type": record_type,
                "clientName": client,
                "environment": environment,
                "activityTime": isoformat(activity_time),
                "status": rng.choice(STATUSES),
                "workNotes": rng.choice(WORK_NOTE_TEMPLATES[record_type]).format(
                    client=client,
                    environment=environment,
                ),
                "assignedTo": rng.choice(ASSIGNEES),
                "severity": rng.choice(SEVERITIES),
                "activity": activity,
            }
        )

    return records


def generate_payload(
    count: int,
    seed: int,
    extra_clients: list[str] | None = None,
) -> dict[str, Any]:
    active_clients = list(dict.fromkeys(CLIENTS + extra_clients)) if extra_clients else CLIENTS
    records = generate_records(count, seed, extra_clients=extra_clients)
    return {
        "system": "ServiceNow",
        "domain": "FIS Asset Finance",
        "generatedAt": isoformat(datetime.now(timezone.utc)),
        "seed": seed,
        "count": len(records),
        "referenceData": {
            "environments": ENVIRONMENTS,
            "statuses": STATUSES,
            "assignees": ASSIGNEES,
            "clients": active_clients,
            "severities": SEVERITIES,
            "types": list(ACTIVITIES),
        },
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic ServiceNow support records as JSON."
    )
    parser.add_argument("--count", type=int, default=100, help="number of records")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output JSON path (default: Documentation/SNOW/snow-synthetic-data_<YYYY-MM-DD_HH-MM-SS>.json)",
    )
    parser.add_argument(
        "--extra-clients",
        type=str,
        default=None,
        help="comma-separated additional client names for cross-system correlation",
    )
    args = parser.parse_args()

    extra_clients = (
        [c.strip() for c in args.extra_clients.split(",") if c.strip()]
        if args.extra_clients
        else None
    )

    try:
        payload = generate_payload(args.count, args.seed, extra_clients=extra_clients)
    except ValueError as error:
        parser.error(str(error))

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = args.output or (OUTPUT_DIR / f"snow-synthetic-data_{timestamp}.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {payload['count']} records to {output_file}")


if __name__ == "__main__":
    main()
