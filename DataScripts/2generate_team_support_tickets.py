"""Generate synthetic FIS Asset Finance Team Support ticket JSON."""

from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "Documentation" / "Team Support"

CONSULTANTS = [
    "Gaurav Singh",
    "Sumit Pandey",
    "Vijay Kumar",
    "Abby Lee",
    "Christy Martin",
    "Amita Nangia",
    "Patrick Lamen",
    "Matthew Fisher",
]

GROUPS = [
    "AF - Support Team",
    "AF - Development Team",
    "AF - AMS",
    "AF - Change Request Team",
    "AF - Professional Services",
]

STATUSES = [
    "Assigned to Support Queue",
    "Additional Information requested for the client",
    "In Progress - Support Investigation",
    "In Progress",
    "Script Requested",
    "In Progress - Script Development",
    "Script Ready for Release",
    "RCA Requested",
    "RCA In Progress",
    "RCA Completed",
    "Client to confirm if issue is resolved",
    "Closed",
    "Support Closed - Client to Test",
]

SEVERITIES = ["4 - Low", "3 - Medium", "2 - High", "1 - Critical"]

COMPONENTS = [
    "Accounting",
    "Cash Management",
    "Collections",
    "Contract End of Life",
    "Contract Servicing",
    "Party",
    "Pricing",
]

HOSTED_CLIENTS = [
    "CNH Industries",
    "Toyota Leasing",
    "Nissan Asset Management",
    "BMW Group Financial Services",
    "Canadian Bank",
    "ICICI BANK",
]

NON_HOSTED_CLIENTS = [
    "HDFC Thailand",
    "Australia and New Zealand Banking Group Limited",
    "Scania Europe",
    "Angle Finance",
    "GMF Finance",
    "J P Financial Services",
]

CLIENTS = HOSTED_CLIENTS + NON_HOSTED_CLIENTS
HOSTED_OPTIONS = ["YES", "NO"]

PRODUCTS = [
    "loan",
    "lease",
    "hire purchase",
    "vehicle finance",
    "equipment finance",
]

ISSUE_TEMPLATES = {
    "Accounting": [
        "GL posting mismatch for {product} schedule after mid-term amendment",
        "Deferred income reversal incorrect on early settlement of {product}",
        "VAT/GST calculation rounding difference on invoice batch",
        "Asset depreciation stop date not aligning with contract termination",
        "Suspense account not clearing after payment allocation",
    ],
    "Cash Management": [
        "Direct debit file rejected by bank for {client} origination batch",
        "Unallocated cash not matching contract after part payment",
        "Payment reversal not releasing held funds on {product}",
        "Lockbox remittance mapping failed for dealer-funded contracts",
        "Split payment not applied to principal and interest correctly",
    ],
    "Collections": [
        "Delinquency bucket not advancing after missed installment",
        "Promise-to-pay not stopping automated reminder letters",
        "Write-off workflow stuck after approval for {product}",
        "Collection activity history missing for transferred party",
        "Late fee not waived after hardship flag applied",
    ],
    "Contract End of Life": [
        "Residual value settlement quote incorrect at contract maturity",
        "Return inspection fee not posting on {product} termination",
        "Balloon payment invoice not generated at end of term",
        "Title release checklist incomplete after payoff",
        "Early termination penalty using outdated rate card",
    ],
    "Contract Servicing": [
        "Rate change not recalculating remaining {product} installments",
        "Mid-term asset substitution failing validation",
        "Insurance premium add-on not billed on next due date",
        "Contract status remains Active after full payoff",
        "Amendment effective date overlapping existing variation",
    ],
    "Party": [
        "Dealer hierarchy not cascading permissions to branch users",
        "Guarantor details not copying to new {product} application",
        "KYC refresh flag blocking contract activation",
        "Duplicate party created after address change from dealer portal",
        "Beneficial owner linkage missing on corporate customer",
    ],
    "Pricing": [
        "Quote APR differs from booked {product} after parameter change",
        "Subsidy rate not applying for manufacturer-supported deal",
        "Fee schedule missing documentation fee for {client} product pack",
        "Residual percent table returning stale version in quote",
        "Campaign rate expiry not honoured on cloned quote",
    ],
}

GROUP_BY_STATUS = {
    "Assigned to Support Queue": "AF - Support Team",
    "Additional Information requested for the client": "AF - Support Team",
    "In Progress - Support Investigation": "AF - Support Team",
    "In Progress": "AF - Support Team",
    "Script Requested": "AF - Development Team",
    "In Progress - Script Development": "AF - Development Team",
    "Script Ready for Release": "AF - Development Team",
    "RCA Requested": "AF - AMS",
    "RCA In Progress": "AF - AMS",
    "RCA Completed": "AF - AMS",
    "Client to confirm if issue is resolved": "AF - Support Team",
    "Closed": "AF - Support Team",
    "Support Closed - Client to Test": "AF - Support Team",
}


def iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def build_ticket_number(seq: int) -> str:
    return f"AF-TST-{seq:06d}"


def jira_key(rng: random.Random, status: str, group: str) -> str | None:
    """At most one JIRA issue can be linked to a Team Support ticket."""
    needs_jira = group in {
        "AF - Development Team",
        "AF - Change Request Team",
        "AF - Professional Services",
    } or status in {
        "Script Requested",
        "In Progress - Script Development",
        "Script Ready for Release",
        "RCA Requested",
        "RCA In Progress",
        "RCA Completed",
    }
    if needs_jira or rng.random() < 0.35:
        prefix = {
            "AF - Change Request Team": "AFCR",
            "AF - Professional Services": "AFPS",
            "AF - AMS": "AFAMS",
            "AF - Development Team": "AFDEV",
        }.get(group, "AFSUP")
        return f"{prefix}-{rng.randint(1200, 9800)}"
    return None


def snow_incidents(rng: random.Random, client: str, hosted: str) -> list[dict]:
    """ServiceNow records are linked only when Hosted is YES."""
    if hosted != "YES":
        return []
    count = rng.choices([1, 2, 3], weights=[50, 35, 15])[0]
    records = []
    used = set()
    for _ in range(count):
        kind = rng.choice(["INC", "RITM", "CHG"])
        number = f"{kind}{rng.randint(10_000_000, 19_999_999)}"
        if number in used:
            continue
        used.add(number)
        records.append(
            {
                "number": number,
                "sourceSystem": "ServiceNow",
                "client": client,
                "shortDescription": rng.choice(
                    [
                        "Production incident raised by client operations",
                        "Service request for data correction",
                        "Change linked to weekend release",
                        "P1/P2 incident from client service desk",
                    ]
                ),
            }
        )
    return records


def choose_group(rng: random.Random, status: str) -> str:
    preferred = GROUP_BY_STATUS.get(status, "AF - Support Team")
    if status in {"In Progress", "Assigned to Support Queue", "Script Requested"}:
        if rng.random() < 0.28:
            return rng.choice(
                ["AF - Change Request Team", "AF - Professional Services", "AF - AMS"]
            )
    return preferred


PUBLIC_STATUSES = {
    "Additional Information requested for the client",
    "Client to confirm if issue is resolved",
    "Support Closed - Client to Test",
    "Closed",
    "Script Ready for Release",
}

SOLUTION_STATUSES = {
    "Client to confirm if issue is resolved",
    "Closed",
    "Support Closed - Client to Test",
    "Script Ready for Release",
}

# Public Tag is shared with the client. Post Tag is internal communication.
TAGS = {
    "Public Tag": "Communication is shared with the client.",
    "Post Tag": "Internal communication.",
}


def tag_for(status: str) -> str:
    return "Public Tag" if status in PUBLIC_STATUSES else "Post Tag"


def investigation_notes(
    rng: random.Random,
    step: str,
    scenario: str,
    component: str,
    client: str,
    product: str,
    contract_ref: str,
    environment: str,
) -> dict:
    """Structured investigation note for one status change."""
    if step == "Assigned to Support Queue":
        return {
            "scenario": "Ticket Triage",
            "investigationPerformed": [
                f"Ticket logged for {client} {component} on contract {contract_ref}.",
                f"Environment recorded as {environment}. Product type is {product}.",
                "Initial severity and component assigned from the client report.",
            ],
            "logFindings": ["Application logs not yet reviewed."],
            "databaseFindings": ["Database checks not yet started."],
            "networkInfrastructure": ["No infrastructure check performed at triage."],
            "actionTaken": [
                "Ticket created and placed on the Asset Finance support queue.",
                "Support consultant assigned.",
            ],
            "rootCause": None,
            "probableCause": "Not yet determined.",
            "currentStatus": "Assigned to Support Queue",
            "nextAction": [
                "Support consultant to start investigation using the reported workflow, logs, and contract evidence.",
            ],
        }

    if scenario == "Application Error":
        root = None
        probable = "Issue appears to originate from application processing logic."
        logs = [
            "Reviewed application logs for the reported timeframe.",
            f"Identified multiple exceptions related to {component} request processing on {contract_ref}.",
            "Additional log analysis is required to identify the exact failure point.",
        ]
        db = [
            "Verified database connectivity and confirmed successful connections.",
            "No database corruption or availability issue observed.",
        ]
        net = ["No infrastructure-level issues observed."]
        performed = [
            f"Reviewed the {product} workflow for contract {contract_ref} in {environment}.",
            "Compared the failing request with a successful transaction in the same component.",
        ]
        actions = [
            "Captured the exception stack and correlated it to the client timestamp.",
            "Recorded the failing request payload for development.",
        ]
        nxt = ["Engage application development team for further analysis."]
        if step in {"Script Requested", "In Progress - Script Development", "Script Ready for Release"}:
            actions.append("Data-correction or code-fix script requested from development.")
            nxt = ["Development to complete the script and confirm the release window."]
        if step in {"Client to confirm if issue is resolved", "Support Closed - Client to Test", "Closed"}:
            probable = "Application processing exception addressed pending client confirmation."
            nxt = [f"Client {client} to retest the {component} transaction and confirm the outcome."]
    elif scenario == "Database Performance Issue":
        root = None
        probable = "Performance degradation may be related to indexing or data volume."
        logs = [
            f"Application logs show slow {component} responses for contract {contract_ref}.",
            "No unhandled application exception found in the reported window.",
        ]
        db = [
            "Reviewed database health and server status.",
            "Database is online and accessible.",
            "Executed the affected query and reproduced the issue.",
            "Execution plan indicates a high-cost table scan.",
            "No database corruption detected.",
        ]
        net = ["Network latency to the database host is within the normal range."]
        performed = [
            "Reviewed database health, server status, and the affected query.",
            "Compared the execution plan with a known-good run.",
        ]
        actions = [
            "Captured the execution plan and query duration for the failing transaction.",
            "Confirmed there is no corruption or availability outage.",
        ]
        nxt = ["Review indexing strategy and query optimization options."]
        if step in {"RCA Requested", "RCA In Progress", "RCA Completed"}:
            nxt = ["AMS to document the query plan and recommend an index or statistics change."]
    elif scenario == "Network Connectivity Issue":
        root = None
        probable = "Issue may be related to firewall, proxy, or network restrictions."
        logs = [
            "Application services on the source host are operational.",
            f"Outbound call from {component} failed before a business response was returned.",
        ]
        db = ["Database connectivity from the application tier is healthy."]
        net = [
            f"Verified application availability from the {environment} source server.",
            "Tested connectivity to the target endpoint.",
            "DNS resolution completed successfully.",
            "Communication to the destination endpoint is failing.",
        ]
        performed = [
            "Tested application availability, DNS resolution, and connectivity to the target endpoint.",
        ]
        actions = [
            "Collected source host, target host, port, and timestamp for the failed call.",
            "Confirmed local application services are operational.",
        ]
        nxt = ["Coordinate with the network team to validate access paths and ports."]
    elif scenario == "Issue Not Reproducible":
        root = None
        probable = "The issue appears to be intermittent."
        logs = [
            "No relevant errors identified in logs during testing.",
            f"Log review for {contract_ref} in the reported window did not show a matching exception.",
        ]
        db = ["Dependent data for the contract is present and readable."]
        net = ["Dependent services are available and healthy."]
        performed = [
            "Reviewed the reported issue details.",
            f"Attempted to reproduce the issue using the provided {product} workflow.",
        ]
        actions = [
            "Functionality is currently operating as expected.",
            "No matching error was found in logs during the retest.",
        ]
        nxt = ["Continue monitoring and request additional logs if the issue recurs."]
        if step == "Additional Information requested for the client":
            nxt = [
                f"Request exact timestamp, user id, contract {contract_ref} screenshots, and log extract from {client}.",
            ]
    else:
        root = "Duplicate record insertion attempt caused by application validation logic."
        probable = "Duplicate key violation during transaction processing."
        logs = [
            "Reviewed application and database logs.",
            f"Identified duplicate key violation during {component} transaction processing on {contract_ref}.",
        ]
        db = [
            "Verified that a record with the same key already exists.",
            "Database availability and performance are normal.",
        ]
        net = ["No network or infrastructure fault observed."]
        performed = [
            "Reviewed application and database logs for the failing transaction.",
            "Confirmed the failing key against the existing contract or party record.",
        ]
        actions = [
            "Ruled out database availability and performance as the cause.",
            "Documented the duplicate key and the validation path that allowed the insert.",
        ]
        nxt = ["Development team to review validation and duplicate handling logic."]
        if step == "RCA Completed":
            nxt = ["Share the root cause with the client and track the permanent fix."]
        if step in {"Client to confirm if issue is resolved", "Support Closed - Client to Test"}:
            nxt = [f"Client {client} to retest contract {contract_ref} and confirm the duplicate is no longer raised."]
        if step == "Closed":
            nxt = ["No further support action. Permanent fix tracked with development if still open."]

    return {
        "scenario": scenario,
        "investigationPerformed": performed,
        "logFindings": logs,
        "databaseFindings": db,
        "networkInfrastructure": net,
        "actionTaken": actions,
        "rootCause": root if step in {
            "RCA Completed",
            "Client to confirm if issue is resolved",
            "Support Closed - Client to Test",
            "Closed",
            "Script Ready for Release",
        } or scenario == "Root Cause Identified" else None,
        "probableCause": probable,
        "currentStatus": step,
        "nextAction": nxt,
    }


def build_solution(
    status: str,
    scenario: str,
    assignee: str,
    updated: datetime,
    component: str,
    client: str,
    product: str,
    contract_ref: str,
    environment: str,
    summary: str,
    linked_jira: str | None,
) -> dict | None:
    """Explain the fix once the ticket has a solution the client can use or test."""
    if status not in SOLUTION_STATUSES:
        return None

    jira_note = f" Tracked under {linked_jira}." if linked_jira else ""
    if scenario == "Application Error":
        cause = (
            f"The {component} process raised an unhandled exception while posting the {product} "
            f"transaction on contract {contract_ref}."
        )
        fix = (
            f"Application processing was corrected so the {component} request completes validation "
            f"before the transaction is committed. The failing contract was reprocessed successfully in {environment}."
        )
        steps = [
            f"Identified the exception in {component} logs for {contract_ref}.",
            "Corrected the processing path that aborted the request.",
            f"Reprocessed the {product} transaction and confirmed it completed without error.",
        ]
    elif scenario == "Database Performance Issue":
        cause = (
            f"The {component} query for contract {contract_ref} was performing a high-cost table scan, "
            f"which made the {product} transaction time out."
        )
        fix = (
            "The query was rewritten to use the existing contract key, and statistics were refreshed "
            f"so the optimizer no longer chooses a full scan. Response time in {environment} is back within the normal range."
        )
        steps = [
            "Reproduced the slow query and captured the execution plan.",
            "Adjusted the query filter and refreshed statistics on the affected tables.",
            f"Re-ran the {component} transaction for {contract_ref} and confirmed the duration dropped.",
        ]
    elif scenario == "Network Connectivity Issue":
        cause = (
            f"The {component} service could resolve the target host but could not open the required port "
            f"from the {environment} application server."
        )
        fix = (
            "Firewall and proxy rules were updated so the application server can reach the destination endpoint. "
            f"Connectivity from {environment} was retested and the call now returns a business response."
        )
        steps = [
            "Confirmed DNS resolution and isolated the failure to the destination port.",
            "Network team opened the required path from the application server.",
            f"Retested the {component} call for {client} and confirmed the endpoint responds.",
        ]
    elif scenario == "Issue Not Reproducible":
        cause = (
            f"The reported {component} behaviour on contract {contract_ref} could not be reproduced "
            "with the details supplied, and no matching error was present in the logs."
        )
        fix = (
            f"The {product} workflow was retested in {environment} and completed as expected. "
            f"Monitoring remains in place for {client}. If the issue returns, a fresh log extract for the same timestamp is required."
        )
        steps = [
            "Retested the reported workflow with the contract and user details provided.",
            "Confirmed dependent services and data are healthy.",
            "Closed the investigation as intermittent, with monitoring left active.",
        ]
    else:
        cause = (
            f"A duplicate key already existed for contract {contract_ref}, and {component} validation "
            f"allowed a second insert during {product} processing."
        )
        fix = (
            "The duplicate row was corrected and validation now rejects a second insert for the same key "
            f"before the transaction is saved. Contract {contract_ref} can be processed again without the violation."
        )
        steps = [
            "Matched the failing key to the existing contract or party record.",
            "Removed or corrected the duplicate data.",
            "Updated validation so a duplicate insert is rejected with a business message.",
        ]

    if status == "Script Ready for Release":
        outcome = (
            f"A data-correction script for {contract_ref} is built and ready for the next {environment} release window. "
            f"It has been validated in a non-production run.{jira_note}"
        )
        client_action = (
            f"{client} will be asked to retest after the script is released. Reported issue: {summary}."
        )
    elif status == "Support Closed - Client to Test":
        outcome = f"The correction has been released to {environment}. Support is closed pending client testing.{jira_note}"
        client_action = f"{client} to test contract {contract_ref} in {component} and report any remaining difference."
    elif status == "Client to confirm if issue is resolved":
        outcome = f"The correction has been applied in {environment} and is waiting on client confirmation.{jira_note}"
        client_action = f"{client} to confirm that the issue '{summary}' no longer occurs on contract {contract_ref}."
    else:
        outcome = f"The client confirmed the issue is resolved in {environment}. The ticket is closed.{jira_note}"
        client_action = "No further client action. Reopen the ticket if the same contract fails again."

    return {
        "providedAt": iso(updated),
        "providedBy": assignee,
        "scenario": scenario,
        "issue": summary,
        "cause": cause,
        "explanation": fix,
        "stepsApplied": steps,
        "outcome": outcome.strip(),
        "clientAction": client_action,
    }


def choose_scenario(rng: random.Random, status: str) -> str:
    if status.startswith("RCA"):
        return rng.choices(
            ["Root Cause Identified", "Database Performance Issue", "Application Error"],
            weights=[5, 3, 2],
            k=1,
        )[0]
    if status == "Additional Information requested for the client":
        return rng.choice(["Issue Not Reproducible", "Application Error", "Network Connectivity Issue"])
    return rng.choice(
        [
            "Application Error",
            "Database Performance Issue",
            "Network Connectivity Issue",
            "Issue Not Reproducible",
            "Root Cause Identified",
        ]
    )


def build_history(
    rng: random.Random,
    created: datetime,
    updated: datetime,
    assignee: str,
    status: str,
    component: str,
    client: str,
    product: str,
    contract_ref: str,
    environment: str,
) -> list[dict]:
    path_prefixes = {
        "Assigned to Support Queue": ["Assigned to Support Queue"],
        "Additional Information requested for the client": [
            "Assigned to Support Queue",
            "In Progress - Support Investigation",
            "Additional Information requested for the client",
        ],
        "In Progress - Support Investigation": [
            "Assigned to Support Queue",
            "In Progress - Support Investigation",
        ],
        "In Progress": [
            "Assigned to Support Queue",
            "In Progress - Support Investigation",
            "In Progress",
        ],
        "Script Requested": [
            "Assigned to Support Queue",
            "In Progress - Support Investigation",
            "Script Requested",
        ],
        "In Progress - Script Development": [
            "Assigned to Support Queue",
            "In Progress - Support Investigation",
            "Script Requested",
            "In Progress - Script Development",
        ],
        "Script Ready for Release": [
            "Assigned to Support Queue",
            "Script Requested",
            "In Progress - Script Development",
            "Script Ready for Release",
        ],
        "RCA Requested": [
            "Assigned to Support Queue",
            "In Progress - Support Investigation",
            "RCA Requested",
        ],
        "RCA In Progress": [
            "Assigned to Support Queue",
            "RCA Requested",
            "RCA In Progress",
        ],
        "RCA Completed": [
            "Assigned to Support Queue",
            "RCA Requested",
            "RCA In Progress",
            "RCA Completed",
        ],
        "Client to confirm if issue is resolved": [
            "Assigned to Support Queue",
            "In Progress - Support Investigation",
            "In Progress",
            "Client to confirm if issue is resolved",
        ],
        "Support Closed - Client to Test": [
            "Assigned to Support Queue",
            "In Progress",
            "Support Closed - Client to Test",
        ],
        "Closed": [
            "Assigned to Support Queue",
            "In Progress - Support Investigation",
            "In Progress",
            "Client to confirm if issue is resolved",
            "Closed",
        ],
    }
    steps = path_prefixes.get(status, [status])
    scenario = choose_scenario(rng, status)
    history = []
    span = max((updated - created).total_seconds(), 3600)
    for i, step in enumerate(steps):
        at = created + timedelta(seconds=span * i / max(len(steps) - 1, 1))
        notes = investigation_notes(
            rng, step, scenario, component, client, product, contract_ref, environment
        )
        tag = tag_for(step)
        history.append(
            {
                "at": iso(at),
                "fromStatus": None if i == 0 else steps[i - 1],
                "toStatus": step,
                "changedBy": "System" if i == 0 else assignee,
                "tags": [tag],
                "investigationNotes": notes,
                "comment": notes["nextAction"][0],
            }
        )
    return history


ENV_JIRA_TO_TS = {
    "PROD": "Production",
    "UAT": "UAT",
    "STAGING": "SIT",
    "GOLD": "Production",
}

ENV_TS_TO_SNOW = {
    "Production": {"PROD", "GOLD"},
    "UAT": {"UAT"},
    "SIT": {"STAGING"},
}

SNOW_SCENARIO_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Database Performance Issue": ("slowly", "database", "sql server", "logs", "uat database"),
    "Network Connectivity Issue": (
        "firewall",
        "load balancer",
        "ssl",
        "certificate",
        "rabbitmq",
        "access or log in",
        "services down",
    ),
    "Application Error": (
        "rest api",
        "500",
        "iis",
        "eom/eod",
        "appsetting.xml",
        "restart asset finance",
        "logs",
    ),
    "Root Cause Identified": ("sql server script", "logs", "appsetting.xml", "eom/eod", "rest api"),
    "Issue Not Reproducible": ("logs", "slowly", "restart asset finance", "access or log in"),
}


def load_snow_records(snow_file: Path) -> list[dict[str, Any]]:
    """Load ServiceNow records generated by 1generate_snow_synthetic_data.py."""
    data = json.loads(snow_file.read_text(encoding="utf-8"))
    records = data.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Invalid ServiceNow JSON structure in {snow_file}: missing 'records' list")
    return records


def load_jira_records(jira_file: Path) -> list[dict[str, Any]]:
    """Load JIRA issues generated by 3generate_jira_synthetic_data.py."""
    tree = ET.parse(jira_file)
    root = tree.getroot()
    channel = root.find("channel")
    if channel is None:
        raise ValueError(f"Invalid JIRA XML structure in {jira_file}: missing <channel>")

    records: list[dict[str, Any]] = []
    for item in channel.findall("item"):
        client_el = item.find("client")
        custom_map: dict[str, str] = {}
        customfields = item.find("customfields")
        if customfields is not None:
            for cf in customfields.findall("customfield"):
                cf_id = cf.attrib.get("id", "")
                val_el = cf.find("customfieldvalues/customfieldvalue")
                if cf_id and val_el is not None and val_el.text:
                    custom_map[cf_id] = val_el.text.strip()

        key_text = (item.findtext("key") or "").strip()
        if not key_text:
            continue
        records.append(
            {
                "key": key_text,
                "summary": (item.findtext("summary") or "").strip(),
                "issueType": (item.findtext("type") or "").strip(),
                "status": (item.findtext("status") or "").strip(),
                "priority": (item.findtext("priority") or "").strip(),
                "component": (item.findtext("component") or "").strip(),
                "clientName": (client_el.text or "").strip() if client_el is not None else custom_map.get("customfield_10100", ""),
                "hosted": client_el.attrib.get("hosted", "NO") if client_el is not None else "NO",
                "environment": (item.findtext("environment") or "").strip(),
                "fixVersion": (item.findtext("fixVersion") or "").strip(),
                "assignee": (item.findtext("assignee") or "").strip(),
                "product": custom_map.get("customfield_10102", ""),
                "contractReference": custom_map.get("customfield_10104", ""),
                "linkedSnow": custom_map.get("customfield_10106"),
            }
        )
    return records


def should_link_jira(rng: random.Random, status: str, group: str) -> bool:
    needs_jira = group in {
        "AF - Development Team",
        "AF - Change Request Team",
        "AF - Professional Services",
    } or status in {
        "Script Requested",
        "In Progress - Script Development",
        "Script Ready for Release",
        "RCA Requested",
        "RCA In Progress",
        "RCA Completed",
    }
    return needs_jira or rng.random() < 0.35


def select_correlated_jira(
    rng: random.Random,
    jira_records: list[dict[str, Any]],
    used_jira_keys: set[str],
    client: str,
    hosted: str,
    component: str,
    environment: str,
    status: str,
    group: str,
) -> dict[str, Any] | None:
    """Pick a real JIRA issue matching client and best aligned in component, type, and environment."""
    same_client = [j for j in jira_records if j["clientName"] == client]
    if not same_client:
        return None

    unused = [j for j in same_client if j["key"] not in used_jira_keys]
    pool = unused if unused else same_client

    if group == "AF - Change Request Team":
        preferred_types = {"Improvement", "Story", "Epic"}
    elif group == "AF - Development Team" or status.startswith("Script") or "Script" in status:
        preferred_types = {"Bug", "Sub-task", "Story"}
    elif group == "AF - AMS" or status.startswith("RCA"):
        preferred_types = {"Spike", "Bug"}
    elif group == "AF - Professional Services":
        preferred_types = {"Story", "Task", "Improvement"}
    else:
        preferred_types = {"Bug", "Task", "Spike"}

    scored: list[tuple[int, dict[str, Any]]] = []
    for j in pool:
        score = 0
        if j["component"] == component:
            score += 5
        if j["issueType"] in preferred_types:
            score += 3
        if ENV_JIRA_TO_TS.get(j["environment"]) == environment:
            score += 2
        if hosted == "YES" and j.get("linkedSnow"):
            score += 1
        scored.append((score, j))

    max_score = max(s for s, _ in scored)
    best = [j for s, j in scored if s == max_score]
    chosen = rng.choice(best)
    used_jira_keys.add(chosen["key"])
    return chosen


def align_summary_with_jira(jira_rec: dict[str, Any]) -> str:
    """Create a Team Support ticket summary aligned with the correlated JIRA issue."""
    j_summary = jira_rec["summary"]
    j_type = jira_rec["issueType"]
    if j_type == "Bug":
        return j_summary
    if j_type == "Spike":
        return f"Support investigation: {j_summary}"
    if j_type in {"Improvement", "Story", "Epic"}:
        return f"Client enhancement request: {j_summary}"
    return f"Operational support follow-up: {j_summary}"


def select_correlated_snow_incidents(
    rng: random.Random,
    snow_records: list[dict[str, Any]],
    used_snow_numbers: set[str],
    client: str,
    hosted: str,
    environment: str,
    scenario: str,
    status: str,
    preferred_snow_number: str | None = None,
) -> list[dict[str, Any]]:
    """Link 1-3 real ServiceNow records for Hosted clients with matching client and aligned context."""
    if hosted != "YES":
        return []

    same_client = [rec for rec in snow_records if rec.get("clientName") == client]
    if not same_client:
        return []

    count = min(len(same_client), rng.choices([1, 2, 3], weights=[50, 35, 15])[0])
    chosen_records: list[dict[str, Any]] = []
    chosen_numbers: set[str] = set()

    # Keep 3-way consistency when the correlated JIRA issue already references a SNOW record.
    if preferred_snow_number:
        pref = next((r for r in same_client if r.get("number") == preferred_snow_number), None)
        if pref is not None:
            chosen_records.append(pref)
            chosen_numbers.add(pref["number"])
            used_snow_numbers.add(pref["number"])

    target_envs = ENV_TS_TO_SNOW.get(environment, set())
    keywords = SNOW_SCENARIO_KEYWORDS.get(scenario, ())

    while len(chosen_records) < count:
        remaining = [r for r in same_client if r.get("number") not in chosen_numbers]
        if not remaining:
            break
        scored: list[tuple[int, dict[str, Any]]] = []
        for rec in remaining:
            score = 0
            if rec.get("environment") in target_envs:
                score += 3
            activity_lower = str(rec.get("activity", "")).lower()
            if any(kw in activity_lower for kw in keywords):
                score += 3
            if "Script" in status and ("sql server script" in activity_lower or "deploy asset finance" in activity_lower):
                score += 3
            if rec.get("number") not in used_snow_numbers:
                score += 1
            scored.append((score, rec))

        max_score = max(s for s, _ in scored)
        top = [rec for s, rec in scored if s >= max_score - 1]
        picked = rng.choice(top)
        chosen_records.append(picked)
        chosen_numbers.add(picked["number"])
        used_snow_numbers.add(picked["number"])

    return [
        {
            "number": rec["number"],
            "type": rec["type"],
            "sourceSystem": "ServiceNow",
            "client": rec["clientName"],
            "environment": rec["environment"],
            "status": rec["status"],
            "shortDescription": rec["activity"],
        }
        for rec in chosen_records
    ]


def generate(
    n: int = 60,
    seed: int = SEED,
    snow_records: list[dict[str, Any]] | None = None,
    jira_records: list[dict[str, Any]] | None = None,
) -> dict:
    rng = random.Random(seed)
    now = datetime(2026, 11, 13, 16, 30, tzinfo=timezone.utc)
    tickets = []
    used_jira_keys: set[str] = set()
    used_snow_numbers: set[str] = set()
    correlated_mode = snow_records is not None or jira_records is not None

    # Keep status coverage reasonably even, with more open work than closed.
    status_weights = [
        8,
        6,
        9,
        8,
        5,
        6,
        4,
        3,
        4,
        3,
        5,
        6,
        5,
    ]

    for seq in range(1, n + 1):
        status = rng.choices(STATUSES, weights=status_weights, k=1)[0]
        component = rng.choice(COMPONENTS)
        hosted = rng.choice(HOSTED_OPTIONS)
        client = rng.choice(HOSTED_CLIENTS if hosted == "YES" else NON_HOSTED_CLIENTS)
        product = rng.choice(PRODUCTS)
        assignee = rng.choice(CONSULTANTS)
        group = choose_group(rng, status)
        severity = rng.choices(SEVERITIES, weights=[28, 42, 22, 8], k=1)[0]
        age_days = rng.randint(1, 120)
        created = now - timedelta(days=age_days, hours=rng.randint(0, 20), minutes=rng.randint(0, 59))
        if status == "Closed":
            updated = created + timedelta(days=rng.randint(2, min(45, age_days)))
        else:
            updated = now - timedelta(hours=rng.randint(0, 72), minutes=rng.randint(0, 59))
            if updated < created:
                updated = created + timedelta(hours=2)

        summary = rng.choice(ISSUE_TEMPLATES[component]).format(product=product, client=client)
        contract_ref = f"{client[:3].upper()}-{rng.randint(100000, 999999)}"
        environment = rng.choice(["Production", "UAT", "SIT"])

        matched_jira: dict[str, Any] | None = None
        if jira_records is not None:
            if should_link_jira(rng, status, group):
                matched_jira = select_correlated_jira(
                    rng=rng,
                    jira_records=jira_records,
                    used_jira_keys=used_jira_keys,
                    client=client,
                    hosted=hosted,
                    component=component,
                    environment=environment,
                    status=status,
                    group=group,
                )
            linked_jira = matched_jira["key"] if matched_jira else None
            if matched_jira:
                component = matched_jira["component"] or component
                if matched_jira.get("product"):
                    product = matched_jira["product"]
                if matched_jira.get("contractReference"):
                    contract_ref = matched_jira["contractReference"]
                environment = ENV_JIRA_TO_TS.get(matched_jira["environment"], environment)
                summary = align_summary_with_jira(matched_jira)
        else:
            linked_jira = jira_key(rng, status, group)

        history = build_history(
            rng,
            created,
            updated,
            assignee,
            status,
            component,
            client,
            product,
            contract_ref,
            environment,
        )
        scenario = history[-1]["investigationNotes"]["scenario"]

        if snow_records is not None:
            linked_snow = select_correlated_snow_incidents(
                rng=rng,
                snow_records=snow_records,
                used_snow_numbers=used_snow_numbers,
                client=client,
                hosted=hosted,
                environment=environment,
                scenario=scenario,
                status=status,
                preferred_snow_number=matched_jira.get("linkedSnow") if matched_jira else None,
            )
        else:
            linked_snow = snow_incidents(rng, client, hosted)

        description = (
            f"Client {client} reported an issue in {component} on the FIS Asset Finance "
            f"platform while processing a {product} contract {contract_ref} in {environment}. "
            f"Support is investigating process, parameter and data impacts across dealer, "
            f"branch and direct origination channels."
        )
        if correlated_mode:
            if linked_snow:
                snow_refs = "; ".join(
                    f"{rec['number']} ({rec['environment']} - {rec['shortDescription']})"
                    for rec in linked_snow
                )
                description += f" Related ServiceNow record(s): {snow_refs}."
                history[-1]["investigationNotes"]["actionTaken"].append(
                    f"Correlated with ServiceNow record(s): {', '.join(rec['number'] for rec in linked_snow)}."
                )
            if matched_jira:
                description += (
                    f" Related JIRA issue: {matched_jira['key']} "
                    f"({matched_jira['issueType']}, {matched_jira['status']}) - {matched_jira['summary']}."
                )
                history[-1]["investigationNotes"]["actionTaken"].append(
                    f"Correlated with JIRA issue {matched_jira['key']} ({matched_jira['summary']})."
                )

        ticket = {
            "ticketNumber": build_ticket_number(seq),
            "assignedTo": assignee,
            "group": group,
            "status": status,
            "severity": severity,
            "component": component,
            "clientName": client,
            "Hosted": hosted,
            "linkedJira": linked_jira,
            "linkedSnow": linked_snow,
            "summary": summary,
            "description": description,
            "product": product,
            "contractReference": contract_ref,
            "environment": environment,
            "createdAt": iso(created),
            "updatedAt": iso(updated),
            "createdBy": "Client Portal / Service Desk",
            "solution": build_solution(
                status,
                scenario,
                assignee,
                updated,
                component,
                client,
                product,
                contract_ref,
                environment,
                summary,
                linked_jira,
            ),
            "statusHistory": history,
        }
        tickets.append(ticket)

    # Guarantee every reference value appears at least once.
    def first_missing(values: list[str], key: str) -> str | None:
        present = {t[key] for t in tickets}
        for value in values:
            if value not in present:
                return value
        return None

    coverage_candidates = (
        sorted(tickets, key=lambda t: (t["linkedJira"] is not None, len(t["linkedSnow"])))
        if correlated_mode
        else tickets
    )

    for ticket in coverage_candidates:
        missing_group = first_missing(GROUPS, "group")
        if missing_group:
            ticket["group"] = missing_group
            continue
        missing_consultant = first_missing(CONSULTANTS, "assignedTo")
        if missing_consultant:
            ticket["assignedTo"] = missing_consultant
            continue
        missing_client = first_missing(CLIENTS, "clientName")
        if missing_client and (not correlated_mode or ticket["linkedJira"] is None):
            ticket["clientName"] = missing_client
            ticket["Hosted"] = "YES" if missing_client in HOSTED_CLIENTS else "NO"
            if snow_records is not None:
                ticket["linkedSnow"] = select_correlated_snow_incidents(
                    rng=rng,
                    snow_records=snow_records,
                    used_snow_numbers=used_snow_numbers,
                    client=missing_client,
                    hosted=ticket["Hosted"],
                    environment=ticket["environment"],
                    scenario=ticket["statusHistory"][-1]["investigationNotes"]["scenario"],
                    status=ticket["status"],
                )
            else:
                for rec in ticket["linkedSnow"]:
                    rec["client"] = missing_client
                ticket["linkedSnow"] = snow_incidents(rng, missing_client, ticket["Hosted"])
            continue
        missing_hosted = first_missing(HOSTED_OPTIONS, "Hosted")
        if missing_hosted and (not correlated_mode or ticket["linkedJira"] is None):
            ticket["Hosted"] = missing_hosted
            candidate_clients = HOSTED_CLIENTS if missing_hosted == "YES" else NON_HOSTED_CLIENTS
            ticket["clientName"] = rng.choice(candidate_clients)
            if snow_records is not None:
                ticket["linkedSnow"] = select_correlated_snow_incidents(
                    rng=rng,
                    snow_records=snow_records,
                    used_snow_numbers=used_snow_numbers,
                    client=ticket["clientName"],
                    hosted=missing_hosted,
                    environment=ticket["environment"],
                    scenario=ticket["statusHistory"][-1]["investigationNotes"]["scenario"],
                    status=ticket["status"],
                )
            else:
                ticket["linkedSnow"] = snow_incidents(rng, ticket["clientName"], missing_hosted)
            continue
        missing_component = first_missing(COMPONENTS, "component")
        if missing_component and (not correlated_mode or ticket["linkedJira"] is None):
            ticket["component"] = missing_component
            continue
        missing_status = first_missing(STATUSES, "status")
        if missing_status:
            ticket["status"] = missing_status
            continue
        missing_severity = first_missing(SEVERITIES, "severity")
        if missing_severity:
            ticket["severity"] = missing_severity
            continue
        if not correlated_mode:
            break

    return {
        "platform": "FIS Asset Finance",
        "system": "Team Support Ticket System",
        "generatedAt": iso(now),
        "seed": seed,
        "count": len(tickets),
        "referenceData": {
            "consultants": CONSULTANTS,
            "groups": GROUPS,
            "statuses": STATUSES,
            "severities": SEVERITIES,
            "components": COMPONENTS,
            "clients": CLIENTS,
            "hostedClients": HOSTED_CLIENTS,
            "nonHostedClients": NON_HOSTED_CLIENTS,
            "hostedOptions": HOSTED_OPTIONS,
            "tags": TAGS,
            "solutionStatuses": sorted(SOLUTION_STATUSES),
            "investigationNoteFields": [
                "investigationPerformed",
                "logFindings",
                "databaseFindings",
                "networkInfrastructure",
                "actionTaken",
                "rootCause",
                "probableCause",
                "currentStatus",
                "nextAction",
            ],
            "linkRules": {
                "linkedJira": "At most one JIRA issue key may be linked to a Team Support ticket.",
                "linkedSnow": "ServiceNow records (INC/RITM/CHG) are created and linked only when Hosted is YES.",
            },
        },
        "tickets": tickets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic FIS Asset Finance Team Support ticket JSON."
    )
    parser.add_argument("--count", type=int, default=60, help="number of tickets")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output JSON path (default: Documentation/Team Support/team-support-tickets_<YYYY-MM-DD_HH-MM-SS>.json)",
    )
    parser.add_argument(
        "--snow-file",
        type=Path,
        default=None,
        help="path to generated ServiceNow JSON file for cross-system correlation",
    )
    parser.add_argument(
        "--jira-file",
        type=Path,
        default=None,
        help="path to generated JIRA XML file for cross-system correlation",
    )
    args = parser.parse_args()

    snow_records = load_snow_records(args.snow_file) if args.snow_file else None
    jira_records = load_jira_records(args.jira_file) if args.jira_file else None

    payload = generate(
        n=args.count,
        seed=args.seed,
        snow_records=snow_records,
        jira_records=jira_records,
    )
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = args.output or (OUTPUT_DIR / f"team-support-tickets_{timestamp}.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {payload['count']} tickets to {output_file}")


if __name__ == "__main__":
    main()