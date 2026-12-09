# Cross-System Synthetic Data Correlation Model

This document describes the relational data model, contextual alignment rules, and pipeline orchestration linking the three FIS Asset Finance synthetic datasets:

1. **ServiceNow (SNOW)** — `Documentation/SNOW/snow-synthetic-data_<timestamp>.json`
2. **JIRA** — `Documentation/JIRA/jira-synthetic-data_<timestamp>.xml`
3. **Team Support** — `Documentation/Team Support/team-support-tickets_<timestamp>.json`

---

## 1. Entity Relationship Model

```mermaid
erDiagram
    SNOW_RECORD {
        string number PK "INC00000001 / RITM00000002 / CHG00000003"
        string type "INC | RITM | CHG"
        string clientName "Hosted & SNOW clients"
        string environment "UAT | PROD | STAGING | GOLD"
        string status "New | In Progress | On Hold | Resolved | Closed | Canceled"
        string severity "1 - Critical .. 4 - Low"
        string activity "Canonical incident/request/change description"
        string assignedTo
        string activityTime
        string workNotes
    }

    TEAM_SUPPORT_TICKET {
        string ticketNumber PK "AF-TST-000001 .. AF-TST-000060"
        string clientName
        string Hosted "YES | NO"
        string component "Accounting | Cash Management | ... | Pricing"
        string product "loan | lease | hire purchase | ..."
        string contractReference "Shared with linked JIRA"
        string environment "Production | UAT | SIT"
        string status
        string group
        string linkedJira FK "0..1 JIRA key (nullable)"
        array linkedSnow FK "0..3 SNOW records (ONLY when Hosted = YES)"
        string summary "Aligned with linked JIRA summary"
        string description "References correlated SNOW & JIRA"
    }

    JIRA_ISSUE {
        string key PK "AFEP-1001 | AFDEV-1002 | AFOPS-1003 | AFCR-1004 | AFARC-1005"
        string issueType "Epic | Story | Task | Bug | Sub-task | Improvement | Spike"
        string clientName
        string hosted "YES | NO"
        string component
        string product
        string contractReference
        string environment "UAT | PROD | STAGING | GOLD"
        string status
        string fixVersion
        string epicLink FK "Self-ref to Epic key"
        string parentKey FK "Self-ref to parent issue key"
        string linkedSnow FK "customfield_10106 (0..1 SNOW number, ONLY when hosted = YES)"
        string linkedTeamSupport FK "customfield_10105 (0..N TS ticketNumber, bidirectional)"
        string summary
        string description "References correlated SNOW & Team Support"
    }

    SNOW_RECORD ||--o{ TEAM_SUPPORT_TICKET : "linkedSnow (1..3 when Hosted=YES)"
    SNOW_RECORD ||--o{ JIRA_ISSUE : "linkedSnow / customfield_10106 (0..1 when hosted=YES)"
    JIRA_ISSUE ||--o{ TEAM_SUPPORT_TICKET : "linkedJira <-> customfield_10105 (bidirectional)"
```

---

## 2. Pipeline Execution Sequence

Orchestrated by `DataScripts/run_synthetic_data_pipeline.py`:

```mermaid
flowchart LR
    S1["Stage 1: 1generate_snow_synthetic_data.py<br/>Generates SNOW JSON<br/>(includes all Hosted clients)"]
    S2["Stage 2: 3generate_jira_synthetic_data.py<br/>Generates JIRA XML<br/>Correlates linkedSnow with SNOW"]
    S3["Stage 3: 2generate_team_support_tickets.py<br/>Generates Team Support JSON<br/>Correlates linkedSnow & linkedJira"]
    S4["Stage 4: 3generate_jira_synthetic_data.py<br/>--sync-ts-file<br/>Writes bidirectional Team Support links"]
    S5["Stage 5: Integrity Validator<br/>Verifies 100% FK & context consistency<br/>Writes correlation-manifest.json"]

    S1 -->|"SNOW JSON"| S2
    S1 -->|"SNOW JSON"| S3
    S2 -->|"JIRA XML"| S3
    S3 -->|"Team Support JSON"| S4
    S4 -->|"Synced JIRA XML"| S5
    S1 --> S5
    S3 --> S5
```

- **Fail-fast behavior**: Each stage runs as an isolated subprocess. If any script returns a non-zero exit code, produces missing/malformed output, or fails cross-system validation, the pipeline stops immediately, logs full diagnostics to `Documentation/logs/pipeline_<timestamp>.log`, writes a failed status manifest, and exits with code `1`.

---

## 3. Cross-System Correlation & Integrity Rules

### 3.1 Team Support ↔ ServiceNow (SNOW)
| Rule | Enforcement |
| :--- | :--- |
| **Hosted-only linking** | `linkedSnow` is populated (`1–3` records) **only** when `Hosted == "YES"`. Non-hosted tickets always have `linkedSnow = []`. |
| **Referential integrity** | Every `linkedSnow[*].number` exists in `1generate_snow_synthetic_data.py` output (`records[*].number`). |
| **Client consistency** | `TS.clientName == TS.linkedSnow[*].client == SNOW.clientName`. |
| **Contextual alignment** | `TS.linkedSnow[*].shortDescription` is populated directly from `SNOW.activity`. Selection scores SNOW records by matching environment (`Production ↔ PROD/GOLD`, `UAT ↔ UAT`, `SIT ↔ STAGING`) and investigation scenario/status keywords (e.g., Database Performance → slow/SQL/DB errors; Network Connectivity → firewall/SSL/RabbitMQ; Script statuses → SQL Server script / deployment). |
| **Narrative context** | Team Support `description` and final `statusHistory` `actionTaken` explicitly cite the correlated SNOW record numbers and activities. |

### 3.2 Team Support ↔ JIRA
| Rule | Enforcement |
| :--- | :--- |
| **Cardinality** | At most **one** JIRA issue (`linkedJira`) per Team Support ticket; unused JIRA issues are prioritized for realistic 1-to-1 escalation mapping. |
| **Referential integrity** | Every non-null `TS.linkedJira` exists in `3generate_jira_synthetic_data.py` output (`<item><key>`). |
| **Bidirectional symmetry** | Stage 4 syncs `customfield_10105` (`Linked Team Support Ticket`) in JIRA XML so `TS.linkedJira == J.key` ⟺ `TS.ticketNumber ∈ J.linkedTeamSupport`. |
| **Contextual alignment** | Linked Team Support tickets match `clientName`, `component`, `product`, `contractReference`, and mapped `environment` with the linked JIRA issue, and align `summary` & `description` to represent the same bug, investigation, enhancement, or operational follow-up. |
| **Group/status compatibility** | Selection favors compatible JIRA issue types (e.g., `AF - Development Team` / `Script*` → `Bug`/`Sub-task`/`Story`; `AF - AMS` / `RCA*` → `Spike`/`Bug`; `AF - Change Request Team` → `Improvement`/`Story`/`Epic`). |

### 3.3 JIRA ↔ ServiceNow & 3-Way Triangles (`SNOW ↔ Team Support ↔ JIRA`)
| Rule | Enforcement |
| :--- | :--- |
| **Hosted-only linking** | JIRA `customfield_10106` (`Linked ServiceNow Ticket`) is populated **only** when `hosted == "YES"`. |
| **Referential integrity** | Every JIRA `linkedSnow` exists in SNOW with matching `clientName`, scored by matching `environment`, preferred SNOW record type (`INC`/`RITM`/`CHG`), and keyword overlap. |
| **3-Way consistency** | When a Hosted Team Support ticket links to a JIRA issue that already references a SNOW record `S`, Team Support includes `S` in `linkedSnow`, forming a verified 3-way correlation triangle (`SNOW ↔ Team Support ↔ JIRA`). |

---

## 4. Environment Normalization Map

| SNOW / JIRA Environment | Team Support Environment |
| :--- | :--- |
| `PROD` | `Production` |
| `GOLD` | `Production` |
| `UAT` | `UAT` |
| `STAGING` | `SIT` |

---

## 5. Running the Pipeline

### Full Correlated Pipeline
```powershell
python DataScripts/run_synthetic_data_pipeline.py
```

### Custom Counts & Seed
```powershell
python DataScripts/run_synthetic_data_pipeline.py --snow-count 150 --jira-count 120 --ts-count 80 --seed 99 --log-level INFO
```

### Outputs Produced per Run (`<run_ts>` = `YYYY-MM-DD_HH-MM-SS`)
- `Documentation/SNOW/snow-synthetic-data_<run_ts>.json`
- `Documentation/JIRA/jira-synthetic-data_<run_ts>.xml`
- `Documentation/Team Support/team-support-tickets_<run_ts>.json`
- `Documentation/correlation-manifest_<run_ts>.json` (full cross-system link index & validation metrics)
- `Documentation/logs/pipeline_<run_ts>.log` (step-by-step execution log)

### Standalone Backward Compatibility
All three generator scripts retain their original standalone behavior when invoked directly without correlation flags:
- `python DataScripts/1generate_snow_synthetic_data.py`
- `python DataScripts/2generate_team_support_tickets.py`
- `python DataScripts/3generate_jira_synthetic_data.py`
