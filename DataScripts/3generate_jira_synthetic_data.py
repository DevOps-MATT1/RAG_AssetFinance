"""Generate synthetic JIRA ticket XML exports for FIS Asset Finance."""

from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "Documentation" / "JIRA"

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

ENVIRONMENTS = ["UAT", "PROD", "STAGING", "GOLD"]

STATUSES = [
    "Open / To Do",
    "In Progress",
    "On Hold / Pending",
    "Blocked",
    "In Review",
    "Ready for Testing",
    "In Testing / QA",
    "Resolved",
    "Done / Closed",
    "Reopened",
    "Cancelled",
]

ISSUE_TYPES = [
    "Epic",
    "Story",
    "Task",
    "Bug",
    "Sub-task",
    "Improvement",
    "Spike",
]

PRIORITIES = [
    "Highest",
    "High",
    "Medium",
    "Low",
    "Lowest",
]

FIX_VERSIONS = [
    "2026.05",
    "2026.06",
    "2026.07",
    "2026.08",
    "2026.09",
    "2026.10",
    "2026.11",
    "2026.12",
]

DEVELOPERS = [
    "Franklin Sierra",
    "Jaylen Blackwell",
    "Zoe Durham",
    "Alexander Morse",
    "Aisha Francis",
    "Vikram Singh",
    "Arvind Kumar Yadav",
    "Pankaj Kumar",
    "Yash Mittal",
    "Sumit Mitra",
]

PRODUCTS = [
    "loan",
    "lease",
    "hire purchase",
    "vehicle finance",
    "equipment finance",
]

CHANNELS = [
    "direct business",
    "dealer network",
    "branch network",
]

RESOLVED_STATUSES = {"Resolved", "Done / Closed"}

PROJECT_KEY_BY_TYPE = {
    "Epic": "AFEP",
    "Story": "AFDEV",
    "Task": "AFOPS",
    "Bug": "AFDEV",
    "Sub-task": "AFDEV",
    "Improvement": "AFCR",
    "Spike": "AFARC",
}

ISSUE_TEMPLATES: dict[str, dict[str, list[str]]] = {
    "Epic": {
        "Accounting": [
            "Modernize automated GL sub-ledger reconciliation for {product} portfolios",
            "Implement multi-entity IFRS 16 lease accounting engine for {client}",
        ],
        "Cash Management": [
            "Implement real-time bank remittance and auto-allocation hub for {client}",
            "Build ISO 20022 direct debit settlement pipeline across {channel}",
        ],
        "Collections": [
            "Implement configurable delinquency workflow and hardship management module",
            "Build omnichannel collections notification and promise-to-pay engine",
        ],
        "Contract End of Life": [
            "Implement end-to-end automated contract maturity and residual settlement suite",
            "Build self-service dealer buyout and title release portal for {client}",
        ],
        "Contract Servicing": [
            "Implement new Loan Origination and mid-term Contract Servicing module",
            "Build bulk contract rate-reset and restructure orchestration engine",
        ],
        "Party": [
            "Implement unified Party KYC/KYB lifecycle and dealer hierarchy governance",
            "Build enterprise customer deduplication and beneficial owner registry",
        ],
        "Pricing": [
            "Implement dynamic parameter-driven Pricing and manufacturer subsidy engine",
            "Build versioned residual-value and APR rate-card studio for {client}",
        ],
    },
    "Story": {
        "Accounting": [
            "Add deferred income amortization breakdown tab to Contract Accounting screen",
            "Support multi-currency VAT/GST rounding rules for {client} {product} invoices",
        ],
        "Cash Management": [
            "Add split-payment allocation preview on Cash Management receipt screen",
            "Support automated lockbox suspense auto-matching for {channel} remittances",
        ],
        "Collections": [
            "Add hardship flag override with approval audit trail on Collections workbench",
            "Display promise-to-pay compliance score on delinquent {product} accounts",
        ],
        "Contract End of Life": [
            "Add itemized return inspection fee breakdown to End of Life payoff quote",
            "Generate automated title release checklist upon {product} full settlement",
        ],
        "Contract Servicing": [
            "Add a new residual guarantee field to the Contract Servicing screen",
            "Enable mid-term asset substitution workflow for {client} {product} contracts",
        ],
        "Party": [
            "Add beneficial owner relationship grid to corporate Party profile screen",
            "Propagate dealer hierarchy permissions automatically to {channel} users",
        ],
        "Pricing": [
            "Expose manufacturer subsidy rate tier selector on {product} quote screen",
            "Add campaign rate effective-date validation to cloned quotes for {client}",
        ],
    },
    "Task": {
        "Accounting": [
            "Configure GL export RabbitMQ exchange and dead-letter queue on {environment} server",
            "Update month-end accounting batch schedule parameters in AppSetting.xml",
        ],
        "Cash Management": [
            "Configure SFTP bank upload polling worker for {client} in {environment}",
            "Rotate payment gateway webhook signing keys on {environment} IIS nodes",
        ],
        "Collections": [
            "Configure automated collections letter template mappings for {client}",
            "Deploy delinquency aging job telemetry counters in {environment}",
        ],
        "Contract End of Life": [
            "Configure End of Life maturity notice batch triggers in {environment}",
            "Archive historical payoff quote XML artifacts for {client}",
        ],
        "Contract Servicing": [
            "Configure RabbitMQ on the {environment} application server for servicing events",
            "Provision service account permissions for Contract Servicing REST endpoints",
        ],
        "Party": [
            "Synchronize external KYC provider certificates on {environment} web-services tier",
            "Seed updated country and tax-identifier validation tables for {client}",
        ],
        "Pricing": [
            "Import Q3/Q4 manufacturer rate-card tables into {environment} Pricing database",
            "Configure distributed cache invalidation for Pricing web services in {environment}",
        ],
    },
    "Bug": {
        "Accounting": [
            "GL posting mismatch for {product} schedule after mid-term amendment in {environment}",
            "Deferred income reversal posts duplicate credit on early settlement of {product}",
        ],
        "Cash Management": [
            "Direct debit XML batch rejected by bank due to invalid decimal formatting for {client}",
            "Payment reversal fails to release held suspense funds on {product} contract",
        ],
        "Collections": [
            "Delinquency bucket fails to advance after missed {product} installment",
            "Promise-to-pay flag does not suppress automated dunning letters in {environment}",
        ],
        "Contract End of Life": [
            "Residual value settlement quote applies expired rate card at contract maturity",
            "Balloon payment invoice not generated when {product} reaches end of term",
        ],
        "Contract Servicing": [
            "Contract creation fails with validation error for {client} {product} via {channel}",
            "Contract status remains Active after full payoff allocation in {environment}",
        ],
        "Party": [
            "Duplicate party record created on address update from {channel} portal",
            "KYC refresh flag incorrectly blocks {product} contract activation for {client}",
        ],
        "Pricing": [
            "Quote APR differs from booked {product} contract after parameter update",
            "Campaign rate expiry is not honoured when dealer clones an existing quote",
        ],
    },
    "Sub-task": {
        "Accounting": [
            "Update SQL stored procedure usp_PostContractGlEntries as part of Accounting fix",
            "Add xUnit rounding boundary tests for {product} GL journal builder",
        ],
        "Cash Management": [
            "Update SQL stored procedure usp_AllocateUnmatchedCash for idempotent retries",
            "Add XML schema validation unit tests for {client} bank upload payload",
        ],
        "Collections": [
            "Update SQL stored procedure usp_UpdateDelinquencyBuckets for grace-period logic",
            "Add integration test covering promise-to-pay dunning suppression",
        ],
        "Contract End of Life": [
            "Update SQL stored procedure usp_GeneratePayoffSchedule for early termination fee",
            "Add regression test for {product} maturity residual quote rounding",
        ],
        "Contract Servicing": [
            "Update SQL stored procedure usp_RecalculateInstallments as part of servicing fix",
            "Update ContractValidationService DTO mapping and OpenAPI contract schema",
        ],
        "Party": [
            "Add unique normalized tax-ID index migration script for Party table",
            "Add unit tests for {channel} permission inheritance resolver",
        ],
        "Pricing": [
            "Update SQL stored procedure usp_GetActiveRateCard to filter expired campaigns",
            "Add benchmark tests for Pricing APR calculation service",
        ],
    },
    "Improvement": {
        "Accounting": [
            "Optimize EOM GL batch posting throughput for high-volume {product} portfolios",
            "Enhance Accounting reconciliation audit logs with correlation IDs",
        ],
        "Cash Management": [
            "Improve unallocated cash matching accuracy using fuzzy invoice references",
            "Reduce latency on Cash Management payment allocation API for {client}",
        ],
        "Collections": [
            "Improve Collections queue search performance with covering composite index",
            "Add bulk promise-to-pay status export to Collections dashboard",
        ],
        "Contract End of Life": [
            "Streamline multi-asset bulk payoff quote generation for fleet {product} deals",
            "Improve End of Life workflow retry resilience when document service times out",
        ],
        "Contract Servicing": [
            "Improve Contract Search performance across large {client} portfolios",
            "Add idempotency key support to Contract Servicing REST amendment endpoints",
        ],
        "Party": [
            "Optimize Party search autocomplete query across {channel} hierarchies",
            "Enhance Party KYC validation error messages for dealer portal users",
        ],
        "Pricing": [
            "Cache immutable rate-card snapshots to speed up {product} quote responses",
            "Improve Pricing parameter diff audit view for business administrators",
        ],
    },
    "Spike": {
        "Accounting": [
            "Investigate intermittent deadlocks during EOM Accounting GL batch run in {environment}",
            "Evaluate asynchronous ledger posting via RabbitMQ for {client} peak volumes",
        ],
        "Cash Management": [
            "Investigate why bank remittance XML ingestion slows down above 50k rows",
            "Research ISO 20022 camt.054 mapping requirements for {client}",
        ],
        "Collections": [
            "Investigate why Collections workflow processing is slow during overnight aging",
            "Evaluate event-driven delinquency triggers versus nightly SQL batch jobs",
        ],
        "Contract End of Life": [
            "Investigate residual quote discrepancies between UAT and PROD for {client}",
            "Analyze payoff document generation memory spikes on {environment} app servers",
        ],
        "Contract Servicing": [
            "Investigate why Contract Servicing workflow processing is slow under dealer peak load",
            "Assess impact of SQL Server parameter sniffing on Contract Search queries",
        ],
        "Party": [
            "Investigate duplicate Party creation race condition from concurrent API calls",
            "Evaluate external sanctions screening webhook timeout behavior in {environment}",
        ],
        "Pricing": [
            "Investigate stale rate-card cache entries across load-balanced {environment} nodes",
            "Benchmark parallel APR quote calculation for multi-asset {product} bundles",
        ],
    },
}

CODE_CHANGES_BY_COMPONENT: dict[str, list[dict[str, str]]] = {
    "Accounting": [
        {
            "language": "C#",
            "filePath": "src/AssetFinance.Accounting/Services/GlPostingService.cs",
            "changeSummary": (
                "Enforce balanced debit/credit rounding adjustment and guard against duplicate "
                "deferred-income reversal entries using transaction correlation keys."
            ),
            "beforeSnippet": (
                "public async Task<GlBatchResult> PostScheduleAsync(ContractSchedule schedule)\n"
                "{\n"
                "    var entries = _journalMapper.MapEntries(schedule);\n"
                "    await _glRepository.InsertBatchAsync(entries);\n"
                "    return GlBatchResult.Success(entries.Count);\n"
                "}"
            ),
            "afterSnippet": (
                "public async Task<GlBatchResult> PostScheduleAsync(ContractSchedule schedule, CancellationToken ct)\n"
                "{\n"
                "    if (await _glRepository.ExistsByCorrelationKeyAsync(schedule.CorrelationKey, ct))\n"
                "        return GlBatchResult.DuplicateSkipped(schedule.CorrelationKey);\n\n"
                "    var entries = _journalMapper.MapEntries(schedule);\n"
                "    _roundingBalancer.ReconcileVariance(entries, schedule.CurrencyCode);\n"
                "    await _glRepository.InsertBatchTransactionalAsync(entries, ct);\n"
                "    return GlBatchResult.Success(entries.Count);\n"
                "}"
            ),
            "testingNotes": (
                "Run GlPostingServiceTests with mid-term amendment and early-settlement fixtures; "
                "verify total debits equal total credits to 2 decimal places across all currencies."
            ),
        },
        {
            "language": "T-SQL",
            "filePath": "db/StoredProcedures/Accounting/usp_PostContractGlEntries.sql",
            "changeSummary": (
                "Add SERIALIZABLE-safe MERGE check on CorrelationKey and batch index hint "
                "to prevent EOM GL posting deadlocks and duplicate reversals."
            ),
            "beforeSnippet": (
                "INSERT INTO dbo.GlJournalEntry (ContractId, PostingDate, DebitAmount, CreditAmount, CorrelationKey)\n"
                "SELECT ContractId, PostingDate, DebitAmount, CreditAmount, CorrelationKey\n"
                "FROM @PendingEntries;"
            ),
            "afterSnippet": (
                "MERGE dbo.GlJournalEntry WITH (HOLDLOCK) AS target\n"
                "USING @PendingEntries AS src\n"
                "   ON target.CorrelationKey = src.CorrelationKey\n"
                "  AND target.LineSequence = src.LineSequence\n"
                "WHEN NOT MATCHED THEN\n"
                "  INSERT (ContractId, PostingDate, DebitAmount, CreditAmount, CorrelationKey, LineSequence)\n"
                "  VALUES (src.ContractId, src.PostingDate, src.DebitAmount, src.CreditAmount, src.CorrelationKey, src.LineSequence);"
            ),
            "testingNotes": (
                "Verify execution plan uses IX_GlJournalEntry_CorrelationKey and run concurrency "
                "stress test with 20 parallel EOM worker threads."
            ),
        },
    ],
    "Cash Management": [
        {
            "language": "C#",
            "filePath": "src/AssetFinance.CashManagement/Services/PaymentAllocationService.cs",
            "changeSummary": (
                "Format direct-debit XML amounts using InvariantCulture with explicit two-decimal "
                "rounding and release suspense hold atomically during payment reversal."
            ),
            "beforeSnippet": (
                "public async Task ReversePaymentAsync(Guid paymentId)\n"
                "{\n"
                "    var payment = await _repo.GetAsync(paymentId);\n"
                "    payment.Status = PaymentStatus.Reversed;\n"
                "    await _repo.UpdateAsync(payment);\n"
                "}"
            ),
            "afterSnippet": (
                "public async Task ReversePaymentAsync(Guid paymentId, CancellationToken ct)\n"
                "{\n"
                "    await using var tx = await _unitOfWork.BeginTransactionAsync(ct);\n"
                "    var payment = await _repo.GetForUpdateAsync(paymentId, ct);\n"
                "    payment.MarkReversed(DateTimeOffset.UtcNow);\n"
                "    await _suspenseLedger.ReleaseHeldFundsAsync(payment.ContractId, payment.Amount, ct);\n"
                "    await _repo.UpdateAsync(payment, ct);\n"
                "    await tx.CommitAsync(ct);\n"
                "}"
            ),
            "testingNotes": (
                "Validate bank-upload XML against ISO 20022 XSD and confirm held suspense balance "
                "returns to zero immediately after reversal."
            ),
        },
        {
            "language": "T-SQL",
            "filePath": "db/StoredProcedures/CashManagement/usp_AllocateUnmatchedCash.sql",
            "changeSummary": (
                "Use UPDLOCK, READPAST on unmatched receipt rows so concurrent lockbox workers "
                "do not double-allocate the same remittance."
            ),
            "beforeSnippet": (
                "SELECT TOP (500) ReceiptId, ContractRef, Amount\n"
                "FROM dbo.UnallocatedCash\n"
                "WHERE AllocationStatus = 'PENDING';"
            ),
            "afterSnippet": (
                "SELECT TOP (500) ReceiptId, ContractRef, Amount\n"
                "FROM dbo.UnallocatedCash WITH (UPDLOCK, READPAST)\n"
                "WHERE AllocationStatus = 'PENDING'\n"
                "ORDER BY ReceivedUtc ASC;"
            ),
            "testingNotes": (
                "Execute parallel batch allocation test in UAT with 5,000 lockbox receipts and "
                "verify zero duplicate allocations."
            ),
        },
    ],
    "Collections": [
        {
            "language": "C#",
            "filePath": "src/AssetFinance.Collections/Engine/CollectionsWorkflowEngine.cs",
            "changeSummary": (
                "Check active Promise-to-Pay and Hardship flags before queuing automated dunning "
                "letters and recalculate delinquency buckets using business-day grace rules."
            ),
            "beforeSnippet": (
                "if (account.DaysPastDue >= rule.TriggerDays)\n"
                "{\n"
                "    await _noticeDispatcher.QueueLetterAsync(account, rule.TemplateCode);\n"
                "}"
            ),
            "afterSnippet": (
                "var hasActivePtp = account.HasActivePromiseToPay(asOfDate);\n"
                "var isHardshipProtected = account.HardshipFlag && !rule.OverrideHardship;\n"
                "if (account.DaysPastDue >= rule.EffectiveTriggerDays && !hasActivePtp && !isHardshipProtected)\n"
                "{\n"
                "    await _noticeDispatcher.QueueLetterAsync(account, rule.TemplateCode, ct);\n"
                "}"
            ),
            "testingNotes": (
                "Add unit tests for active PTP, expired PTP, and hardship-protected contracts; "
                "verify overnight aging job advances buckets accurately."
            ),
        },
        {
            "language": "T-SQL",
            "filePath": "db/StoredProcedures/Collections/usp_UpdateDelinquencyBuckets.sql",
            "changeSummary": (
                "Add covering index on ContractInstallment(ContractId, DueDate, Status) and "
                "replace correlated subquery with set-based aging aggregation."
            ),
            "beforeSnippet": (
                "UPDATE c\n"
                "SET DelinquencyBucket = dbo.fn_GetBucket(c.ContractId, @AsOfDate)\n"
                "FROM dbo.CollectionAccount c;"
            ),
            "afterSnippet": (
                ";WITH Overdue AS (\n"
                "    SELECT ContractId, DATEDIFF(DAY, MIN(DueDate), @AsOfDate) AS MaxDpd\n"
                "    FROM dbo.ContractInstallment\n"
                "    WHERE Status = 'UNPAID' AND DueDate < @AsOfDate\n"
                "    GROUP BY ContractId\n"
                ")\n"
                "UPDATE c\n"
                "SET c.DaysPastDue = ISNULL(o.MaxDpd, 0),\n"
                "    c.DelinquencyBucket = CASE\n"
                "        WHEN ISNULL(o.MaxDpd, 0) = 0 THEN 'CURRENT'\n"
                "        WHEN o.MaxDpd <= 30 THEN '1-30'\n"
                "        WHEN o.MaxDpd <= 60 THEN '31-60'\n"
                "        ELSE '61+'\n"
                "    END\n"
                "FROM dbo.CollectionAccount c\n"
                "LEFT JOIN Overdue o ON o.ContractId = c.ContractId;"
            ),
            "testingNotes": (
                "Compare query duration on 250k active contracts; verify execution time drops "
                "from >180s to <8s with no table scans."
            ),
        },
    ],
    "Contract End of Life": [
        {
            "language": "C#",
            "filePath": "src/AssetFinance.EndOfLife/Services/SettlementQuoteCalculator.cs",
            "changeSummary": (
                "Resolve active termination rate card by quote effective date and include "
                "residual balloon and return inspection fees in maturity payoff totals."
            ),
            "beforeSnippet": (
                "var rateCard = await _rateCardRepo.GetLatestAsync(contract.ProductCode);\n"
                "var payoff = contract.PrincipalBalance + contract.AccruedInterest;"
            ),
            "afterSnippet": (
                "var rateCard = await _rateCardRepo.GetEffectiveAsync(contract.ProductCode, quoteDate, ct);\n"
                "var penalty = _penaltyEngine.Calculate(contract, rateCard, quoteDate);\n"
                "var inspectionFee = await _feeService.GetReturnInspectionFeeAsync(contract.AssetId, ct);\n"
                "var payoff = contract.PrincipalBalance + contract.AccruedInterest + contract.ResidualBalloon + penalty + inspectionFee;"
            ),
            "testingNotes": (
                "Verify early-termination and maturity payoff quotes against finance control "
                "spreadsheets for lease, loan, and hire purchase contracts."
            ),
        },
        {
            "language": "T-SQL",
            "filePath": "db/StoredProcedures/EndOfLife/usp_GeneratePayoffSchedule.sql",
            "changeSummary": (
                "Include final balloon installment row when maturity date falls on a non-business "
                "day and enforce effective-date filter on fee schedules."
            ),
            "beforeSnippet": (
                "SELECT InstallmentNo, DueDate, PrincipalAmt, InterestAmt\n"
                "FROM dbo.PaymentSchedule\n"
                "WHERE ContractId = @ContractId AND DueDate <= @MaturityDate;"
            ),
            "afterSnippet": (
                "SELECT InstallmentNo, DueDate, PrincipalAmt, InterestAmt, BalloonAmt\n"
                "FROM dbo.PaymentSchedule\n"
                "WHERE ContractId = @ContractId\n"
                "  AND (DueDate <= @AdjustedMaturityDate OR IsBalloon = 1)\n"
                "ORDER BY InstallmentNo ASC;"
            ),
            "testingNotes": (
                "Test contracts maturing on weekends/holidays and verify balloon invoice is "
                "generated cleanly."
            ),
        },
    ],
    "Contract Servicing": [
        {
            "language": "C#",
            "filePath": "src/AssetFinance.Servicing/Services/ContractAmendmentService.cs",
            "changeSummary": (
                "Validate overlapping amendment effective dates, transition contract status to "
                "Settled when balance reaches zero, and guard workflow publish with idempotency."
            ),
            "beforeSnippet": (
                "public async Task ApplyAmendmentAsync(ContractAmendmentRequest request)\n"
                "{\n"
                "    var contract = await _contractRepo.GetAsync(request.ContractId);\n"
                "    contract.ApplyVariation(request);\n"
                "    await _contractRepo.SaveAsync(contract);\n"
                "}"
            ),
            "afterSnippet": (
                "public async Task<AmendmentResult> ApplyAmendmentAsync(ContractAmendmentRequest request, CancellationToken ct)\n"
                "{\n"
                "    var contract = await _contractRepo.GetWithScheduleAsync(request.ContractId, ct);\n"
                "    if (contract.HasOverlappingVariation(request.EffectiveDate))\n"
                "        throw new DomainValidationException(\"Amendment effective date overlaps an existing variation.\");\n\n"
                "    contract.ApplyVariation(request);\n"
                "    if (contract.RemainingBalance == 0m)\n"
                "        contract.TransitionStatus(ContractStatus.Settled);\n\n"
                "    await _contractRepo.SaveAsync(contract, ct);\n"
                "    await _eventBus.PublishIdempotentAsync(new ContractAmendedEvent(contract.Id, request.IdempotencyKey), ct);\n"
                "    return AmendmentResult.Applied(contract.Version);\n"
                "}"
            ),
            "testingNotes": (
                "Verify overlapping variations return HTTP 422 with clear validation message and "
                "full payoff transitions status from Active to Settled."
            ),
        },
        {
            "language": "XML",
            "filePath": "config/AssetFinance.Servicing/AppSetting.xml",
            "changeSummary": (
                "Tune RabbitMQ prefetch count, consumer concurrency, and SQL command timeout "
                "to eliminate workflow backlog during dealer peak origination."
            ),
            "beforeSnippet": (
                "<MessagingSettings>\n"
                "  <RabbitMqPrefetchCount>1</RabbitMqPrefetchCount>\n"
                "  <ConcurrentConsumers>2</ConcurrentConsumers>\n"
                "  <RetryLimit>2</RetryLimit>\n"
                "</MessagingSettings>"
            ),
            "afterSnippet": (
                "<MessagingSettings>\n"
                "  <RabbitMqPrefetchCount>25</RabbitMqPrefetchCount>\n"
                "  <ConcurrentConsumers>8</ConcurrentConsumers>\n"
                "  <RetryLimit>5</RetryLimit>\n"
                "  <DeadLetterExchange>af.servicing.dlx</DeadLetterExchange>\n"
                "</MessagingSettings>"
            ),
            "testingNotes": (
                "Deploy to STAGING and replay 10,000 servicing events; confirm queue drain rate "
                "improves by at least 4x with zero dropped messages."
            ),
        },
    ],
    "Party": [
        {
            "language": "C#",
            "filePath": "src/AssetFinance.Party/Validators/PartyDeduplicationValidator.cs",
            "changeSummary": (
                "Normalize tax ID, legal name, and postal code before upsert and enforce "
                "optimistic concurrency to prevent duplicate Party creation from dealer portals."
            ),
            "beforeSnippet": (
                "var existing = await _partyRepo.FindByEmailAsync(cmd.Email);\n"
                "if (existing == null)\n"
                "    return await _partyRepo.CreateAsync(cmd.ToEntity());"
            ),
            "afterSnippet": (
                "var normalizedTaxId = TaxIdNormalizer.Normalize(cmd.TaxIdentifier, cmd.CountryCode);\n"
                "var existing = await _partyRepo.FindByTaxIdOrExternalKeyAsync(normalizedTaxId, cmd.ExternalDealerRef, ct);\n"
                "if (existing is not null)\n"
                "{\n"
                "    existing.MergeAddressAndContacts(cmd);\n"
                "    return await _partyRepo.UpdateAsync(existing, ct);\n"
                "}\n"
                "return await _partyRepo.CreateWithUniqueGuardAsync(cmd.ToEntity(normalizedTaxId), ct);"
            ),
            "testingNotes": (
                "Send concurrent address-update payloads for the same customer from dealer portal "
                "and verify a single Party record is updated without duplicate rows."
            ),
        },
        {
            "language": "T-SQL",
            "filePath": "db/StoredProcedures/Party/usp_SyncDealerPermissions.sql",
            "changeSummary": (
                "Use recursive CTE over DealerHierarchy to cascade parent dealer permissions "
                "down to child branch user groups."
            ),
            "beforeSnippet": (
                "SELECT UserId, RoleCode\n"
                "FROM dbo.DealerUserRole\n"
                "WHERE DealerId = @DealerId;"
            ),
            "afterSnippet": (
                ";WITH Hierarchy AS (\n"
                "    SELECT DealerId, ParentDealerId FROM dbo.Dealer WHERE DealerId = @DealerId\n"
                "    UNION ALL\n"
                "    SELECT d.DealerId, d.ParentDealerId\n"
                "    FROM dbo.Dealer d\n"
                "    INNER JOIN Hierarchy h ON d.ParentDealerId = h.DealerId\n"
                ")\n"
                "SELECT DISTINCT r.UserId, r.RoleCode, h.DealerId\n"
                "FROM Hierarchy h\n"
                "INNER JOIN dbo.DealerUserRole r ON r.DealerId = h.DealerId;"
            ),
            "testingNotes": (
                "Verify 3-level dealer-branch hierarchy cascades permissions cleanly without cycles."
            ),
        },
    ],
    "Pricing": [
        {
            "language": "C#",
            "filePath": "src/AssetFinance.Pricing/Engine/PricingQuoteEngine.cs",
            "changeSummary": (
                "Re-evaluate campaign expiry and manufacturer subsidy tiers on quote clone and "
                "include rate-card version hash in distributed cache key."
            ),
            "beforeSnippet": (
                "public Quote CloneQuote(Quote source)\n"
                "{\n"
                "    return source.ShallowCopyWithNewId();\n"
                "}"
            ),
            "afterSnippet": (
                "public async Task<Quote> CloneQuoteAsync(Quote source, DateOnly quoteDate, CancellationToken ct)\n"
                "{\n"
                "    var cloned = source.CopyStructureWithNewId(quoteDate);\n"
                "    var activeCard = await _rateCardService.GetActiveCardAsync(source.ProductPackId, quoteDate, ct);\n"
                "    if (source.CampaignId.HasValue && !activeCard.IsCampaignActive(source.CampaignId.Value, quoteDate))\n"
                "        cloned.ClearExpiredCampaign();\n\n"
                "    await _aprCalculator.RecalculateAsync(cloned, activeCard, ct);\n"
                "    return cloned;\n"
                "}"
            ),
            "testingNotes": (
                "Clone a quote referencing an expired campaign and confirm standard rate card "
                "and APR are recalculated consistently between quote and booked contract."
            ),
        },
        {
            "language": "T-SQL",
            "filePath": "db/StoredProcedures/Pricing/usp_GetActiveRateCard.sql",
            "changeSummary": (
                "Filter rate cards strictly by EffectiveFrom/EffectiveTo UTC bounds and return "
                "RowVersion to prevent stale cache hydration across IIS nodes."
            ),
            "beforeSnippet": (
                "SELECT TOP (1) RateCardId, BaseRate, ResidualPct\n"
                "FROM dbo.PricingRateCard\n"
                "WHERE ProductPackId = @ProductPackId\n"
                "ORDER BY CreatedUtc DESC;"
            ),
            "afterSnippet": (
                "SELECT TOP (1) RateCardId, BaseRate, ResidualPct, SubsidyRate, VersionTag\n"
                "FROM dbo.PricingRateCard\n"
                "WHERE ProductPackId = @ProductPackId\n"
                "  AND IsActive = 1\n"
                "  AND @AsOfDate >= EffectiveFrom\n"
                "  AND (@AsOfDate <= EffectiveTo OR EffectiveTo IS NULL)\n"
                "ORDER BY EffectiveFrom DESC, VersionNumber DESC;"
            ),
            "testingNotes": (
                "Verify expired rate cards are never returned and VersionTag invalidates "
                "distributed cache entries on update."
            ),
        },
    ],
}


def isoformat(value: datetime) -> str:
    return value.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def choose_resolution(status: str) -> str:
    if status in RESOLVED_STATUSES:
        return "Done"
    if status == "Cancelled":
        return "Won't Do"
    return "Unresolved"


def build_description(
    issue_type: str,
    component: str,
    client: str,
    hosted: bool,
    environment: str,
    product: str,
    channel: str,
    contract_ref: str,
    fix_version: str,
    summary: str,
) -> str:
    hosting_label = "Hosted" if hosted else "Non-Hosted"
    base_context = (
        f"Context: FIS Asset Finance ({component} module) for {hosting_label} client {client} "
        f"in {environment} targeting release {fix_version}. "
        f"Affected business flow: {product} origination/servicing via {channel} (sample ref: {contract_ref})."
    )
    if issue_type == "Bug":
        return (
            f"{base_context}\n\n"
            f"Issue Details:\n"
            f"{summary}. Observed inconsistent processing behavior when executing parameterized "
            f"{component} checks under {environment} configuration.\n\n"
            f"Steps to Reproduce:\n"
            f"1. Open FIS Asset Finance {component} workspace in {environment} for {client}.\n"
            f"2. Process {product} transaction on contract {contract_ref} submitted via {channel}.\n"
            f"3. Observe validation/calculation failure in application logs and UI response.\n\n"
            f"Expected Result:\n"
            f"Transaction completes cleanly according to {client} product parameters with accurate "
            f"audit trail and web-service payload."
        )
    if issue_type == "Story":
        return (
            f"{base_context}\n\n"
            f"User Story:\n"
            f"As a {client} Asset Finance operations user working on {channel} {product} deals, "
            f"I want to {summary[0].lower() + summary[1:]} so that business checks and controls "
            f"are enforced automatically.\n\n"
            f"Acceptance Criteria:\n"
            f"- Configurable via Asset Finance parameter tables without hardcoding client rules.\n"
            f"- Exposed consistently in UI and client-managed REST web services.\n"
            f"- Verified in {environment} with regression coverage for {component}."
        )
    if issue_type == "Epic":
        return (
            f"{base_context}\n\n"
            f"Epic Objective:\n"
            f"{summary}. Consolidates dependent stories, API enhancements, database migrations, "
            f"and QA automation across the {component} lifecycle for {product} portfolios.\n\n"
            f"Scope:\n"
            f"- Core domain service updates and parameterized rules.\n"
            f"- Backwards-compatible web-service contracts for {channel} integrations.\n"
            f"- Release readiness sign-off for version {fix_version}."
        )
    if issue_type == "Spike":
        return (
            f"{base_context}\n\n"
            f"Investigation Goal:\n"
            f"{summary}. Collect application traces, SQL execution plans, and message-queue "
            f"telemetry from {environment} to produce a concrete engineering recommendation.\n\n"
            f"Deliverables:\n"
            f"- Root cause / bottleneck analysis report.\n"
            f"- Proposed architecture or code-change design for release {fix_version}."
        )
    if issue_type == "Improvement":
        return (
            f"{base_context}\n\n"
            f"Enhancement Summary:\n"
            f"{summary}. Improves reliability, maintainability, and processing throughput for "
            f"{client} {product} transactions without breaking existing client integrations."
        )
    if issue_type == "Sub-task":
        return (
            f"{base_context}\n\n"
            f"Sub-task Scope:\n"
            f"{summary}. Technical implementation unit supporting parent {component} ticket "
            f"delivery for release {fix_version}."
        )
    return (
        f"{base_context}\n\n"
        f"Operational Task:\n"
        f"{summary}. Execute configuration and verification steps in {environment} and document "
        f"rollback instructions before sign-off."
    )


def build_comments(
    rng: random.Random,
    status: str,
    issue_type: str,
    component: str,
    client: str,
    environment: str,
    assignee: str,
    reviewer: str,
    created: datetime,
    updated: datetime,
    fix_version: str,
    code_change: dict[str, str],
) -> list[dict[str, str]]:
    """Build a chronological list of realistic developer comments matching status."""
    comments_spec: list[tuple[str, str]] = []

    comments_spec.append(
        (
            assignee,
            (
                f"Triaged {issue_type} for {client} ({environment}) in {component}. "
                f"Reviewed logs and traced affected logic to `{code_change['filePath']}`."
            ),
        )
    )

    if status != "Open / To Do":
        comments_spec.append(
            (
                assignee,
                (
                    f"Analyzed root cause and drafted proposed code change in `{code_change['filePath']}` "
                    f"({code_change['language']}). {code_change['changeSummary']}"
                ),
            )
        )

    if status == "On Hold / Pending":
        comments_spec.append(
            (
                assignee,
                (
                    f"Placing ticket On Hold pending confirmation of parameterized business rules "
                    f"and sample {environment} payload sign-off from {client}."
                ),
            )
        )
    elif status == "Blocked":
        comments_spec.append(
            (
                assignee,
                (
                    f"Blocked on upstream {environment} database schema refresh and service-account "
                    f"permissions needed to validate changes for release {fix_version}."
                ),
            )
        )
    elif status == "Cancelled":
        comments_spec.append(
            (
                reviewer,
                (
                    f"Confirmed with Product Owner that this change is superseded by an existing "
                    f"{fix_version} configuration update for {client}. Cancelling ticket."
                ),
            )
        )
    elif status in {
        "In Review",
        "Ready for Testing",
        "In Testing / QA",
        "Resolved",
        "Done / Closed",
        "Reopened",
    }:
        comments_spec.append(
            (
                reviewer,
                (
                    f"Peer code review completed for `{code_change['filePath']}`. Verified error "
                    f"handling, transaction boundaries, and unit test coverage; approved PR for {fix_version}."
                ),
            )
        )

    if status in {"Ready for Testing", "In Testing / QA", "Resolved", "Done / Closed", "Reopened"}:
        comments_spec.append(
            (
                assignee,
                (
                    f"Merged changes to release/{fix_version} branch and deployed build to {environment}. "
                    f"Testing guidance: {code_change['testingNotes']}"
                ),
            )
        )

    if status in {"In Testing / QA", "Resolved", "Done / Closed"}:
        qa_dev = rng.choice([d for d in DEVELOPERS if d != assignee])
        qa_note = (
            f"QA validation in progress in {environment} for {client}; executing {component} "
            f"regression suite and REST API contract checks."
            if status == "In Testing / QA"
            else f"QA validation passed in {environment} for {client}. All {component} regression "
            f"scenarios and performance checks succeeded for release {fix_version}."
        )
        comments_spec.append((qa_dev, qa_note))

    if status == "Done / Closed":
        comments_spec.append(
            (
                assignee,
                (
                    f"Release {fix_version} sign-off complete and verified in {environment}. "
                    f"Closing JIRA ticket."
                ),
            )
        )
    elif status == "Reopened":
        comments_spec.append(
            (
                reviewer,
                (
                    f"Reopened after edge-case regression observed in {environment} for {client} "
                    f"multi-asset contracts. Re-evaluating `{code_change['filePath']}`."
                ),
            )
        )

    total_span = max((updated - created).total_seconds(), 1800.0)
    n = len(comments_spec)
    result: list[dict[str, str]] = []
    for idx, (author, body) in enumerate(comments_spec, start=1):
        fraction = idx / (n + 1) if n > 1 else 0.75
        comment_time = created + timedelta(seconds=total_span * fraction)
        result.append(
            {
                "id": str(idx),
                "author": author,
                "created": isoformat(comment_time),
                "body": body,
            }
        )
    return result


PREFERRED_SNOW_TYPES_BY_JIRA_TYPE: dict[str, list[str]] = {
    "Bug": ["INC", "RITM", "CHG"],
    "Spike": ["INC", "RITM", "CHG"],
    "Task": ["CHG", "RITM", "INC"],
    "Improvement": ["CHG", "RITM", "INC"],
    "Story": ["RITM", "CHG", "INC"],
    "Sub-task": ["RITM", "CHG", "INC"],
    "Epic": ["CHG", "RITM", "INC"],
}

SNOW_CONTEXT_KEYWORDS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("slow", "performance", "latency", "deadlock", "bottleneck"), ("slowly", "database", "sql", "logs")),
    (("rabbitmq", "queue", "message", "event"), ("rabbitmq", "message-processing", "services")),
    (("sql", "stored procedure", "database", "index", "query"), ("sql server", "database", "uat database")),
    (("eom", "eod", "month-end", "batch"), ("eom/eod", "services", "logs")),
    (("rest", "api", "endpoint", "webhook", "iis"), ("rest api", "iis", "web.config")),
    (("xml", "bank", "remittance", "upload"), ("bankupload xml", "sql server", "logs")),
    (("certificate", "ssl", "kyc", "signing"), ("certificate", "ssl", "firewall")),
    (("appsetting", "config", "parameter", "cache"), ("appsetting.xml", "configuration", "environment variable")),
    (("deploy", "release", "version"), ("deploy asset finance", "restart asset finance")),
]


def load_snow_records(snow_file: Path) -> list[dict[str, Any]]:
    """Load ServiceNow records generated by 1generate_snow_synthetic_data.py."""
    data = json.loads(snow_file.read_text(encoding="utf-8"))
    records = data.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Invalid ServiceNow JSON structure in {snow_file}: missing 'records' list")
    return records


def select_correlated_snow(
    rng: random.Random,
    snow_records: list[dict[str, Any]],
    client: str,
    environment: str,
    issue_type: str,
    summary: str,
) -> dict[str, Any] | None:
    """Pick a real ServiceNow record matching client and best aligned in environment and context."""
    same_client = [rec for rec in snow_records if rec.get("clientName") == client]
    if not same_client:
        return None

    preferred_types = PREFERRED_SNOW_TYPES_BY_JIRA_TYPE.get(issue_type, ["INC", "RITM", "CHG"])
    summary_lower = summary.lower()

    scored: list[tuple[int, dict[str, Any]]] = []
    for rec in same_client:
        score = 0
        if rec.get("environment") == environment:
            score += 3
        rec_type = rec.get("type", "")
        if rec_type == preferred_types[0]:
            score += 2
        elif len(preferred_types) > 1 and rec_type == preferred_types[1]:
            score += 1

        activity_lower = str(rec.get("activity", "")).lower()
        for jira_terms, snow_terms in SNOW_CONTEXT_KEYWORDS:
            if any(t in summary_lower for t in jira_terms) and any(t in activity_lower for t in snow_terms):
                score += 3

        scored.append((score, rec))

    max_score = max(s for s, _ in scored)
    top_candidates = [rec for s, rec in scored if s >= max_score - 1]
    return rng.choice(top_candidates)


def sync_team_support_links(jira_xml_path: Path, ts_json_path: Path) -> int:
    """Back-populate Linked Team Support Ticket customfield in JIRA XML from Team Support JSON."""
    ts_payload = json.loads(ts_json_path.read_text(encoding="utf-8"))
    ts_tickets = ts_payload.get("tickets")
    if not isinstance(ts_tickets, list):
        raise ValueError(f"Invalid Team Support JSON structure in {ts_json_path}: missing 'tickets' list")

    ts_by_jira: dict[str, list[dict[str, Any]]] = {}
    for ts in ts_tickets:
        jira_ref = ts.get("linkedJira")
        if jira_ref:
            ts_by_jira.setdefault(jira_ref, []).append(ts)

    tree = ET.parse(jira_xml_path)
    root = tree.getroot()
    channel = root.find("channel")
    if channel is None:
        raise ValueError(f"Invalid JIRA XML structure in {jira_xml_path}: missing <channel>")

    synced_count = 0
    for item in channel.findall("item"):
        key_el = item.find("key")
        if key_el is None or not key_el.text:
            continue
        jira_key_val = key_el.text.strip()

        customfields = item.find("customfields")
        if customfields is None:
            customfields = ET.SubElement(item, "customfields")

        # Remove any existing Linked Team Support Ticket custom field for idempotency.
        for cf in list(customfields.findall("customfield")):
            if cf.attrib.get("id") == "customfield_10105":
                customfields.remove(cf)

        linked_ts_list = ts_by_jira.get(jira_key_val, [])
        if not linked_ts_list:
            continue

        cf = ET.SubElement(customfields, "customfield", {"id": "customfield_10105"})
        _add_text(cf, "customfieldname", "Linked Team Support Ticket")
        cf_vals = ET.SubElement(cf, "customfieldvalues")
        for ts in linked_ts_list:
            _add_text(cf_vals, "customfieldvalue", ts["ticketNumber"])

        desc_el = item.find("description")
        if desc_el is not None:
            current_desc = desc_el.text or ""
            marker = "Correlated Team Support Ticket(s):"
            if marker not in current_desc:
                lines = [
                    f"- {ts['ticketNumber']} ({ts['status']}): {ts['summary']}"
                    for ts in linked_ts_list
                ]
                desc_el.text = f"{current_desc}\n\n{marker}\n" + "\n".join(lines)

        synced_count += 1

    ET.indent(root, space="  ")
    tree.write(jira_xml_path, encoding="utf-8", xml_declaration=True)
    return synced_count


def generate_tickets(
    count: int,
    seed: int,
    snow_records: list[dict[str, Any]] | None = None,
    defer_ts_links: bool = False,
) -> list[dict[str, Any]]:
    """Generate seeded synthetic JIRA tickets covering all required reference data."""
    if count < 1:
        raise ValueError("count must be at least 1")

    rng = random.Random(seed)
    now = datetime.now(timezone.utc).replace(microsecond=0)

    # Pre-plan balanced issue types so Epics exist before Stories/Bugs and parents exist for Sub-tasks.
    base_types: list[str] = []
    if count >= len(ISSUE_TYPES):
        # Ensure at least one Epic early and every type represented.
        base_types.append("Epic")
        remaining_required = [t for t in ISSUE_TYPES if t != "Epic"]
        base_types.extend(remaining_required)
        type_weights = [6, 22, 16, 28, 10, 11, 7]
        for _ in range(count - len(base_types)):
            base_types.append(rng.choices(ISSUE_TYPES, weights=type_weights, k=1)[0])
        # Keep Epic first, shuffle the rest while ensuring a parent exists before Sub-task.
        tail = base_types[1:]
        rng.shuffle(tail)
        # Make sure the first Sub-task isn't at index 1 if index 0 is Epic (Epic can't be direct parent of Sub-task usually, better Story/Bug/Task).
        non_sub_idx = next((i for i, t in enumerate(tail) if t in {"Story", "Bug", "Task", "Improvement"}), None)
        if non_sub_idx is not None and non_sub_idx > 0:
            tail[0], tail[non_sub_idx] = tail[non_sub_idx], tail[0]
        planned_types = [base_types[0]] + tail
    else:
        planned_types = [rng.choice(ISSUE_TYPES) for _ in range(count)]

    # Build cyclic shuffled queues so every reference value is guaranteed coverage when count allows.
    def make_coverage_list(values: list[str], total: int) -> list[str]:
        items: list[str] = []
        while len(items) < total:
            batch = list(values)
            rng.shuffle(batch)
            items.extend(batch)
        return items[:total]

    planned_components = make_coverage_list(COMPONENTS, count)
    planned_clients = make_coverage_list(CLIENTS, count)
    planned_environments = make_coverage_list(ENVIRONMENTS, count)
    planned_statuses = make_coverage_list(STATUSES, count)
    planned_priorities = make_coverage_list(PRIORITIES, count)
    planned_versions = make_coverage_list(FIX_VERSIONS, count)
    planned_developers = make_coverage_list(DEVELOPERS, count)

    tickets: list[dict[str, Any]] = []
    epic_keys: list[str] = []
    parent_candidates: list[str] = []

    for seq in range(1, count + 1):
        issue_type = planned_types[seq - 1]
        component = planned_components[seq - 1]
        client = planned_clients[seq - 1]
        hosted = client in HOSTED_CLIENTS
        environment = planned_environments[seq - 1]
        status = planned_statuses[seq - 1]
        priority = planned_priorities[seq - 1]
        fix_version = planned_versions[seq - 1]
        assignee = planned_developers[seq - 1]
        reporter = rng.choice([d for d in DEVELOPERS if d != assignee])
        reviewer = rng.choice([d for d in DEVELOPERS if d != assignee])

        product = rng.choice(PRODUCTS)
        channel = rng.choice(CHANNELS)
        contract_ref = f"{client[:3].upper()}-{rng.randint(100000, 999999)}"

        key_prefix = PROJECT_KEY_BY_TYPE[issue_type]
        issue_key = f"{key_prefix}-{1000 + seq}"

        age_days = rng.randint(2, 180)
        created = now - timedelta(
            days=age_days,
            hours=rng.randint(0, 23),
            minutes=rng.randint(0, 59),
        )
        if status in RESOLVED_STATUSES or status == "Cancelled":
            duration_days = rng.randint(1, min(30, max(1, age_days)))
            updated = created + timedelta(
                days=duration_days,
                hours=rng.randint(1, 18),
                minutes=rng.randint(0, 59),
            )
            if updated > now:
                updated = now - timedelta(hours=rng.randint(1, 6))
        else:
            updated = now - timedelta(
                days=rng.randint(0, min(14, age_days - 1)),
                hours=rng.randint(0, 23),
                minutes=rng.randint(0, 59),
            )
            if updated <= created:
                updated = created + timedelta(hours=4)

        resolved_at = isoformat(updated) if status in RESOLVED_STATUSES else None

        summary = rng.choice(ISSUE_TEMPLATES[issue_type][component]).format(
            product=product,
            client=client,
            environment=environment,
            channel=channel,
        )
        description = build_description(
            issue_type=issue_type,
            component=component,
            client=client,
            hosted=hosted,
            environment=environment,
            product=product,
            channel=channel,
            contract_ref=contract_ref,
            fix_version=fix_version,
            summary=summary,
        )

        code_change = rng.choice(CODE_CHANGES_BY_COMPONENT[component])
        comments = build_comments(
            rng=rng,
            status=status,
            issue_type=issue_type,
            component=component,
            client=client,
            environment=environment,
            assignee=assignee,
            reviewer=reviewer,
            created=created,
            updated=updated,
            fix_version=fix_version,
            code_change=code_change,
        )

        epic_link = None
        parent_key = None
        if issue_type == "Epic":
            epic_keys.append(issue_key)
        elif issue_type == "Sub-task" and parent_candidates:
            parent_key = rng.choice(parent_candidates)
        else:
            if epic_keys and rng.random() < 0.7:
                epic_link = rng.choice(epic_keys)
            if issue_type in {"Story", "Bug", "Task", "Improvement"}:
                parent_candidates.append(issue_key)

        if defer_ts_links:
            linked_team_support = None
        else:
            linked_team_support = (
                f"AF-TST-{rng.randint(1, 60):06d}" if rng.random() < 0.45 else None
            )

        if snow_records is not None:
            if hosted and rng.random() < 0.5:
                matched_snow = select_correlated_snow(
                    rng=rng,
                    snow_records=snow_records,
                    client=client,
                    environment=environment,
                    issue_type=issue_type,
                    summary=summary,
                )
                linked_snow = matched_snow["number"] if matched_snow else None
                if matched_snow:
                    description = (
                        f"{description}\n\n"
                        f"Correlated ServiceNow Record:\n"
                        f"- {matched_snow['number']} ({matched_snow['type']}, {matched_snow['environment']}, "
                        f"Status: {matched_snow['status']}): {matched_snow['activity']}"
                    )
            else:
                linked_snow = None
        else:
            linked_snow = (
                f"{rng.choice(['INC', 'RITM', 'CHG'])}{rng.randint(1, 100):08d}"
                if hosted and rng.random() < 0.5
                else None
            )

        tickets.append(
            {
                "id": str(10000 + seq),
                "key": issue_key,
                "projectKey": key_prefix,
                "projectName": "FIS Asset Finance",
                "issueType": issue_type,
                "priority": priority,
                "status": status,
                "resolution": choose_resolution(status),
                "component": component,
                "clientName": client,
                "clientHosting": "Hosted" if hosted else "Non-Hosted",
                "hosted": "YES" if hosted else "NO",
                "environment": environment,
                "fixVersion": fix_version,
                "assignee": assignee,
                "reporter": reporter,
                "product": product,
                "channel": channel,
                "contractReference": contract_ref,
                "epicLink": epic_link,
                "parentKey": parent_key,
                "linkedTeamSupport": linked_team_support,
                "linkedSnow": linked_snow,
                "created": isoformat(created),
                "updated": isoformat(updated),
                "resolved": resolved_at,
                "summary": summary,
                "description": description,
                "comments": comments,
                "suggestedCodeChanges": code_change,
            }
        )

    return tickets


def _add_text(parent: ET.Element, tag: str, text: str | None, attrib: dict[str, str] | None = None) -> ET.Element:
    elem = ET.SubElement(parent, tag, attrib or {})
    if text is not None:
        elem.text = text
    return elem


def build_xml_tree(tickets: list[dict[str, Any]], seed: int) -> ET.ElementTree:
    """Serialize generated JIRA tickets into a standard JIRA RSS/XML document."""
    generated_at = isoformat(datetime.now(timezone.utc))
    root = ET.Element("rss", {"version": "0.92"})
    channel = ET.SubElement(root, "channel")

    _add_text(channel, "title", "FIS Asset Finance - JIRA Ticket System Export")
    _add_text(
        channel,
        "description",
        "Synthetic JIRA ticket XML dataset for FIS Asset Finance auto and equipment finance platform.",
    )
    _add_text(channel, "system", "JIRA")
    _add_text(channel, "domain", "FIS Asset Finance")
    _add_text(channel, "generatedAt", generated_at)
    _add_text(channel, "seed", str(seed))
    _add_text(channel, "issueCount", str(len(tickets)))

    ref = ET.SubElement(channel, "referenceData")
    for group_tag, item_tag, values in [
        ("components", "component", COMPONENTS),
        ("hostedClients", "client", HOSTED_CLIENTS),
        ("nonHostedClients", "client", NON_HOSTED_CLIENTS),
        ("environments", "environment", ENVIRONMENTS),
        ("statuses", "status", STATUSES),
        ("issueTypes", "issueType", ISSUE_TYPES),
        ("priorities", "priority", PRIORITIES),
        ("fixVersions", "fixVersion", FIX_VERSIONS),
        ("developers", "developer", DEVELOPERS),
    ]:
        container = ET.SubElement(ref, group_tag)
        for val in values:
            _add_text(container, item_tag, val)

    for ticket in tickets:
        item = ET.SubElement(channel, "item")
        _add_text(item, "title", f"[{ticket['key']}] {ticket['summary']}")
        _add_text(item, "key", ticket["key"], {"id": ticket["id"]})
        _add_text(item, "project", ticket["projectName"], {"key": ticket["projectKey"]})
        _add_text(item, "summary", ticket["summary"])
        _add_text(item, "description", ticket["description"])
        _add_text(item, "type", ticket["issueType"])
        _add_text(item, "priority", ticket["priority"])
        _add_text(item, "status", ticket["status"])
        _add_text(item, "resolution", ticket["resolution"])
        _add_text(item, "component", ticket["component"])
        _add_text(
            item,
            "client",
            ticket["clientName"],
            {"hostingType": ticket["clientHosting"], "hosted": ticket["hosted"]},
        )
        _add_text(item, "environment", ticket["environment"])
        _add_text(item, "fixVersion", ticket["fixVersion"])
        _add_text(item, "assignee", ticket["assignee"])
        _add_text(item, "reporter", ticket["reporter"])
        _add_text(item, "created", ticket["created"])
        _add_text(item, "updated", ticket["updated"])
        if ticket["resolved"]:
            _add_text(item, "resolved", ticket["resolved"])
        if ticket["parentKey"]:
            _add_text(item, "parent", ticket["parentKey"])
        if ticket["epicLink"]:
            _add_text(item, "epicLink", ticket["epicLink"])

        comments_el = ET.SubElement(item, "comments")
        for comment in ticket["comments"]:
            _add_text(
                comments_el,
                "comment",
                comment["body"],
                {
                    "id": comment["id"],
                    "author": comment["author"],
                    "created": comment["created"],
                },
            )

        code_el = ET.SubElement(item, "suggestedCodeChanges")
        code_data = ticket["suggestedCodeChanges"]
        _add_text(code_el, "language", code_data["language"])
        _add_text(code_el, "filePath", code_data["filePath"])
        _add_text(code_el, "changeSummary", code_data["changeSummary"])
        _add_text(code_el, "beforeSnippet", code_data["beforeSnippet"])
        _add_text(code_el, "afterSnippet", code_data["afterSnippet"])
        _add_text(code_el, "testingNotes", code_data["testingNotes"])

        customfields = ET.SubElement(item, "customfields")
        cf_entries = [
            ("customfield_10100", "Client Name", ticket["clientName"]),
            ("customfield_10101", "Client Hosting", ticket["clientHosting"]),
            ("customfield_10102", "Product Type", ticket["product"]),
            ("customfield_10103", "Origination Channel", ticket["channel"]),
            ("customfield_10104", "Contract Reference", ticket["contractReference"]),
        ]
        if ticket["linkedTeamSupport"]:
            cf_entries.append(("customfield_10105", "Linked Team Support Ticket", ticket["linkedTeamSupport"]))
        if ticket["linkedSnow"]:
            cf_entries.append(("customfield_10106", "Linked ServiceNow Ticket", ticket["linkedSnow"]))

        for cf_id, cf_name, cf_val in cf_entries:
            cf = ET.SubElement(customfields, "customfield", {"id": cf_id})
            _add_text(cf, "customfieldname", cf_name)
            cf_vals = ET.SubElement(cf, "customfieldvalues")
            _add_text(cf_vals, "customfieldvalue", cf_val)

    ET.indent(root, space="  ")
    return ET.ElementTree(root)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic JIRA ticket records as XML."
    )
    parser.add_argument("--count", type=int, default=100, help="number of JIRA tickets")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output XML path (default: Documentation/JIRA/jira-synthetic-data_<YYYY-MM-DD_HH-MM-SS>.xml)",
    )
    parser.add_argument(
        "--snow-file",
        type=Path,
        default=None,
        help="path to generated ServiceNow JSON file for cross-system correlation",
    )
    parser.add_argument(
        "--defer-ts-links",
        action="store_true",
        help="omit placeholder Team Support IDs so they can be synced after Team Support generation",
    )
    parser.add_argument(
        "--sync-ts-file",
        type=Path,
        default=None,
        help="path to generated Team Support JSON file to sync bidirectional links into --jira-file",
    )
    parser.add_argument(
        "--jira-file",
        type=Path,
        default=None,
        help="existing JIRA XML file to update when using --sync-ts-file",
    )
    args = parser.parse_args()

    if args.sync_ts_file is not None:
        target_xml = args.jira_file or args.output
        if target_xml is None:
            parser.error("--sync-ts-file requires --jira-file or --output")
        synced = sync_team_support_links(target_xml, args.sync_ts_file)
        print(f"Synced Team Support links on {synced} JIRA tickets in {target_xml}")
        return

    snow_records = load_snow_records(args.snow_file) if args.snow_file else None

    try:
        tickets = generate_tickets(
            args.count,
            args.seed,
            snow_records=snow_records,
            defer_ts_links=args.defer_ts_links,
        )
    except ValueError as error:
        parser.error(str(error))

    tree = build_xml_tree(tickets, args.seed)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = args.output or (OUTPUT_DIR / f"jira-synthetic-data_{timestamp}.xml")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_file, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {len(tickets)} JIRA tickets to {output_file}")


if __name__ == "__main__":
    main()
