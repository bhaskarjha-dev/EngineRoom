"""Standalone CiteRight and Dutybound trace workload generator for GuideLLM sweeps."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "doc_id",
        "clause_id",
        "effective_date",
        "applicable_entities",
        "obligation_summary",
        "severity",
    ],
    "properties": {
        "doc_id": {"type": "string"},
        "clause_id": {"type": "string"},
        "effective_date": {"type": "string"},
        "applicable_entities": {"type": "array", "items": {"type": "string"}},
        "obligation_summary": {"type": "string"},
        "severity": {"type": "string", "enum": ["mandatory", "advisory", "reporting"]},
    },
}

_REGULATORY_SECTIONS: list[dict[str, Any]] = [
    {
        "doc_id": "RBI-DOR-2026-14",
        "clause_id": "RBI-DOR-2026-14#4.2.1",
        "title": "Master Direction on Liquidity Risk Management and Daily LCR Reporting",
        "effective_date": "2026-04-01",
        "entities": ["bank", "nbfc"],
        "severity": "mandatory",
        "text": (
            "Every scheduled commercial bank and upper-layer NBFC shall compute Liquidity Coverage Ratio "
            "daily on solo and consolidated bases, submit automated XBRL returns to the Reserve Bank by "
            "11:00 IST on T+1 working days, and maintain unencumbered High Quality Liquid Assets above "
            "100 percent of net stressed cash outflows over a 30-day stress window. Intra-day liquidity "
            "buffers must be reconciled with treasury settlement feeds and approved by the Asset Liability "
            "Management Committee every calendar quarter without delegation."
        ),
    },
    {
        "doc_id": "SEBI-MIRSD-2026-08",
        "clause_id": "SEBI-MIRSD-2026-08#7.3",
        "title": "Master Circular for Stock Brokers on Client Collateral Segregation",
        "effective_date": "2026-05-15",
        "entities": ["stockbroker"],
        "severity": "mandatory",
        "text": (
            "Trading members and clearing members shall upstream client funds solely via designated client "
            "bank accounts tagged as Upstream Nodal Accounts on end-of-day basis before 17:30 IST. No broker "
            "may pledge securities belonging to a credit-balance client for proprietary margin obligations. "
            "Exceptions detected during clearing corporation end-of-day reconciliation must be logged with "
            "root cause codes and reported to the Designated Stock Exchange within 24 hours."
        ),
    },
    {
        "doc_id": "RBI-DPSS-2026-19",
        "clause_id": "RBI-DPSS-2026-19#3.1.4",
        "title": "Directions on Payment Aggregators Escrow Settlement and Reconciliation",
        "effective_date": "2026-06-01",
        "entities": ["payment_aggregator", "bank"],
        "severity": "mandatory",
        "text": (
            "Authorized online and offline Payment Aggregators shall maintain an escrow account with a "
            "scheduled commercial bank exclusively for merchant settlement flows. Settlement to merchants "
            "for transactions without an explicit dispute hold shall complete within T+1 business days after "
            "successful capture confirmation. Core ledger and escrow bank statements must undergo automated "
            "three-way reconciliation daily with zero uninvestigated variance older than 48 hours."
        ),
    },
    {
        "doc_id": "SEBI-IMD-2026-12",
        "clause_id": "SEBI-IMD-2026-12#9.1",
        "title": "Asset Management Companies Cyber Resilience and Audit Trail Standard",
        "effective_date": "2026-07-01",
        "entities": ["amc"],
        "severity": "reporting",
        "text": (
            "Mutual fund Asset Management Companies and registrars shall maintain immutable WORM audit "
            "trails for all NAV calculation adjustments, trade execution overrides, and investor KYC "
            "modifications for a minimum retention horizon of eight years. Quarterly vulnerability assessments "
            "and penetration tests signed off by CERT-In empanelled auditors must be filed with trustees."
        ),
    },
    {
        "doc_id": "RBI-DBR-2026-22",
        "clause_id": "RBI-DBR-2026-22#5.4",
        "title": "Outsourcing of Information Technology and Cloud Risk Controls",
        "effective_date": "2026-08-01",
        "entities": ["bank", "nbfc", "payment_aggregator"],
        "severity": "mandatory",
        "text": (
            "Regulated entities procuring multi-tenant cloud inference or core ledger services shall enforce "
            "cryptographic tenant isolation, maintain regional data residency within India for production "
            "customer records, and test business continuity failover across independent availability zones "
            "every six months with recovery time objectives under four hours documented for supervisory review."
        ),
    },
    {
        "doc_id": "SEBI-LODR-2026-03",
        "clause_id": "SEBI-LODR-2026-03#12.2",
        "title": "BRSR Core Value Chain Disclosure Verification Guidance",
        "effective_date": "2026-04-15",
        "entities": ["bank", "amc", "stockbroker"],
        "severity": "advisory",
        "text": (
            "Listed financial institutions preparing BRSR Core disclosures for upstream and downstream "
            "value chain partners may rely on reasonable assurance attestations for Scope 3 intensity "
            "metrics during the initial transition year while maintaining underlying invoice hash digests "
            "and methodology notes in board audit committee packs."
        ),
    },
]

_SHARED_CITERIGHT_SYSTEM_PREFIX = (
    "You are CiteRight, a regulatory compliance citation engine for Indian financial services. "
    "Analyze the provided RBI/SEBI circular clauses, respect effective-from supersession dates, "
    "enforce tenant entity applicability (bank, nbfc, payment_aggregator, stockbroker, amc), and "
    "respond concisely with verified clause references and compliance actions. " * 6
).strip()

_SHARED_DUTYBOUND_SYSTEM_PREFIX = (
    "You are Dutybound, an automated compliance change-impact extraction engine. "
    "Extract exact document identifiers, clause identifiers, effective dates, applicable entity "
    "types, mandatory/reporting/advisory severity, and actionable obligation summaries matching the "
    "JSON schema strictly without fabricating clause numbers or dates. " * 5
).strip()


class TraceRequest(BaseModel):
    """Single replayed workload request from CiteRight or Dutybound trace distributions."""

    request_id: str
    workload: str
    timestamp_s: float = Field(ge=0.0)
    priority: str
    tenant_id: str
    prefix_group: str
    doc_id: str
    clause_id: str
    prompt: str
    output_tokens: int = Field(ge=16)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_trace_corpora(
    out_dir: Path = Path("bench/workloads"),
    *,
    citeright_count: int = 120,
    dutybound_count: int = 120,
    smoke_count: int = 24,
    seed: int = 20261128,
) -> dict[str, Any]:
    """Generate deterministic CiteRight, Dutybound, and smoke JSONL trace files + C1 manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)  # noqa: S311

    citeright_rows: list[TraceRequest] = []
    t_cr = 0.0
    for idx in range(citeright_count):
        sec = _REGULATORY_SECTIONS[idx % len(_REGULATORY_SECTIONS)]
        tenant = f"tenant_{chr(ord('a') + (idx % 5))}"
        # Bursty trace arrival pattern (pairs + short gaps)
        t_cr += rng.choice([0.08, 0.12, 0.25, 0.60, 1.15])
        context_block = f"{sec['text']} " * rng.randint(5, 8)
        prompt = (
            f"{_SHARED_CITERIGHT_SYSTEM_PREFIX}\n\n"
            f"[TENANT: {tenant} | DOC: {sec['doc_id']} | CLAUSE: {sec['clause_id']} | "
            f"EFFECTIVE: {sec['effective_date']}]\n"
            f"CIRCULAR EXCERPT:\n{context_block.strip()}\n\n"
            f"QUESTION #{idx + 1}: Summarize the compliance obligations, deadlines, and "
            f"escalation triggers under {sec['clause_id']} for {tenant}."
        )
        citeright_rows.append(
            TraceRequest(
                request_id=f"cr-{idx:04d}",
                workload="citeright-rag",
                timestamp_s=round(t_cr, 3),
                priority="critical" if idx % 3 == 0 else "best-effort",
                tenant_id=tenant,
                prefix_group=sec["doc_id"],
                doc_id=sec["doc_id"],
                clause_id=sec["clause_id"],
                prompt=prompt,
                output_tokens=rng.randint(96, 192),
            )
        )

    dutybound_rows: list[TraceRequest] = []
    t_db = 0.0
    for idx in range(dutybound_count):
        sec = _REGULATORY_SECTIONS[(idx * 2 + 1) % len(_REGULATORY_SECTIONS)]
        tenant = f"tenant_{chr(ord('a') + ((idx + 2) % 5))}"
        t_db += rng.choice([0.10, 0.20, 0.45, 0.85])
        context_block = f"{sec['text']} " * rng.randint(3, 5)
        prompt = (
            f"{_SHARED_DUTYBOUND_SYSTEM_PREFIX}\n\n"
            f"DOC_ID: {sec['doc_id']}\n"
            f"CLAUSE_ID: {sec['clause_id']}\n"
            f"EFFECTIVE_DATE: {sec['effective_date']}\n"
            f"TITLE: {sec['title']}\n"
            f"TEXT: {context_block.strip()}\n\n"
            f"Return JSON with doc_id, clause_id, effective_date, applicable_entities, "
            f"obligation_summary, and severity."
        )
        dutybound_rows.append(
            TraceRequest(
                request_id=f"db-{idx:04d}",
                workload="dutybound-agent",
                timestamp_s=round(t_db, 3),
                priority="critical" if idx % 2 == 0 else "best-effort",
                tenant_id=tenant,
                prefix_group=sec["doc_id"],
                doc_id=sec["doc_id"],
                clause_id=sec["clause_id"],
                prompt=prompt,
                output_tokens=rng.randint(80, 144),
            )
        )

    smoke_rows = [
        r.model_copy(
            update={"request_id": f"smk-{i:04d}", "workload": "smoke", "output_tokens": 64}
        )
        for i, r in enumerate(dutybound_rows[:smoke_count])
    ]

    datasets = {
        "citeright-rag": citeright_rows,
        "dutybound-agent": dutybound_rows,
        "smoke": smoke_rows,
    }
    checksums: dict[str, str] = {}
    counts: dict[str, int] = {}
    for name, rows in datasets.items():
        raw_path = out_dir / f"{name}.jsonl"
        gl_path = out_dir / f"guidellm_{name}.jsonl"
        with (
            raw_path.open("w", encoding="utf-8") as f_raw,
            gl_path.open("w", encoding="utf-8") as f_gl,
        ):
            for row in rows:
                f_raw.write(row.model_dump_json() + "\n")
                # GuideLLM prompt+output-length JSONL record
                f_gl.write(
                    json.dumps(
                        {
                            "prompt": row.prompt,
                            "output_tokens": row.output_tokens,
                            "timestamp": row.timestamp_s,
                        }
                    )
                    + "\n"
                )
        checksums[raw_path.name] = _sha256_file(raw_path)
        checksums[gl_path.name] = _sha256_file(gl_path)
        counts[name] = len(rows)

    manifest = {
        "schema_version": "1.0.0",
        "snapshot_tag": "corpus-fixture-v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "workloads": counts,
        "sha256": checksums,
        "source_note": "Synthetic RBI/SEBI circular-shaped traces matching CiteRight and Dutybound token lengths",
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
