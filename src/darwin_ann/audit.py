"""Dependency-audit allowlist policy (ADR-0014, SECURITY.md).

``uv audit`` reports known advisories; this module decides which ones are
accepted, for which package and until when. Anything not covered by a live
allowlist entry is unexpected and must fail CI instead of being ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

ALLOWLIST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class AuditFinding:
    """One advisory affecting one dependency, with every identifier."""

    package: str
    version: str
    advisory: str
    ids: tuple[str, ...]
    fix_versions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "version": self.version,
            "advisory": self.advisory,
            "ids": list(self.ids),
            "fix_versions": list(self.fix_versions),
        }


@dataclass(frozen=True)
class AuditVerdict:
    """Classified findings plus expired allowlist entries."""

    allowed: tuple[AuditFinding, ...]
    unexpected: tuple[AuditFinding, ...]
    expired: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.unexpected and not self.expired

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "allowed": [finding.to_dict() for finding in self.allowed],
            "unexpected": [finding.to_dict() for finding in self.unexpected],
            "expired": list(self.expired),
        }


def parse_audit_report(report: Any) -> tuple[AuditFinding, ...]:
    """Normalize ``uv audit --output-format json`` into unique findings."""

    if not isinstance(report, dict):
        raise ValueError("El reporte de auditoría debe ser un objeto JSON")
    entries = report.get("vulnerabilities")
    if not isinstance(entries, list):
        raise ValueError("El reporte de auditoría no declara 'vulnerabilities'")

    findings: dict[tuple[str, str, frozenset[str]], AuditFinding] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Cada vulnerabilidad debe ser un objeto")
        dependency = entry.get("dependency")
        if not isinstance(dependency, dict) or not dependency.get("name"):
            raise ValueError("Cada vulnerabilidad debe declarar dependency.name")
        advisory = str(entry.get("id") or entry.get("display_id") or "").strip()
        if not advisory:
            raise ValueError("Cada vulnerabilidad debe declarar un id")
        ids = tuple(
            sorted(
                {
                    advisory,
                    str(entry.get("display_id") or advisory),
                    *(str(alias) for alias in entry.get("aliases") or ()),
                }
            )
        )
        fix_versions = tuple(sorted(str(value) for value in entry.get("fix_versions") or ()))
        key = (str(dependency["name"]), str(dependency.get("version", "")), frozenset(ids))
        candidate = AuditFinding(
            package=str(dependency["name"]),
            version=str(dependency.get("version", "")),
            advisory=advisory,
            ids=ids,
            fix_versions=fix_versions,
        )
        previous = findings.get(key)
        # The same advisory is often published once per database (PYSEC/GHSA).
        # Keep the lexicographically smaller id so the result is deterministic.
        if previous is None or candidate.advisory < previous.advisory:
            findings[key] = candidate
    return tuple(findings[key] for key in sorted(findings))


def evaluate_audit(
    findings: tuple[AuditFinding, ...],
    allowlist: Any,
    *,
    today: str,
) -> AuditVerdict:
    """Classify findings against a dated allowlist.

    An entry allows a finding only when the package matches, one of the
    finding's identifiers equals the entry advisory and ``review_by`` has not
    passed. Expired entries are reported even if nothing matches them.
    """

    if not isinstance(allowlist, dict) or allowlist.get("schema_version") != (
        ALLOWLIST_SCHEMA_VERSION
    ):
        raise ValueError(f"La allowlist debe declarar schema_version={ALLOWLIST_SCHEMA_VERSION}")
    entries = allowlist.get("entries")
    if not isinstance(entries, list):
        raise ValueError("La allowlist debe declarar 'entries'")
    current = date.fromisoformat(today)

    parsed: list[tuple[str, str, date]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Cada entrada de la allowlist debe ser un objeto")
        package = str(entry.get("package") or "").strip()
        advisory = str(entry.get("advisory") or "").strip()
        review_by = str(entry.get("review_by") or "").strip()
        if not package or not advisory or not review_by:
            raise ValueError("Cada entrada necesita package, advisory y review_by")
        parsed.append((package, advisory, date.fromisoformat(review_by)))

    allowed: list[AuditFinding] = []
    unexpected: list[AuditFinding] = []
    for finding in findings:
        covered = any(
            package == finding.package and advisory in finding.ids and review_by >= current
            for package, advisory, review_by in parsed
        )
        (allowed if covered else unexpected).append(finding)

    expired = tuple(
        sorted({review_by.isoformat() for _, _, review_by in parsed if review_by < current})
    )
    return AuditVerdict(
        allowed=tuple(allowed),
        unexpected=tuple(unexpected),
        expired=expired,
    )
