"""Contract tests for the dependency-audit allowlist policy."""

from __future__ import annotations

import pytest

from darwin_ann.audit import evaluate_audit, parse_audit_report


def _report(*entries: dict) -> dict:
    return {
        "schema": {"version": "preview"},
        "summary": {"audited_packages": 1, "vulnerabilities": len(entries)},
        "vulnerabilities": list(entries),
    }


def _entry(
    advisory: str,
    *,
    package: str = "transformers",
    version: str = "4.57.6",
    aliases: list[str] | None = None,
) -> dict:
    return {
        "dependency": {"name": package, "version": version},
        "id": advisory,
        "display_id": advisory,
        "aliases": aliases or [],
        "fix_versions": [],
    }


def _allowlist(*entries: dict, review_by: str = "2027-03-31") -> dict:
    return {
        "schema_version": 1,
        "reviewed": "2026-12-19",
        "entries": [
            {
                "package": "transformers",
                "advisory": advisory,
                "reason": "riesgo aceptado",
                "review_by": review_by,
            }
            for advisory in entries
        ],
    }


def test_a_finding_is_allowed_by_its_canonical_id() -> None:
    findings = parse_audit_report(_report(_entry("PYSEC-2026-2288")))

    verdict = evaluate_audit(findings, _allowlist("PYSEC-2026-2288"), today="2027-01-01")

    assert len(verdict.allowed) == 1
    assert verdict.unexpected == ()
    assert verdict.expired == ()


def test_a_finding_is_allowed_through_an_alias() -> None:
    findings = parse_audit_report(
        _report(_entry("GHSA-69w3-r845-3855", aliases=["CVE-2026-1839", "PYSEC-2026-2288"]))
    )

    verdict = evaluate_audit(findings, _allowlist("PYSEC-2026-2288"), today="2027-01-01")

    assert verdict.unexpected == ()


def test_an_allowlist_entry_for_another_package_does_not_allow() -> None:
    findings = parse_audit_report(_report(_entry("PYSEC-2026-2288", package="torch")))

    verdict = evaluate_audit(findings, _allowlist("PYSEC-2026-2288"), today="2027-01-01")

    assert verdict.unexpected == findings


def test_an_expired_entry_stops_allowing_and_is_reported() -> None:
    findings = parse_audit_report(_report(_entry("PYSEC-2026-2288")))

    verdict = evaluate_audit(
        findings,
        _allowlist("PYSEC-2026-2288", review_by="2027-01-01"),
        today="2027-01-02",
    )

    assert verdict.unexpected == findings
    assert verdict.expired == ("2027-01-01",)


def test_duplicate_advisories_are_collapsed() -> None:
    findings = parse_audit_report(
        _report(
            _entry("PYSEC-2026-2288", aliases=["GHSA-69w3-r845-3855"]),
            _entry("GHSA-69w3-r845-3855", aliases=["PYSEC-2026-2288"]),
        )
    )

    assert len(findings) == 1
    assert findings[0].advisory == "GHSA-69w3-r845-3855"
    assert findings[0].ids == ("GHSA-69w3-r845-3855", "PYSEC-2026-2288")


def test_a_malformed_report_is_rejected() -> None:
    with pytest.raises(ValueError, match="vulnerabilities"):
        parse_audit_report({"summary": {}})
    with pytest.raises(ValueError, match="dependency"):
        parse_audit_report(_report({"id": "X"}))


def test_a_malformed_allowlist_is_rejected() -> None:
    findings = parse_audit_report(_report(_entry("PYSEC-2026-2288")))

    with pytest.raises(ValueError, match="schema_version"):
        evaluate_audit(findings, {"entries": []}, today="2027-01-01")
    with pytest.raises(ValueError, match="entries"):
        evaluate_audit(findings, {"schema_version": 1}, today="2027-01-01")
