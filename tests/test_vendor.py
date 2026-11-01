"""Smoke tests for vendored third-party modules."""

from __future__ import annotations


def test_vendored_genoarmory_is_importable() -> None:
    from darwin_ann.vendor.genoarmory import GenoArmory

    assert GenoArmory.__name__ == "GenoArmory"
