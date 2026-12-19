"""Contract tests for the SBOM and license inventory (T-604)."""

from __future__ import annotations

import pytest

from darwin_ann.sbom import (
    UNKNOWN_LICENSE,
    PackageInfo,
    build_cyclonedx,
    collect_packages,
    license_inventory,
)

PACKAGES = [
    PackageInfo(name="PyYAML", version="6.0.3", license="MIT"),
    PackageInfo(name="numpy", version="2.3.3", license="BSD-3-Clause"),
    PackageInfo(name="acme_lib", version="1.0.0", license=UNKNOWN_LICENSE),
]


def test_purl_normalizes_the_distribution_name() -> None:
    assert PackageInfo("PyYAML", "6.0.3", "MIT").purl == "pkg:pypi/pyyaml@6.0.3"
    assert PackageInfo("acme_lib", "1.0.0", "MIT").purl == "pkg:pypi/acme-lib@1.0.0"


def test_cyclonedx_document_has_the_required_shape() -> None:
    document = build_cyclonedx(PACKAGES, project="Darwin-Finch", version="0.1.0")

    assert document["bomFormat"] == "CycloneDX"
    assert document["specVersion"] == "1.5"
    assert document["metadata"] == {
        "component": {"type": "application", "name": "Darwin-Finch", "version": "0.1.0"}
    }
    components = document["components"]
    assert isinstance(components, list)
    assert len(components) == 3
    assert [item["name"] for item in components] == ["acme_lib", "numpy", "PyYAML"]
    for item in components:
        assert item["type"] == "library"
        assert item["purl"].startswith("pkg:pypi/")
        assert item["licenses"]


def test_cyclonedx_uses_ids_only_for_known_spdx_names() -> None:
    document = build_cyclonedx(PACKAGES)
    components = {item["name"]: item for item in document["components"]}

    assert components["numpy"]["licenses"] == [{"license": {"id": "BSD-3-Clause"}}]
    assert components["acme_lib"]["licenses"] == [{"license": {"name": UNKNOWN_LICENSE}}]


def test_cyclonedx_is_deterministic_and_deduplicates() -> None:
    first = build_cyclonedx(PACKAGES + PACKAGES)
    second = build_cyclonedx(PACKAGES)

    assert first == second


def test_cyclonedx_rejects_an_empty_environment() -> None:
    with pytest.raises(ValueError, match="al menos un paquete"):
        build_cyclonedx([])


def test_license_inventory_groups_and_sorts() -> None:
    inventory = license_inventory(PACKAGES)

    assert inventory["MIT"] == ("PyYAML==6.0.3",)
    assert inventory["BSD-3-Clause"] == ("numpy==2.3.3",)
    assert inventory[UNKNOWN_LICENSE] == ("acme_lib==1.0.0",)
    assert list(inventory) == sorted(inventory)


def test_collect_packages_reads_the_real_environment() -> None:
    packages = collect_packages()

    assert packages
    assert all(package.name and package.version for package in packages)
    assert len({package.purl for package in packages}) == len(packages)
