"""Software bill of materials and license inventory (T-604)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import metadata as importlib_metadata

UNKNOWN_LICENSE = "UNKNOWN"

# Conservative set: only names that are unambiguous SPDX identifiers.
_KNOWN_SPDX = frozenset(
    {
        "0BSD",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "GPL-3.0-only",
        "ISC",
        "LGPL-3.0-only",
        "MIT",
        "MPL-2.0",
        "PSF-2.0",
        "Unlicense",
    }
)


@dataclass(frozen=True)
class PackageInfo:
    """One installed distribution."""

    name: str
    version: str
    license: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name no puede estar vacío")
        if not self.version.strip():
            raise ValueError("version no puede estar vacía")

    @property
    def purl(self) -> str:
        """Return the canonical PyPI package URL."""

        normalized = re.sub(r"[-_.]+", "-", self.name).lower()
        return f"pkg:pypi/{normalized}@{self.version}"


def collect_packages() -> tuple[PackageInfo, ...]:
    """Return the installed distributions, sorted and deduplicated."""

    packages = []
    for distribution in importlib_metadata.distributions():
        name = distribution.metadata.get("Name")
        version = distribution.version
        if not name or not version:
            continue
        packages.append(
            PackageInfo(
                name=str(name),
                version=str(version),
                license=_license_of(distribution.metadata),
            )
        )
    return _sorted_unique(packages)


def build_cyclonedx(
    packages: Iterable[PackageInfo],
    *,
    project: str = "Darwin-Finch",
    version: str = "0.1.0",
    properties: dict[str, str] | None = None,
) -> dict[str, object]:
    """Return a minimal CycloneDX 1.5 JSON document."""

    items = _sorted_unique(list(packages))
    if not items:
        raise ValueError("Se requiere al menos un paquete para el SBOM")
    if not project.strip() or not version.strip():
        raise ValueError("project y version no pueden estar vacíos")

    components = []
    for package in items:
        license_entry: dict[str, str]
        if package.license in _KNOWN_SPDX:
            license_entry = {"id": package.license}
        else:
            license_entry = {"name": package.license}
        components.append(
            {
                "type": "library",
                "name": package.name,
                "version": package.version,
                "purl": package.purl,
                "licenses": [{"license": license_entry}],
            }
        )

    metadata: dict[str, object] = {
        "component": {
            "type": "application",
            "name": project,
            "version": version,
        }
    }
    if properties:
        metadata["properties"] = [
            {"name": name, "value": value} for name, value in sorted(properties.items())
        ]

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": metadata,
        "components": components,
    }


def license_inventory(
    packages: Iterable[PackageInfo],
) -> dict[str, tuple[str, ...]]:
    """Group ``name==version`` entries by license, sorted and deduplicated."""

    grouped: dict[str, set[str]] = {}
    for package in packages:
        grouped.setdefault(package.license, set()).add(f"{package.name}=={package.version}")
    return {
        license_name: tuple(sorted(entries)) for license_name, entries in sorted(grouped.items())
    }


def _license_of(metadata: object) -> str:
    getter = getattr(metadata, "get", None)
    get_all = getattr(metadata, "get_all", None)
    if getter is None:
        return UNKNOWN_LICENSE

    expression = getter("License-Expression")
    if expression and str(expression).strip():
        return str(expression).strip()

    classifiers = get_all("Classifier") if get_all is not None else None
    for classifier in classifiers or []:
        if classifier.startswith("License ::"):
            return classifier.rsplit("::", 1)[-1].strip()

    raw = getter("License")
    if raw:
        text = str(raw).strip()
        if text and len(text) <= 60 and "\n" not in text:
            return text
    return UNKNOWN_LICENSE


def _sorted_unique(packages: Iterable[PackageInfo]) -> tuple[PackageInfo, ...]:
    unique = {
        (package.name.lower(), package.version, package.license): package for package in packages
    }
    return tuple(unique[key] for key in sorted(unique))
