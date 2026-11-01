# Vendored GenoArmory

- **Upstream:** https://github.com/MAGICS-LAB/GenoArmory
- **Commit:** `efa462d93fda6cd8b473dd830ac50d969831662d`
- **File:** `GenoArmory.py` (1365 lines)
- **SHA-256:** `e1c146a6f977a4dd6610d682a8bf80e591f75c236579882fac8d6443ecb2fbe7`
- **License:** MIT, copyright MAGICS-LAB (see `LICENSE`)

## Why this exists

The `genoarmory==0.1.0` wheel on PyPI installs only a console entry point and
does not ship the importable `GenoArmory` module. Vendoring the pinned source
file makes `from darwin_ann.vendor.genoarmory import GenoArmory` stable and
independent of PyPI.

## Scope

Only the importable module is vendored. `GenoArmory.attack("pgd", ...)` invokes
the upstream `PGD/` subprocess assets, which are not included here. Those assets
must be vendored (or referenced from a pinned checkout) before the `Attack`
module can execute PGD end-to-end. See `docs/adr/0005-genoarmory-vendoring.md`.
