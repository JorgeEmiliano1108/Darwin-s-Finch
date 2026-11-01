# Vendor GenoArmory from a pinned GitHub commit

The `genoarmory==0.1.0` wheel on PyPI is a broken stub: it installs a console
script but no importable `GenoArmory` module, so `from GenoArmory import
GenoArmory` fails. We vendor `GenoArmory.py` from
`MAGICS-LAB/GenoArmory` at commit `efa462d93fda6cd8b473dd830ac50d969831662d`
(MIT) under `src/darwin_ann/vendor/genoarmory/` and remove the PyPI pin from
the environment lock.

## Consequences

- The import is reproducible and independent of PyPI.
- The vendored file's SHA-256 is recorded in its `README.md` and can be checked
  against the pinned source.
- Only `GenoArmory.py` is vendored. Its PGD path shells out to the upstream
  `PGD/` directory (~8 MB, 1,448 files), which is deliberately deferred until
  the `Attack` module is implemented. Until then, the import is valid but PGD
  execution is not available.
