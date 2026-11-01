"""Vendored GenoArmory module.

Source: https://github.com/MAGICS-LAB/GenoArmory
Pinned commit: efa462d93fda6cd8b473dd830ac50d969831662d
License: MIT (see ``LICENSE``).

Only ``GenoArmory.py`` is vendored at this stage. The ``PGD/`` subprocess
assets are intentionally deferred until the ``Attack`` module is implemented.
"""

from .GenoArmory import GenoArmory

__all__ = ["GenoArmory"]
