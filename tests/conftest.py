"""Pytest configuration for headless and deterministic test runs."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
