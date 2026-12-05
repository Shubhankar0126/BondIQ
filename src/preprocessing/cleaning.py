"""CSV loading and cleaning entry point."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .validation import ValidationResult, validate_frame


def load_and_validate(source: str | Path | bytes) -> ValidationResult:
    buf = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        raw = pd.read_csv(buf, dtype={"bond_id": str, "issuer": str, "rating": str})
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise ValueError(f"could not parse CSV: {exc}") from exc
    return validate_frame(raw)
