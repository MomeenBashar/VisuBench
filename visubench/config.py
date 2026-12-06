"""Central configuration and visual design constants for VisuBench AI."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Load key=value pairs from local .env file without overriding exported env vars."""
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and value:
            os.environ.setdefault(key, value)


# Automatically load local gitignored .env on package import (shell exports still win)
load_dotenv_file()


def get_secret(key: str, default: str = "") -> str:
    """Securely read a configuration secret from environment variables or Streamlit secrets.

    Precedence:
    1. Process environment variables (includes shell exports and local gitignored .env)
    2. Streamlit Community Cloud / local `.streamlit/secrets.toml` via `st.secrets`
    Never logs or exposes secret values.
    """
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st

        if key in st.secrets:
            sec_val = str(st.secrets[key]).strip()
            if sec_val:
                return sec_val
    except Exception:
        # Non-Streamlit contexts (CLI, FastAPI, pytest) or missing secrets.toml
        pass
    return default


_custom_data_dir = os.getenv("VISUBENCH_DATA_DIR", "").strip()
DATA_DIR = Path(_custom_data_dir).expanduser().resolve() if _custom_data_dir else (PROJECT_ROOT / "data")
DB_PATH = DATA_DIR / "visubench.db"
IMAGES_DIR = DATA_DIR / "images"

# Deterministic image canvas settings (pixels)
CHART_WIDTH_PX = 900
CHART_HEIGHT_PX = 560
CHART_DPI = 100

# High-contrast saturated bar palette (background/axes/text are strictly achromatic grayscale)
# Keeping bars saturated and chrome achromatic enables clean, zero-leakage OpenCV pixel extraction.
BAR_PALETTES: list[list[str]] = [
    ["#2563EB", "#0891B2", "#059669", "#D97706", "#DC2626", "#7C3AED"],
    ["#1D4ED8", "#0284C7", "#0D9488", "#CA8A04", "#EA580C", "#9333EA"],
    ["#3B82F6", "#06B6D4", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"],
]

# Verification thresholds (pixel-space, independent of generator scale)
VERIFIER_MIN_BAR_HEIGHT_PX = 14
VERIFIER_MIN_MARGIN_PX = 6
VERIFIER_BASELINE_TOLERANCE_PX = 4
VERIFIER_UNCHANGED_BAR_TOLERANCE_PX = 3
VERIFIER_MIN_MUTATION_DELTA_PX = 10
VERIFIER_MIN_SATURATION = 65
VERIFIER_MIN_VALUE = 45

