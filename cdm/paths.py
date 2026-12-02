"""Where runtime data is written."""

import os


def data_path(name: str) -> str:
    """A file under CDM_DATA_DIR (default: experiments)."""
    return os.path.join(os.environ.get("CDM_DATA_DIR", "experiments"), name)
