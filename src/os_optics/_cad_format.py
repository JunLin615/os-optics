"""Map local filename extensions to the same format names as DisplayCadRefV2."""

from pathlib import Path
from typing import Literal


def local_cad_format(path: Path) -> Literal["STEP", "IGS"] | None:
    """Identify a candidate file by extension. The CAD worker validates its contents."""
    extension = path.suffix.removeprefix(".").lower()
    if extension in ("step", "stp"):
        return "STEP"
    if extension in ("igs", "iges"):
        return "IGS"
    return None
