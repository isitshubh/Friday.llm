"""Small shared data types."""
from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ImagePart:
    """A base64-encoded image ready to be attached to a chat message."""

    data: str
    media_type: str = "image/jpeg"
    path: str = ""
    width: int = 0
    height: int = 0

    @classmethod
    def from_file(cls, path: str | Path, media_type: str | None = None, width: int = 0, height: int = 0) -> "ImagePart":
        p = Path(path)
        raw = p.read_bytes()
        if media_type is None:
            media_type = mimetypes.guess_type(p.name)[0] or "image/jpeg"
        return cls(
            data=base64.b64encode(raw).decode("ascii"),
            media_type=media_type,
            path=str(p),
            width=width,
            height=height,
        )

    @property
    def approx_chars(self) -> int:
        # Images are budgeted as a fixed token cost rather than by base64 length.
        return 480
