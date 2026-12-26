"""Shared value types used across providers, deciders, capture and the brain.

Kept dependency-free so every module (and every provider adapter) can import it.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class Message:
    """One chat message. `content` is plain text; images travel separately."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass
class DisplayGeometry:
    """Where a captured display sits in global screen space.

    The main display starts at (0, 0) and Y grows downward. Geometry is in
    Quartz points on macOS and physical pixels on Windows (scale 1).
    """

    display_id: int
    x: float
    y: float
    width_pt: float
    height_pt: float
    scale: float = 2.0  # backing pixels per point (Retina = 2)
    is_main: bool = True


@dataclass
class Frame:
    """One captured, downscaled, JPEG-encoded screen frame."""

    jpeg: bytes
    width: int  # screenshot pixel space the model sees (<= 1280 long edge)
    height: int
    t: float  # session clock seconds at capture
    seq: int = 0
    display: DisplayGeometry | None = None
    changed: bool = True  # passed the change gate
    diff: float = 0.0  # change score vs previous kept frame (0..255)
    label: str = ""  # e.g. "screen 1 of 2 (cursor here)"
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def mime(self) -> str:
        return "image/jpeg"

    def compressed(self, max_edge: int = 1024, quality: int = 55, max_bytes: int = 180_000) -> "Frame":
        """A smaller JPEG for the cloud model: longest edge <= max_edge and a
        modest byte size. Keeps the frame's geometry (width/height change only
        when it is scaled down; normalized coordinates do not depend on it).
        A frame that is already small enough is returned unchanged."""
        if max(self.width, self.height) <= max_edge and len(self.jpeg) <= max_bytes:
            return self
        from dataclasses import replace
        from io import BytesIO

        from PIL import Image

        with Image.open(BytesIO(self.jpeg)) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((max_edge, max_edge))
            buf = BytesIO()
            rgb.save(buf, "JPEG", quality=quality, optimize=True)
            data = buf.getvalue()
            w, h = rgb.size
        if len(data) >= len(self.jpeg) and max(self.width, self.height) <= max_edge:
            return self
        return replace(self, jpeg=data, width=w, height=h)

    def b64(self) -> str:
        return base64.b64encode(self.jpeg).decode("ascii")

    def data_url(self) -> str:
        return f"data:image/jpeg;base64,{self.b64()}"


@dataclass
class ToolSpec:
    """Optional function/tool description. The MVP drives models with the
    line-command grammar, so most adapters ignore tools."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
