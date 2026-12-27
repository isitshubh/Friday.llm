"""Live RAM usage chart box shown in the wide-side TUI panel."""
from __future__ import annotations

from rich.text import Text
from textual.widgets import Static

SPARK = "▁▂▃▄▅▆▇█"
BAR_WIDTH = 24
HISTORY_SAMPLES = 28


class RamChart(Static):
    """Boxed live RAM display: current usage bar + rolling sparkline history."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.samples: list[float] = []
        self.used_mb: float | None = None
        self.total_mb: float | None = None
        self.percent: float | None = None

    def on_mount(self) -> None:
        self._render_placeholder()

    def _render_placeholder(self) -> None:
        t = Text()
        t.append("RAM  ", style="bold cyan")
        t.append("waiting for a memory sample…", style="dim")
        self.update(t)

    @staticmethod
    def _level(pct: float) -> str:
        if pct >= 85:
            return "bold red"
        if pct >= 65:
            return "bold yellow"
        return "bold green"

    def _render_text(self) -> Text:
        t = Text()
        if self.total_mb is None or self.used_mb is None or self.percent is None:
            t.append("RAM  ", style="bold cyan")
            t.append("unavailable on this device", style="dim")
            return t
        pct = max(0.0, min(100.0, float(self.percent)))
        level = self._level(pct)
        t.append("RAM  ", style="bold cyan")
        t.append(f"{self.used_mb / 1024:.1f} / {self.total_mb / 1024:.1f} GB", style="bold")
        t.append(f"  {pct:.0f}%", style=level)
        t.append("\n")
        filled = int(round(pct / 100.0 * BAR_WIDTH))
        filled = max(0, min(BAR_WIDTH, filled))
        t.append("█" * filled, style=level)
        t.append("░" * (BAR_WIDTH - filled), style="dim")
        t.append("\n")
        recent = self.samples[-HISTORY_SAMPLES:]
        pad = HISTORY_SAMPLES - len(recent)
        if pad > 0:
            t.append("·" * pad, style="dim")
        for value in recent:
            v = max(0.0, min(100.0, float(value)))
            idx = min(len(SPARK) - 1, int(round(v / 100.0 * (len(SPARK) - 1))))
            t.append(SPARK[idx], style=self._level(v))
        return t

    def add_sample(self, percent: float | None, used_mb: float | None = None, total_mb: float | None = None) -> None:
        self.percent = None if percent is None else max(0.0, min(100.0, float(percent)))
        self.used_mb = used_mb
        self.total_mb = total_mb
        if self.percent is not None:
            self.samples.append(self.percent)
            if len(self.samples) > HISTORY_SAMPLES:
                del self.samples[:-HISTORY_SAMPLES]
        self.update(self._render_text())
