"""
Common OCR interface (03_ARCHITECTURE.md, Layer 3).

Design decision (per Koushik's explicit instruction): the benchmark
must be modular so additional OCR engines can be added later without
rewriting the harness. Every engine implements the same OCREngine
interface and returns the same OCRResult shape -- the benchmark
harness (benchmark.py) only ever talks to this interface, never to
PaddleOCR or Tesseract APIs directly.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class OCRWord:
    """A single recognized word/token with its position and confidence."""

    text: str
    confidence: float  # 0-100 scale, both engines report this way
    # Bounding box as (x_min, y_min, x_max, y_max) in pixel coordinates
    bbox: tuple[int, int, int, int]


@dataclass
class OCRResult:
    """
    Normalized output from any OCR engine, regardless of its native
    API shape. This is the contract every adapter must produce.
    """

    engine_name: str
    words: list[OCRWord]
    processing_time_seconds: float
    succeeded: bool  # False if the engine errored/crashed/timed out
    error_message: str | None = None
    raw_metadata: dict = field(default_factory=dict)  # engine-specific
    # extras (e.g. detected language, orientation) kept for debugging,
    # never relied on by the benchmark harness itself

    @property
    def full_text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def word_count(self) -> int:
        return len(self.words)

    @property
    def mean_confidence(self) -> float | None:
        if not self.words:
            return None
        return sum(w.confidence for w in self.words) / len(self.words)


class OCREngine(ABC):
    """
    Abstract interface every OCR engine adapter must implement.
    Adding a new engine to the benchmark = implementing this interface
    in a new file, registering it in benchmark.py's ENGINE_REGISTRY --
    no changes to the harness itself.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used in benchmark output, e.g. 'tesseract'."""
        ...

    @abstractmethod
    def run(self, image_path: str) -> OCRResult:
        """
        Run OCR on a single image file and return a normalized
        OCRResult. Must catch and report engine-level failures via
        OCRResult(succeeded=False, error_message=...) rather than
        letting exceptions propagate -- a single bad image must not
        crash a 400-image benchmark run.
        """
        ...
