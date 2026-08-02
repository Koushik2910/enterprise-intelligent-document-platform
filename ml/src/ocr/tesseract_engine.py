"""
Tesseract OCR adapter, implementing the common OCREngine interface.

Uses pytesseract's image_to_data, which returns per-word bounding
boxes and confidences directly (as opposed to image_to_string, which
only returns raw text with no structure) -- we need word-level
confidence and position for the benchmark, and position specifically
is also required later for Sprint 4 field extraction.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from src.ocr.base import OCREngine, OCRResult, OCRWord
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Common Windows install location for the UB-Mannheim Tesseract
# installer (winget install --id UB-Mannheim.TesseractOCR). winget
# registers this on PATH system-wide, but an already-open shell
# session won't see the updated PATH until restarted -- rather than
# require the user to always restart their terminal, fall back to
# this known location if the binary isn't resolvable via PATH.
# (Found during Sprint 2: pytesseract raised TesseractNotFoundError
# even though the binary was confirmed present at this exact path.)
_WINDOWS_FALLBACK_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

_tesseract_configured = False


def _ensure_tesseract_cmd_configured() -> None:
    """
    Configure pytesseract.pytesseract.tesseract_cmd if the binary
    isn't already resolvable on PATH. Runs once per process.
    """
    global _tesseract_configured
    if _tesseract_configured:
        return

    import pytesseract

    if shutil.which("tesseract") is None and Path(_WINDOWS_FALLBACK_PATH).exists():
        logger.info(
            "tesseract not found on PATH; using known install location: %s",
            _WINDOWS_FALLBACK_PATH,
        )
        pytesseract.pytesseract.tesseract_cmd = _WINDOWS_FALLBACK_PATH

    _tesseract_configured = True


class TesseractEngine(OCREngine):
    @property
    def name(self) -> str:
        return "tesseract"

    def run(self, image_path: str) -> OCRResult:
        start = time.time()
        try:
            import pytesseract
            from PIL import Image

            _ensure_tesseract_cmd_configured()

            img = Image.open(image_path)
            data = pytesseract.image_to_data(
                img, output_type=pytesseract.Output.DICT
            )

            words: list[OCRWord] = []
            n = len(data["text"])
            for i in range(n):
                text = data["text"][i].strip()
                if not text:
                    # Tesseract returns many empty-text rows (layout
                    # blocks/lines with no recognized word) -- skip,
                    # they're not real OCR output.
                    continue
                conf = float(data["conf"][i])
                if conf < 0:
                    # Tesseract uses -1 for "no confidence available"
                    # on some structural rows; treat as unrecognized
                    # rather than a real 0% confidence word.
                    continue
                x, y, w, h = (
                    data["left"][i],
                    data["top"][i],
                    data["width"][i],
                    data["height"][i],
                )
                words.append(
                    OCRWord(
                        text=text,
                        confidence=conf,
                        bbox=(x, y, x + w, y + h),
                    )
                )

            elapsed = time.time() - start
            return OCRResult(
                engine_name=self.name,
                words=words,
                processing_time_seconds=elapsed,
                succeeded=True,
            )
        except Exception as e:
            elapsed = time.time() - start
            logger.warning(
                "Tesseract failed on %s: %s: %s", image_path, type(e).__name__, e
            )
            return OCRResult(
                engine_name=self.name,
                words=[],
                processing_time_seconds=elapsed,
                succeeded=False,
                error_message=f"{type(e).__name__}: {e}",
            )
