"""
PaddleOCR adapter, implementing the common OCREngine interface.

PaddleOCR's API returns detection+recognition results per text line
(not always per single word like Tesseract) -- we split on whitespace
to approximate word-level granularity so both engines' outputs are
comparable in the benchmark, at the cost of losing PaddleOCR's
sometimes-more-accurate line-level confidence being spread evenly
across the words in that line. This approximation is stated explicitly
here since it affects how the benchmark's word_count and
mean_confidence metrics should be interpreted for PaddleOCR
specifically.
"""
from __future__ import annotations

import time

from src.ocr.base import OCREngine, OCRResult, OCRWord
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# PaddleOCR initialization is expensive (loads model weights) -- do it
# once per process, not per image, via a module-level lazy singleton.
_paddle_instance = None


def _get_paddle_ocr():
    global _paddle_instance
    if _paddle_instance is None:
        from paddleocr import PaddleOCR

        logger.info("Initializing PaddleOCR (one-time model load)...")
        _paddle_instance = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    return _paddle_instance


class PaddleOCREngine(OCREngine):
    @property
    def name(self) -> str:
        return "paddleocr"

    def run(self, image_path: str) -> OCRResult:
        start = time.time()
        try:
            ocr = _get_paddle_ocr()
            result = ocr.ocr(image_path, cls=True)

            words: list[OCRWord] = []
            # PaddleOCR result shape: list (per image) of list (per
            # detected line) of [bbox_points, (text, confidence)]
            lines = result[0] if result and result[0] else []
            for line in lines:
                bbox_points, (text, confidence) = line
                # bbox_points is 4 (x,y) corner points; convert to
                # axis-aligned (x_min, y_min, x_max, y_max) to match
                # the common OCRWord shape.
                xs = [p[0] for p in bbox_points]
                ys = [p[1] for p in bbox_points]
                line_bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))

                # Split line into words, approximating word-level
                # granularity (see module docstring) -- confidence and
                # bbox are shared across all words in the line since
                # PaddleOCR doesn't give us finer-grained data than
                # this without additional processing.
                for word_text in text.split():
                    words.append(
                        OCRWord(
                            text=word_text,
                            confidence=float(confidence) * 100,  # PaddleOCR
                            # returns 0-1, normalize to the same 0-100
                            # scale Tesseract uses for direct comparability
                            bbox=line_bbox,
                        )
                    )

            elapsed = time.time() - start
            return OCRResult(
                engine_name=self.name,
                words=words,
                processing_time_seconds=elapsed,
                succeeded=True,
                raw_metadata={"num_lines_detected": len(lines)},
            )
        except Exception as e:
            elapsed = time.time() - start
            logger.warning(
                "PaddleOCR failed on %s: %s: %s", image_path, type(e).__name__, e
            )
            return OCRResult(
                engine_name=self.name,
                words=[],
                processing_time_seconds=elapsed,
                succeeded=False,
                error_message=f"{type(e).__name__}: {e}",
            )
