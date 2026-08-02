"""
Token-length measurement for LayoutLM max_length tuning (Sprint 4,
Experiment 6). Measures the REAL token count distribution across the
SROIE train manifest, so max_length is chosen from evidence rather
than guessed -- padding every batch to 512 when real receipts tokenize
to a fraction of that wastes real CPU compute (attention cost scales
roughly quadratically with sequence length), a real, measurable
contributor to Sprint 4's slow training time (1081s/epoch in the
first real run).

Usage (from repo root, with venv active):
    python ml/measure_layoutlm_token_lengths.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from src.extraction.train_layoutlm import MODEL_CHECKPOINT, _prepare_document_examples
from src.ocr.tesseract_engine import TesseractEngine
from src.utils.logging_utils import configure_logging, get_logger


def main() -> None:
    configure_logging()
    logger = get_logger(__name__)

    from transformers import LayoutLMTokenizerFast

    tokenizer = LayoutLMTokenizerFast.from_pretrained(MODEL_CHECKPOINT)

    train_manifest_path = Path("ml/data/sroie_manifest_train.csv")
    full_train = pd.read_csv(train_manifest_path, keep_default_na=False)

    logger.info(
        "Measuring real token-length distribution across all %d SROIE "
        "training receipts (this runs real OCR on every receipt, same "
        "as a real training prep pass -- expect this to take a few "
        "minutes, not seconds).",
        len(full_train),
    )

    engine = TesseractEngine()
    examples = _prepare_document_examples(full_train, engine)

    token_counts = []
    word_counts = []
    for ex in examples:
        words = ex["words"]
        word_counts.append(len(words))
        # Tokenize WITHOUT truncation/padding to see the real,
        # unconstrained token count -- this is what matters for
        # picking max_length correctly (measuring against an already-
        # truncated count would hide exactly the truncation risk
        # we're trying to evidence-check).
        if words:
            encoding = tokenizer(
                words, boxes=[(0, 0, 0, 0)] * len(words),
                is_split_into_words=True, truncation=False,
            )
            token_counts.append(len(encoding["input_ids"]))
        else:
            token_counts.append(0)

    token_counts = np.array(token_counts)
    word_counts = np.array(word_counts)

    print()
    print("=" * 60)
    print("SROIE TRAIN SET TOKEN-LENGTH DISTRIBUTION")
    print("=" * 60)
    print(f"Documents measured: {len(token_counts)}")
    print()
    print("Word counts (raw OCR word count, before tokenization):")
    print(f"  Min:    {word_counts.min()}")
    print(f"  Mean:   {word_counts.mean():.1f}")
    print(f"  Median: {np.median(word_counts):.1f}")
    print(f"  Max:    {word_counts.max()}")
    print()
    print("Token counts (after LayoutLM tokenizer, incl. subword splits + [CLS]/[SEP]):")
    print(f"  Minimum:            {token_counts.min()}")
    print(f"  Average:            {token_counts.mean():.1f}")
    print(f"  Median:             {np.median(token_counts):.1f}")
    print(f"  90th percentile:    {np.percentile(token_counts, 90):.1f}")
    print(f"  95th percentile:    {np.percentile(token_counts, 95):.1f}")
    print(f"  Maximum:            {token_counts.max()}")
    print()

    p95 = np.percentile(token_counts, 95)
    p100 = token_counts.max()

    # Recommend the smallest power-of-2-friendly length that covers
    # the 95th percentile with a small safety margin, capping at the
    # true max if that's smaller (no point padding beyond the longest
    # real document). Common transformer max_length choices are
    # multiples of 8 for hardware efficiency; round up to the nearest
    # multiple of 8 above the 95th percentile + margin.
    recommended_covering_95 = int(np.ceil((p95 + 8) / 8) * 8)
    recommended_covering_100 = int(np.ceil((p100 + 8) / 8) * 8)

    print("=" * 60)
    print("RECOMMENDATION")
    print("=" * 60)
    print(f"Current max_length: 512 (unconditionally padded, per-document)")
    print()
    print(f"Option A -- cover 95th percentile (truncates ~5% of longest "
          f"documents' EXCESS tokens beyond this length, not the whole "
          f"document): max_length = {recommended_covering_95}")
    print(f"Option B -- cover 100% (zero truncation risk, real max "
          f"observed length + margin): max_length = {recommended_covering_100}")
    print()
    print(f"Recommended: Option B ({recommended_covering_100}) if the max "
          f"is reasonably small (avoids ANY truncation of real field "
          f"values, which would directly hurt BIO-labeling correctness "
          f"and is a worse trade-off than a modest amount of extra "
          f"padding on the few longest documents). Option A only if the "
          f"true max is a clear outlier making Option B impractically "
          f"large -- compare the max to the 95th percentile above to "
          f"judge this.")
    print("=" * 60)


if __name__ == "__main__":
    main()
