"""
Diagnostic script for the Sprint 4 LayoutLM 0.0% field-accuracy result
(Experiment 6, first real run, 2026-08-02). Investigates, with real
evidence, per Koushik's explicit checklist, before assuming the cause:

1. Sample predictions vs ground truth (raw, before field-value
   reconstruction) -- what is the model actually outputting?
2. Label alignment -- do the BIO labels line up with the right tokens
   during training (spot-check a few real training examples)?
3. Token-label mapping -- does the tokenizer's word_ids() -> label
   assignment work as expected on real SROIE data (not just the
   synthetic unit tests already run)?
4. Whether the model is predicting only one class (a classic symptom
   of an undertrained token classifier collapsing to the majority
   class, "O").
5. Whether the evaluation pipeline itself is functioning correctly
   (feed it a KNOWN-correct prediction and confirm it scores as
   correct).

Runs on a SMALL subset (default 20 train / 10 val documents) so this
diagnostic itself is fast -- we don't need all 529 documents to see
whether the pipeline mechanics are sound; a small, fast, real check is
what's needed before deciding whether to retrain at full scale.

Usage (from repo root, with venv active):
    python ml/diagnose_layoutlm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from src.extraction.evaluation import score_extraction
from src.extraction.layoutlm_labeling import ID2LABEL, LABEL2ID, LABEL_LIST
from src.extraction.train_layoutlm import (
    MAX_LENGTH,
    MODEL_CHECKPOINT,
    _build_torch_dataset,
    _prepare_document_examples,
)
from src.ocr.tesseract_engine import TesseractEngine
from src.utils.logging_utils import configure_logging, get_logger

SMALL_TRAIN_SIZE = 20
SMALL_VAL_SIZE = 10
RANDOM_SEED = 42


def check_5_evaluation_pipeline_sanity():
    """
    Check 5 (run first, needs no model/training at all): feed the
    evaluation pipeline a KNOWN-correct prediction and confirm it
    scores as correct. If this fails, nothing downstream can be
    trusted regardless of model quality.
    """
    print("\n" + "=" * 70)
    print("CHECK 5: Evaluation pipeline sanity (no model needed)")
    print("=" * 70)
    predicted = {"vendor": "Starbucks Coffee", "date": "14/03/2015",
                 "address": "123 Jalan Sagu", "total": "4.95"}
    ground_truth = {"vendor": "STARBUCKS COFFEE", "date": "14/03/2015",
                     "address": "123 JALAN SAGU", "total": "RM 4.95"}
    scores = score_extraction(predicted, ground_truth)
    print("Known-correct prediction scores:", scores)
    all_correct = all(v is True for v in scores.values())
    print("All fields scored correct?", all_correct)
    if not all_correct:
        print("  *** EVALUATION PIPELINE BUG SUSPECTED -- a known-correct")
        print("  *** prediction did not score as correct. Investigate")
        print("  *** normalize_field_value/score_extraction before anything else.")
    else:
        print("  Evaluation pipeline confirmed working correctly on a known case.")
    return all_correct


def check_2_and_3_label_alignment(examples: list[dict]):
    """
    Checks 2 and 3 combined: for a few real training examples, print
    the words alongside their assigned BIO labels, so we can visually
    confirm (a) labels line up with the RIGHT tokens, and (b) at least
    some non-O labels exist at all (if every example is 100% "O",
    that's a real problem worth seeing directly, not inferring).
    """
    print("\n" + "=" * 70)
    print("CHECKS 2 & 3: Label alignment (real training examples)")
    print("=" * 70)
    total_non_o = 0
    total_tokens = 0
    for i, ex in enumerate(examples[:5]):
        print(f"\n--- Example {i} ({ex['image_path']}) ---")
        non_o_in_doc = sum(1 for l in ex["labels"] if l != "O")
        total_non_o += non_o_in_doc
        total_tokens += len(ex["labels"])
        print(f"  {non_o_in_doc}/{len(ex['labels'])} tokens have a non-O label")
        for word, label in zip(ex["words"], ex["labels"]):
            if label != "O":
                print(f"    {word!r:20s} -> {label}")
    print(f"\nAcross first 5 examples: {total_non_o}/{total_tokens} tokens "
          f"non-O ({total_non_o/max(total_tokens,1):.1%})")
    if total_non_o == 0:
        print("  *** ZERO non-O labels found in the first 5 examples --")
        print("  *** either BIO labeling is broken, or these specific")
        print("  *** examples genuinely had no field matches. Check more.")


def check_4_prediction_class_distribution(pred_ids_flat: list[int]):
    """
    Check 4: is the model predicting only one class (collapsed to
    majority-class "O")? Reports the real distribution of predicted
    label IDs across all evaluated tokens.
    """
    print("\n" + "=" * 70)
    print("CHECK 4: Prediction class distribution")
    print("=" * 70)
    from collections import Counter
    counts = Counter(pred_ids_flat)
    total = len(pred_ids_flat)
    for label_id, count in sorted(counts.items(), key=lambda x: -x[1]):
        label_name = ID2LABEL.get(label_id, f"UNKNOWN({label_id})")
        print(f"  {label_name:15s} {count:6d}  ({count/total:.2%})")
    o_fraction = counts.get(LABEL2ID["O"], 0) / total
    print(f"\n'O' fraction: {o_fraction:.2%}")
    if o_fraction > 0.99:
        print("  *** Model is predicting almost EXCLUSIVELY 'O' --")
        print("  *** consistent with an undertrained classifier that has")
        print("  *** collapsed to the majority class after only 1 epoch.")
    return counts


def check_1_sample_predictions(model, tokenizer, examples: list[dict], device):
    """
    Check 1: for a few real test examples, print RAW token-level
    predictions (before field-value reconstruction) alongside the
    real ground truth, so we can see exactly what the model outputs.
    """
    import torch

    print("\n" + "=" * 70)
    print("CHECK 1: Sample raw predictions vs ground truth")
    print("=" * 70)

    model.eval()
    all_pred_ids_flat: list[int] = []

    with torch.no_grad():
        for i, ex in enumerate(examples[:5]):
            words = ex["words"]
            boxes = ex["boxes"]
            encoding = tokenizer(
                words, boxes=boxes, is_split_into_words=True, truncation=True,
                padding="max_length", max_length=MAX_LENGTH, return_tensors="pt",
            )
            word_ids = encoding.word_ids(batch_index=0)
            encoding_on_device = {k: v.to(device) for k, v in encoding.items()}
            outputs = model(**encoding_on_device)
            pred_ids = torch.argmax(outputs.logits, dim=2).squeeze(0).cpu().numpy()

            print(f"\n--- Test example {i} ({ex['image_path']}) ---")
            print(f"  Ground truth: {ex['ground_truth']}")
            seen = set()
            non_o_preds = []
            for token_idx, word_id in enumerate(word_ids):
                if word_id is None or word_id in seen:
                    continue
                seen.add(word_id)
                pid = int(pred_ids[token_idx])
                all_pred_ids_flat.append(pid)
                label = ID2LABEL.get(pid, "O")
                if label != "O":
                    non_o_preds.append((words[word_id], label))
            if non_o_preds:
                print(f"  Predicted non-O tokens: {non_o_preds}")
            else:
                print("  Predicted non-O tokens: NONE (predicted all 'O')")

    return all_pred_ids_flat


def main() -> None:
    configure_logging()
    logger = get_logger(__name__)

    import torch
    from transformers import LayoutLMForTokenClassification, LayoutLMTokenizerFast

    torch.manual_seed(RANDOM_SEED)

    eval_ok = check_5_evaluation_pipeline_sanity()

    train_manifest_path = Path("ml/data/sroie_manifest_train.csv")
    test_manifest_path = Path("ml/data/sroie_manifest_test.csv")
    full_train = pd.read_csv(train_manifest_path, keep_default_na=False)
    test_manifest = pd.read_csv(test_manifest_path, keep_default_na=False)

    shuffled = full_train.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    small_train = shuffled.iloc[:SMALL_TRAIN_SIZE].reset_index(drop=True)
    small_val = shuffled.iloc[SMALL_TRAIN_SIZE:SMALL_TRAIN_SIZE + SMALL_VAL_SIZE].reset_index(drop=True)
    small_test = test_manifest.iloc[:10].reset_index(drop=True)

    logger.info(
        "Diagnostic run: train=%d val=%d test=%d (small subset for speed)",
        len(small_train), len(small_val), len(small_test),
    )

    engine = TesseractEngine()
    logger.info("Preparing small training set (OCR + BIO labeling)...")
    train_examples = _prepare_document_examples(small_train, engine)

    check_2_and_3_label_alignment(train_examples)

    logger.info("Loading model...")
    tokenizer = LayoutLMTokenizerFast.from_pretrained(MODEL_CHECKPOINT)
    model = LayoutLMForTokenClassification.from_pretrained(
        MODEL_CHECKPOINT, num_labels=len(LABEL_LIST), id2label=ID2LABEL, label2id=LABEL2ID
    )
    device = torch.device("cpu")
    model = model.to(device)

    print("\n" + "=" * 70)
    print("PRE-TRAINING CHECK: predictions from a FRESH (untrained) model")
    print("=" * 70)
    print("(Expected: mostly/all 'O', since classifier.weight/bias are")
    print(" randomly initialized -- this is the baseline we're comparing")
    print(" post-training predictions against, not itself a bug.)")
    test_examples = _prepare_document_examples(small_test, engine)
    fresh_pred_ids = check_1_sample_predictions(model, tokenizer, test_examples, device)
    check_4_prediction_class_distribution(fresh_pred_ids)

    # Now actually train for 1 epoch on the SMALL set (fast) and
    # re-check -- this directly answers "is the model learning
    # anything at all, or is something structurally broken."
    print("\n" + "=" * 70)
    print("Training 1 epoch on the SMALL subset for a fast diagnostic...")
    print("=" * 70)
    val_examples = _prepare_document_examples(small_val, engine)
    train_dataset = _build_torch_dataset(train_examples, tokenizer)
    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    model.train()
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()
        outputs = model(**batch)
        outputs.loss.backward()
        optimizer.step()

    print("\n" + "=" * 70)
    print("POST-TRAINING CHECK: predictions after 1 epoch on the small subset")
    print("=" * 70)
    post_pred_ids = check_1_sample_predictions(model, tokenizer, test_examples, device)
    check_4_prediction_class_distribution(post_pred_ids)

    print("\n" + "=" * 70)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 70)
    print(f"Check 5 (evaluation pipeline): {'PASS' if eval_ok else 'FAIL -- investigate first'}")
    print("Check 2/3 (label alignment): see output above -- did real")
    print("  training examples show non-O labels with correct word alignment?")
    print("Check 1/4 (fresh vs post-training predictions): see output above --")
    print("  did the 'O' fraction change at all after training on the small set?")
    print("If fresh and post-training predictions look nearly IDENTICAL (both")
    print("~100% 'O'), that's real evidence the model isn't learning even on a")
    print("tiny set within 1 epoch -- points to needing more training, not a bug.")
    print("If post-training shows SOME non-O predictions but they're wrong,")
    print("that's consistent with genuine undertraining (Candidate A).")
    print("If checks 2/3 show broken label alignment, that IS a real bug to fix")
    print("before any amount of additional training would help.")


if __name__ == "__main__":
    main()
