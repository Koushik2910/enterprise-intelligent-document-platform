"""
LayoutLM fine-tuning for field extraction (03_ARCHITECTURE.md, Sprint
4, Experiment 6) -- the layout-aware model compared against the
rule-based baseline (Experiment 5), per Koushik's explicit
requirement: same 4 fields, same train/test split, same labeling
scheme conceptually (both produce vendor/date/address/total values),
same evaluation metrics, with ONLY the extraction approach varying.

Model: microsoft/layoutlm-base-uncased (LayoutLM v1), fine-tuned via
LayoutLMForTokenClassification. Chosen over LayoutLMv2/v3 given this
project's established CPU-only constraint (Sprint 3, Design Decision
#15) -- v2/v3 add a visual encoder that is meaningfully heavier to
fine-tune, and this project already made a deliberate, evidenced
choice to favor lighter models under CPU constraints (frozen ResNet-18
backbone). LayoutLM v1 is also the only MIT-licensed model in the
family (v2/v3 are more restrictively licensed), which matters for a
portfolio project.

Uses the SAME evaluation module (src/extraction/evaluation.py) as the
rule-based baseline -- this is what actually guarantees an
apples-to-apples comparison, not just using the same field names.
Token-level BIO predictions are converted back to whole-field string
values (via span reconstruction) before scoring, so both experiments
are compared on the same "did we get the field value right" basis,
not on a token-level metric the rule-based approach was never designed
to be measured against.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from src.extraction.evaluation import score_extraction, summarize_field_accuracy
from src.extraction.layoutlm_labeling import (
    ID2LABEL,
    LABEL2ID,
    LABEL_LIST,
    TARGET_FIELDS,
    build_bio_labels,
    normalize_bbox_for_layoutlm,
)
from src.ocr.tesseract_engine import TesseractEngine
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

MODEL_CHECKPOINT = "microsoft/layoutlm-base-uncased"

# Evidence-based max sequence length (Sprint 4, 2026-08-02). Measured
# via ml/measure_layoutlm_token_lengths.py across all 626 real SROIE
# training receipts (tokenized WITHOUT truncation to see true length):
#   min=15  mean=70.6  median=63.0  p90=118.2  p95=137.0  max=253
# Chosen as the true observed maximum (253) + an 8-token safety margin,
# rounded up to a multiple of 8 (264) -- zero truncation risk, since a
# truncated field value would directly corrupt BIO-labeling correctness
# (the same class of problem as the punctuation-inclusion bug fixed
# earlier this sprint), which is a worse trade-off than a modest amount
# of extra padding on the few longest documents. The alternative
# (covering only the 95th percentile, ~152 tokens) was considered and
# rejected: 253 vs. a 137 p95 is a real but not extreme skew (~1.8x),
# not enough of an outlier to justify accepting truncation risk on the
# longest ~5% of real receipts. Replaces the original placeholder value
# of 512, which was never measured against real data -- attention cost
# scales roughly quadratically with sequence length, so this alone is
# expected to reduce training compute by roughly (264/512)^2 ~= 0.27x,
# a real, measured fix for Experiment 6's slow first-epoch time
# (1081s/epoch), not just "train for longer." Full measurement and
# reasoning logged in 02_EXPERIMENTS.md.
MAX_LENGTH = 264


@dataclass
class LayoutLMTrainingResult:
    model: "object"  # torch.nn.Module, typed loosely (lazy-import
    # pattern, consistent with train_resnet.py) so this module is
    # importable without torch/transformers installed just to read
    # type hints elsewhere.
    tokenizer: "object"
    train_time_seconds: float
    inference_time_ms_per_document: float
    token_level_metrics: dict[str, float]  # precision/recall/f1 on
    # raw BIO token predictions, per 04_RULES.md ML Standards
    field_level_metrics: dict[str, dict]  # from evaluation.py's
    # summarize_field_accuracy -- the metric directly comparable to
    # Experiment 5's rule-based results
    best_epoch: int
    epochs_completed: int


def _prepare_document_examples(
    manifest: pd.DataFrame, engine: TesseractEngine
) -> list[dict]:
    """
    Run OCR + BIO labeling for every document in a manifest, producing
    the raw (words, boxes, labels, image_size) examples LayoutLM
    training/eval needs. Shared by both the train and eval paths so
    OCR is never run twice for the same image.
    """
    from PIL import Image

    examples = []
    match_failures = {field: 0 for field in TARGET_FIELDS}
    total_docs = 0

    for _, row in manifest.iterrows():
        ocr_result = engine.run(row["image_path"])
        if not ocr_result.succeeded or not ocr_result.words:
            logger.warning(
                "OCR failed or found no words for %s, skipping document.",
                row["image_path"],
            )
            continue

        ground_truth = {
            "vendor": row["vendor"],
            "date": row["date"],
            "address": row["address"],
            "total": row["total"],
        }
        labeling = build_bio_labels(ocr_result, ground_truth)
        total_docs += 1
        for field, matched in labeling.fields_matched.items():
            if ground_truth.get(field, "") and not matched:
                match_failures[field] += 1

        with Image.open(row["image_path"]) as img:
            width, height = img.size

        normalized_boxes = [
            normalize_bbox_for_layoutlm(box, width, height) for box in labeling.boxes
        ]

        examples.append(
            {
                "image_path": row["image_path"],
                "words": labeling.words,
                "boxes": normalized_boxes,
                "labels": labeling.labels,
                "ground_truth": ground_truth,
            }
        )

    if total_docs > 0:
        logger.info(
            "BIO labeling match-failure rate (ground truth present but "
            "not found in OCR tokens), out of %d documents: %s",
            total_docs,
            {k: f"{v}/{total_docs}" for k, v in match_failures.items()},
        )

    return examples


def _build_torch_dataset(examples: list[dict], tokenizer, max_length: int = MAX_LENGTH):
    """
    Wrap prepared examples into a torch Dataset, handling LayoutLM's
    subword tokenization correctly: when a single OCR word gets split
    into multiple subword tokens (e.g. "Starbucks" -> "star", "##bucks"),
    only the FIRST subword keeps the original word's label; subsequent
    subwords are labeled -100 (PyTorch's standard "ignore this position
    in the loss" sentinel) so the model isn't penalized for sub-token
    boundaries it has no ground truth for at that granularity. This is
    the standard, documented pattern for token classification with
    subword tokenizers (see Hugging Face's own token classification
    guide), not a project-specific invention.
    """
    import torch
    from torch.utils.data import Dataset

    class LayoutLMDataset(Dataset):
        def __init__(self, examples: list[dict]):
            self.examples = examples

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            ex = self.examples[idx]
            words = ex["words"]
            boxes = ex["boxes"]
            word_labels = [LABEL2ID[label] for label in ex["labels"]]

            encoding = tokenizer(
                words,
                boxes=boxes,
                is_split_into_words=True,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )

            word_ids = encoding.word_ids(batch_index=0)
            labels = []
            previous_word_id = None
            for word_id in word_ids:
                if word_id is None:
                    labels.append(-100)
                elif word_id != previous_word_id:
                    labels.append(word_labels[word_id])
                else:
                    labels.append(-100)
                previous_word_id = word_id

            item = {k: v.squeeze(0) for k, v in encoding.items()}
            item["labels"] = torch.tensor(labels, dtype=torch.long)
            return item

    return LayoutLMDataset(examples)


def _predict_field_values(
    model, tokenizer, examples: list[dict], device
) -> list[dict[str, str | None]]:
    """
    Run inference and reconstruct whole-field string VALUES from
    token-level BIO predictions -- e.g. tokens predicted
    [B-TOTAL, I-TOTAL] -> the reconstructed string "4.95". This
    conversion is what makes the comparison against Experiment 5
    apples-to-apples: both approaches are scored on "did we get the
    field VALUE right," not on a token-level metric the rule-based
    approach was never designed to be measured against.
    """
    import torch

    model.eval()
    predictions = []

    with torch.no_grad():
        for ex in examples:
            words = ex["words"]
            boxes = ex["boxes"]

            encoding = tokenizer(
                words,
                boxes=boxes,
                is_split_into_words=True,
                truncation=True,
                padding="max_length",
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            word_ids = encoding.word_ids(batch_index=0)

            encoding_on_device = {k: v.to(device) for k, v in encoding.items()}
            outputs = model(**encoding_on_device)
            pred_ids = torch.argmax(outputs.logits, dim=2).squeeze(0).cpu().numpy()

            # Reconstruct per-field token spans from B-/I- predictions,
            # taking the FIRST predicted span per field (majority
            # real-world case: one field occurs once per receipt).
            field_tokens: dict[str, list[str]] = {f: [] for f in TARGET_FIELDS}
            current_field: str | None = None
            seen_word_ids: set[int] = set()

            for token_idx, word_id in enumerate(word_ids):
                if word_id is None or word_id in seen_word_ids:
                    continue
                seen_word_ids.add(word_id)
                label = ID2LABEL.get(int(pred_ids[token_idx]), "O")
                if label.startswith("B-"):
                    field = label[2:].lower()
                    if field in field_tokens and not field_tokens[field]:
                        current_field = field
                        field_tokens[field].append(words[word_id])
                    else:
                        current_field = None
                elif label.startswith("I-") and current_field:
                    field = label[2:].lower()
                    if field == current_field:
                        field_tokens[field].append(words[word_id])
                else:
                    current_field = None

            predictions.append(
                {
                    field: " ".join(tokens) if tokens else None
                    for field, tokens in field_tokens.items()
                }
            )

    return predictions


def train_layoutlm_extractor(
    train_manifest: pd.DataFrame,
    val_manifest: pd.DataFrame,
    test_manifest: pd.DataFrame,
    random_seed: int,
    max_epochs: int = 10,
    batch_size: int = 4,
    learning_rate: float = 5e-5,
    time_budget_seconds: float | None = 3600.0,
) -> LayoutLMTrainingResult:
    """
    Fine-tune LayoutLM for field extraction, checkpointing on best
    validation F1, then evaluate on the held-out test set using the
    SAME evaluation module as the rule-based baseline.

    Args:
        train_manifest, val_manifest, test_manifest: DataFrames with
            image_path, vendor, date, address, total columns (SROIE
            manifest schema, see acquire_sroie.py).
        random_seed: for reproducibility.
        max_epochs: upper bound on training epochs.
        batch_size: conservative default for CPU memory, consistent
            with train_resnet.py's approach to this same constraint.
        learning_rate: standard LayoutLM fine-tuning LR per Hugging
            Face's own documented examples.
        time_budget_seconds: stop after the first epoch if projected
            total time would exceed this, same safety pattern as
            train_resnet.py -- CPU-only training risk is identical
            here, not re-litigated, just reapplied.

    Returns:
        LayoutLMTrainingResult with the fitted model, timing, and
        both token-level and field-level metrics.
    """
    import torch
    from transformers import LayoutLMForTokenClassification, LayoutLMTokenizerFast

    torch.manual_seed(random_seed)

    logger.info("Loading %s tokenizer and model...", MODEL_CHECKPOINT)
    tokenizer = LayoutLMTokenizerFast.from_pretrained(MODEL_CHECKPOINT)
    model = LayoutLMForTokenClassification.from_pretrained(
        MODEL_CHECKPOINT, num_labels=len(LABEL_LIST), id2label=ID2LABEL, label2id=LABEL2ID
    )
    device = torch.device("cpu")
    model = model.to(device)

    engine = TesseractEngine()

    logger.info("Preparing training examples (OCR + BIO labeling)...")
    train_examples = _prepare_document_examples(train_manifest, engine)
    logger.info("Preparing validation examples...")
    val_examples = _prepare_document_examples(val_manifest, engine)

    train_dataset = _build_torch_dataset(train_examples, tokenizer)
    val_dataset = _build_torch_dataset(val_examples, tokenizer)

    from torch.utils.data import DataLoader

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    best_val_f1 = -1.0
    best_epoch = -1
    best_state_dict = None
    epochs_completed = 0

    train_start = time.time()

    for epoch in range(max_epochs):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            if batch_idx == 4:
                elapsed = time.time() - epoch_start
                per_batch = elapsed / 5
                projected_epoch = per_batch * len(train_loader)
                logger.info(
                    "  First 5 batches took %.1fs (%.2fs/batch). "
                    "Projected epoch time: ~%.1f min.",
                    elapsed,
                    per_batch,
                    projected_epoch / 60,
                )

        epoch_time = time.time() - epoch_start
        epochs_completed += 1
        avg_loss = running_loss / max(len(train_loader), 1)

        # Validation pass -- token-level metrics used only for
        # checkpoint selection (fast to compute every epoch); the
        # field-level, apples-to-apples metrics are computed once at
        # the end on the TEST set with the best checkpoint restored.
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch_device = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch_device)
                preds = torch.argmax(outputs.logits, dim=2)
                for i in range(preds.shape[0]):
                    for j in range(preds.shape[1]):
                        label = batch["labels"][i][j].item()
                        if label != -100:
                            val_labels.append(label)
                            val_preds.append(preds[i][j].item())

        if val_labels:
            _, _, val_f1, _ = precision_recall_fscore_support(
                val_labels, val_preds, average="macro", zero_division=0
            )
        else:
            val_f1 = 0.0

        logger.info(
            "Epoch %d/%d complete in %.1fs. Avg loss: %.4f. Val token-F1: %.4f",
            epoch + 1,
            max_epochs,
            epoch_time,
            avg_loss,
            val_f1,
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
            logger.info("  New best checkpoint (val token-F1: %.4f)", val_f1)

        if epoch == 0:
            first_epoch_time = epoch_time
            estimated_total = first_epoch_time * max_epochs
            logger.info(
                "First epoch measured at %.1fs. Estimated total for %d "
                "epochs: %.1f min.",
                first_epoch_time,
                max_epochs,
                estimated_total / 60,
            )
            if time_budget_seconds is not None and estimated_total > time_budget_seconds:
                logger.warning(
                    "Estimated total time (%.1f min) exceeds the "
                    "configured time budget (%.1f min). Stopping after "
                    "this epoch.",
                    estimated_total / 60,
                    time_budget_seconds / 60,
                )
                break

    train_time = time.time() - train_start

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        logger.info(
            "Restored best checkpoint from epoch %d (val token-F1: %.4f)",
            best_epoch,
            best_val_f1,
        )

    # Final evaluation on the held-out TEST set (same 361 receipts as
    # Experiment 5), using the SAME evaluation module.
    logger.info("Preparing test examples for final evaluation...")
    test_examples = _prepare_document_examples(test_manifest, engine)

    inference_start = time.time()
    predictions = _predict_field_values(model, tokenizer, test_examples, device)
    inference_time = time.time() - inference_start
    inference_ms_per_doc = (
        (inference_time / len(test_examples)) * 1000 if test_examples else 0.0
    )

    per_document_scores = []
    for pred, ex in zip(predictions, test_examples):
        scores = score_extraction(pred, ex["ground_truth"])
        per_document_scores.append(scores)

    field_level_metrics = summarize_field_accuracy(per_document_scores)

    token_level_metrics = {
        "val_token_f1_macro": best_val_f1,
        "best_epoch": best_epoch,
    }

    logger.info(
        "LayoutLM training complete: %d epochs, best epoch %d, "
        "field-level results: %s",
        epochs_completed,
        best_epoch,
        field_level_metrics,
    )

    return LayoutLMTrainingResult(
        model=model,
        tokenizer=tokenizer,
        train_time_seconds=train_time,
        inference_time_ms_per_document=inference_ms_per_doc,
        token_level_metrics=token_level_metrics,
        field_level_metrics=field_level_metrics,
        best_epoch=best_epoch,
        epochs_completed=epochs_completed,
    )
