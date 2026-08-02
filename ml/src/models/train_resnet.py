"""
ResNet-18 deep learning classifier (03_ARCHITECTURE.md, Layer 4 --
deep learning path, Sprint 3, Experiment 4).

Design decisions (all stated explicitly, per Koushik's instruction to
document sizing/hardware/time trade-offs):

- CPU-only training. Koushik's machine has Intel Arc integrated
  graphics, no NVIDIA GPU (confirmed via `nvidia-smi` not found).
  PyTorch's mainstream CUDA acceleration doesn't apply; Intel Arc's
  own PyTorch extension (intel-extension-for-pytorch) is a real but
  fragile additional dependency chain, and this project has already
  hit real fragility with PaddleOCR's dependency chain -- not worth
  the same risk here. Training targets CPU explicitly.

- Frozen-backbone fine-tuning by default (only the final classification
  layer is trained; the pretrained ResNet-18 backbone stays frozen).
  This is dramatically cheaper on CPU than full fine-tuning and a
  legitimate, standard transfer-learning strategy for limited compute
  -- not a corner-cut. Full fine-tuning (unfreeze_backbone=True) is
  supported for later use if CPU time permits or hardware changes.

- Reduced input resolution (default 160x160, not the typical 224x224)
  -- document classification doesn't need the fine pixel detail
  natural-image tasks do, and this materially reduces CPU compute per
  image. Stated as a real trade-off: some visual detail is lost.

- First-epoch timing is measured and reported BEFORE committing to
  the full training run, so Koushik gets a real, measured time
  estimate rather than a guessed one -- this module cannot reliably
  predict CPU throughput in advance (no GPU-based estimate would be
  honest here), so it measures instead of guessing.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class DLTrainingResult:
    model: "object"  # torch.nn.Module, typed loosely so this module
    # doesn't require torch to be importable just to read type hints
    # elsewhere in the codebase (consistent with the lazy-import
    # pattern used for pytesseract/paddleocr in src/ocr/).
    label_encoder: LabelEncoder
    train_time_seconds: float
    inference_time_ms_per_sample: float
    metrics: dict[str, float]
    confusion_matrix: np.ndarray
    class_labels: list[str]
    epochs_completed: int
    estimated_total_time_seconds: float


def _build_model(num_classes: int, unfreeze_backbone: bool):
    """
    Load a pretrained ResNet-18 and replace its final layer for
    num_classes outputs. Backbone frozen by default (see module
    docstring for why).
    """
    import torch
    import torchvision.models as models

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    if not unfreeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the final fully-connected layer -- this new layer's
    # parameters are trainable regardless of unfreeze_backbone, since
    # it's randomly initialized and MUST be trained for the new task.
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, num_classes)

    return model


def _build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    label_encoder: LabelEncoder,
    image_size: int,
    batch_size: int,
):
    """
    Build PyTorch DataLoaders from image_path/label DataFrames.
    Images are grayscale document scans; ResNet-18 expects 3-channel
    input, so grayscale is replicated to 3 channels rather than
    retraining the first conv layer for 1 channel -- keeps the
    pretrained weights directly usable without surgery.
    """
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    # ImageNet normalization stats -- required since we're using
    # ImageNet-pretrained weights; the model expects input normalized
    # the same way its pretraining data was.
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            normalize,
        ]
    )

    class DocumentImageDataset(Dataset):
        def __init__(self, df: pd.DataFrame, labels: np.ndarray):
            self.paths = df["image_path"].tolist()
            self.labels = labels

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            img = Image.open(self.paths[idx]).convert("L")
            img = transform(img)
            return img, self.labels[idx]

    y_train = label_encoder.transform(train_df["label"])
    y_val = label_encoder.transform(val_df["label"])

    train_dataset = DocumentImageDataset(train_df, y_train)
    val_dataset = DocumentImageDataset(val_df, y_val)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    return train_loader, val_loader


def train_resnet18_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    random_seed: int,
    image_size: int = 160,
    batch_size: int = 16,
    max_epochs: int = 5,
    learning_rate: float = 1e-3,
    unfreeze_backbone: bool = False,
    time_budget_seconds: float | None = None,
) -> DLTrainingResult:
    """
    Fine-tune a pretrained ResNet-18 on document images.

    Args:
        train_df: must contain image_path, label columns.
        val_df: same schema, held-out validation set.
        random_seed: for reproducibility.
        image_size: input resolution (square). Default 160, not the
            typical 224 -- see module docstring.
        batch_size: default 16, conservative for CPU memory.
        max_epochs: upper bound on training epochs.
        learning_rate: for the Adam optimizer.
        unfreeze_backbone: if False (default), only the final
            classification layer trains -- see module docstring.
        time_budget_seconds: if set, training stops after the first
            epoch if the measured per-epoch time would make
            max_epochs exceed this budget, logging a clear warning
            rather than silently running for hours. None means no
            budget check -- runs all max_epochs regardless of time.

    Returns:
        DLTrainingResult with the fitted model, timing, and full
        metric suite (accuracy, precision, recall, F1, ROC-AUC,
        confusion matrix) per 04_RULES.md ML Standards.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(random_seed)

    label_encoder = LabelEncoder()
    label_encoder.fit(train_df["label"])
    class_labels = list(label_encoder.classes_)
    num_classes = len(class_labels)

    logger.info(
        "Building ResNet-18 (unfreeze_backbone=%s, image_size=%d, "
        "batch_size=%d) for %d classes...",
        unfreeze_backbone,
        image_size,
        batch_size,
        num_classes,
    )
    model = _build_model(num_classes, unfreeze_backbone)
    device = torch.device("cpu")
    model = model.to(device)

    train_loader, val_loader = _build_dataloaders(
        train_df, val_df, label_encoder, image_size, batch_size
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    logger.info(
        "Training %d trainable parameters (of %d total) on CPU. "
        "Measuring first-epoch time before committing to the full run...",
        sum(p.numel() for p in trainable_params),
        sum(p.numel() for p in model.parameters()),
    )

    train_start = time.time()
    epochs_completed = 0
    first_epoch_time = None
    estimated_total_time = 0.0

    for epoch in range(max_epochs):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            if batch_idx == 4:  # after 5 batches, give an early signal
                elapsed = time.time() - epoch_start
                per_batch = elapsed / 5
                projected_epoch = per_batch * len(train_loader)
                logger.info(
                    "  First 5 batches took %.1fs (%.2fs/batch). "
                    "Projected epoch time: ~%.1f min. Projected total "
                    "for %d epochs: ~%.1f min.",
                    elapsed,
                    per_batch,
                    projected_epoch / 60,
                    max_epochs,
                    (projected_epoch * max_epochs) / 60,
                )

        epoch_time = time.time() - epoch_start
        epochs_completed += 1
        avg_loss = running_loss / len(train_loader)
        logger.info(
            "Epoch %d/%d complete in %.1fs. Avg loss: %.4f",
            epoch + 1,
            max_epochs,
            epoch_time,
            avg_loss,
        )

        if epoch == 0:
            first_epoch_time = epoch_time
            estimated_total_time = first_epoch_time * max_epochs
            logger.info(
                "First epoch measured at %.1fs. Estimated total for "
                "%d epochs: %.1f min.",
                first_epoch_time,
                max_epochs,
                estimated_total_time / 60,
            )
            if time_budget_seconds is not None and estimated_total_time > time_budget_seconds:
                logger.warning(
                    "Estimated total time (%.1f min) exceeds the "
                    "configured time budget (%.1f min). Stopping "
                    "after this epoch rather than silently running "
                    "over budget -- re-run with a smaller sample, "
                    "fewer epochs, or a larger time_budget_seconds "
                    "if you want to continue.",
                    estimated_total_time / 60,
                    time_budget_seconds / 60,
                )
                break

    train_time = time.time() - train_start

    # Evaluation
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    inference_start = time.time()
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    inference_time = time.time() - inference_start
    inference_ms_per_sample = (inference_time / len(val_loader.dataset)) * 1000

    y_val = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_probs = np.array(all_probs)

    metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "precision_macro": float(
            precision_score(y_val, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_val, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
        "train_time_seconds": train_time,
        "inference_ms_per_sample": inference_ms_per_sample,
    }

    # ROC-AUC (macro, one-vs-rest) -- only meaningful if all classes
    # appear in y_val; guard against a degenerate small-sample edge
    # case rather than letting sklearn raise an unclear error.
    try:
        metrics["roc_auc_macro"] = float(
            roc_auc_score(y_val, y_probs, multi_class="ovr", average="macro")
        )
    except ValueError as e:
        logger.warning("ROC-AUC could not be computed: %s", e)
        metrics["roc_auc_macro"] = None

    cm = confusion_matrix(y_val, y_pred)

    logger.info(
        "Training complete: %d epochs, %.1fs total. Metrics: %s",
        epochs_completed,
        train_time,
        metrics,
    )

    return DLTrainingResult(
        model=model,
        label_encoder=label_encoder,
        train_time_seconds=train_time,
        inference_time_ms_per_sample=inference_ms_per_sample,
        metrics=metrics,
        confusion_matrix=cm,
        class_labels=class_labels,
        epochs_completed=epochs_completed,
        estimated_total_time_seconds=estimated_total_time,
    )


def log_dl_to_mlflow(
    result: DLTrainingResult,
    hyperparameters: dict,
    dataset_config: dict,
    tracking_uri: str,
    experiment_name: str,
    image_size: int,
) -> str:
    """
    Log a deep learning training run to MLflow. Separate from
    log_to_mlflow (train_baseline.py) since it logs a PyTorch model
    (mlflow.pytorch.log_model), not an XGBoost one.

    Args:
        image_size: the square input resolution the model expects
            (must match what train_resnet18_classifier used). Needed
            to build a correctly-shaped example input tensor -- see
            note below on why this is now required.
    """
    import mlflow
    import mlflow.pytorch
    import numpy as np

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run() as run:
        mlflow.log_params(hyperparameters)
        mlflow.log_params(
            {
                "samples_per_class": dataset_config.get("samples_per_class"),
                "num_classes": len(dataset_config.get("classes", [])),
                "epochs_completed": result.epochs_completed,
            }
        )
        mlflow.log_metrics(
            {k: v for k, v in result.metrics.items() if v is not None}
        )

        cm_df = pd.DataFrame(
            result.confusion_matrix,
            index=result.class_labels,
            columns=result.class_labels,
        )
        cm_path = Path("ml/experiments") / f"dl_confusion_matrix_{run.info.run_id}.csv"
        cm_path.parent.mkdir(parents=True, exist_ok=True)
        cm_df.to_csv(cm_path)
        mlflow.log_artifact(str(cm_path))

        # NOTE: the resolved mlflow version defaults PyTorch model
        # logging to the 'pt2' traced-graph serialization format,
        # which requires a real example input to trace model.forward
        # -- omitting it raises MlflowException (found during Sprint 3
        # real-machine verification). Build a single-image batch
        # (1, 3, image_size, image_size) matching exactly what the
        # model was trained on: 3 channels (grayscale replicated,
        # per _build_dataloaders), same square resolution.
        example_input = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
        mlflow.pytorch.log_model(
            result.model, name="model", input_example=example_input
        )

        logger.info(
            "Logged run %s to MLflow experiment '%s'", run.info.run_id, experiment_name
        )
        return run.info.run_id
