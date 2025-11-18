from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence

import faiss
import torch
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession
from torch import nn
from torch.utils.data import DataLoader

from ..config import TwoTowerTrainingConfig
from .data import EncodedTrainingData, InteractionDataset, prepare_training_data
from .model import TwoTowerModel


def _build_spark_session(app_name: str = "two-tower-trainer") -> SparkSession:
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def _resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_dataloader(
    dataset: InteractionDataset, batch_size: int
) -> DataLoader[InteractionDataset]:
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)


def _train_epoch(
    model: TwoTowerModel,
    dataloader: DataLoader[InteractionDataset],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    for batch in dataloader:
        users, items, labels = batch
        users = users.to(device=device, dtype=torch.long)
        items = items.to(device=device, dtype=torch.long)
        labels = labels.to(device=device, dtype=torch.float32)

        optimizer.zero_grad()
        logits = model(users, items)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * len(labels)
    return running_loss / len(dataloader.dataset)


def _train_model(
    config: TwoTowerTrainingConfig, encoded_data: EncodedTrainingData, device: torch.device
) -> tuple[TwoTowerModel, List[float]]:
    model = TwoTowerModel(
        num_users=len(encoded_data.user_ids),
        num_items=len(encoded_data.item_ids),
        embedding_dim=config.model.embedding_dim,
        hidden_dims=config.model.hidden_dims,
        dropout=config.model.dropout,
    ).to(device)

    dataloader = _build_dataloader(encoded_data.dataset, config.training.batch_size)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.lr,
        weight_decay=config.training.weight_decay,
    )

    history = []
    for epoch in range(config.training.num_epochs):
        epoch_loss = _train_epoch(model, dataloader, criterion, optimizer, device)
        history.append(epoch_loss)
        print(f"[TwoTower] epoch={epoch+1} loss={epoch_loss:.4f}")

    return model, history


def _export_artifacts(
    config: TwoTowerTrainingConfig,
    model: TwoTowerModel,
    encoded_data: EncodedTrainingData,
    device: torch.device,
) -> None:
    config.output.model_dir.mkdir(parents=True, exist_ok=True)
    config.output.faiss_index.parent.mkdir(parents=True, exist_ok=True)

    model_path = config.output.model_dir / "two_tower.pt"
    torch.save(model.state_dict(), model_path)

    with torch.no_grad():
        item_indices = torch.arange(len(encoded_data.item_ids), device=device)
        item_embeddings = model.encode_items(item_indices).cpu().numpy().astype("float32")

    index = faiss.IndexFlatIP(item_embeddings.shape[1])
    index.add(item_embeddings)
    faiss.write_index(index, str(config.output.faiss_index))

    metadata = {
        "model_path": str(model_path),
        "faiss_index": str(config.output.faiss_index),
        "embedding_dim": item_embeddings.shape[1],
        "hidden_dims": list(config.model.hidden_dims),
        "dropout": config.model.dropout,
        "user_ids": encoded_data.user_ids,
        "item_ids": encoded_data.item_ids,
    }
    config.output.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output.metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def run_pipeline(config: TwoTowerTrainingConfig) -> Dict[str, Sequence[float]]:
    _set_seed(config.training.seed)
    device = _resolve_device(config.training.device)
    spark = _build_spark_session()

    try:
        encoded_data = prepare_training_data(
            spark,
            clickstream_path=str(config.data.clickstream_delta),
            catalog_path=str(config.data.catalog_delta),
            negative_samples=config.training.negative_samples,
            seed=config.training.seed,
        )

        model, history = _train_model(config, encoded_data, device)
        _export_artifacts(config, model, encoded_data, device)
        return {"loss_history": history}
    finally:
        spark.stop()

