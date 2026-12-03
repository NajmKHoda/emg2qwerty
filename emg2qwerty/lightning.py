# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import (
    LSTMEncoder,
    MultiBandRotationInvariantMLP,
    RoPETransformerEncoder,
    SpectrogramNorm,
    TDSConvEncoder,
    TrimTime,
)
from emg2qwerty.transforms import Transform


class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.train_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=True,
                )
                for hdf5_path in self.train_sessions
            ]
        )
        self.val_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.val_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    # Feed the entire session at once without windowing/padding
                    # at test time for more realism
                    window_length=None,
                    padding=(0, 0),
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )


class CTCModule(pl.LightningModule):
    """Base `pl.LightningModule` holding the architecture-agnostic parts of
    CTC training: loss, decoding, metrics, logging and optimizer setup.

    Subclasses take their architecture's own arguments plus ``optimizer``,
    ``lr_scheduler`` and ``decoder``, pass the latter three to
    ``super().__init__()``, and assign ``self.model``. The model must map
    inputs of shape (T_in, N, ...) to log-probabilities of shape
    (T_out, N, num_classes). ``_step`` assumes no temporal striding, i.e.
    each item's output length is its input length minus (T_in - T_out).

    ``save_hyperparameters()`` is called here and also records the
    subclass's ``__init__`` arguments, so subclasses must not call it.

    Args:
        optimizer (DictConfig): Optimizer config, instantiated in
            ``configure_optimizers``.
        lr_scheduler (DictConfig): LR scheduler config, instantiated in
            ``configure_optimizers``.
        decoder (DictConfig): CTC decoder config.
    """

    model: nn.Module

    def __init__(
        self,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        emissions = self.forward(inputs)

        # Shrink input lengths by an amount equivalent to the conv encoder's
        # temporal receptive field to compute output activation lengths for CTCLoss.
        # NOTE: This assumes the encoder doesn't perform any temporal downsampling
        # such as by striding.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


class TDSConvCTCModule(CTCModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__(
            optimizer=optimizer, lr_scheduler=lr_scheduler, decoder=decoder
        )

        num_features = self.NUM_BANDS * mlp_features[-1]

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            TDSConvEncoder(
                num_features=num_features,
                block_channels=block_channels,
                kernel_width=kernel_width,
            ),
            # (T, N, num_classes)
            nn.Linear(num_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )


class LSTMCTCModule(CTCModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        lstm_layers: int,
        lstm_hidden_features: int,
        bidirectional_lstm: bool,
        left_padding: int,
        hop_length: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__(
            optimizer=optimizer, lr_scheduler=lr_scheduler, decoder=decoder
        )

        num_features = self.NUM_BANDS * mlp_features[-1]
        lstm_out_features = lstm_hidden_features
        if bidirectional_lstm:
            lstm_out_features *= 2

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),

            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            # (T, N, lstm_out_features)
            LSTMEncoder(
                num_features=num_features,
                hidden_features=lstm_hidden_features,
                bidirectional=bidirectional_lstm,
                num_layers=lstm_layers
            ),

            # (T, N, lstm_hidden_features)
            nn.Linear(
                in_features=lstm_out_features,
                out_features=charset().num_classes
            ),
            nn.LogSoftmax(dim=-1),

            # Avoid emitting contextual time steps
            TrimTime(left_padding // hop_length, 0),
        )


class TDSLSTMCTCModule(CTCModule):
    """`TDSConvEncoder` for local feature extraction followed by an
    `LSTMEncoder` for longer-range sequence modelling.

    The TDS encoder is causal and unpadded, so it already drops its
    ``receptive_field[0]`` leading steps; only the remainder of the left
    contextual padding, if any, is trimmed from the output.
    """

    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        lstm_layers: int,
        lstm_hidden_features: int,
        bidirectional_lstm: bool,
        left_padding: int,
        hop_length: int,
        dropout: float,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__(
            optimizer=optimizer, lr_scheduler=lr_scheduler, decoder=decoder
        )

        num_features = self.NUM_BANDS * mlp_features[-1]
        lstm_out_features = lstm_hidden_features
        if bidirectional_lstm:
            lstm_out_features *= 2

        tds_encoder = TDSConvEncoder(
            num_features=num_features,
            block_channels=block_channels,
            kernel_width=kernel_width,
        )
        # Padding steps not already consumed by the TDS receptive field
        trim = max(0, left_padding // hop_length - tds_encoder.receptive_field[0])

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            # (T - tds_past, N, num_features)
            tds_encoder,
            # (T - tds_past, N, lstm_out_features)
            LSTMEncoder(
                num_features=num_features,
                hidden_features=lstm_hidden_features,
                bidirectional=bidirectional_lstm,
                num_layers=lstm_layers,
                dropout=dropout
            ),
            # (T - tds_past, N, num_classes)
            nn.Linear(
                in_features=lstm_out_features, out_features=charset().num_classes
            ),
            nn.LogSoftmax(dim=-1),
            # (T - tds_past - trim, N, num_classes): drops steps still covering
            # the window's left contextual padding.
            TrimTime(trim, 0),
        )


class TransformerCTCModule(CTCModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        d_model: int,
        hidden_ff_features: int,
        num_heads: int,
        num_layers: int,
        attention_window: Sequence[int],
        window_size: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__(
            optimizer=optimizer, lr_scheduler=lr_scheduler, decoder=decoder
        )

        num_features = self.NUM_BANDS * mlp_features[-1]

        encoder = RoPETransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            dim_feedforward=hidden_ff_features,
            num_layers=num_layers,
            attention_window=attention_window,
            window_size=window_size,
        )

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            # (T, N, d_model)
            nn.Linear(in_features=num_features, out_features=d_model),
            # (T, N, d_model)
            encoder,
            # (T, N, num_classes)
            nn.Linear(in_features=d_model, out_features=charset().num_classes),
            nn.LogSoftmax(dim=-1),
            # (T - past - future, N, num_classes): drops steps lacking full
            # context. Last, so existing checkpoints' state_dict keys still match.
            TrimTime(*encoder.receptive_field),
        )


class ConformerCTCModule(CTCModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        d_model: int,
        hidden_ff_features: int,
        num_heads: int,
        num_layers: int,
        attention_window: Sequence[int],
        conv_window: Sequence[int],
        window_size: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__(
            optimizer=optimizer, lr_scheduler=lr_scheduler, decoder=decoder
        )

        num_features = self.NUM_BANDS * mlp_features[-1]

        encoder = RoPETransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            dim_feedforward=hidden_ff_features,
            num_layers=num_layers,
            attention_window=attention_window,
            window_size=window_size,
            conv_window=conv_window,
        )

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            # (T, N, d_model)
            nn.Linear(in_features=num_features, out_features=d_model),
            # (T, N, d_model)
            encoder,
            # (T, N, num_classes)
            nn.Linear(in_features=d_model, out_features=charset().num_classes),
            nn.LogSoftmax(dim=-1),
            # (T - past - future, N, num_classes): drops steps lacking full
            # context. Last, so existing checkpoints' state_dict keys still match.
            TrimTime(*encoder.receptive_field),
        )
