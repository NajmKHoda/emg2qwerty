# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from emg2qwerty.charset import charset
from emg2qwerty.lightning import (
    ConformerCTCModule,
    CTCModule,
    TDSConvCTCModule,
    TransformerCTCModule,
)


FREQ = 3
ELECTRODE_CHANNELS = 16

OPTIMIZER = OmegaConf.create({"_target_": "torch.optim.Adam", "lr": 1e-3})
LR_SCHEDULER = OmegaConf.create(
    {
        "scheduler": {
            "_target_": "torch.optim.lr_scheduler.StepLR",
            "step_size": 1,
        },
        "interval": "epoch",
    }
)
DECODER = OmegaConf.create({"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"})


class _FrameLinearCTCModule(CTCModule):
    """Minimal subclass: a per-frame linear layer, so T_out == T_in."""

    def __init__(
        self,
        in_features: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__(
            optimizer=optimizer, lr_scheduler=lr_scheduler, decoder=decoder
        )
        self.model = nn.Sequential(
            nn.Flatten(start_dim=2),
            nn.Linear(in_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )


def _make_batch(input_lengths: list[int], target_lengths: list[int]) -> dict:
    """Builds a padded (T, N, ...) batch like `WindowedEMGDataset.collate`."""
    T, N = max(input_lengths), len(input_lengths)
    inputs = torch.randn(T, N, 2, ELECTRODE_CHANNELS, FREQ)
    targets = torch.zeros(max(target_lengths), N, dtype=torch.long)
    for i, (t_in, t_tgt) in enumerate(zip(input_lengths, target_lengths)):
        inputs[t_in:, i] = 0.0  # zero padding past each item's length
        # Exclude the blank class from targets
        targets[:t_tgt, i] = torch.randint(0, charset().null_class, (t_tgt,))
    return {
        "inputs": inputs,
        "targets": targets,
        "input_lengths": torch.tensor(input_lengths, dtype=torch.int32),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.int32),
    }


def _tds_module() -> TDSConvCTCModule:
    return TDSConvCTCModule(
        in_features=FREQ * ELECTRODE_CHANNELS,
        mlp_features=[8],
        block_channels=[4, 4],
        kernel_width=3,
        optimizer=OPTIMIZER,
        lr_scheduler=LR_SCHEDULER,
        decoder=DECODER,
    )


def test_base_records_subclass_hparams():
    module = _FrameLinearCTCModule(
        in_features=2 * ELECTRODE_CHANNELS * FREQ,
        optimizer=OPTIMIZER,
        lr_scheduler=LR_SCHEDULER,
        decoder=DECODER,
    )
    assert set(module.hparams) == {
        "in_features",
        "optimizer",
        "lr_scheduler",
        "decoder",
    }


@pytest.mark.parametrize("module_fn", ["frame_linear", "tds"])
def test_step_with_variable_lengths(module_fn: str):
    if module_fn == "tds":
        module: CTCModule = _tds_module()
    else:
        module = _FrameLinearCTCModule(
            in_features=2 * ELECTRODE_CHANNELS * FREQ,
            optimizer=OPTIMIZER,
            lr_scheduler=LR_SCHEDULER,
            decoder=DECODER,
        )
    batch = _make_batch(input_lengths=[40, 33], target_lengths=[5, 3])

    loss = module.training_step(batch)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in module.parameters() if p.requires_grad)


def test_tds_output_length():
    module = _tds_module()
    T_in = 40
    emissions = module(torch.randn(T_in, 2, 2, ELECTRODE_CHANNELS, FREQ))
    # Each TDSConv2dBlock shrinks T by (kernel_width - 1)
    assert emissions.shape == (T_in - 2 * 2, 2, charset().num_classes)


def test_tds_rebuilds_from_hparams():
    """Mirrors `load_from_checkpoint`: hparams alone rebuild the module."""
    module = _tds_module()
    rebuilt = TDSConvCTCModule(**module.hparams)
    rebuilt.load_state_dict(module.state_dict(), strict=True)


def _attention_module(kind: str) -> CTCModule:
    """Small causal transformer/conformer: receptive field 2 x (3 + 2) = 10
    past frames for the conformer, 2 x 3 = 6 for the transformer."""
    kwargs = dict(
        in_features=FREQ * ELECTRODE_CHANNELS,
        mlp_features=[8],
        d_model=16,
        hidden_ff_features=32,
        num_heads=2,
        num_layers=2,
        attention_window=[3, 0],
        window_size=7,
        optimizer=OPTIMIZER,
        lr_scheduler=LR_SCHEDULER,
        decoder=DECODER,
    )
    torch.manual_seed(0)
    if kind == "conformer":
        return ConformerCTCModule(conv_window=[2, 0], **kwargs)
    return TransformerCTCModule(**kwargs)


ATTENTION_RECEPTIVE_FIELDS = {"transformer": 6, "conformer": 10}


@pytest.mark.parametrize("kind", ["transformer", "conformer"])
def test_attention_output_drops_receptive_field(kind: str):
    module = _attention_module(kind)
    T_in = 40
    emissions = module(torch.randn(T_in, 2, 2, ELECTRODE_CHANNELS, FREQ))
    past = ATTENTION_RECEPTIVE_FIELDS[kind]
    assert emissions.shape == (T_in - past, 2, charset().num_classes)


@pytest.mark.parametrize("kind", ["transformer", "conformer"])
def test_attention_kept_frames_have_full_context(kind: str):
    """Every kept output frame sees its whole receptive field inside the input,
    so prepending earlier input (as a session's preceding data would be at
    test time) leaves the kept outputs unchanged."""
    module = _attention_module(kind).eval()
    x = torch.randn(30, 2, 2, ELECTRODE_CHANNELS, FREQ)
    extra = torch.randn(9, 2, 2, ELECTRODE_CHANNELS, FREQ)
    with torch.no_grad():
        short = module(x)
        long = module(torch.cat([extra, x]))
    n_extra = len(extra)
    torch.testing.assert_close(long[n_extra:], short, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", ["transformer", "conformer"])
def test_attention_step_with_variable_lengths(kind: str):
    module = _attention_module(kind)
    batch = _make_batch(input_lengths=[40, 33], target_lengths=[5, 3])
    loss = module.training_step(batch)
    assert torch.isfinite(loss)
    loss.backward()


@pytest.mark.parametrize("kind", ["transformer", "conformer"])
def test_attention_rebuilds_from_hparams(kind: str):
    module = _attention_module(kind)
    rebuilt = type(module)(**module.hparams)
    rebuilt.load_state_dict(module.state_dict(), strict=True)


def test_configure_optimizers():
    module = _tds_module()
    out = module.configure_optimizers()
    assert isinstance(out["optimizer"], torch.optim.Adam)
    assert isinstance(out["lr_scheduler"]["scheduler"], torch.optim.lr_scheduler.StepLR)
    assert out["lr_scheduler"]["interval"] == "epoch"
