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
from emg2qwerty.lightning import ConformerCTCModule, CTCModule, TDSConvCTCModule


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


ATTENTION_KINDS = ["transformer", "conformer"]
LEFT_PADDING, HOP_LENGTH = 32, 8
TRIM = LEFT_PADDING // HOP_LENGTH  # Leading output steps dropped


def _attention_module(kind: str, causal: bool = True) -> ConformerCTCModule:
    """Small windowed RoPE transformer (``conv_window=None``) or conformer."""
    torch.manual_seed(0)
    return ConformerCTCModule(
        in_features=FREQ * ELECTRODE_CHANNELS,
        mlp_features=[8],
        d_model=16,
        hidden_ff_features=32,
        num_heads=2,
        num_layers=2,
        causal=causal,
        window_size=7,
        conv_window=[2, 0] if kind == "conformer" else None,
        left_padding=LEFT_PADDING,
        hop_length=HOP_LENGTH,
        optimizer=OPTIMIZER,
        lr_scheduler=LR_SCHEDULER,
        decoder=DECODER,
    )


@pytest.mark.parametrize("kind", ATTENTION_KINDS)
def test_attention_output_drops_left_padding(kind: str):
    module = _attention_module(kind)
    T_in = 40
    emissions = module(torch.randn(T_in, 2, 2, ELECTRODE_CHANNELS, FREQ))
    assert emissions.shape == (T_in - TRIM, 2, charset().num_classes)


@pytest.mark.parametrize("kind", ATTENTION_KINDS)
def test_attention_causal_ignores_future_input(kind: str):
    """With ``causal=True``, changing input step ``t`` leaves every output
    step before ``t`` unchanged, within and across attention windows."""
    module = _attention_module(kind, causal=True).eval()
    x = torch.randn(30, 2, 2, ELECTRODE_CHANNELS, FREQ)
    t = 17  # Inside the third attention window (window_size=7)
    x_changed = x.clone()
    x_changed[t] += 5.0
    with torch.no_grad():
        out, out_changed = module(x), module(x_changed)
    torch.testing.assert_close(out_changed[: t - TRIM], out[: t - TRIM])
    assert not torch.allclose(out_changed[t - TRIM], out[t - TRIM])


@pytest.mark.parametrize("kind", ATTENTION_KINDS)
def test_attention_step_with_variable_lengths(kind: str):
    module = _attention_module(kind)
    batch = _make_batch(input_lengths=[40, 33], target_lengths=[5, 3])
    loss = module.training_step(batch)
    assert torch.isfinite(loss)
    loss.backward()


@pytest.mark.parametrize("kind", ATTENTION_KINDS)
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
