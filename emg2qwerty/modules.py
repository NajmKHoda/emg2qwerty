# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)


class LSTMEncoder(nn.Module):
    """A thin wrapper around `nn.LSTM` that returns only the per-timestep
    outputs of the final layer, discarding the ``(h_n, c_n)`` state tuple so
    it can be used inside `nn.Sequential`.

    Args:
        num_features (int): ``input_size`` for the LSTM.
        hidden_size (int): Number of hidden features per LSTM layer.
        num_layers (int): Number of stacked LSTM layers.
    """

    def __init__(
        self, num_features: int, hidden_size: int, bidirectional: bool, num_layers: int
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            bidirectional=bidirectional,
            num_layers=num_layers,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.lstm(inputs)  # (T, N, num_features) -> (T, N, hidden)
        return outputs


class RotaryPositionalEmbedding(nn.Module):
    """Rotary positional embedding (RoPE, Su et al. 2021) applied to attention
    queries or keys. Consecutive halves of each head's features are rotated
    pairwise by a position-dependent angle, so the query-key dot product
    depends only on the relative offset between time steps.

    Args:
        head_dim (int): Per-head feature dimension. Must be even.
        base (float): Base of the geometric frequency progression.
            (default: 10000.0)
    """

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Rotates ``inputs`` of shape (N, num_heads, T, head_dim)."""
        T = inputs.shape[-2]
        positions = torch.arange(T, device=inputs.device, dtype=self.inv_freq.dtype)
        angles = torch.outer(positions, self.inv_freq)  # (T, head_dim // 2)
        angles = torch.cat([angles, angles], dim=-1)  # (T, head_dim)
        cos = angles.cos().to(inputs.dtype)
        sin = angles.sin().to(inputs.dtype)

        x1, x2 = inputs.chunk(2, dim=-1)
        rotated = torch.cat([-x2, x1], dim=-1)
        return inputs * cos + rotated * sin


class RoPETransformerEncoderLayer(nn.Module):
    """A pre-LayerNorm transformer encoder layer whose self-attention applies
    rotary positional embeddings to queries and keys. Inputs and outputs are
    of shape (T, N, d_model).

    Args:
        d_model (int): Input and output feature dimension.
        num_heads (int): Number of attention heads. Must divide ``d_model``.
        dim_feedforward (int): Hidden size of the feedforward block.
        dropout (float): Dropout applied to attention weights and to each
            residual branch. (default: 0.1)
    """

    def __init__(
        self, d_model: int, num_heads: int, dim_feedforward: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "num_heads must evenly divide d_model"
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding(self.head_dim)
        self.attn_dropout = nn.Dropout(dropout)

        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def _self_attention(
        self, inputs: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        T, N, d_model = inputs.shape
        qkv = self.qkv_proj(inputs)  # (T, N, 3 * d_model)
        qkv = qkv.view(T, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 1, 3, 0, 4)  # 3 x (N, num_heads, T, head_dim)

        q, k = self.rope(q), self.rope(k)
        attn = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )  # (N, num_heads, T, head_dim)

        attn = attn.permute(2, 0, 1, 3).reshape(T, N, d_model)
        return self.attn_dropout(self.out_proj(attn))

    def forward(
        self, inputs: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``attn_mask`` is an optional boolean tensor broadcastable to
        (N, num_heads, T_query, T_key), True where attention is allowed."""
        x = inputs + self._self_attention(self.attn_norm(inputs), attn_mask)
        return x + self.ff(self.ff_norm(x))  # (T, N, d_model)


class RoPETransformerEncoder(nn.Module):
    """A stack of `RoPETransformerEncoderLayer` blocks followed by a final
    LayerNorm, which pre-LN layers need since they leave the residual stream
    unnormalized. Inputs and outputs are of shape (T, N, d_model). Applies no
    temporal padding or downsampling, so T is preserved.

    With ``causal=True``, step t attends only to steps <= t. ``attention_window``
    further limits each step to the ``attention_window`` most recent steps
    (itself included), analogous to a causal convolution's kernel width, so the
    stack's total receptive field is ``num_layers * (attention_window - 1) + 1``.

    With ``window_size`` set, every layer attends within overlapping windows
    instead of over the full sequence, bounding attention cost and memory for
    long inputs (e.g. entire test sessions). Before each layer the sequence is
    split into ``ceil(T / window_size)`` non-overlapping windows, each prefixed
    with the ``window_padding`` steps preceding it (overlapping the previous
    window) as left context. All chunks run through the layer as one batch of
    ``num_windows * N``, the outputs at the context positions are dropped, and
    the windows are stitched back together before the next layer. Positions
    outside the sequence (the first window's context and the last window's
    tail) are zero-filled and masked out of attention.

    Because the windows are re-formed from the full sequence at every layer,
    a causal encoder with ``window_padding >= attention_window - 1`` produces
    exactly the same output as without windowing. Without ``attention_window``,
    windowing is an approximation in which context reaches back up to
    ``window_padding`` steps further with each layer.

    Args:
        d_model (int): Input and output feature dimension.
        num_heads (int): Number of attention heads per layer.
        dim_feedforward (int): Hidden size of each feedforward block.
        num_layers (int): Number of encoder layers.
        dropout (float): Dropout rate within each layer. (default: 0.1)
        causal (bool): Whether to mask attention to future steps.
            (default: False)
        attention_window (int | None): Number of steps (including the current
            one) each step may attend to per layer. Requires ``causal``.
            ``None`` means unbounded. (default: None)
        window_size (int | None): Number of output steps per attention window.
            ``None`` attends over the full sequence. (default: None)
        window_padding (int | None): Number of left-context steps prepended to
            each window. ``None`` picks ``attention_window - 1`` (the smallest
            exact value) when ``attention_window`` is set, else 0.
            (default: None)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        num_layers: int,
        dropout: float = 0.1,
        causal: bool = False,
        attention_window: int | None = None,
        window_size: int | None = None,
        window_padding: int | None = None,
    ) -> None:
        super().__init__()
        if attention_window is not None:
            assert causal, "attention_window requires causal=True"
            assert attention_window > 0, "attention_window must be positive"
        if window_size is not None:
            assert window_size > 0, "window_size must be positive"
        if window_padding is None:
            window_padding = 0 if attention_window is None else attention_window - 1
        assert window_padding >= 0, "window_padding must be non-negative"
        self.causal = causal
        self.attention_window = attention_window
        self.window_size = window_size
        self.window_padding = window_padding

        # ModuleList (not Sequential) so the attention mask can be threaded
        # through; state_dict keys ("layers.<i>....") are identical either way.
        self.layers = nn.ModuleList(
            [
                RoPETransformerEncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, _ = inputs.shape  # (T, N, d_model)
        x = inputs

        if self.window_size is None:
            attn_mask = self._causal_mask(T, inputs.device)
            for layer in self.layers:
                x = layer(x, attn_mask)
            return self.norm(x)  # (T, N, d_model)

        W, P = self.window_size, self.window_padding
        num_windows = -(-T // W)  # ceil(T / W)
        right_pad = num_windows * W - T
        attn_mask = self._window_mask(T, N, right_pad, inputs.device)
        for layer in self.layers:
            chunks = self._to_chunks(x, num_windows, right_pad)
            chunks = layer(chunks, attn_mask)  # (P + W, num_windows * N, d_model)
            x = self._from_chunks(chunks[P:], num_windows, N)[:T]
        return self.norm(x)  # (T, N, d_model)

    def _to_chunks(
        self, x: torch.Tensor, num_windows: int, right_pad: int
    ) -> torch.Tensor:
        """(T, N, C) -> (P + W, num_windows * N, C), window-major in dim 1."""
        W, P = self.window_size, self.window_padding
        assert W is not None
        _, N, C = x.shape
        x = F.pad(x, (0, 0, 0, 0, P, right_pad))  # (P + num_windows * W, N, C)
        x = x.unfold(0, P + W, W)  # (num_windows, N, C, P + W)
        return x.permute(3, 0, 1, 2).reshape(P + W, num_windows * N, C)

    def _from_chunks(self, x: torch.Tensor, num_windows: int, N: int) -> torch.Tensor:
        """(W, num_windows * N, C) -> (num_windows * W, N, C)."""
        W = x.shape[0]
        x = x.reshape(W, num_windows, N, -1).transpose(0, 1)
        return x.reshape(num_windows * W, N, -1)

    def _causal_mask(self, T: int, device: torch.device) -> torch.Tensor | None:
        """Boolean (T_query, T_key) mask, True where attention is allowed, or
        ``None`` when not causal."""
        if not self.causal:
            return None
        steps = torch.arange(T, device=device)
        lag = steps[:, None] - steps[None, :]  # (T_query, T_key)
        mask = lag >= 0
        if self.attention_window is not None:
            mask &= lag < self.attention_window
        return mask

    def _window_mask(
        self, T: int, N: int, right_pad: int, device: torch.device
    ) -> torch.Tensor:
        """Boolean mask of shape (num_windows * N, 1, P + W, P + W) combining the
        causal mask with the exclusion of zero-filled out-of-sequence steps."""
        W, P = self.window_size, self.window_padding
        assert W is not None
        chunk_len = P + W

        valid = torch.ones(T, dtype=torch.bool, device=device)
        valid = F.pad(valid, (P, right_pad), value=False)
        key_mask = valid.unfold(0, chunk_len, W)  # (num_windows, chunk_len)
        # Repeat each window's row N times to match the window-major chunk order
        key_mask = key_mask.repeat_interleave(N, dim=0)
        mask = key_mask[:, None, None, :]  # (num_windows * N, 1, 1, chunk_len)

        causal = self._causal_mask(chunk_len, device)
        if causal is not None:
            mask = mask & causal  # (num_windows * N, 1, chunk_len, chunk_len)
        # A zero-filled query can otherwise end up with no allowed keys, giving
        # NaNs that leak into real steps through the value matmul. Letting every
        # step attend to itself avoids that; real queries never see masked keys.
        return mask | torch.eye(chunk_len, dtype=torch.bool, device=device)
