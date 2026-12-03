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
        self.num_conv_blocks = len(block_channels)
        self.kernel_width = kernel_width

    @property
    def receptive_field(self) -> tuple[int, int]:
        """``(past, future)``: how many steps before and after step t the
        encoder's output at t depends on. The unpadded convolutions align each
        output with the last step of its window, so ``past`` is also how much
        the encoder shrinks T."""
        return self.num_conv_blocks * (self.kernel_width - 1), 0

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
        self,
        num_features: int,
        hidden_features: int,
        bidirectional: bool,
        num_layers: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        layer_features = hidden_features
        if bidirectional:
            layer_features *= 2

        self.num_layers = num_layers
        self.input_norm = nn.LayerNorm(num_features)

        lstm_layers = []
        for i in range(num_layers):
            input_features = num_features if i == 0 else layer_features
            lstm_layers.append(
                nn.LSTM(
                    input_size=input_features,
                    hidden_size=hidden_features,
                    bidirectional=bidirectional,
                )
            )
        self.lstm_layers = nn.ModuleList(lstm_layers)

        norm_layers = [nn.LayerNorm(layer_features) for _ in range(num_layers)]
        self.norm_layers = nn.ModuleList(norm_layers)

        self.has_dropout = dropout > 0.0
        if self.has_dropout:
            dropout_layers = [nn.Dropout(dropout) for _ in range(num_layers)]
            self.dropout_layers = nn.ModuleList(dropout_layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(inputs)
        for i in range(self.num_layers):
            x, _ = self.lstm_layers[i](x)
            x = self.norm_layers[i](x)
            if self.has_dropout:
                x = self.dropout_layers[i](x)

        return x


class TrimTime(nn.Module):
    """Drops the first ``left`` and last ``right`` steps of a (T, N, ...)
    tensor.

    Placed after a length-preserving encoder with ``left``/``right`` set to its
    receptive field, this keeps only the steps whose full context lies inside
    the input, as the unpadded convolutions of `TDSConvEncoder` do. CTC then
    scores no steps whose context ran past the window edges, and
    `CTCModule._step` shrinks the emission lengths to match.

    Args:
        left (int): Number of leading steps to drop.
        right (int): Number of trailing steps to drop.
    """

    def __init__(self, left: int, right: int) -> None:
        super().__init__()
        assert left >= 0 and right >= 0, "trim amounts must be non-negative"
        self.left = left
        self.right = right

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        start, stop = self.left, inputs.shape[0] - self.right
        return inputs[start:stop]  # (T - left - right, N, ...)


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
        self,
        inputs: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``attn_mask`` is an optional boolean tensor broadcastable to
        (N, num_heads, T_query, T_key), True where attention is allowed.
        ``valid_mask`` is unused here; it is accepted so that encoders can call
        this layer and `RoPEConformerEncoderLayer` the same way."""
        x = inputs + self._self_attention(self.attn_norm(inputs), attn_mask)
        return x + self.ff(self.ff_norm(x))  # (T, N, d_model)


class ConformerConvModule(nn.Module):
    """The convolution module of a Conformer block (Gulati et al. 2020), with
    LayerNorm in place of BatchNorm after the depthwise convolution, so each
    step is normalized on its own. Returns only the residual branch. Inputs and
    outputs are of shape (T, N, d_model).

    ``conv_window = (L, R)`` gives the depthwise convolution a kernel of width
    ``L + R + 1`` covering steps ``t - L`` through ``t + R``, zero-padded at the
    sequence edges. ``R = 0`` is causal.

    Args:
        d_model (int): Input and output feature dimension.
        conv_window (tuple): ``(L, R)``, the number of steps to the left and to
            the right of each step covered by the depthwise convolution.
        dropout (float): Dropout applied to the output. (default: 0.1)
    """

    def __init__(
        self, d_model: int, conv_window: Sequence[int], dropout: float = 0.1
    ) -> None:
        super().__init__()
        left, right = conv_window
        self.conv_window = (left, right)

        self.norm = nn.LayerNorm(d_model)
        self.pointwise_in = nn.Linear(d_model, 2 * d_model)
        self.glu = nn.GLU(dim=-1)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=left + right + 1, groups=d_model
        )
        self.depthwise_norm = nn.LayerNorm(d_model)
        self.activation = nn.SiLU()
        self.pointwise_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, inputs: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``valid_mask`` is an optional boolean tensor of shape (T, N), True at
        steps inside the sequence. Other steps are zeroed before the depthwise
        convolution, as zero padding past the sequence edges would be."""
        L, R = self.conv_window
        x = self.glu(self.pointwise_in(self.norm(inputs)))  # (T, N, d_model)
        if valid_mask is not None:
            x = x * valid_mask[..., None]

        x = x.permute(1, 2, 0)  # (N, d_model, T)
        x = self.depthwise(F.pad(x, (L, R)))
        x = x.permute(2, 0, 1)  # (T, N, d_model)

        x = self.activation(self.depthwise_norm(x))
        return self.dropout(self.pointwise_out(x))


class RoPEConformerEncoderLayer(RoPETransformerEncoderLayer):
    """A pre-LayerNorm Conformer-style encoder layer without Macaron-style
    feedforward sandwiching: RoPE self-attention, then a `ConformerConvModule`,
    then a feedforward block, each wrapped in a residual connection. Inputs and
    outputs are of shape (T, N, d_model).

    Args:
        d_model (int): Input and output feature dimension.
        num_heads (int): Number of attention heads. Must divide ``d_model``.
        dim_feedforward (int): Hidden size of the feedforward block.
        conv_window (tuple): ``(L, R)`` steps covered by the convolution
            module's depthwise convolution; see `ConformerConvModule`.
        dropout (float): Dropout applied to attention weights and to each
            residual branch. (default: 0.1)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        conv_window: Sequence[int],
        dropout: float = 0.1,
    ) -> None:
        super().__init__(
            d_model=d_model,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.conv = ConformerConvModule(d_model, conv_window, dropout)

    def forward(
        self,
        inputs: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``attn_mask`` is as in `RoPETransformerEncoderLayer`; ``valid_mask``
        is as in `ConformerConvModule`."""
        x = inputs + self._self_attention(self.attn_norm(inputs), attn_mask)
        x = x + self.conv(x, valid_mask)
        return x + self.ff(self.ff_norm(x))  # (T, N, d_model)


class RoPETransformerEncoder(nn.Module):
    """A stack of `RoPETransformerEncoderLayer` blocks (or, with ``conv_window``,
    `RoPEConformerEncoderLayer` blocks) with banded, windowed attention,
    followed by a final LayerNorm, which pre-LN layers need since they leave
    the residual stream unnormalized. Inputs and outputs are of shape
    (T, N, d_model). Applies no temporal padding or downsampling, so T is
    preserved.

    ``attention_window = (L, R)`` lets step t attend to steps ``t - L`` through
    ``t + R`` (itself always included), analogous to a convolution kernel of
    width ``L + R + 1`` with ``R`` steps of lookahead. ``R = 0`` is causal. An
    optional ``conv_window = (Lc, Rc)`` adds a Conformer convolution module
    after attention in each layer, covering steps ``t - Lc`` through ``t + Rc``.
    Each layer thus sees ``(L + Lc, R + Rc)`` steps of context (``(L, R)``
    without a convolution), and the stack's total receptive field spans
    ``num_layers`` times that into the past and into the future.

    To bound attention cost and memory on long inputs (e.g. entire test
    sessions), every layer runs within windows instead of over the full
    sequence. Before each layer the sequence is split into
    ``ceil(T / window_size)`` non-overlapping windows, each extended by the
    layer's left and right context. All chunks run through the layer as one
    batch of ``num_windows * N``, the outputs at the context positions are
    dropped, and the windows are stitched back together before the next layer.
    A window step's convolution reads attention outputs up to ``Lc``/``Rc``
    steps away, which in turn attend up to ``L``/``R`` steps further, all inside
    the chunk; the truncated attention at the chunk edges only reaches context
    positions, which are dropped. So the output is identical to running each
    layer over the full sequence. Steps outside the sequence are zero-filled,
    masked out of attention, and zeroed again before each convolution.

    Args:
        d_model (int): Input and output feature dimension.
        num_heads (int): Number of attention heads per layer.
        dim_feedforward (int): Hidden size of each feedforward block.
        num_layers (int): Number of encoder layers.
        attention_window (tuple): ``(L, R)``, the number of steps to the left
            and to the right of each step that it may attend to per layer.
        window_size (int): Number of output steps per attention window.
        conv_window (tuple, optional): ``(Lc, Rc)``, the number of steps to the
            left and to the right of each step covered by each layer's
            convolution module. ``None`` builds plain transformer layers.
            (default: None)
        dropout (float): Dropout rate within each layer. (default: 0.1)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        num_layers: int,
        attention_window: Sequence[int],
        window_size: int,
        conv_window: Sequence[int] | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert len(attention_window) == 2, "attention_window must be (L, R)"
        left, right = (int(n) for n in attention_window)
        assert left >= 0 and right >= 0, "attention_window must be non-negative"
        assert window_size > 0, "window_size must be positive"
        self.attention_window = (left, right)
        self.window_size = window_size

        self.conv_window: tuple[int, int] | None = None
        self.context = self.attention_window
        if conv_window is not None:
            assert len(conv_window) == 2, "conv_window must be (L, R)"
            conv_left, conv_right = (int(n) for n in conv_window)
            assert (
                conv_left >= 0 and conv_right >= 0
            ), "conv_window must be non-negative"
            self.conv_window = (conv_left, conv_right)
            self.context = (left + conv_left, right + conv_right)

        def make_layer() -> nn.Module:
            if self.conv_window is None:
                return RoPETransformerEncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
            return RoPEConformerEncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                dim_feedforward=dim_feedforward,
                conv_window=self.conv_window,
                dropout=dropout,
            )

        # ModuleList (not Sequential) so the masks can be threaded through;
        # state_dict keys ("layers.<i>....") are identical either way.
        self.layers = nn.ModuleList([make_layer() for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    @property
    def receptive_field(self) -> tuple[int, int]:
        """``(past, future)``: how many steps before and after step t the
        stack's output at t depends on."""
        L, R = self.context
        return len(self.layers) * L, len(self.layers) * R

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, _ = inputs.shape  # (T, N, d_model)
        W = self.window_size
        L, _ = self.context
        num_windows = -(-T // W)  # ceil(T / W)
        tail_pad = num_windows * W - T  # fills out the last window

        valid = self._valid_mask(T, N, tail_pad, inputs.device)
        attn_mask = self._attention_mask(valid)
        valid_mask = valid.T  # (chunk_len, num_windows * N)
        x = inputs
        for layer in self.layers:
            chunks = self._to_chunks(x, num_windows, tail_pad)
            # (L + W + R, num_windows * N, C), with (L, R) = self.context
            chunks = layer(chunks, attn_mask, valid_mask)
            windows = chunks[L:][:W]  # drop left and right context
            x = self._from_chunks(windows, num_windows, N)[:T]
        return self.norm(x)  # (T, N, d_model)

    def _to_chunks(
        self, x: torch.Tensor, num_windows: int, tail_pad: int
    ) -> torch.Tensor:
        """(T, N, C) -> (L + W + R, num_windows * N, C), window-major in dim 1,
        where ``(L, R) = self.context``."""
        W = self.window_size
        L, R = self.context
        _, N, C = x.shape
        x = F.pad(x, (0, 0, 0, 0, L, tail_pad + R))  # (L + num_windows*W + R, N, C)
        x = x.unfold(0, L + W + R, W)  # (num_windows, N, C, L + W + R)
        return x.permute(3, 0, 1, 2).reshape(L + W + R, num_windows * N, C)

    def _from_chunks(self, x: torch.Tensor, num_windows: int, N: int) -> torch.Tensor:
        """(W, num_windows * N, C) -> (num_windows * W, N, C)."""
        W = x.shape[0]
        x = x.reshape(W, num_windows, N, -1).transpose(0, 1)
        return x.reshape(num_windows * W, N, -1)

    def _valid_mask(
        self, T: int, N: int, tail_pad: int, device: torch.device
    ) -> torch.Tensor:
        """Boolean mask of shape (num_windows * N, chunk_len), True at chunk
        steps that lie inside the sequence rather than being zero-filled."""
        W = self.window_size
        L, R = self.context
        valid = torch.ones(T, dtype=torch.bool, device=device)
        valid = F.pad(valid, (L, tail_pad + R), value=False)
        valid = valid.unfold(0, L + W + R, W)  # (num_windows, chunk_len)
        # Repeat each window's row N times to match the window-major chunk order
        return valid.repeat_interleave(N, dim=0)

    def _attention_mask(self, valid: torch.Tensor) -> torch.Tensor:
        """Boolean mask of shape (num_windows * N, 1, chunk_len, chunk_len), True
        where attention is allowed: within ``attention_window`` of the query and
        not onto zero-filled steps outside the sequence. ``valid`` is the output
        of `_valid_mask`."""
        L, R = self.attention_window
        chunk_len = valid.shape[1]

        steps = torch.arange(chunk_len, device=valid.device)
        lag = steps[:, None] - steps[None, :]  # query - key: > 0 means key is past
        band = (lag <= L) & (lag >= -R)

        mask = band & valid[:, None, None, :]
        # A zero-filled query can otherwise end up with no allowed keys, giving
        # NaNs that leak into real steps through the value matmul. Letting every
        # step attend to itself avoids that; real queries never see masked keys.
        return mask | torch.eye(chunk_len, dtype=torch.bool, device=valid.device)
