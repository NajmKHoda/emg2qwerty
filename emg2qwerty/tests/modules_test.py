import pytest
import torch

from emg2qwerty.modules import RoPETransformerEncoder, TrimTime

CONV_WINDOWS = [None, (2, 0), (0, 2), (2, 1)]


def _encoder(
    num_layers: int = 3,
    attention_window: tuple[int, int] = (3, 0),
    window_size: int = 7,
    conv_window: tuple[int, int] | None = None,
    dropout: float = 0.1,
) -> RoPETransformerEncoder:
    torch.manual_seed(0)
    encoder = RoPETransformerEncoder(
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        num_layers=num_layers,
        attention_window=attention_window,
        window_size=window_size,
        conv_window=conv_window,
        dropout=dropout,
    )
    encoder.eval()
    return encoder


def _full_sequence_reference(
    encoder: RoPETransformerEncoder, x: torch.Tensor
) -> torch.Tensor:
    """Runs the encoder's layers over the full sequence without windowing,
    using a plain band mask: step t attends to steps t - L through t + R."""
    L, R = encoder.attention_window
    steps = torch.arange(x.shape[0])
    lag = steps[:, None] - steps[None, :]
    mask = (lag <= L) & (lag >= -R)
    valid = torch.ones(x.shape[:2], dtype=torch.bool)
    for layer in encoder.layers:
        x = layer(x, mask, valid)
    return encoder.norm(x)


def _perturbed(x: torch.Tensor, steps: slice | int) -> torch.Tensor:
    # Random (not constant) noise: a per-frame constant shift is invisible to
    # the pre-LayerNorm, which would make the tests below vacuous.
    x = x.clone()
    x[steps] += torch.randn_like(x[steps])
    return x


@pytest.mark.parametrize("T", [1, 7, 23, 31])
@pytest.mark.parametrize("window_size", [1, 3, 7, 40])
@pytest.mark.parametrize("attention_window", [(3, 0), (0, 2), (3, 2), (0, 0)])
@pytest.mark.parametrize("conv_window", CONV_WINDOWS)
def test_windowed_encoder_matches_full_sequence(
    T: int,
    window_size: int,
    attention_window: tuple[int, int],
    conv_window: tuple[int, int] | None,
) -> None:
    encoder = _encoder(
        attention_window=attention_window,
        window_size=window_size,
        conv_window=conv_window,
    )
    x = torch.randn(T, 2, 16)
    with torch.no_grad():
        out = encoder(x)
        assert not out.isnan().any()
        expected = _full_sequence_reference(encoder, x)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("conv_window", CONV_WINDOWS)
def test_windowed_encoder_matches_full_sequence_in_train_mode(
    conv_window: tuple[int, int] | None,
) -> None:
    # No layer keeps batch statistics, so windowing stays exact in train mode
    encoder = _encoder(attention_window=(3, 2), conv_window=conv_window, dropout=0)
    encoder.train()
    x = torch.randn(23, 2, 16)
    with torch.no_grad():
        torch.testing.assert_close(
            encoder(x), _full_sequence_reference(encoder, x), atol=1e-5, rtol=1e-5
        )


@pytest.mark.parametrize("conv_window", [None, (2, 0)])
def test_encoder_ignores_future(conv_window: tuple[int, int] | None) -> None:
    encoder = _encoder(conv_window=conv_window)
    x = torch.randn(20, 2, 16)
    with torch.no_grad():
        torch.testing.assert_close(
            encoder(x)[:12], encoder(_perturbed(x, slice(12, None)))[:12]
        )


@pytest.mark.parametrize("window_size", [1, 7, 40])
@pytest.mark.parametrize("conv_window", CONV_WINDOWS)
def test_receptive_field_is_bounded(
    window_size: int, conv_window: tuple[int, int] | None
) -> None:
    # Checked through the gradient's support in float64 rather than by
    # perturbing inputs: at the receptive field's edges the influence of a step
    # is real but can fall below float32 noise from the batched chunk matmuls.
    # Masked keys, zero padding and dropped context give exactly zero gradient.
    num_layers, L, R = 3, 3, 2
    Lc, Rc = conv_window or (0, 0)
    encoder = _encoder(
        num_layers,
        attention_window=(L, R),
        window_size=window_size,
        conv_window=conv_window,
    ).double()
    x = torch.randn(50, 2, 16, dtype=torch.float64, requires_grad=True)
    t = 25
    # A random projection: the plain sum of a LayerNorm output is constant
    out = encoder(x)[t, 0]
    (out @ torch.randn_like(out)).backward()
    assert x.grad is not None
    influence = x.grad[:, 0].abs().amax(dim=-1)  # (T,)
    assert not x.grad[:, 1].any()  # batch elements stay independent

    reached = influence.nonzero().squeeze(-1)
    oldest, newest = t - num_layers * (L + Lc), t + num_layers * (R + Rc)
    assert reached.min() == oldest and reached.max() == newest
    assert encoder.receptive_field == (t - oldest, newest - t)


@pytest.mark.parametrize("attention_window", [(3,), (3, 0, 1), (-1, 0)])
def test_invalid_attention_window(attention_window: tuple[int, ...]) -> None:
    with pytest.raises(AssertionError):
        _encoder(attention_window=attention_window)  # type: ignore[arg-type]


@pytest.mark.parametrize("conv_window", [(3,), (3, 0, 1), (0, -1)])
def test_invalid_conv_window(conv_window: tuple[int, ...]) -> None:
    with pytest.raises(AssertionError):
        _encoder(conv_window=conv_window)  # type: ignore[arg-type]


@pytest.mark.parametrize("left,right", [(0, 0), (3, 0), (0, 2), (3, 2)])
def test_trim_time(left: int, right: int) -> None:
    x = torch.randn(10, 2, 4)
    stop = 10 - right
    torch.testing.assert_close(TrimTime(left, right)(x), x[left:stop])


def test_trim_time_rejects_negative() -> None:
    with pytest.raises(AssertionError):
        TrimTime(-1, 0)
