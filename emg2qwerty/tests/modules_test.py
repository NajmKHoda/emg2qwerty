import pytest
import torch

from emg2qwerty.modules import RoPETransformerEncoder


def _encoder(
    num_layers: int = 3,
    attention_window: tuple[int, int] = (3, 0),
    window_size: int = 7,
) -> RoPETransformerEncoder:
    torch.manual_seed(0)
    encoder = RoPETransformerEncoder(
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        num_layers=num_layers,
        attention_window=attention_window,
        window_size=window_size,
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
    for layer in encoder.layers:
        x = layer(x, mask)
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
def test_windowed_encoder_matches_full_sequence(
    T: int, window_size: int, attention_window: tuple[int, int]
) -> None:
    encoder = _encoder(attention_window=attention_window, window_size=window_size)
    x = torch.randn(T, 2, 16)
    with torch.no_grad():
        out = encoder(x)
        assert not out.isnan().any()
        expected = _full_sequence_reference(encoder, x)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


def test_encoder_ignores_future() -> None:
    encoder = _encoder()
    x = torch.randn(20, 2, 16)
    with torch.no_grad():
        torch.testing.assert_close(
            encoder(x)[:12], encoder(_perturbed(x, slice(12, None)))[:12]
        )


def test_attention_window_bounds_receptive_field() -> None:
    num_layers, L, R = 3, 3, 2
    encoder = _encoder(num_layers, attention_window=(L, R))
    x = torch.randn(40, 2, 16)
    t = 20
    oldest, newest = t - num_layers * L, t + num_layers * R  # 11, 26
    with torch.no_grad():
        out = encoder(x)[t]
        # Steps just outside the receptive field have no effect...
        outside = encoder(
            _perturbed(_perturbed(x, slice(oldest)), slice(newest + 1, None))
        )
        torch.testing.assert_close(out, outside[t])
        # ...while the furthest steps inside it on either side do
        assert not torch.allclose(out, encoder(_perturbed(x, oldest))[t])
        assert not torch.allclose(out, encoder(_perturbed(x, newest))[t])


@pytest.mark.parametrize("attention_window", [(3,), (3, 0, 1), (-1, 0)])
def test_invalid_attention_window(attention_window: tuple[int, ...]) -> None:
    with pytest.raises(AssertionError):
        _encoder(attention_window=attention_window)  # type: ignore[arg-type]
