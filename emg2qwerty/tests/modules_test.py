import pytest
import torch

from emg2qwerty.modules import RoPETransformerEncoder


def _encoder(
    num_layers: int = 3,
    causal: bool = False,
    attention_window: int | None = None,
    window_size: int | None = None,
    window_padding: int | None = None,
) -> RoPETransformerEncoder:
    torch.manual_seed(0)
    encoder = RoPETransformerEncoder(
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        num_layers=num_layers,
        causal=causal,
        attention_window=attention_window,
        window_size=window_size,
        window_padding=window_padding,
    )
    encoder.eval()
    return encoder


def _perturbed(x: torch.Tensor, steps: slice | int) -> torch.Tensor:
    # Random (not constant) noise: a per-frame constant shift is invisible to
    # the pre-LayerNorm, which would make the tests below vacuous.
    x = x.clone()
    x[steps] += torch.randn_like(x[steps])
    return x


@pytest.mark.parametrize("attention_window", [None, 4])
def test_causal_encoder_ignores_future(attention_window: int | None) -> None:
    encoder = _encoder(causal=True, attention_window=attention_window)
    x = torch.randn(20, 2, 16)
    with torch.no_grad():
        torch.testing.assert_close(
            encoder(x)[:12], encoder(_perturbed(x, slice(12, None)))[:12]
        )


def test_attention_window_bounds_receptive_field() -> None:
    num_layers, k = 3, 4
    receptive_field = num_layers * (k - 1) + 1  # 10
    encoder = _encoder(num_layers, causal=True, attention_window=k)
    x = torch.randn(30, 2, 16)
    t = 25
    oldest = t - receptive_field + 1
    with torch.no_grad():
        out = encoder(x)[t]
        # Steps just outside the receptive field have no effect...
        torch.testing.assert_close(out, encoder(_perturbed(x, slice(oldest)))[t])
        # ...while the oldest step inside it does
        assert not torch.allclose(out, encoder(_perturbed(x, oldest))[t])


def test_attention_window_requires_causal() -> None:
    with pytest.raises(AssertionError):
        _encoder(causal=False, attention_window=4)


@pytest.mark.parametrize("T", [1, 7, 23, 31])
@pytest.mark.parametrize("window_size", [3, 7, 40])
def test_windowed_causal_encoder_matches_full_sequence(
    T: int, window_size: int
) -> None:
    # Default window_padding (attention_window - 1) is exact when re-windowing
    # per layer, regardless of depth or of window_size < attention_window.
    full = _encoder(causal=True, attention_window=4)
    windowed = _encoder(causal=True, attention_window=4, window_size=window_size)
    assert windowed.window_padding == 3
    x = torch.randn(T, 2, 16)
    with torch.no_grad():
        out = windowed(x)
        assert not out.isnan().any()
        torch.testing.assert_close(out, full(x), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("causal", [False, True])
def test_single_window_matches_full_sequence(causal: bool) -> None:
    # One window covering the input: the zero-filled left context must be
    # fully masked out for the outputs to match.
    full = _encoder(causal=causal)
    windowed = _encoder(causal=causal, window_size=13, window_padding=4)
    x = torch.randn(13, 2, 16)
    with torch.no_grad():
        torch.testing.assert_close(windowed(x), full(x), atol=1e-5, rtol=1e-5)


def test_non_causal_windowed_context_grows_per_layer() -> None:
    # T=16, W=4, P=2, 2 layers. Step 12 opens window [12, 16) whose chunk
    # spans keys 10..15. Layer-1 step 10 belongs to window [8, 12), whose chunk
    # spans 6..11, so step 6 is the earliest input that can reach step 12.
    encoder = _encoder(num_layers=2, window_size=4, window_padding=2)
    x = torch.randn(16, 2, 16)
    with torch.no_grad():
        out = encoder(x)[12]
        torch.testing.assert_close(out, encoder(_perturbed(x, slice(6)))[12])
        assert not torch.allclose(out, encoder(_perturbed(x, 6))[12])
