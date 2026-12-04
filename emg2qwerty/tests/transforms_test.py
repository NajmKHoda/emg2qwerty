import pytest
import torch

from emg2qwerty.transforms import ChannelSubset, Resample


@pytest.mark.parametrize(
    "num_channels,expected",
    [
        (16, list(range(16))),
        (8, [0, 2, 4, 6, 8, 10, 12, 14]),
        (4, [0, 4, 8, 12]),
        (2, [0, 8]),
        (1, [0]),
    ],
)
def test_channel_subset_even_spacing(num_channels: int, expected: list[int]) -> None:
    transform = ChannelSubset(num_channels=num_channels)
    assert transform.kept_indices(16) == expected

    # (T, bands, C), as produced by ToTensor
    x = torch.randn(100, 2, 16)
    out = transform(x)

    assert out.shape == x.shape
    dropped = [c for c in range(16) if c not in expected]
    torch.testing.assert_close(out[..., expected], x[..., expected])
    assert torch.all(out[..., dropped] == 0)


def test_channel_subset_deterministic() -> None:
    transform = ChannelSubset(num_channels=4)
    x = torch.randn(50, 2, 16)
    torch.testing.assert_close(transform(x), transform(x))


def test_channel_subset_too_many_channels() -> None:
    with pytest.raises(AssertionError):
        ChannelSubset(num_channels=17)(torch.randn(10, 2, 16))


@pytest.mark.parametrize("new_freq", [2000, 1000, 500, 250])
def test_resample_shape(new_freq: int) -> None:
    # (T, bands, C), as produced by ToTensor
    x = torch.randn(8000, 2, 16)
    out = Resample(orig_freq=2000, new_freq=new_freq)(x)
    assert out.shape == (8000 * new_freq // 2000, 2, 16)


def test_resample_identity() -> None:
    x = torch.randn(1000, 2, 16)
    torch.testing.assert_close(Resample(orig_freq=2000, new_freq=2000)(x), x)


def test_resample_antialiasing() -> None:
    # At 2 kHz -> 500 Hz (Nyquist 250 Hz), a 50 Hz tone must survive and a
    # 400 Hz tone must be filtered out rather than aliased down to 100 Hz.
    t = torch.arange(4000) / 2000
    low = torch.sin(2 * torch.pi * 50 * t)
    high = torch.sin(2 * torch.pi * 400 * t)
    transform = Resample(orig_freq=2000, new_freq=500)

    def rms(x: torch.Tensor) -> float:
        # Trim edges to skip filter transients
        return float(x[100:-100].pow(2).mean().sqrt())

    low_out = transform(low.view(-1, 1, 1)).flatten()
    high_out = transform(high.view(-1, 1, 1)).flatten()
    assert rms(low_out) == pytest.approx(rms(low), rel=0.05)
    assert rms(high_out) < 0.01 * rms(high)
