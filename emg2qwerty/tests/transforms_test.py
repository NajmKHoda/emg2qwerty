import pytest
import torch

from emg2qwerty.transforms import ChannelSubset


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
