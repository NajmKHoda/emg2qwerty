from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

import emg2qwerty.train  # noqa: F401  (registers the `eval` resolver)
from emg2qwerty.transforms import Resample


CONFIG_DIR = str(Path(__file__).parents[2] / "config")


@pytest.mark.parametrize(
    "factor,sampling_rate,n_fft,hop_length,freq_mask_param",
    [
        (1, 2000, 64, 16, 4),
        (2, 1000, 32, 8, 2),
        (4, 500, 16, 4, 2),
        (8, 250, 8, 2, 2),
        (16, 125, 4, 1, 2),
    ],
)
def test_sampling_rate_ablation_config(
    factor: int,
    sampling_rate: int,
    n_fft: int,
    hop_length: int,
    freq_mask_param: int,
) -> None:
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        config = compose(
            config_name="base",
            overrides=[
                "+experiment=sampling_rate_ablation",
                f"downsample_factor={factor}",
            ],
        )

    assert config.tag == f"fs{sampling_rate}"
    assert config.resample.new_freq == sampling_rate
    assert config.logspec.n_fft == n_fft
    assert config.logspec.hop_length == hop_length
    assert config.specaug.freq_mask_param == freq_mask_param
    # torchaudio masks 0..param-1 bins, so param < 2 would never mask anything
    assert config.specaug.freq_mask_param >= 2
    # Constant 125 Hz frame rate
    assert sampling_rate // hop_length == 125
    # Model input size matches the spectrogram's bin count
    assert config.module.in_features == (n_fft // 2 + 1) * 16

    train = [type(instantiate(t)) for t in config.transforms.train]
    val = [type(instantiate(t)) for t in config.transforms.val]
    assert Resample in train and Resample in val
