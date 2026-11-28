"""
Binary-search the ``lstm_hidden_features`` of a bidirectional `LSTMCTCModule`
so that its total parameter count matches a unidirectional `LSTMCTCModule`
built from ``config/model/lstm_ctc.yaml``.

The config is composed through Hydra exactly as ``emg2qwerty.train`` does, so
any extra Hydra overrides (e.g. ``module.lstm_layers=3``) apply to both the
reference and the searched model.

Usage:
    python scripts/match_lstm_params.py
    python scripts/match_lstm_params.py module.lstm_layers=3 module.mlp_features=[512]
"""

from __future__ import annotations

from pathlib import Path

import click
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def count_params(config: DictConfig, bidirectional: bool, hidden: int) -> int:
    """Total parameter count of the `LSTMCTCModule` described by ``config``,
    with ``bidirectional_lstm`` and ``lstm_hidden_features`` overridden."""
    module_config = OmegaConf.merge(
        config.module,
        {"bidirectional_lstm": bidirectional, "lstm_hidden_features": hidden},
    )
    module = instantiate(
        module_config,
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
        decoder=config.decoder,
        _recursive_=False,
    )
    return sum(p.numel() for p in module.parameters())


def binary_search_hidden(config: DictConfig, target: int) -> int:
    """Smallest bidirectional hidden size whose parameter count is >= ``target``
    (parameter count is strictly increasing in hidden size)."""
    lo, hi = 1, 1
    while count_params(config, True, hi) < target:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if count_params(config, True, mid) < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@click.command(context_settings={"ignore_unknown_options": True})
@click.argument("overrides", nargs=-1, type=click.UNPROCESSED)
def main(overrides: tuple[str, ...]) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(
            config_name="base", overrides=["model=lstm_ctc", *overrides]
        )

    uni_hidden = config.module.lstm_hidden_features
    target = count_params(config, False, uni_hidden)

    upper = binary_search_hidden(config, target)
    candidates = [h for h in (upper - 1, upper) if h >= 1]
    counts = {h: count_params(config, True, h) for h in candidates}
    best = min(candidates, key=lambda h: abs(counts[h] - target))

    print(f"Unidirectional: hidden={uni_hidden}, params={target:,}")
    for h in candidates:
        diff = counts[h] - target
        marker = "  <- closest" if h == best else ""
        print(
            f"Bidirectional:  hidden={h}, params={counts[h]:,} "
            f"({diff:+,}, {100 * diff / target:+.3f}%){marker}"
        )
    print(f"\nUse: module.lstm_hidden_features={best}")


if __name__ == "__main__":
    main()
