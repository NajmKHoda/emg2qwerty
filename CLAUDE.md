# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

This is a UCLA EC ENGR C147/C247 final project built on Meta's `emg2qwerty` repo: predicting typed characters from two-wrist surface EMG (sEMG) via a CTC-trained sequence model. Upstream code is CC-BY-NC-4.0 and mostly unmodified; coursework changes concentrate in `lightning.py`, `modules.py`, `transforms.py`, and `config/`.

The assignment spec (requirements, required splits, deliverables, grading) is imported below:

@PROJECT_SPEC.md

## Environment

This checkout has a uv-created `.venv` (Python 3.12, `requirements.txt`). Activate it before running any of the commands below:

```shell
source .venv/bin/activate
```

If it is missing (e.g. in a fresh clone, since it is gitignored), create it first:

```shell
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install -e .    # setup.py declares no dependencies, so the previous step is required
```

`kenlm` is a hard import in `decoder.py`, so even greedy decoding requires it installed (built from source / the pip archive in `requirements.txt`). Checkpoints under `models/` are git-lfs pointers (`.gitattributes`) — run `git lfs install`/`git lfs pull` before loading them.

## Commands

```shell
pytest                                   # full test suite
pytest emg2qwerty/tests/decoder_test.py  # one file
pytest emg2qwerty/tests/data_test.py -k windowed   # one test by name
pre-commit run --all-files               # lint/format/typecheck (ufmt+black, flake8, mypy, ruff)
```

CI (`.github/workflows/testing.yml`) runs `pre-commit run --all-files` then `pytest`, in a uv env built from `requirements.txt` (Python 3.12, CPU-only torch). CI skips the `no-commit-to-branch` hook via `SKIP`, since it would fail every run on `main`. A pre-commit hook blocks direct commits to `main`.

Training / evaluation all go through one Hydra entrypoint:

```shell
# train single-user
python -m emg2qwerty.train user=single_user trainer.accelerator=gpu trainer.devices=1

# train generic (multi-user) model
python -m emg2qwerty.train user=generic trainer.accelerator=gpu trainer.devices=8 --multirun

# evaluate a checkpoint without training
python -m emg2qwerty.train user=single_user checkpoint=<path.ckpt> \
  train=False trainer.accelerator=cpu decoder=ctc_beam
```

Any config value is overridable on the CLI (e.g. `batch_size=16 module.mlp_features=[512] trainer.max_epochs=50`). `--multirun` is required for `glob(user*)`-style sweeps and routes output through the Submitit launcher (`config/cluster/local.yaml`, or `cluster=slurm`).

Run outputs are grouped by the selected `model` config (`hydra.run`/`hydra.sweep` in `config/base.yaml`):

- Single run: `logs/arch/<model>/<YYYY-MM-DD_HH-MM-SS>_<tag>/`
- Sweep: `logs/arch/sweeps/<YYYY-MM-DD_HH-MM-SS>/<model>/job<N>_<overrides>/`, with `submitit_logs/` and `multirun.yaml` at the sweep root

`tag` (default `default`) is a free-text label for the run's purpose. Experimental variants live in `config/experiment/` (`# @package _global_`, each sets its own `tag` and does `override /model: ...`) and are selected with `+experiment=<name>`, so the variant shows up in the run's `overrides.yaml`. Keep `config/model/*.yaml` to the architecture alone; put training-recipe changes such as gradient clipping in an experiment config.

Each run dir holds `checkpoints/` (best by `val/CER`, plus `last.ckpt`), `hydra_configs/` (resolved config and CLI overrides), `lightning_logs/version_0/` (TensorBoard events for every logged metric), and `emg2qwerty.log`; view with `tensorboard --logdir logs`. `hydra.sweep.dir` is resolved before any job config exists, so it (and the launcher's `submitit_folder`, which points at it) must not use `${hydra:runtime.choices.*}`; only the per-job `subdir` can. `train.py` auto-resumes from the newest `*.ckpt` in the run's `checkpoints/` dir, so reusing a fixed `hydra.run.dir` silently resumes rather than starting fresh.

Dataset utilities: `scripts/print_dataset_stats.py`, `scripts/generate_splits.py` (regenerates `config/user/*.yaml`), `scripts/convert_to_bids.py`, `scripts/experimental_results.py`, `scripts/lm/build_char_lm.sh <ngram_order>` (needs kenlm built from source).

## Architecture

**Hydra composition is the backbone.** `config/base.yaml` composes one group each from `user/`, `transforms/`, `model/`, `optimizer/`, `lr_scheduler/`, `decoder/`, `cluster/`. Every group file starts with `# @package _global_` and writes top-level keys, so e.g. `config/model/tds_conv_ctc.yaml` defines *both* `module` (the LightningModule) and `datamodule` (window length / padding) — swapping model configs also swaps data windowing. `train.py` instantiates `module`, `datamodule`, callbacks, and transform lists via `hydra.utils.instantiate` on `_target_` keys; adding a new model or transform means writing the class plus a YAML entry, not touching `train.py`.

**Tensor convention is time-first `(T, N, ...)` throughout** — dataset, collate, modules, CTC loss. EMG input is specifically `(T, N, bands=2, electrode_channels=16, freq)`.

**Data path** (`data.py`): `EMGSessionData` is a read-only HDF5 wrapper per session — metadata/ground-truth load eagerly, the EMG timeseries stays on disk, so dataloader workers mask seek latency (`h5py.File` is unpicklable, hence lazy per-worker init in `WindowedEMGDataset.__getitem__`). `WindowedEMGDataset` slices fixed windows with contextual left/right padding, plus optional offset `jitter` for training. Labels come from `session.ground_truth(start_t, end_t)`, which uses keylogger keystrokes when `condition == "on_keyboard"` (the only condition this dataset class supports) and prompts otherwise.

`LabelData` is the canonical text representation — always build it with the `from_*` factory classmethods, not the constructor. `charset.py` holds the global lazily-initialized `CharacterSet` (`charset()`) mapping characters and pynput modifier keys to unicode and to CTC class labels; **label-index order is defined by `KEY_TO_UNICODE` order**, so reordering it invalidates all existing checkpoints. `charset().null_class` is the CTC blank.

**Train/val/test asymmetry is deliberate** (`WindowedEMGDataModule`): train uses jitter + augmenting transforms; val uses fixed windows and plain transforms; test feeds **entire sessions unwindowed with `batch_size=1`** so padding cannot affect reported scores. Keep that asymmetry when changing data handling.

**Model** (`modules.py`, assembled in `TDSConvCTCModule`): `SpectrogramNorm` (per-channel BatchNorm2d over 2×16 channels) → `MultiBandRotationInvariantMLP` (one MLP per wrist band, pooled over electrode-rotation offsets to absorb band-placement variation) → flatten → `TDSConvEncoder` (time-depth-separable conv blocks + FC blocks, Hannun et al.) → linear → log-softmax. The encoder applies **no temporal padding and no temporal downsampling**: it shrinks `T` by its receptive field, and `_step` compensates with `emission_lengths = input_lengths - (T_in - T_out)`. Any new encoder that strides or pads in time breaks that assumption and must adjust the length computation. `block_channels` must evenly divide `num_features = 2 * mlp_features[-1]`, and `module.in_features` must equal `(n_fft // 2 + 1) * 16` — so changing `logspec.n_fft` in `config/transforms/` requires updating `in_features` in `config/model/`.

**Transforms** (`transforms.py`) are plain callable dataclasses composed by `Compose`; `ForEach` applies one per band. The train chain is ToTensor → RandomBandRotation → TemporalAlignmentJitter → LogSpectrogram → SpecAugment; `LogSpectrogram(hop_length=16)` downsamples 2 kHz EMG to 125 Hz, which is the unit for every "ms" comment in the configs.

**Decoding and metrics**: `decoder.py` has `CTCGreedyDecoder` and `CTCBeamDecoder` (kenlm char-LM, `lm_weight`/`insertion_bonus`, and `delete_key` so predicted backspaces actually delete). Both expose a stateful online `decode()` plus `decode_batch()`; `_step` calls `decode_batch` on CPU numpy emissions every batch, which makes beam search dominate step time. `metrics.py` reports CER/IER/DER/SER from Levenshtein editops. `val/CER` is the checkpoint-selection metric (`monitor_metric` in `base.yaml`).

## Conventions

Python 3.10+ typing (`X | None`, builtin generics, `from __future__ import annotations` where needed), 88-char lines, `@dataclass` for config-instantiated components, numpy-style docstrings with explicit tensor shapes. mypy runs with `check_untyped_defs`/`strict_optional` (`setup.cfg`). Test files must end in `_test.py` (`name-tests-test` hook), and live in `emg2qwerty/tests/`.
