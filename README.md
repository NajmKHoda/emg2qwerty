# C147/247 Final Project
### Fall 2026

This course project is built upon the emg2qwerty work from Meta. The first section of this README provides some guidance for working with the repo and contains a running list of FAQs. **Note that the rest of the README is from the original repo and we encourage you to take a look at their work.**

## Guiding Tips + FAQs
_Last updated 2/13/2025_
- Read through the Project Guidelines to ensure that you have a clear understanding of what we expect
- Familiarize yourself with the prediction task and get a high-level understanding of their base architecture (it would be beneficial to read about CTC loss)
- Get comfortable with the codebase
  - ```lightning.py``` + ```modules.py``` - where most of your model architecture development will take place
  - ```data.py``` - defines PyTorch dataset (likely will not need to touch this much)
  - ```transforms.py``` - implement more data transforms and other preprocessing techniques
  - ```config/*.yaml``` - modify model hyperparameters and PyTorch Lightning training configuration
    - **Q: How do we update these configuration files?** A: Note the structure of YAML files include basic key-value pairs (i.e. ```<key>: <value>```) and hierarchical structure. So, for instance, if we wanted to update the ```mlp_features``` hyperparameter of the ```TDSConvCTCModule```, we would change the value at line 5 of ```config/model/tds_conv_ctc.yaml``` (under ```module```). _Read more details [here](https://pytorch-lightning.readthedocs.io/en/1.3.8/common/lightning_cli.html)._
    - **Q: Where do we configure data splitting?** A: Refer to ```config/user/single_user.yaml```. Be careful with your edits, so that you don't accidentally move the test data into your training set.

## Running Our Experiments

Every experiment is a Hydra config in [`config/experiment/`](config/experiment/), selected with `+experiment=<name>`. All of them train on the required single-user split (`user=single_user`, the default) for 60 epochs on one GPU, then evaluate the best checkpoint (by `val/CER`) on the validation and test sets. The data for subject #89335547 is expected under `./data`.

### Architecture comparison (task a)

| Experiment | Model | Command |
|---|---|---|
| `tds_conv` | TDS conv baseline | `python -m emg2qwerty.train +experiment=tds_conv` |
| `lstm` | Unidirectional LSTM | `python -m emg2qwerty.train +experiment=lstm` |
| `bilstm` | Bidirectional LSTM | `python -m emg2qwerty.train +experiment=bilstm` |
| `tds_lstm` | TDS conv front-end → unidirectional LSTM | `python -m emg2qwerty.train +experiment=tds_lstm` |
| `tds_bilstm` | TDS conv front-end → BiLSTM | `python -m emg2qwerty.train +experiment=tds_bilstm` |
| `tds_bilstm_reg` | TDS-BiLSTM + dropout 0.4, AdamW (weight decay 0.05) | `python -m emg2qwerty.train +experiment=tds_bilstm_reg` |
| `causal_transformer` | Causal windowed RoPE transformer | `python -m emg2qwerty.train +experiment=causal_transformer` |
| `noncausal_transformer` | Non-causal windowed RoPE transformer | `python -m emg2qwerty.train +experiment=noncausal_transformer` |
| `causal_conformer` | Causal windowed RoPE conformer | `python -m emg2qwerty.train +experiment=causal_conformer` |
| `noncausal_conformer` | Non-causal windowed RoPE conformer | `python -m emg2qwerty.train +experiment=noncausal_conformer` |

Single runs write to `logs/arch/<model>/<YYYY-MM-DD_HH-MM-SS>_<tag>/`, where `<model>` is the underlying model config (e.g. `tds_lstm_ctc`) and `<tag>` is the experiment name.

### Channel ablation (direction c)

Keeps `num_channels` evenly spaced electrodes per band (same positions on both wrists) on the TDS conv baseline, in train, val and test alike. Sweep all channel counts with:

```shell
python -m emg2qwerty.train +experiment=channel_ablation --multirun \
  channel_subset.num_channels=16,8,4,2,1
```

### Sampling-rate ablation (direction e)

Anti-alias resamples the 2 kHz EMG to `2000 / downsample_factor` Hz on the TDS conv baseline, keeping the STFT window (32 ms) and frame rate (125 Hz) fixed so bandwidth is the only variable (see the comments in [`config/experiment/sampling_rate_ablation.yaml`](config/experiment/sampling_rate_ablation.yaml)). `downsample_factor` must divide 16:

```shell
python -m emg2qwerty.train +experiment=sampling_rate_ablation --multirun \
  downsample_factor=1,2,4,8
```

A single point of a sweep can also be run without `--multirun`, e.g. `python -m emg2qwerty.train +experiment=channel_ablation channel_subset.num_channels=4`.

### Common overrides and evaluation

Any config value can be overridden on the command line, e.g. `trainer.max_epochs=40 batch_size=16 trainer.accelerator=cpu`. To evaluate a trained checkpoint without retraining, pass the same experiment along with the checkpoint:

```shell
python -m emg2qwerty.train +experiment=<name> \
  checkpoint=<run_dir>/checkpoints/<best>.ckpt train=False
```

Add `decoder=ctc_beam` to decode with the 6-gram character LM instead of greedy decoding. Each run dir contains `checkpoints/` (best by `val/CER`, plus `last.ckpt`), the resolved config and CLI overrides in `hydra_configs/`, and TensorBoard logs in `lightning_logs/version_0/`.

### Monitoring with TensorBoard

Every logged metric (train/val loss, CER and its substitution/insertion/deletion breakdown, learning rate) is written as TensorBoard events. TensorBoard is installed with the project's requirements. Start it from the repo root, in the same environment, while training runs or afterwards:

```shell
tensorboard --logdir logs
```

Then open <http://localhost:6006>. Each run appears under its directory name, so the `<tag>` in the run name tells experiments apart. To compare only some runs, point `--logdir` at a subdirectory, e.g. `--logdir logs/arch/tds_lstm_ctc` for one model, or `--logdir logs/arch/sweeps/<YYYY-MM-DD_HH-MM-SS>` for one sweep. Add `--port <n>` if 6006 is already in use.

# emg2qwerty
[ [`Paper`](https://arxiv.org/abs/2410.20081) ] [ [`Dataset`](https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz) ] [ [`Blog`](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/) ] [ [`BibTeX`](#citing-emg2qwerty) ]

A dataset of surface electromyography (sEMG) recordings while touch typing on a QWERTY keyboard with ground-truth, benchmarks and baselines.

<p align="center">
  <img src="https://github.com/user-attachments/assets/71a9f361-7685-4188-83c3-099a009b6b81" height="80%" width="80%" alt="alt="sEMG recording" >
</p>

## Setup

```shell
# Install [git-lfs](https://git-lfs.github.com/) (for pretrained checkpoints)
git lfs install

# Clone the repo, setup environment, and install local package
git clone git@github.com:joe-lin-tech/emg2qwerty.git ~/emg2qwerty
cd ~/emg2qwerty
conda env create -f environment.yml
conda activate emg2qwerty
pip install -e .

# Download the dataset, extract, and symlink to ~/emg2qwerty/data
cd ~ && wget https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz
tar -xvzf emg2qwerty-data-2021-08.tar.gz
ln -s ~/emg2qwerty-data-2021-08 ~/emg2qwerty/data
```

## Data

The dataset consists of 1,136 files in total - 1,135 session files spanning 108 users and 346 hours of recording, and one `metadata.csv` file. Each session file is in a simple HDF5 format and includes the left and right sEMG signal data, prompted text, keylogger ground-truth, and their corresponding timestamps. `emg2qwerty.data.EMGSessionData` offers a programmatic read-only interface into the HDF5 session files.

To load the `metadata.csv` file and print dataset statistics,

```shell
python scripts/print_dataset_stats.py
```

<p align="center">
  <img src="https://user-images.githubusercontent.com/172884/131012947-66cab4c4-963c-4f1a-af12-47fea1681f09.png" alt="Dataset statistics" height="50%" width="50%">
</p>

To re-generate data splits,

```shell
python scripts/generate_splits.py
```

The following figure visualizes the dataset splits for training, validation and testing of generic and personalized user models. Refer to the paper for details of the benchmark setup and data splits.

<p align="center">
  <img src="https://user-images.githubusercontent.com/172884/131012465-504eccbf-8eac-4432-b8aa-0e453ad85b49.png" alt="Data splits">
</p>

To re-format data in [EEG BIDS format](https://bids-specification.readthedocs.io/en/stable/04-modality-specific-files/03-electroencephalography.html),

```shell
python scripts/convert_to_bids.py
```

## Training

Generic user model:

```shell
python -m emg2qwerty.train \
  user=generic \
  trainer.accelerator=gpu trainer.devices=8 \
  --multirun
```

Personalized user models:

```shell
python -m emg2qwerty.train \
  user="single_user" \
  trainer.accelerator=gpu trainer.devices=1
```

If you are using a Slurm cluster, include "cluster=slurm" override in the argument list of above commands to pick up `config/cluster/slurm.yaml`. This overrides the Hydra Launcher to use [Submitit plugin](https://hydra.cc/docs/plugins/submitit_launcher). Refer to Hydra documentation for the list of available launcher plugins if you are not using a Slurm cluster.

## Testing

Greedy decoding:

```shell
python -m emg2qwerty.train \
  user="glob(user*)" \
  checkpoint="${HOME}/emg2qwerty/models/personalized-finetuned/\${user}.ckpt" \
  train=False trainer.accelerator=cpu \
  decoder=ctc_greedy \
  hydra.launcher.mem_gb=64 \
  --multirun
```

Beam-search decoding with 6-gram character-level language model:

```shell
python -m emg2qwerty.train \
  user="glob(user*)" \
  checkpoint="${HOME}/emg2qwerty/models/personalized-finetuned/\${user}.ckpt" \
  train=False trainer.accelerator=cpu \
  decoder=ctc_beam \
  hydra.launcher.mem_gb=64 \
  --multirun
```

The 6-gram character-level language model, used by the first-pass beam-search decoder above, is generated from [WikiText-103 raw dataset](https://huggingface.co/datasets/wikitext), and built using [KenLM](https://github.com/kpu/kenlm). The LM is available under `models/lm/`, both in the binary format, and the human-readable [ARPA format](https://cmusphinx.github.io/wiki/arpaformat/). These can be regenerated as follows:

1. Build kenlm from source: <https://github.com/kpu/kenlm#compiling>
2. Run `./scripts/lm/build_char_lm.sh <ngram_order>`

## License

emg2qwerty is CC-BY-NC-4.0 licensed, as found in the LICENSE file.

## Citing emg2qwerty

```
@misc{sivakumar2024emg2qwertylargedatasetbaselines,
      title={emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography},
      author={Viswanath Sivakumar and Jeffrey Seely and Alan Du and Sean R Bittner and Adam Berenzweig and Anuoluwapo Bolarinwa and Alexandre Gramfort and Michael I Mandel},
      year={2024},
      eprint={2410.20081},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2410.20081},
}
```
