# Final Project: Keystroke Prediction from sEMG Signals

**Course:** Neural Networks & Deep Learning, ECE C147A/C247A, UCLA, Fall Quarter 2026
**Instructor:** Prof. Suhas Diggavi (Handout #18, Thursday, November 5, 2026)
**Due:** Monday, Dec 7, 2026, 11:59 PM PST

---

## Quick Reference (for Claude Code)

| Item | Value |
|---|---|
| Task | Predict QWERTY keystroke sequences from sEMG signals |
| Dataset | Meta Reality Labs `emg2qwerty` |
| Required subject | ID **#89335547** (single user) |
| Data download (single subject) | https://ucla.box.com/s/3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg |
| Baseline repo (course fork) | https://github.com/Calvin-Pang/emg2qwerty |
| Official repo (full dataset) | https://github.com/facebookresearch/emg2qwerty |
| Paper | https://arxiv.org/abs/2410.20081 |
| Required splits | `config/user/single_user.yaml` in the course fork (do not change) |
| Loss | CTC loss (already implemented in codebase) |
| Metric | Character Error Rate (CER), lower is better |
| Baseline | TDS model, ~1 hr on Colab for 40 epochs, ~30% validation CER |
| Setup notebook | `Colab setup.ipynb` in the course fork |
| Input shape | $(T_{in}, N, B=2, C=16)$ |
| Output shape | $(T_{out}, N, \text{num\_classes})$, includes a null/blank class |
| Frameworks allowed | Any (PyTorch, PyTorch Lightning, TensorFlow, JAX, etc.) |
| Group size | Up to 4 people, or individual |
| Compute | Google Cloud Education Credits (claim via Bruin Learn) |
| Write-up | Max 7 pages, NeurIPS 2024 template, `final` option |

**Hard requirements:** complete task (a) (must include at least one recurrent model compared against the baseline) **plus at least one** of directions (b) through (f). Use validation set for model/hyperparameter selection and test set only for final evaluation.

---

## Overview

This final project applies course skills to a practical research application, with an emphasis on exploring architectures beyond CNNs. In addition to CNNs, students may explore RNNs, CNN+RNN hybrids, Transformers, and other architectures not explicitly covered in class that are easy to implement with PyTorch, JAX, etc. Any deep learning framework may be used (PyTorch, PyTorch Lightning, TensorFlow, JAX, etc.). The course assumes students already understand training principles such as backpropagation and optimization, so using these packages is encouraged.

Students may work in groups of up to (and including) 4 people, or individually. Teammates can be found via Piazza's Search for Teammates feature (https://support.piazza.com/support/solutions/articles/48001158117-search-for-teammates). Google Cloud Education Credits are provided for GPU computation; see Bruin Learn for instructions on claiming and using them.

## Introduction

The course has worked extensively with computer vision data. This project extends those concepts to sequential temporal data through the task of predicting QWERTY keystrokes from surface electromyography (sEMG) signals. sEMG is a non-invasive technique that records electrical activity from muscles and holds promise for neural interfaces supporting movement and communication, including for people with amputations or paralysis.

The project uses the `emg2qwerty` dataset released by Meta Reality Labs, which contains synchronized sEMG recordings and ground-truth keystrokes from a QWERTY keyboard [2]. Dataset details are in the accompanying paper: https://arxiv.org/abs/2410.20081.

## Dataset

The `emg2qwerty` dataset consists of preprocessed sEMG signals recorded from both wrists and the corresponding ground-truth key logger sequence.

- Each participant wore sEMG recording bands on the left and right wrists.
- Each band recorded from **16 electrode channels** at a **2 kHz sampling rate** (2000 samples per second).
- Participants typed while wearing the bands; struck keys and their timestamps were recorded.
- The dataset therefore contains simultaneous sEMG signals from **32 total channels** plus corresponding key presses (Figure 1 in the handout visualizes sEMG from both hands alongside ground-truth key presses).
- Data are released as **hdf5 files**, and **each hdf5 file corresponds to a single experimental session**.

The full dataset contains 108 users and 346 hours of recordings, which may require substantial compute. **The baseline project only requires training on a single subject (ID #89335547)**, downloadable from https://ucla.box.com/s/3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg. Maximum credit is achievable through thorough experiments on this subject alone, but exploring additional subjects or the full dataset is welcome. The full dataset is available via the official repo: https://github.com/facebookresearch/emg2qwerty.

## Task Inputs and Outputs

The objective is to correctly predict typed keystrokes from a sequence of sEMG signals. The pipeline takes input sEMG signals

$$
x \in \mathbb{R}^{T_{in} \times N \times B \times C}
$$

and predicts an output character probability sequence

$$
\hat{y} \in \mathbb{R}^{T_{out} \times N \times \text{num\_classes}}
$$

where:

- $T_{in}$ is the temporal length of the input sEMG signal,
- $N$ is the batch size,
- $B$ is the number of EMG recording bands ($B = 2$),
- $C$ is the number of electrode channels per band ($C = 16$),
- $T_{out}$ is the temporal length of the model output.

The output character sequence may contain both typed characters and the **null character** (indicating nothing was typed at that time).

The ground-truth labels $y \in \mathbb{R}^{T \times N}$ are the class indices for the $T$ non-null characters within the input window $T_{in}$. Because in general $T \neq T_{out}$, this is not a simple classification task, so the **CTC loss** [1] is recommended.

### CTC Loss

Connectionist Temporal Classification (CTC), proposed in 2006 [1], addresses classification on **unsegmented** sequential data, such as this task where labels are characters typed at arbitrary timestamps. In a segmented setup, one would instead create uniform time intervals with a ground-truth character per segment, which is not ideal here. CTC loss is **already implemented in the codebase**, but deeper reading is encouraged (e.g., https://distill.pub/2017/ctc/).

## Model Evaluation

Models are evaluated with the **Character Error Rate (CER)**:

$$
\text{CER} = \frac{S + D + I}{N_{char}}
$$

where $S$ is the number of substitutions, $D$ the number of deletions, $I$ the number of insertions, and $N_{char}$ the total number of characters.

## Training and Evaluating a Baseline Model

- Baseline implementation: https://github.com/Calvin-Pang/emg2qwerty
- The repo includes a Google Colab setup notebook. To train the base **TDS model** (see [2]) on a single subject, follow `Colab setup.ipynb`.
- Reference result: training on a single subject (the one with the most data) took about **1 hour on Google Colab for 40 epochs** and achieved a **validation CER of 30%**.

## Project Requirements and Suggested Directions

Each project must complete **required task (a)** and explore **at least one additional direction from (b) through (f)**. Students may also propose their own experimental direction.

### (a) Required: Architecture Comparison

Train, evaluate, and compare different neural network architectures on subject **#89335547**. You **must** experiment with **at least one recurrent architecture** (e.g., RNN, LSTM, or GRU) and compare it against the provided baseline. Additional architectures such as CNN+RNN hybrids or Transformers are encouraged.

The data for subject #89335547 is already split into train/val/test at https://github.com/Calvin-Pang/emg2qwerty/blob/main/config/user/single_user.yaml. **Use these splits.** Use the **validation set** for model and hyperparameter selection and the **test set** for final evaluation.

### (b) Data Preprocessing and Augmentation

Experiment with different data preprocessing or augmentation techniques and investigate their effects on CER.

### (c) Channel Ablation

How many channels are needed for good decoding performance? Investigate the relationship between the number of electrode channels and CER.

### (d) Training Data Efficiency

How much training data is needed for good decoding performance? Investigate the relationship between the amount of training data and CER.

### (e) Sampling Rate

How fast does sEMG need to be sampled for good performance? Investigate the relationship between sampling rate and CER.

### (f) Further Exploration

Alternative research directions are allowed, provided they include meaningful experiments and analysis comparable in scope to (b) through (e).

**Guiding principle:** meaningful experimental comparisons and analysis of *why* approaches succeed or fail matter more than the number of models or methods evaluated.

## Project Logistics

### Submittables

- A write-up of **no more than 7 pages**. The Contribution Statement, AI Usage Statement, and References are **excluded** from the page count. Being under the limit is fine.
- **Code** must also be submitted so results can be validated.
- The write-up must use the **NeurIPS 2024 template**: https://media.neurips.cc/Conferences/NeurIPS2024/Styles.zip
- To remove line numbers, change the package line at the top of the `.tex` file to:

  ```latex
  \usepackage[final]{neurips_2024}
  ```

### Write-up Sections

1. **Abstract:** brief description of what was done and the results observed.
2. **Introduction:** do *not* formulate the general sEMG decoding problem (everyone knows it). Instead, set up and motivate the specific research questions and techniques pursued (e.g., minimizing single-subject CER, or maximizing generalization with minimal data, and why that matters). End with a brief summary of the work, preferably as **bullet points** highlighting key approaches, experiments, and findings rather than just listing methods.
3. **Methods:** architectures, data preprocessing, and other techniques used.
4. **Results:** results of the experiments.
5. **Discussion:** insights gained, e.g., what produced good performance and hypotheses for why.
6. **Contribution Statement:** each member's contributions, including model implementation, experimental design, analysis, and report preparation. All members are expected to actively participate and understand the submitted work.
7. **AI Usage Statement:** clearly disclose whether and how AI-assisted tools (e.g., ChatGPT, Claude, Gemini) were used, specifying tools and their roles. If none were used, state so explicitly.
8. **References:** references used in the write-up.

## Grading

Graded out of **20 points**. Section points sum to more than 20, but the final score is **capped at 20**. Aim to do well in all areas.

| Category | Points | Criteria |
|---|---|---|
| Creativity | 7 | How creative/diverse is the approach? Are various architectures and algorithms tried? Are multiple directions explored? |
| Insight | 7 | Does the project reveal why approaches worked or did not? Is there reasonable explanation or intuition for the results (not blindly applying algorithms and comparing)? |
| Performance | 6 | Does the project achieve relatively good performance? How do different algorithms compare? |
| Write-up | 4 | Are approach, insight, and results clearly presented and explained? |

Total available: 24 (capped at 20).

## Use of AI Tools

AI-assisted tools may be used for debugging, writing assistance (language editing and polishing), etc., subject to course policies. However, **all students are responsible for understanding, validating, and explaining** the methods, experiments, and results submitted. Course staff may request additional details or verification, such as an **individual oral examination**, to assess understanding and contributions.

## References

[1] Alex Graves, Santiago Fernández, Faustino Gomez, and Jürgen Schmidhuber. Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. Volume 2006, pages 369–376, 2006.

[2] Viswanath Sivakumar, Jeffrey Seely, Alan Du, Sean R. Bittner, Adam Berenzweig, Anuoluwapo Bolarinwa, Alexandre Gramfort, and Michael I. Mandel. emg2qwerty: A large dataset with baselines for touch typing using surface electromyography, 2024.
