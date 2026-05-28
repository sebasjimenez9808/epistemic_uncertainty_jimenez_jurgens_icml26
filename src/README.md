# Epistemic uncertainty estimation methods are fundamentally incomplete

Code accompanying the paper *"Epistemic uncertainty estimation methods are fundamentally incomplete"*. This repository contains the minimal
source needed to reproduce every experiment and figure reported in the
paper.

---

## 1. Installation

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

CUDA-enabled PyTorch wheels are pinned in `requirements.txt`. Replace
with CPU wheels if no GPU is available.

## 2. Repository layout

```
.
├── scripts/                 # entry points
│   ├── run_experiment.py                argparse CLI; one model / one dataset / one seed.
│   │                                    Single Python entry point for every experiment.
│   ├── presentation_plots.py            regenerates every figure in the paper
│   ├── running_example.bat              full Windows pipeline across models / seeds / sizes
│   ├── running_experiments_example.sh   parallel launcher: MCDropout + HMC + Laplace + ViELBO
│   └── running_binary.sh                sequential DeepEnsemble sweep on binary_data
├── src/                     # model code (do not modify)
│   ├── distributions/               base/normal/GP posterior distributions
│   ├── losses/                      NLL, EDL (NIG), GP losses, binary loss
│   ├── models/
│   │   ├── architectures/           MLP, Bayesian, GP, ResNet backbones
│   │   ├── bayesian/                BNN-VI (ViELBONet), HMC, Laplace
│   │   ├── ensemble/                Deep ensemble / Bootstrap / Reference, MC-Dropout
│   │   ├── evidential/              Deep Evidential Regression (EDL)
│   │   ├── gp/                      Variational GP
│   │   ├── hamiltonian/             HMC samplers & utilities
│   │   ├── callbacks/               Lightning callbacks (EDL, GP, Laplace, HMC)
│   │   ├── data_models/             toy data (sine / binary / cubic) + taxi data
│   │   ├── parameters_models/       Pydantic ModelConfig
│   │   ├── plots/                   ModelManager / DataPlots helpers
│   │   └── uncertainty_measures/    aleatoric / epistemic decompositions
│   ├── utils/                       seed manager, sampler, formatters, models_config
│   └── comparative_metrics/         ground-truth & predictive-performance helpers
├── plots/                   # plotting library used by presentation_plots.py
├── external_data/           # taxi CSVs (see external_data/README.md)
├── requirements.txt
└── README.md
```

All entry-point scripts prepend the repository root to `sys.path`, so
commands must be run from this directory:

```bash
python scripts/run_experiment.py ...
```

## 3. Reproducing the experiments

### 3.1 Synthetic datasets (`sine_data`, `binary_data`)

`scripts/run_experiment.py` is the only Python entry point. It runs one
model on one synthetic dataset for one seed and writes its results to

```
experiments_results/<dataset>/<model_type>/<model>/N=<n>/seed_<s>/...json
```

The full sweep used in the paper is encoded in
[`scripts/running_example.bat`](scripts/running_example.bat). It loops
over seeds `{50,100,…,750}`, training sizes `{250,1000}`, and runs every
method (`DeepEnsemble`, `MCDropoutNet`, `ViELBONet`, `GP`, `EDL`,
`HMCNet`, `LaplaceNet`). Representative single runs:

```bash
# Sine-data regression with Deep Ensemble
python scripts/run_experiment.py \
    --model DeepEnsemble --model_type mlp --dataset sine_data \
    --learning_rate 0.009 --prediction_samples 10 \
    --seed_train 42 --n_samples_train 500 --batch_size 64 \
    --max_epochs 1000 --early_stopping False \
    --accelerator cpu --devices 1

# Binary classification with MC-Dropout
python scripts/run_experiment.py \
    --model MCDropoutNet --model_type mlp --dataset binary_data \
    --learning_rate 0.009 --dropout_rate 0.1 \
    --seed_train 42 --n_samples_train 1000 --batch_size 64 \
    --max_epochs 1000 --early_stopping False \
    --accelerator cpu --devices 1
```

Every CLI flag has a sensible default — see `python scripts/run_experiment.py --help`.

### 3.2 Taxi data

The taxi runs are launched in parallel via the bash scripts:

```bash
bash scripts/running_experiments_example.sh   # MCDropoutNet + HMC + Laplace + ViELBO
```

The binary classification experiment is launched the same way:

```bash
bash scripts/running_binary.sh
```

All `running_*.sh` scripts call `scripts/running_in_script.py`, whose
default `CONFIG` block at the bottom of the file documents every
hyper-parameter.

### 3.3 Taxi data input

The taxi experiments expect `external_data/train_non_outliers.csv` and
`external_data/test.csv`. They are not committed to the repository — see
[`external_data/README.md`](external_data/README.md) for the expected
schema and provenance.

## 4. Reproducing the figures

The results needed to reproduce the figures will be stored in JSONs in `experiments_results/`.

## 5. Pre-trained models

Training is comparatively cheap (minutes on a single GPU per run), so no
pre-trained checkpoints are distributed.

## 6. Citation

If you use this code, please cite the accompanying paper.
