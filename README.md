# CardioAI

Research implementation accompanying **CardioAI: Improving Multi-Label ECG Classification through LLM-Guided Deep Learning Optimization**.

This release candidate contains the revised patient-disjoint classification experiments. It excludes raw ECG data, patient-level predictions, checkpoints, private clinical data and obsolete training scripts. It is research software, not a clinical diagnostic tool.

## Setup

Use Python 3.10 or later and a CUDA-enabled PyTorch installation appropriate for your GPU. Install the required dependencies using `pip install -r requirements.txt`. The original experiments used GPU training; exact package versions other than Optuna have not been recovered. For fresh LLM search, install Ollama and run `ollama pull llama3`.

Download PTB-XL v1.0.3 from https://physionet.org/content/ptb-xl/1.0.3/ under its own data license. Set `PTBXL_ROOT` to the directory containing `ptbxl_database.csv`, `scp_statements.csv` and `records500`. On Windows Command Prompt: `set PTBXL_ROOT=C:\path\to\ptb-xl`. Run all commands from this repository root in a fresh working directory.

## Preprocessing

```sh
python ptbxl_preprocessing_corrected.py
python ptbxl_preprocessing_amplitude.py
python ptbxl_preprocessing_train_standardized.py
```

The first script creates reference manifests and filtered, per-record normalized intermediate files for all folds (including fold 10); these are not used for model training. The amplitude-preserving stage processes train/validation, then training-derived standardization fits only training data. Expected counts: 17,084 train, 2,146 validation, 2,158 test. Training uses folds 1-8; validation uses fold 9. Fold 10 is excluded from fitting and selection.

## Architectural ablation

```sh
python ptbxl_baseline_auroc.py
python ptbxl_b6a_multiscale_residual.py
python ptbxl_b6b_channel_attention.py
python ptbxl_b6c_class_specific_attention.py
```

## Reproduce recorded search configurations

The recommended route for reproducing the published configurations is replay, rather than asking an LLM to generate them again. The aggregate recorded histories contain 20 LLM, 12 Bayesian and 13 random trials; the formal comparison uses the first 10 of each relevant method. Random trials are included because the original evaluation scripts depend on them.

```sh
python replay_trials.py --method llm
python replay_trials.py --method bayesian
python replay_trials.py --method random
```

Use `--resume` to continue interrupted replay. New checkpoints and metrics are generated locally. Results can differ with hardware and software versions.

For a fresh search (alternative to replay, not in the same results directory), the original LLM controller is `ptbxl_b7_llm_optimization_v1.py`; the refined controller is `ptbxl_b7_llm_optimization.py`. The original experiment used v1 for the first nine trials and resumed with v2 after nine completed trials, with a planned budget of 20 throughout. Fresh LLM proposals are not guaranteed to match the recorded configurations. Bayesian and random controllers are also included. The downstream historical evaluation scripts assume recorded trial identities and counts; do not use them unchanged for a new search.

## Validation and ensembles

```sh
python ptbxl_b7_evaluate_metrics.py --trials 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
python ptbxl_e8a_evaluate.py --method random
python ptbxl_e8a_evaluate.py --method bayesian
python ptbxl_e7a_equal_ensemble.py
python ptbxl_e7b_diversity_selection.py
python ptbxl_e7cd_weighted_ensemble.py --budget 100
python ptbxl_e8b_ensemble.py --budget 100
python ptbxl_e9_reproducibility.py
```

The historical ensemble scripts exclude LLM trials 7, 10 and 19 because their original checkpoints duplicated earlier trials. The diagnostic script can check this on replayed checkpoints. If replay produces different weights, the historical exclusions and fixed trial identities must be understood as reproducing the original protocol, not a general-purpose selection algorithm.

## Independent evaluation

After completing all validation-based selection:

```sh
python ptbxl_e10_preprocess_test.py
python ptbxl_e10_independent_evaluation.py --check-only
python ptbxl_e10_independent_evaluation.py --evaluate
```

The check-only step freezes the selected configurations, checkpoint hashes, ensemble weights and thresholds. Do not modify the plan based on test performance. The evaluation script produces aggregate metrics and patient-cluster bootstrap intervals. Only load trusted locally generated checkpoints.

## Reported results

`reported_results/` contains aggregate original experiment histories and test metrics, not newly generated results. Reference test macro-AUROC 93.24%; optimized individual 93.29%; unrestricted ensemble 93.78%; two-million-budget ensemble 93.62% (macro-F1 76.44%).

## Explainability and clinical reports

The manuscript's clinical assessment and example explanations were obtained with the original model, not the revised ensemble. This package does not reproduce that assessment or the original LLM report generation; the original report-generation implementation is unavailable. The incomplete exploratory ensemble explainability experiment is not included. Do not interpret the classification code as reproducing the clinical assessment.

## Release checks and license

The original Apache 2.0 license is retained. Confirm author approval before publishing. The package has undergone static Python syntax checks only, not end-to-end training or evaluation. Original algorithms are retained; packaging changes include portable data paths, a recorded-configuration replay helper and documentation. Generated files are excluded through `.gitignore`.
