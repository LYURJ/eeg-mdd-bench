# EEG MDD Bench

A subject-independent benchmark for classifying major depressive disorder (MDD) and healthy controls (HC) from eyes-closed resting EEG. The benchmark evaluates band power with a linear SVM, Riemannian tangent-space features with logistic regression, and EEGNet on the same cohorts under the same protocols. Each participant receives one held-out score per model and protocol.

[Quick start](#quick-start) · [Within-cohort results](#within-cohort-results) · [Cross-dataset results](#cross-dataset-results) · [Dataset access](#dataset-access)

## Why split by participant?

Five minutes of EEG gives 75 non-overlapping four-second windows. If 60 windows go into training and the other 15 into testing, all 15 test windows come from someone the model has already seen. A model can recognize stable features of that person's EEG and recover their training label. Accuracy measured this way can overstate performance on a new participant. [Brookshire et al., 2024](https://doi.org/10.3389/fnins.2024.1373515)

The benchmark assigns participants to folds before windowing. Every recording and window from one person stays in the same partition within a fold. Each fit estimates its scaling parameters, Riemannian reference covariance and EEGNet channel statistics using training participants only.

## Evaluation protocols

The fold sizes below illustrate the Mumtaz cohort of 54 participants. Both datasets have results under all four within-cohort protocols. Five- and ten-fold splits are stratified by diagnosis, and each participant appears in the test set exactly once.

| Protocol | Training and test sets | What it measures |
|---|---|---|
| Subject-independent five-fold | Train on 43–44 people, test on 10–11, repeat five times | Performance of a fixed model on new people from the same cohort |
| Subject-independent ten-fold | Train on 48–49 people, test on 5–6, repeat ten times | Within-cohort performance with about 90% of participants available for training |
| Leave-one-subject-out (LOSO) | Train on 53 people, test on one, repeat 54 times | Performance on each unseen person with hyperparameters fixed in advance |
| Nested LOSO | Hold out one person for testing. Within the remaining 53, train on 52 and validate on one at a time. Refit on 53 after selection. | Performance of the full hyperparameter-selection and training procedure on new people |
| Cross-dataset | Train on one entire cohort and test on the other, then reverse the direction | Transfer of both score ranking and the fixed decision threshold across cohorts and acquisition settings |

A single LOSO test fold contains one person. To calculate AUROC, pool the outer held-out scores across all participants. Using these same outer scores to choose hyperparameters would bias the estimate. Nested LOSO makes that choice inside each outer training set. [Varma and Simon, 2006](https://doi.org/10.1186/1471-2105-7-91)

## Within-cohort results

Models were trained and tested separately within Mumtaz (54 people, 28 MDD and 26 HC) and MODMA (53 people, 24 MDD and 29 HC). BA denotes balanced accuracy. The AUROC intervals are stratified participant-level bootstrap intervals based on 2,000 resamples of the held-out scores. MDD is the positive class, and the decision-score threshold is zero. [Full-precision results, including sensitivity and specificity](results/within-cohort-metrics.json)

| Protocol | Model | Mumtaz AUROC (95% CI) | Mumtaz BA | MODMA AUROC (95% CI) | MODMA BA |
|---|---|---:|---:|---:|---:|
| Five-fold | Band power + linear SVM | 0.834 (0.713–0.931) | 0.758 | 0.578 (0.425–0.730) | 0.606 |
| Five-fold | Riemannian tangent space + logistic regression | 0.709 (0.566–0.849) | 0.701 | 0.619 (0.464–0.777) | 0.598 |
| Five-fold | EEGNet | 0.885 (0.779–0.966) | 0.791 | 0.632 (0.476–0.784) | 0.629 |
| Ten-fold | Band power + linear SVM | 0.845 (0.723–0.938) | 0.740 | 0.546 (0.391–0.694) | 0.568 |
| Ten-fold | Riemannian tangent space + logistic regression | 0.670 (0.525–0.810) | 0.647 | 0.698 (0.546–0.839) | 0.636 |
| Ten-fold | EEGNet | 0.809 (0.676–0.913) | 0.718 | 0.624 (0.467–0.776) | 0.616 |
| LOSO | Band power + linear SVM | 0.841 (0.718–0.934) | 0.740 | 0.565 (0.404–0.717) | 0.568 |
| LOSO | Riemannian tangent space + logistic regression | 0.674 (0.522–0.826) | 0.684 | 0.638 (0.478–0.790) | 0.581 |
| LOSO | EEGNet | 0.902 (0.805–0.974) | 0.791 | 0.659 (0.497–0.806) | 0.709 |
| Nested LOSO | Band power + linear SVM | 0.898 (0.797–0.974) | 0.852 | 0.533 (0.365–0.693) | 0.509 |
| Nested LOSO | Riemannian tangent space + logistic regression | 0.650 (0.500–0.797) | 0.606 | 0.490 (0.326–0.652) | 0.501 |
| Nested LOSO | EEGNet | 0.887 (0.777–0.974) | 0.773 | 0.659 (0.497–0.806) | 0.709 |

Five- and ten-fold runs for both datasets used the same Linux CPU environment. For both LOSO protocols, EEGNet used an RTX 2080 Ti and the classical models ran on CPU. Fixed-parameter protocols used C = 1, 20 EEGNet epochs and seed 42. Nested LOSO selected C from 0.1, 1 and 10 or the EEGNet checkpoint at epoch 10 or 20 within each outer training set.

In MODMA, each outer fold reserved one person for testing. Each inner fold then used 51 people for training and one for validation, giving 2,756 inner splits. All 53 outer folds selected epoch 20 for EEGNet, so its nested and fixed-epoch LOSO scores coincide. [Mumtaz LOSO results and hyperparameter selection frequencies](reference/mumtaz-loso-v0.2/README.md)

### Original Mumtaz five-fold reference

The original Mac five-fold run and the Linux five-fold rerun used identical participant assignments. The server five- and ten-fold results above use PyTorch 2.4.1. The original Mac run used PyTorch 2.15.0. The 54 participants contributed 4,031 eyes-closed windows. [Original five-fold metrics](reference/mumtaz-v0.1/metrics.csv)

| Model | Original Mac five-fold AUROC / BA | Linux five-fold AUROC (95% CI) | Five-fold BA | Linux ten-fold AUROC (95% CI) | Ten-fold BA |
|---|---:|---:|---:|---:|---:|
| Band power + linear SVM | 0.834 / 0.758 | 0.834 (0.713–0.931) | 0.758 | 0.845 (0.723–0.938) | 0.740 |
| Riemannian tangent space + logistic regression | 0.709 / 0.701 | 0.709 (0.566–0.849) | 0.701 | 0.670 (0.525–0.810) | 0.647 |
| EEGNet | 0.839 / 0.790 | 0.885 (0.779–0.966) | 0.791 | 0.809 (0.676–0.913) | 0.718 |

## Cross-dataset results

Each direction uses a single fit on the source cohort and tests every participant in the target cohort. Both directions use the same prespecified hyperparameters, training-set normalization, seed and decision threshold as the fixed-parameter within-cohort experiments. EEGNet used the RTX 2080 Ti. Confidence intervals resample target participants within diagnostic group and are conditional on the fitted model.

| Train → test | Model | AUROC (95% CI) | BA | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|
| Mumtaz → MODMA | Band power + linear SVM | 0.477 (0.313–0.642) | 0.463 | 0.167 | 0.759 |
| Mumtaz → MODMA | Riemannian tangent space + logistic regression | 0.497 (0.332–0.648) | 0.502 | 0.625 | 0.379 |
| Mumtaz → MODMA | EEGNet | 0.524 (0.364–0.681) | 0.546 | 0.333 | 0.759 |
| MODMA → Mumtaz | Band power + linear SVM | 0.444 (0.286–0.606) | 0.549 | 0.714 | 0.385 |
| MODMA → Mumtaz | Riemannian tangent space + logistic regression | 0.423 (0.273–0.585) | 0.391 | 0.321 | 0.462 |
| MODMA → Mumtaz | EEGNet | 0.747 (0.611–0.883) | 0.500 | 0.000 | 1.000 |

EEGNet reached an AUROC of 0.902 under LOSO within Mumtaz and 0.524 when trained on Mumtaz and tested on MODMA. All three AUROC intervals in the latter direction include 0.5. In the reverse direction, EEGNet reached an AUROC of 0.747 but classified all 54 Mumtaz participants as HC at the fixed threshold, giving zero sensitivity and a BA of 0.500. A drop across cohorts demonstrates a limit on transfer. Diagnosing leakage requires inspecting the split, fitting and selection steps.

## Quick start

Run these commands from a checkout with Python 3.10 or later. All three baselines support CPU execution.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
eeg-mdd-bench demo --out runs/first-demo
eeg-mdd-bench audit runs/first-demo/splits.csv
```

The demo generates two synthetic cohorts of 12 participants each, runs within-cohort five-fold evaluation and tests both cross-dataset directions. Read `metrics.csv` for scores and the `synthetic` flag in `run.json` for data provenance. Use a new output directory for each run.

## Dataset access

### Mumtaz v2

Wajid Mumtaz released the dataset in 2016 under CC BY 4.0. The loader reads the official version metadata, checks the inventory fingerprint and caches it in the data directory when writable. Downloads are verified by size and MD5 and can be resumed by rerunning the command. An existing directory of original EDF files can also be supplied to `--mumtaz`. [Official Figshare dataset, version 2](https://doi.org/10.6084/m9.figshare.4244171.v2)

The release lists 64 eyes-closed EDF entries. Six lack a Figshare-computed checksum. Two additional pairs have identical file contents and ambiguous participant assignments, so the benchmark excludes both members of each pair. The resulting reference cohort contains 54 people. Numbering restarts within each diagnostic group, so the loader combines the group and original identifier to distinguish participants. Each run writes a local inclusion ledger. An incomplete local copy can yield a different cohort.

```bash
eeg-mdd-bench fetch-mumtaz --out data/mumtaz-v2
eeg-mdd-bench run --mumtaz data/mumtaz-v2 --out runs/mumtaz-fivefold
eeg-mdd-bench run --mumtaz data/mumtaz-v2 --protocol kfold --folds 10 --out runs/mumtaz-tenfold
eeg-mdd-bench run --mumtaz data/mumtaz-v2 --protocol loso --out runs/mumtaz-loso
```

Ten-fold evaluation requires at least ten participants in each diagnostic group.

### MODMA 128-channel resting EEG

Apply to the MODMA project at Lanzhou University, accept its data-use agreement and obtain approval before extracting the files in your authorized environment. Pass the original resting-state MAT files and their participant workbook together in the `--modma` directory. The loader reads the workbook's `subject id` and `type` columns, preserves leading zeros and checks participant-to-recording assignments, 250 Hz sampling and 128- or 129-row electrode matrices. Set `--modma-unit` to the unit of your export (`uV` or `V`). The example uses microvolts. [Official MODMA access application](https://modma.lzu.edu.cn/data/application/)

```bash
eeg-mdd-bench run --mumtaz data/mumtaz-v2 --modma data/modma-rest \
  --modma-unit uV --protocol all --out runs/both-sites
```

`all` runs within-cohort five-fold evaluation on both datasets and both directions of external testing. Use `--protocol cross` to run the external tests alone.

## Signal processing, models and statistics

- **Signals.** The shared montage uses F3, F4, C3, C4, P3, P4, O1 and O2. The approximate HydroCel equivalents are E24, E124, E36, E104, E52, E92, E70 and E83, respectively. The loader converts Mumtaz EDF amplitudes to microvolts. Each recording is average-referenced over the eight channels, filtered at 1–40 Hz with a fourth-order forward–backward Butterworth filter, resampled to 128 Hz by polyphase resampling and cut into four-second non-overlapping windows. Incomplete final windows are discarded. Missing electrodes, flat channels and non-finite signals raise an error. [HydroCel electrode mapping](https://pmc.ncbi.nlm.nih.gov/articles/PMC13427779/)
- **Splits.** Participants are indexed by cohort and participant ID. The default seed for stratified splits is 42. The cross-dataset protocol fits normalization on the source cohort and fixes the threshold and epoch count in advance. Before fitting, the pipeline checks for identical files and byte-identical decoded signals. Linking distinct recordings assigned different identifiers to the same person requires acquisition records.
- **Band power + linear SVM.** Compute a Welch power spectrum per window using two-second segments. Integrate power over five left-closed, right-open bands spanning 1–4, 4–8, 8–13, 13–30 and 30–40 Hz. Take log power, average within each participant, standardize using the training participants and fit the linear SVM.
- **Riemannian tangent space + logistic regression.** Project the average-referenced signal onto a seven-dimensional orthonormal contrast basis. Estimate an OAS shrinkage covariance per window and take the arithmetic mean within each person. Fit the tangent-space reference using the affine-invariant Riemannian mean of the training covariances, then standardize and fit L2 logistic regression. [pyRiemann](https://pyriemann.readthedocs.io/)
- **EEGNet.** The PyTorch implementation uses EEGNet-8,2, Adam with a learning rate of 0.001, batch size 32 and dropout 0.5. Training participants contribute equally to channel normalization and each supplies eight sampled windows per epoch. At inference, the participant's score is the mean logit over all their windows. The default is 20 epochs on real data and two in the demo. [EEGNet paper](https://doi.org/10.1088/1741-2552/aace8c)
- **Uncertainty and paired comparisons.** Confidence intervals condition on the observed held-out scores and exclude variability from retraining or generating new splits. For fixed external test cohorts the reporting code also computes all three pairwise AUROC differences with paired bootstrap intervals and exact McNemar tests. The exploratory p-values are unadjusted for multiple comparisons.

## Audit and reproduce a run

```bash
eeg-mdd-bench audit runs/mumtaz-fivefold/splits.csv
eeg-mdd-bench report runs/mumtaz-fivefold/predictions.csv --out runs/rebuilt-tables
python -m unittest discover -s tests -v
```

The audit accepts custom CSV files with `fold,role,dataset,subject` columns. Valid roles are `train`, `val` and `test`. A participant assigned to more than one role within the same experiment, fold and cohort triggers a nonzero exit code. Use `protocol,train_site,test_site` to distinguish experiments in a combined file. Use a consistent participant identifier across that person's recordings and windows.

| Local output | Contents |
|---|---|
| `splits.csv` | Training and test participants in each fold |
| `recordings.csv`, `mumtaz_cohort.csv` | Original recording checksums, units and cohort inclusion decisions |
| `predictions.csv` | Participant, fold, label, window count, model, decision score and predicted class |
| `metrics.csv`, `table.tex` | AUROC with a 95% interval and balanced accuracy. The CSV also includes sensitivity and specificity. |
| `paired_comparisons.csv` | Paired comparisons on fixed external test cohorts |
| `run.json` | Protocol, training epochs, seed, software versions and implementation fingerprint |

### Nested LOSO

```bash
eeg-mdd-bench run --protocol nested-loso --mumtaz data/mumtaz-v2 \
  --epochs 20 --threads 1 --workers 5 --out runs/mumtaz-nested-loso-cpu-v0.2
```

For Mumtaz, hold out one of 54 participants for the outer test. Within the remaining 53, train on 52 at a time and obtain one validation score per person for each candidate. Choose the candidate with the highest pooled inner AUROC, breaking ties in favor of the smaller C or earlier epoch. Refit on all 53 outer training participants and score the held-out person.

The 2,862 inner splits in Mumtaz yield 1,431 distinct training sets. Swapping the outer test person and inner validation person gives the same training set, order and seed. Each unordered pair therefore requires one training trajectory per candidate, with both EEGNet checkpoints taken from the same trajectory. Predictions are computed per person in evaluation mode. Each outer fold uses only its own inner validation scores for selection. CPU inner results are cached beside the output in a directory ending in `.inner-cache`, keyed by input waveforms, software and training configuration. Rerun the same command to resume. `--threads` sets PyTorch threads per worker.

| Additional local output | Contents |
|---|---|
| `inner_splits.csv` | Outer test participant, inner validation participant and inner training membership |
| `inner_predictions.csv` | Inner validation decision scores for each hyperparameter candidate |
| `inner_selection.csv` | Inner AUROC per candidate and the selected setting for each outer fold |

### Run the Mumtaz EEGNet LOSO fits on CUDA

The portable pack command prepares the Mumtaz cohort. Use the bundle and the `eeg_mdd_bench` package on a server covered by the dataset's terms. The GPU worker requires NumPy and CUDA-enabled PyTorch. The reference CUDA worker used Python 3.8.10 and PyTorch 1.11.0+cu113 on an RTX 2080 Ti. The local environment used to assemble the original Mumtaz LOSO reference used Python 3.13.9.

```bash
# Prepare the input bundle locally.
python -m eeg_mdd_bench.gpu_worker pack --mumtaz data/mumtaz-v2 --out runs/gpu-input

# Train on the authorized GPU server.
python -m eeg_mdd_bench.gpu_worker fit --bundle runs/gpu-input --out eegnet_scores.json
```

Return the score file to the environment assembling the results. The CLI validates the waveform and label fingerprint, implementation, checkpoints, seed and held-out sets, then refits the classical baselines under the requested protocol.

```bash
eeg-mdd-bench run --protocol loso --mumtaz data/mumtaz-v2 \
  --gpu-scores eegnet_scores.json --out runs/loso-gpu

eeg-mdd-bench run --protocol nested-loso --mumtaz data/mumtaz-v2 \
  --gpu-scores eegnet_scores.json --out runs/nested-loso-gpu
```

The worker trains in FP32 with a fixed seed and records the GPU, PyTorch, CUDA and cuDNN versions. For each outer training set it fits a new trajectory and saves both prespecified checkpoints. Nested LOSO selects a checkpoint using inner validation scores. Fixed LOSO uses epoch 20. The two protocols can share identical outer fits. Use the same EEGNet backend when comparing protocols because CPU and CUDA implementations can differ numerically.

## License and citation

The software is released under the MIT License. Use GitHub's **Cite this repository** action to cite the software and credit the original dataset authors and baseline methods. When reporting results, identify the cohort and evaluation protocol. [License](LICENSE) · [Citation metadata](CITATION.cff)

The public repository contains cohort-level results. Dataset access and use are governed by each provider's terms. Raw recordings, participant metadata, splits, individual predictions and model artifacts belong in the user's own authorized environment.
