# Mumtaz LOSO and nested LOSO reference results

Both protocols use the same 54 eyes-closed participants (28 MDD and 26 HC) and 4,031 windows. Each model contributes one outer test score per participant. The decision-score threshold is zero.

| Model | LOSO AUROC (95% CI) | LOSO BA | Nested LOSO AUROC (95% CI) | Nested LOSO BA |
|---|---:|---:|---:|---:|
| Band power + linear SVM | 0.841 (0.718–0.934) | 0.740 | 0.898 (0.797–0.974) | 0.852 |
| Riemannian tangent space + logistic regression | 0.674 (0.522–0.826) | 0.684 | 0.650 (0.500–0.797) | 0.606 |
| EEGNet | 0.902 (0.805–0.974) | 0.791 | 0.887 (0.777–0.974) | 0.773 |

The classical models ran on CPU. Both EEGNet protocols used scores from the same RTX 2080 Ti. Fixed LOSO used C = 1 and 20 EEGNet epochs. Within each nested outer fold, each inner fit used 52 training participants and one validation participant. Candidates were ranked by AUROC over all 53 inner validation scores. Ties favored the smaller C or earlier epoch. The selected model was then refit on the full 53-person outer training set and evaluated on the remaining person.

| Model | Hyperparameter | Selections across 54 outer folds |
|---|---|---|
| Band power + linear SVM | C | 0.1 in 54 folds |
| Riemannian tangent space + logistic regression | C | 0.1 in 51 folds, 1.0 in 3 folds |
| EEGNet | Epochs | 10 in 13 folds, 20 in 41 folds |

AUROC pools all outer held-out scores. The 95% percentile intervals use 2,000 participant-level bootstrap resamples stratified by diagnosis and are conditional on these scores. Both protocols measure discrimination of new participants from the same cohort.

To reproduce the table, obtain Mumtaz v2, run the corresponding protocols and use `eeg-mdd-bench report` on your local outer predictions. [Full-precision metrics](metrics.csv) · [Setup and protocol instructions](../../README.md)
