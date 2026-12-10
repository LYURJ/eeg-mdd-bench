"""Fixed baselines. Fit functions receive training labels only."""
import numpy as np
from pyriemann.tangentspace import TangentSpace
from scipy.linalg import helmert
from scipy.signal import welch
from sklearn.covariance import oas
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .eegnet import (BATCH_SIZE, CHANNELS, EEGNet, RATE, SECONDS, WINDOWS_PER_EPOCH,
                     neural, neural_checkpoints)

MODELS = ("bandpower-svm", "riemann-lr", "eegnet")
BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 40))


def subject_features(windows):
    freqs, psd = welch(windows, fs=RATE, nperseg=2 * RATE, axis=-1)
    resolution = freqs[1] - freqs[0]
    bands = [psd[..., (freqs >= lo) & (freqs < hi)].sum(-1) * resolution for lo, hi in BANDS]
    power = np.log(np.maximum(np.stack(bands, axis=-1), 1e-12)).mean(axis=0).ravel()
    # The common average reference removes one dimension. Use an orthonormal
    # contrast basis before estimating positive-definite covariances.
    contrasts = helmert(len(CHANNELS)) @ windows
    cov = np.mean([oas(window.T)[0] for window in contrasts], axis=0)
    return power, cov


def classical(model, features, train, test, y, c=1.):
    if model == "bandpower-svm":
        index = 0
        clf = make_pipeline(StandardScaler(), LinearSVC(C=c, dual=False, max_iter=5000))
    else:
        index = 1
        clf = make_pipeline(TangentSpace(metric="riemann", tsupdate=False), StandardScaler(),
                            LogisticRegression(C=c, max_iter=1000))
    clf.fit(np.stack([features[k][index] for k in train]), y)
    return clf.decision_function(np.stack([features[k][index] for k in test]))
