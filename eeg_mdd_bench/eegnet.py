"""Mumtaz EEGNet worker using the v0.1 fixed montage and training recipe."""
import numpy as np
import torch
from torch import nn
CHANNELS = ("F3","F4","C3","C4","P3","P4","O1","O2")
RATE, SECONDS = 128, 4
WINDOWS_PER_EPOCH, BATCH_SIZE = 8, 32

class EEGNet(nn.Module):
    """EEGNet-8,2 with temporal, depthwise spatial and separable convolutions."""
    def __init__(self):
        super().__init__()
        f1, depth, f2 = 8, 2, 16
        self.spatial = nn.Conv2d(f1, f1 * depth, (len(CHANNELS), 1), groups=f1, bias=False)
        self.first = nn.Sequential(
            nn.ZeroPad2d((31, 32, 0, 0)), nn.Conv2d(1, f1, (1, 64), bias=False),
            nn.BatchNorm2d(f1), self.spatial, nn.BatchNorm2d(f1 * depth), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(0.5))
        self.second = nn.Sequential(
            nn.ZeroPad2d((7, 8, 0, 0)),
            nn.Conv2d(f1 * depth, f1 * depth, (1, 16), groups=f1 * depth, bias=False),
            nn.Conv2d(f1 * depth, f2, 1, bias=False), nn.BatchNorm2d(f2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(0.5), nn.Flatten())
        self.head = nn.Linear(f2 * (RATE * SECONDS // 32), 1)

    def forward(self, x):
        return self.head(self.second(self.first(x[:, None]))).squeeze(-1)

    @torch.no_grad()
    def constrain(self):
        self.spatial.weight.renorm_(2, 0, 1.)
        self.head.weight.renorm_(2, 0, 0.25)


def neural(waveforms, train, test, y, epochs, seed):
    return neural_checkpoints(waveforms, train, test, y, (epochs,), seed)[epochs]


def neural_checkpoints(waveforms, train, test, y, checkpoints, seed, device="cpu"):
    """Evaluate fixed epoch candidates on the same training trajectory."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EEGNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    # Equal weight per training person when estimating per-channel moments.
    training = [waveforms[k] for k in train]
    means = np.stack([w.mean(axis=(0, 2), dtype=np.float64) for w in training])
    seconds = np.stack([np.square(w, dtype=np.float64).mean(axis=(0, 2)) for w in training])
    mean = means.mean(0).astype("float32")[:, None]
    sd = np.sqrt(np.maximum(seconds.mean(0) - means.mean(0)**2, 1e-12)).astype("float32")[:, None]
    scores_by_epoch = {}
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        samples = [w[rng.choice(len(w), WINDOWS_PER_EPOCH, replace=len(w) < WINDOWS_PER_EPOCH)]
                   for w in training]
        inputs = torch.from_numpy((np.concatenate(samples) - mean) / sd).to(device)
        targets = torch.tensor(np.repeat(y, WINDOWS_PER_EPOCH), dtype=torch.float32, device=device)
        for indices in torch.randperm(len(targets)).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss = criterion(model(inputs[indices]), targets[indices])
            loss.backward()
            optimizer.step()
            model.constrain()
        if epoch in checkpoints:
            model.eval()
            scores = []
            with torch.inference_mode():
                for key in test:
                    samples = torch.from_numpy((waveforms[key] - mean) / sd).to(device)
                    scores.append(float(torch.cat([model(batch) for batch in samples.split(BATCH_SIZE)]).mean()))
            scores_by_epoch[epoch] = np.array(scores)
    return scores_by_epoch
