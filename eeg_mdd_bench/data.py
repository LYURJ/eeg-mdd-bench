"""Index people before preprocessing recordings. All loaders return microvolts."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from pathlib import Path
import re

import numpy as np
from scipy import io, signal

from .mumtaz import NAME, digest, inventory, subject_id

from .eegnet import CHANNELS, RATE, SECONDS

EGI = (24, 124, 36, 104, 52, 92, 70, 83)


@dataclass(frozen=True)
class Record:
    dataset: str
    person: str
    label: int
    path: Path
    sha256: str
    unit: str

    @property
    def key(self):
        return self.dataset, self.person


def files(root, suffix):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Missing data directory: {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and
                  p.suffix.lower() == suffix and not any(
                      part.startswith(".") for part in p.relative_to(root).parts))


def index_mumtaz(root):
    records = []
    reference = {subject_id(row["name"]): row for row in inventory(root)}
    found = set()
    for path in files(root, ".edf"):
        match = NAME.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unrecognized original Mumtaz EDF name: {path.name}")
        if match[4].upper() == "EC":
            group = match[2].upper()
            person = subject_id(path.name)
            if person not in reference:
                raise ValueError(f"Unexpected subject in Mumtaz v2: {person}")
            row = reference[person]
            if person in found:
                raise ValueError(f"Multiple copies of original Mumtaz EC file: {person}")
            found.add(person)
            if row["status"] != "unverified_source_file" and digest(path, "md5") != row["md5"]:
                raise ValueError(f"File differs from pinned Figshare v2 checksum: {path.name}")
            if row["status"] != "include":
                continue
            records.append(Record("mumtaz", person, int(group == "MDD"), path, digest(path), "EDF"))
    if not records:
        raise ValueError("No eyes-closed Mumtaz recordings found")
    ledger = []
    for person, row in reference.items():
        status = row["status"]
        if status == "include" and person not in found:
            status = "missing_locally"
        ledger.append(dict(subject=person, file_id=row["file_id"], filename=row["name"],
                           present=int(person in found), status=status, source_md5=row["md5"]))
    return records, ledger


def modma_labels(root):
    from openpyxl import load_workbook

    tables = [p for p in files(root, ".xlsx") if "rest" in p.stem.lower()
              and not p.name.startswith("~$")]
    if len(tables) != 1:
        raise ValueError("Point --modma to one extracted original 128-channel resting package with its workbook")
    book = load_workbook(tables[0], read_only=True, data_only=True)
    try:
        rows = iter(book.worksheets[0].values)
        header = [str(v).strip().lower() for v in next(rows, ())]
        if not {"subject id", "type"}.issubset(header):
            raise ValueError(f"Expected 'subject id' and 'type' in {tables[0].name}")
        labels = {}
        for row in rows:
            value, group = row[header.index("subject id")], row[header.index("type")]
            if value is None and group is None:
                continue
            number = re.fullmatch(r"(\d{7,8})(?:\.0+)?", str(value).strip())
            label = {"HC": 0, "MDD": 1}.get(str(group).strip().upper())
            if not number or label is None:
                raise ValueError(f"Invalid subject or group in {tables[0].name}: {value}, {group}")
            person = number[1].zfill(8)
            if person in labels:
                raise ValueError(f"Duplicate MODMA subject in workbook: {person}")
            labels[person] = label
        return labels
    finally:
        book.close()


def index_modma(root, unit):
    if unit not in {"uV", "V"}:
        raise ValueError("Specify --modma-unit uV or V according to your Net Station export")
    labels = modma_labels(root)
    records = []
    for path in files(root, ".mat"):
        match = re.match(r"^(\d{7,8})[\s_-]*rest", path.stem, re.I)
        if not match:
            raise ValueError(f"Unexpected file in original MODMA resting directory: {path.name}")
        person = match[1].zfill(8)
        if person not in labels:
            raise ValueError(f"MODMA file missing from workbook: {person}")
        records.append(Record("modma", person, labels[person], path, digest(path), unit))
    missing = set(labels) - {r.person for r in records}
    if missing or not records:
        raise ValueError(f"Missing MODMA recordings for workbook participants: {sorted(missing)}")
    return records


def roster(records):
    labels = {}
    seen = set()
    for r in records:
        if r.sha256 in seen:
            raise ValueError(f"Duplicate recording content: {r.path.name}")
        if r.key in labels and labels[r.key] != r.label:
            raise ValueError(f"Conflicting labels for {r.key}")
        seen.add(r.sha256)
        labels[r.key] = r.label
    return labels


def load_signal(record):
    if record.dataset == "mumtaz":
        from mne.io import read_raw_edf

        with read_raw_edf(record.path, preload=False, verbose="ERROR") as raw:
            names = defaultdict(list)
            for name in raw.ch_names:
                canonical = re.sub(r"^EEG\s+", "", name.strip(), flags=re.I)
                canonical = re.sub(r"-(LE|REF|A1|A2)$", "", canonical, flags=re.I)
                names[canonical.upper()].append(name)
            if any(len(names[ch]) != 1 for ch in CHANNELS):
                raise ValueError(f"Missing/ambiguous common EEG channels in {record.path.name}: {raw.ch_names}")
            picks = [names[ch][0] for ch in CHANNELS]
            return raw.get_data(picks=picks, units="uV"), raw.info["sfreq"]
    mat = io.loadmat(record.path)
    arrays = [a for k, a in mat.items() if not k.startswith("_") and isinstance(a, np.ndarray)
              and a.ndim == 2 and a.shape[0] in (128, 129) and a.shape[1] >= 1000]
    if len(arrays) != 1 or "samplingRate" not in mat:
        raise ValueError(f"Expected one EGI channel-by-time matrix and samplingRate in {record.path.name}")
    rate = float(np.asarray(mat["samplingRate"]).item())
    if rate != 250 or not np.isrealobj(arrays[0]):
        raise ValueError(f"Unexpected original MODMA signal in {record.path.name}")
    eeg = arrays[0][np.array(EGI) - 1].astype(np.float64)
    return eeg * (1e6 if record.unit == "V" else 1), rate


def windows(eeg, rate):
    if not np.isfinite(rate) or rate < 2 * 45 or eeg.shape[0] != len(CHANNELS):
        raise ValueError("Unsupported input sample rate or montage")
    if not np.isfinite(eeg).all() or not np.all(np.ptp(eeg, axis=1) > 0):
        raise ValueError("Non-finite signal or flat common electrode")
    if eeg.shape[1] < rate * SECONDS:
        raise ValueError("Recording is shorter than one complete window")
    eeg = eeg - eeg.mean(axis=0, keepdims=True)
    bandpass = signal.butter(4, (1, 40), btype="bandpass", fs=rate, output="sos")
    eeg = signal.sosfiltfilt(bandpass, eeg, axis=-1)
    ratio = Fraction(RATE / rate).limit_denominator(10000)
    eeg = signal.resample_poly(eeg, ratio.numerator, ratio.denominator, axis=-1)
    width = RATE * SECONDS
    count = eeg.shape[-1] // width
    return eeg[:, :count * width].reshape(len(CHANNELS), count, width).transpose(1, 0, 2).astype("float32")


def prepare(records):
    by_person = defaultdict(list)
    seen_signals = {}
    for r in records:
        try:
            eeg, rate = load_signal(r)
            normalized = np.ascontiguousarray(eeg, dtype="<f8")
            fingerprint = hashlib.sha256(normalized).hexdigest()
            if fingerprint in seen_signals:
                raise ValueError(f"Duplicate decoded EEG signal, also in {seen_signals[fingerprint]}")
            seen_signals[fingerprint] = r.path.name
            by_person[r.key].append(windows(eeg, rate))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{r.path.name}: {exc}") from exc
    return {k: np.concatenate(parts) for k, parts in by_person.items()}


def synthetic(seed):
    rng = np.random.default_rng(seed)
    data, labels = {}, {}
    for site in ("demo-a", "demo-b"):
        for i in range(12):
            key = (site, f"P{i:02d}")
            label = i % 2
            t = np.arange(3 * RATE * SECONDS) / RATE
            eeg = rng.normal(0, 8, (len(CHANNELS), len(t)))
            eeg[0] += (1.5 + label + rng.normal(0, 0.5)) * np.sin(2 * np.pi * 10 * t)
            data[key] = windows(eeg, RATE)
            labels[key] = label
    return data, labels
