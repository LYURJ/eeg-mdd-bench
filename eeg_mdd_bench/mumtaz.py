"""Official Figshare v2 eyes-closed EDF files."""
import hashlib
import json
import re
import shutil
import time
from collections import Counter
from http.client import IncompleteRead
from urllib.error import URLError
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

NAME = re.compile(r"(?:(\d+)_)?(H|MDD)\s+S(\d+)\s+(EC|EO|TASK)\.edf", re.I)


VERSION_URL = "https://api.figshare.com/v2/articles/4244171/versions/2"
MANIFEST_SHA256 = "f4eaef2567941896524206ae4a6bdec4711a3bbb3ce0bb29090ba03fe79af62d"
CACHE_NAME = ".figshare-4244171-v2.json"


def eyes_closed_rows(metadata):
    if (metadata["id"], metadata["version"]) != (4244171, 2):
        raise ValueError("Expected the official Mumtaz Figshare release v2")
    rows = []
    for item in metadata["files"]:
        match = NAME.fullmatch(item["name"])
        if match and match[4].upper() == "EC":
            verified = item.get("computed_md5")
            rows.append(dict(file_id=str(item["id"]), name=item["name"], size=str(item["size"]),
                             md5=verified or item["supplied_md5"],
                             status="include" if verified else "unverified_source_file"))
    counts = Counter(r["md5"] for r in rows if r["status"] == "include")
    for row in rows:
        if row["status"] == "include" and counts[row["md5"]] > 1:
            row["status"] = "ambiguous_duplicate"
    return sorted(rows, key=lambda row: int(row["file_id"]))


def inventory(root):
    cache = Path(root) / CACHE_NAME
    cached = cache.is_file()
    if cached:
        raw = cache.read_bytes()
    else:
        with urlopen(VERSION_URL, timeout=45) as response:
            raw = response.read()
    rows = eyes_closed_rows(json.loads(raw))
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Figshare v2 inventory differs from the benchmark release")
    if not cached:
        # Read-only EDF directories can still be evaluated using the official API.
        try:
            with NamedTemporaryFile(dir=root, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    stream.write(raw)
                    stream.close()
                    temporary.replace(cache)
                finally:
                    temporary.unlink(missing_ok=True)
        except PermissionError:
            pass
    return rows


def subject_id(name):
    match = NAME.fullmatch(name)
    return f"{match[2].upper()}-S{int(match[3]):02d}"


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        result = hashlib.new(algorithm)
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
        return result.hexdigest()


def fetch(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    selected = [item for item in inventory(destination) if item["status"] != "unverified_source_file"]

    def download(item):
        path = destination / item["name"]
        checksum = item["md5"]
        if path.exists():
            if digest(path, "md5") == checksum:
                return
            raise ValueError(f"Existing file differs from Figshare: {path}")
        with NamedTemporaryFile(dir=destination, suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            urls = [f"https://ndownloader.figshare.com/files/{item['file_id']}",
                    f"https://figshare.com/ndownloader/files/{item['file_id']}"]
            for attempt in range(3):
                try:
                    url = urls[min(attempt, 1)]
                    if attempt == 2:
                        url += f"?request={time.time_ns()}"
                    with urlopen(url, timeout=90) as response, temporary.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                    if temporary.stat().st_size != int(item["size"]) or digest(temporary, "md5") != checksum:
                        raise ValueError(f"Size or checksum mismatch for {path.name}")
                    break
                except (URLError, TimeoutError, IncompleteRead, ValueError) as exc:
                    if attempt == 2:
                        raise ValueError(f"Could not download {path.name}: {exc}") from exc
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(download, item) for item in selected]
        failures = [str(job.exception()) for job in futures if job.exception() is not None]
    if failures:
        raise ValueError("Download incomplete. Re-run to resume. " + " | ".join(failures))
    return len(selected)
