"""Download and extract published Ninapro subject archives."""
import hashlib
import json
import re
import shutil
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path


def download(root, database, subjects):
    """Use subject links published on Ninapro rather than guessing filenames."""
    root = Path(root) / database
    root.mkdir(parents=True, exist_ok=True)
    page = f"https://ninapro.hevs.ch/instructions/{database}.html"
    with urllib.request.urlopen(page, timeout=60) as response:
        html = response.read().decode()
    links = dict(re.findall(r'href=[\"\']([^\"\']+\.zip)[\"\'][^>]*>\s*s(\d+)\.zip', html, re.IGNORECASE))
    links = {int(subject): urllib.parse.urljoin(page, url) for url, subject in links.items()}
    for subject in subjects:
        destination = root / f"s{subject}"
        if (destination / "download.json").exists():
            continue
        if subject not in links:
            raise ValueError(f"No published download for {database} subject {subject}")
        archive = root / f"s{subject}.zip"
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(links[subject], timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        with zipfile.ZipFile(partial) as bundle:
            bad = bundle.testzip()
            if bad:
                raise ValueError(f"Corrupted ZIP member: {bad}")
            destination.mkdir(exist_ok=True)
            for member in bundle.infolist():
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError("Unsafe archive path")
            bundle.extractall(destination)
        partial.replace(archive)
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        (destination / "download.json").write_text(json.dumps({"url": links[subject], "sha256": digest}))
