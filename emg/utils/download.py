"""Download and extract published Ninapro subject archives."""
import hashlib
import re
import shutil
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .artifacts import atomic_path, write_json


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
        with atomic_path(archive, suffix=".part") as partial:
            with urllib.request.urlopen(links[subject], timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            with zipfile.ZipFile(partial) as bundle:
                bad = bundle.testzip()
                if bad:
                    raise ValueError(f"Corrupted ZIP member: {bad}")
                destination = destination.resolve()
                members = [(member, (destination / member.filename).resolve()) for member in bundle.infolist()]
                if any(not target.is_relative_to(destination) for _, target in members):
                    raise ValueError("Unsafe archive path")
                for member, target in members:
                    if member.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    with (
                        atomic_path(target, suffix=".part") as draft,
                        bundle.open(member) as source,
                        draft.open("wb") as out,
                    ):
                        shutil.copyfileobj(source, out)
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        write_json(destination / "download.json", {"url": links[subject], "sha256": digest})
