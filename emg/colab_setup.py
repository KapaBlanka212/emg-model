import os
import subprocess
import sys
from collections import ChainMap
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import gettempdir


@dataclass
class ColabConfig:
    data_dir: Path
    cache_dir: Path
    database: str
    protocol: str
    target_subject: int | None
    download_if_missing: bool
    resume_run: Path | None
    run_dir: Path | None
    model: str
    personal_subject: str

    @property
    def latest_run_filename(self):
        return "latest_held_out_run.json" if self.protocol == "held_out_subject" else "latest_run.json"


def _pip_install(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *args])


def read_config(project, environ=None, *, env_file=None):
    from dotenv import dotenv_values

    env_file = Path(env_file if env_file is not None else Path(project) / ".env").resolve()
    env = ChainMap(os.environ if environ is None else environ, dotenv_values(env_file))

    def path(key, default=""):
        value = env.get(key) or default
        return (env_file.parent / Path(value).expanduser()).resolve() if value else None

    def enabled(key):
        value = env.get(key, "1")
        if value not in ("0", "1"):
            raise ValueError(f"{key} должен быть 0 или 1.")
        return value == "1"

    database = env.get("DATABASE", "DB2")
    if database not in ("DB2", "DB3"):
        raise ValueError("DATABASE должна быть DB2 или DB3.")
    protocol = env.get("SPLIT_PROTOCOL", "held_out_subject")
    target = env.get("TARGET_SUBJECT", "1" if protocol == "held_out_subject" else "")
    config = ColabConfig(
        data_dir=path("EMG_DATA_DIR", "."),
        cache_dir=path("EMG_CACHE_DIR", "/content/ninapro_cache"),
        database=database,
        protocol=protocol,
        target_subject=int(target) if target else None,
        download_if_missing=enabled("DOWNLOAD_IF_MISSING"),
        resume_run=path("RESUME_RUN"),
        run_dir=path("RUN_DIR"),
        model=env.get("PERSONAL_MODEL", "temgnet4"),
        personal_subject=env.get("PERSONAL_SUBJECT", "auto"),
    )
    return config, enabled("INSTALL_DEPENDENCIES")


def setup_colab(project, *, env_file=None, requirements_file="requirements.txt"):
    project = Path(project).resolve()
    requirements = project / requirements_file
    if not requirements.is_file():
        raise FileNotFoundError(f"В папке проекта отсутствует {requirements_file}: {project}")

    try:
        config, install = read_config(project, env_file=env_file)
    except ModuleNotFoundError as error:
        if error.name != "dotenv":
            raise
        _pip_install("python-dotenv>=1.0,<2")
        config, install = read_config(project, env_file=env_file)
    if install:
        files = sorted(project.glob("requirements*.txt"))
        fingerprint = sha256(b"\0".join(path.read_bytes() for path in files)
                             + requirements_file.encode() + sys.executable.encode() + sys.version.encode()).hexdigest()
        marker = Path(gettempdir()) / f"emg-colab-pip-{fingerprint}"
        if not marker.is_file():
            _pip_install("-r", str(requirements))
            marker.touch()
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return config


def open_configured_run(config):
    from emg.experiment import open_run
    from emg.utils.artifacts import read_json

    root = config.data_dir / config.database
    path = config.run_dir or read_json(root / config.latest_run_filename)["path"]
    run = open_run(path, prepared=root / "prepared")
    if run.data.info["database"] != config.database:
        raise ValueError("DATABASE должна совпадать с базой выбранного прогона.")
    if config.run_dir is None and run.data.protocol.value != config.protocol:
        raise ValueError("Укажите RUN_DIR для выбранного протокола.")
    run.data = run.data.with_local_cache(config.cache_dir)
    return run
