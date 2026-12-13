"""Project settings from config.toml at the repo root.

The file is committed and holds no secrets: credentials stay in .env. rag.py,
experiments.py, python -m src.retriever and the website read it. Precedence, highest
first: command-line flags, environment variables (including .env), the settings file,
then DEFAULTS below.

Use another file with --config <path> (rag.py, experiments.py) or the COURSE_RAG_CONFIG
environment variable; COURSE_RAG_CONFIG=none ignores the file (the unit tests do this).
Standard library only, like rag.py; torch_device() and torch_dtype() import torch
only when a local model asks for them.
"""

import copy
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
DEFAULT_FILE = ROOT / "config.toml"

# Every setting and its built-in value. Keys missing from the file keep these values.
DEFAULTS = {
    "corpus": {
        "db": "course.db",
        "captions": "private-course/captions_json",
        "materials": ["private-course/slides.jsonl"],
        "chunk_size": "default",
    },
    "retrieval": {"retriever": "bm25", "top_k": 5},
    "answer": {"model": "extractive", "prompt": "concise"},
    "openai": {"chat_model": "gpt-4.1-mini", "embedding_model": "text-embedding-3-small"},
    "hardware": {"device": "auto", "dtype": "auto", "threads": 4},
    "experiments": {
        "eval": "private-course/eval.jsonl",
        "split": "dev",
        "limit": 0,
        "chunks": ["default"],
        "retrievers": ["bm25"],
        "models": ["extractive"],
        "prompts": ["concise"],
    },
}
# Paths are relative to the settings file's folder ("" means none).
PATHS = {("corpus", "db"), ("corpus", "captions"), ("corpus", "materials"), ("experiments", "eval")}
CHOICES = {
    ("experiments", "split"): ("dev", "test"),
    ("hardware", "dtype"): ("auto", "float32", "float16", "bfloat16"),
}
DEVICE = re.compile(r"auto|cpu|mps|cuda(:\d+)?")


def config_path():
    """The settings file to read, or None for the built-in defaults."""
    value = os.environ.get("COURSE_RAG_CONFIG", "").strip()
    if value.lower() == "none":
        return None
    return Path(value) if value else DEFAULT_FILE


def load(path=None):
    """Settings as a dict of sections. path: a file, "none", or None for config_path()."""
    if path is None:
        path = config_path()
    elif str(path).lower() == "none":
        path = None
    settings = copy.deepcopy(DEFAULTS)
    base = ROOT
    if path is not None:
        path = Path(path)
        if path.is_file():
            settings = merge(settings, read_toml(path), path)
            base = path.resolve().parent
        elif path != DEFAULT_FILE:
            # Only a missing default file falls back to the built-in defaults.
            raise ValueError(f"Settings file not found: {path}")
    for section, key in PATHS:
        value = settings[section][key]
        settings[section][key] = (
            [resolve(base, item) for item in value]
            if isinstance(value, list)
            else resolve(base, value)
        )
    settings["file"] = str(path) if path is not None and path.is_file() else None
    return settings


def read_toml(path):
    """Parse a TOML file; syntax errors become ValueError naming the file."""
    try:
        import tomllib
    except ImportError as exc:  # tomllib is new in Python 3.11
        raise ValueError("Reading config.toml needs Python 3.11 or later") from exc
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def merge(settings, data, path):
    """Overlay the file's values on the defaults, rejecting unknown sections and keys."""
    for section, values in data.items():
        if section not in DEFAULTS or not isinstance(values, dict):
            raise ValueError(
                f"{path}: unknown section [{section}]. Sections: {', '.join(DEFAULTS)}"
            )
        for key, value in values.items():
            if key not in DEFAULTS[section]:
                raise ValueError(
                    f"{path}: unknown setting {key!r} in [{section}]. "
                    f"Settings: {', '.join(DEFAULTS[section])}"
                )
            settings[section][key] = check(section, key, value, path)
    return settings


def check(section, key, value, path):
    """Coerce a value to the type of its default: numbers are allowed where text is
    expected (chunk sizes), and a single value where a list is expected."""
    default = DEFAULTS[section][key]
    name = f"{path}: [{section}] {key}"
    if isinstance(default, list):
        items = value if isinstance(value, list) else [value]
        if not items or not all(
            isinstance(item, (str, int)) and not isinstance(item, bool) for item in items
        ):
            raise ValueError(f"{name} must be a non-empty list of names")
        return [str(item) for item in items]
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a whole number of at least 0")
        return value
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise ValueError(f"{name} must be text")
    value = str(value)
    if (section, key) in CHOICES and value not in CHOICES[section, key]:
        raise ValueError(f"{name} must be one of {', '.join(CHOICES[section, key])}")
    if (section, key) == ("hardware", "device") and not DEVICE.fullmatch(value):
        raise ValueError(f"{name} must be auto, cpu, cuda, cuda:<number> or mps")
    return value


def resolve(base, value):
    """A relative path made absolute against base; empty and absolute paths stay as they are."""
    return value if not value or Path(value).is_absolute() else str(base / value)


def export(settings):
    """Export the settings that components deep in the code read from the environment."""
    export_openai(settings)
    export_hardware(settings)


def export_hardware(settings):
    """[hardware] device and dtype for every local model (embedders, rerankers, the answer
    model, dense.py). COURSE_RAG_DEVICE / COURSE_RAG_DTYPE already set in the environment win."""
    os.environ.setdefault("COURSE_RAG_DEVICE", settings["hardware"]["device"])
    os.environ.setdefault("COURSE_RAG_DTYPE", settings["hardware"]["dtype"])


def torch_device(device=None):
    """The torch device for a local model: `device`, else COURSE_RAG_DEVICE, else auto.
    auto picks CUDA, then Apple MPS, then the CPU. Asking for CUDA without a CUDA build of
    PyTorch is an error rather than a silent fallback, so timings never mix devices."""
    import torch

    name = (device or os.environ.get("COURSE_RAG_DEVICE") or "auto").strip().lower()
    if not DEVICE.fullmatch(name):
        raise ValueError(f"Unknown device {name!r}: use auto, cpu, cuda, cuda:<number> or mps")
    mps = getattr(torch.backends, "mps", None)
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if mps is not None and mps.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"device = {name!r}, but PyTorch {torch.__version__} can't use a GPU. Install "
            'a CUDA build of PyTorch (README, GPU) or set [hardware] device = "auto".'
        )
    if name == "mps" and (mps is None or not mps.is_available()):
        raise RuntimeError("device = 'mps', but Apple's Metal backend isn't available here.")
    return name


def torch_dtype(device, dtype=None):
    """The weight dtype for a local answer model: `dtype`, else COURSE_RAG_DTYPE, else auto.
    auto: bfloat16 on GPUs that have it natively (compute capability 8.0+, RTX 30xx and newer),
    float32 everywhere else, which matches CPU answers. float16 halves the memory, so it fits
    models that float32 can't, but on GPUs without tensor cores it is slower than float32 and
    can change answers."""
    import torch

    name = (dtype or os.environ.get("COURSE_RAG_DTYPE") or "auto").strip().lower()
    if name not in CHOICES["hardware", "dtype"]:
        raise ValueError(f"Unknown dtype {name!r}: use {', '.join(CHOICES['hardware', 'dtype'])}")
    if name != "auto":
        return getattr(torch, name)
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float32
    return torch.float32


def device_info(device):
    """A short description of the device for logs and results, e.g. its GPU name."""
    import torch

    if device.startswith("cuda"):
        props = torch.cuda.get_device_properties(device)
        return {
            "device": device,
            "gpu": props.name,
            "gpu_memory_mb": props.total_memory // 2**20,
            "cuda": torch.version.cuda,
            "compute_capability": f"{props.major}.{props.minor}",
        }
    return {"device": device}


def export_openai(settings):
    """Make the [openai] models the defaults for every OpenAI component. Variables that
    are already set (real environment or .env) win."""
    os.environ.setdefault("OPENAI_MODEL", settings["openai"]["chat_model"])
    os.environ.setdefault("OPENAI_EMBEDDING_MODEL", settings["openai"]["embedding_model"])
