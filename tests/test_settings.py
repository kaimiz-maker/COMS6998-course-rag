"""Tests for settings.py and config.toml: loading, validation, precedence, and the
commands that read their defaults from it. Offline, with fictional data.
Run from the project root:  python -m unittest tests.test_settings
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import experiments
from generation import PROMPTS, model_spec
import rag
import settings

ROOT = Path(__file__).resolve().parents[1]  # project root (this file is in tests/)


def write(directory, text):
    path = Path(directory) / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


class CommittedSettingsTest(unittest.TestCase):
    """The team's config.toml must load and name only things that exist."""

    def test_committed_file_is_valid(self):
        config = settings.load(ROOT / "config.toml")
        self.assertEqual(config["file"], str(ROOT / "config.toml"))
        self.assertEqual(Path(config["corpus"]["db"]), ROOT / "semester.db")
        grid = config["experiments"]
        for size in grid["chunks"] + [config["corpus"]["chunk_size"]]:
            rag.chunking(size)
        for prompt in grid["prompts"] + [config["answer"]["prompt"]]:
            self.assertIn(prompt, PROMPTS)
        for model in grid["models"] + [config["answer"]["model"]]:
            if model != experiments.EXTRACTIVE:
                model_spec(model)
        for name in grid["retrievers"] + [config["retrieval"]["retriever"]]:
            experiments.retriever_spec(name)


class LoadTest(unittest.TestCase):
    def test_none_gives_the_defaults(self):
        config = settings.load("none")
        self.assertIsNone(config["file"])
        self.assertEqual(config["retrieval"], settings.DEFAULTS["retrieval"])
        self.assertEqual(Path(config["corpus"]["db"]), ROOT / "course.db")
        # tests/__init__.py sets COURSE_RAG_CONFIG=none
        self.assertEqual(settings.config_path(), None)

    def test_values_are_merged_and_coerced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write(
                directory,
                '[corpus]\ndb = "x.db"\ncaptions = ""\nmaterials = "a.jsonl"\n'
                'chunk_size = 512\n[experiments]\nchunks = ["default", 256]\n',
            )
            config = settings.load(path)
            self.assertEqual(Path(config["corpus"]["db"]), Path(directory).resolve() / "x.db")
            self.assertEqual(config["corpus"]["captions"], "")
            self.assertEqual(
                config["corpus"]["materials"], [str(Path(directory).resolve() / "a.jsonl")]
            )
            self.assertEqual(config["corpus"]["chunk_size"], "512")
            self.assertEqual(config["experiments"]["chunks"], ["default", "256"])
            self.assertEqual(config["retrieval"]["top_k"], 5)  # untouched default

    def test_mistakes_are_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            for text, message in [
                ("[retreival]\ntop_k = 3\n", "unknown section"),
                ("[retrieval]\ntopk = 3\n", "unknown setting 'topk'"),
                ('[retrieval]\ntop_k = "five"\n', "whole number"),
                ("[retrieval]\ntop_k = true\n", "whole number"),
                ('[experiments]\nsplit = "train"\n', "one of dev, test"),
                ("[experiments]\nmodels = []\n", "non-empty list"),
                ('[hardware]\ndevice = "gpu"\n', "auto, cpu, cuda"),
                ('[hardware]\ndtype = "int8"\n', "one of auto, float32"),
                # threads moved to [hardware]
                (
                    "[experiments]\nthreads = 4\n",
                    "unknown setting 'threads'",
                ),
                ("[retrieval\n", "config.toml"),
            ]:
                with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                    settings.load(write(directory, text))
        with self.assertRaisesRegex(ValueError, "not found"):
            settings.load(Path("missing-settings.toml"))

    def test_openai_models_yield_to_the_environment(self):
        config = settings.load("none")
        config["openai"] = {"chat_model": "gpt-from-toml", "embedding_model": "embed-from-toml"}
        with patch.dict(os.environ, {"OPENAI_EMBEDDING_MODEL": "embed-from-env"}):
            os.environ.pop("OPENAI_MODEL", None)
            settings.export_openai(config)
            self.assertEqual(rag.default_model(), "gpt-from-toml")
            self.assertEqual(os.environ["OPENAI_EMBEDDING_MODEL"], "embed-from-env")


def fake_torch(cuda=False, capability=(7, 5), mps=False):
    """Enough of torch for settings.torch_device/torch_dtype, so CI needs no PyTorch."""
    return types.SimpleNamespace(
        __version__="0.0+fake",
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda, get_device_capability=lambda device: capability
        ),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
    )


class DeviceTest(unittest.TestCase):
    def device(self, setting=None, **torch):
        with patch.dict(sys.modules, {"torch": fake_torch(**torch)}), patch.dict(os.environ):
            os.environ.pop("COURSE_RAG_DEVICE", None)
            os.environ.pop("COURSE_RAG_DTYPE", None)
            if setting:
                os.environ["COURSE_RAG_DEVICE"] = setting
            device = settings.torch_device()
            return device, settings.torch_dtype(device)

    def test_auto_prefers_a_gpu(self):
        self.assertEqual(self.device(cuda=True), ("cuda", "float32"))  # Turing: no native bfloat16
        self.assertEqual(self.device(cuda=True, capability=(8, 6)), ("cuda", "bfloat16"))
        self.assertEqual(self.device(mps=True), ("mps", "float32"))
        self.assertEqual(self.device(), ("cpu", "float32"))

    def test_explicit_device(self):
        self.assertEqual(self.device("cpu", cuda=True), ("cpu", "float32"))
        self.assertEqual(self.device("cuda:1", cuda=True)[0], "cuda:1")
        with self.assertRaisesRegex(RuntimeError, "CUDA build of PyTorch"):
            self.device("cuda")
        with self.assertRaisesRegex(RuntimeError, "Metal"):
            self.device("mps")

    def test_dtype_setting(self):
        with (
            patch.dict(sys.modules, {"torch": fake_torch(cuda=True)}),
            patch.dict(os.environ, {"COURSE_RAG_DTYPE": "float32"}),
        ):
            self.assertEqual(settings.torch_dtype("cuda"), "float32")

    def test_settings_export_device(self):
        config = settings.load("none")
        config["hardware"]["device"] = "cpu"
        with patch.dict(os.environ):
            os.environ.pop("COURSE_RAG_DEVICE", None)
            settings.export(config)
            self.assertEqual(os.environ["COURSE_RAG_DEVICE"], "cpu")
            os.environ["COURSE_RAG_DEVICE"] = "cuda"
            settings.export(config)  # the environment wins
            self.assertEqual(os.environ["COURSE_RAG_DEVICE"], "cuda")


class CommandsUseSettingsTest(unittest.TestCase):
    """rag.py and experiments.py with a settings file over the fictional example course."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = write(
            self.directory.name,
            f"""
[corpus]
db = "course.db"
captions = ""
materials = [{json.dumps(str(ROOT / "examples/sources.jsonl"))}]
[retrieval]
retriever = "bm25"
top_k = 2
[experiments]
chunks = ["default", 64]
models = ["extractive"]
prompts = ["few-shot"]
limit = 2
""",
        )

    def tearDown(self):
        self.directory.cleanup()

    def run_rag(self, *args, env=None):
        done = subprocess.run(
            [sys.executable, "rag.py", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, **(env or {})},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout), done.stderr

    def test_rag_needs_no_corpus_id(self):
        hits, log = self.run_rag("--config", str(self.path), "search", "What is retrieval?")
        self.assertEqual(len(hits), 2)  # top_k from the file (3 chunks match)
        self.assertIn("chunk size default", log)
        self.assertTrue((Path(self.directory.name) / "course.db").is_file())  # db from the file
        flagged, _ = self.run_rag(
            "--config", str(self.path), "search", "What is retrieval?", "--top-k", "1"
        )
        self.assertEqual(len(flagged), 1)  # a flag beats the file
        answer, _ = self.run_rag("ask", "What is BM25?", env={"COURSE_RAG_CONFIG": str(self.path)})
        self.assertEqual(answer["route"], "answer")
        self.assertEqual(answer["citations"][0]["locator"], "p. 7")

    def test_bad_settings_stop_the_command(self):
        bad = write(self.directory.name, "[retrieval]\ntopk = 3\n")
        done = subprocess.run(
            [sys.executable, "rag.py", "--config", str(bad), "search", "x"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("unknown setting 'topk'", done.stderr)

    def test_answer_setup(self):
        self.assertEqual(rag.answer_setup("extractive", "concise"), (None, None))
        self.assertEqual(rag.answer_setup("openai:gpt-4o-mini", "concise"), ("gpt-4o-mini", None))
        self.assertEqual(rag.answer_setup("gpt-4o-mini", "concise"), ("gpt-4o-mini", None))
        with patch.dict(os.environ, {"OPENAI_MODEL": "gpt-env"}):
            self.assertEqual(rag.answer_setup("openai", "concise"), ("gpt-env", None))

    def test_experiments_defaults_come_from_the_file(self):
        with patch.dict(os.environ):
            _, args, config = experiments.parse_args(
                ["--config", str(self.path), "--prompts", "concise"]
            )
        self.assertEqual(config["file"], str(self.path))
        self.assertEqual(
            (args.chunks, args.models, args.limit, args.top_k),
            (["default", "64"], ["extractive"], 2, 2),
        )
        self.assertEqual(args.prompts, ["concise"])  # a flag beats the file
        self.assertEqual(args.captions, "none")
        self.assertEqual(args.db, Path(self.directory.name).resolve() / "course.db")
        self.assertEqual(args.threads, 4)  # [hardware] threads
        with patch.dict(os.environ):
            experiments.parse_args(["--config", str(self.path), "--device", "cpu"])
            self.assertEqual(os.environ["COURSE_RAG_DEVICE"], "cpu")  # the flag beats the file


if __name__ == "__main__":
    unittest.main()
