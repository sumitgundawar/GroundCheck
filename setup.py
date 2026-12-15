"""Copies the web UI, migrations and eval sets into the wheel as app/_bundle, where app.config finds them."""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

HERE = Path(__file__).resolve().parent
BUNDLE = [("web", "web"), ("migrations", "migrations"), ("alembic.ini", "alembic.ini"),
          ("eval/golden.json", "eval/golden.json"), ("eval/patient_cases.json", "eval/patient_cases.json"),
          ("eval/eval_summary.json", "eval/eval_summary.json")]


class BuildPy(build_py):
    def run(self):
        super().run()
        target = Path(self.build_lib) / "app" / "_bundle"
        for src, dest in BUNDLE:
            source = HERE / src
            if not source.exists():
                continue
            out = target / dest
            out.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, out, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
            else:
                shutil.copy2(source, out)


setup(cmdclass={"build_py": BuildPy})
