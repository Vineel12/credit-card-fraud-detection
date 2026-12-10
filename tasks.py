"""Project task runner (works the same on Windows, macOS and Linux).

Usage:  python tasks.py <task> [extra args]

Tasks:
  install    install runtime + dev dependencies and the pre-commit hook
  train      train a model             (extra args go to `python -m src.train`)
  retrain    retrain with analyst feedback, promote only if better (`python -m src.retrain`)
  serve      run the API with reload   (http://localhost:8000/docs)
  dashboard  run the Streamlit dashboard (http://localhost:8501; API must be running)
  test       run tests with coverage   (extra args go to pytest)
  lint       ruff check + format check
  format     auto-fix lint issues and format the code
  typecheck  mypy
  check      lint + typecheck + test (what CI runs)
  docker     build the Docker image
"""

import subprocess
import sys

PY = sys.executable


def run(*cmd: str) -> None:
    print("$", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, check=False)  # noqa: S603 - fixed commands defined below
    if result.returncode:
        sys.exit(result.returncode)


def install(args):
    run(PY, "-m", "pip", "install", "-r", "requirements-dev.txt")
    run(PY, "-m", "pre_commit", "install")


def train(args):
    run(PY, "-m", "src.train", *args)


def retrain(args):
    run(PY, "-m", "src.retrain", *args)


def dashboard(args):
    run(PY, "-m", "streamlit", "run", "dashboard/app.py", *args)


def serve(args):
    run(PY, "-m", "uvicorn", "src.api.main:app", "--reload", *args)


def test(args):
    run(PY, "-m", "pytest", "--cov", *args)


def lint(args):
    run(PY, "-m", "ruff", "check", ".")
    run(PY, "-m", "ruff", "format", "--check", ".")


def format_code(args):
    run(PY, "-m", "ruff", "check", "--fix", ".")
    run(PY, "-m", "ruff", "format", ".")


def typecheck(args):
    run(PY, "-m", "mypy")


def check(args):
    lint(args)
    typecheck(args)
    test(args)


def docker(args):
    run("docker", "build", "-t", "fraud-detection:latest", *args, ".")


TASKS = {
    "install": install,
    "train": train,
    "retrain": retrain,
    "serve": serve,
    "dashboard": dashboard,
    "test": test,
    "lint": lint,
    "format": format_code,
    "typecheck": typecheck,
    "check": check,
    "docker": docker,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        print(__doc__)
        sys.exit(1)
    TASKS[sys.argv[1]](sys.argv[2:])
