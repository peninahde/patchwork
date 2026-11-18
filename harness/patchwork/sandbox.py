"""Run the workspace tests in a disposable, hardened Docker container: no network, no secrets.

The container is the official python:3.13-slim image, pinned by digest, with no custom Dockerfile.
pytest is installed once into a cache folder on this computer (pinned to the same version as the
harness's own lock file) and mounted read-only into every test container.
"""

import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from patchwork import workspace

# Official image, pinned by digest: every run uses exactly the same bytes, even if the tag moves.
IMAGE_TAG = "python:3.13-slim"
IMAGE_DIGEST = "sha256:e48f59cdba69a3cbd9ed2cf0f348d90d45a8d350d98134cf1070bc106ee9ed90"
IMAGE = f"python@{IMAGE_DIGEST}"
DEPS_ROOT = Path.home() / ".cache" / "patchwork"
SANDBOX_USER = "65534:65534"  # 'nobody': not root inside the container
HARDENING = [
    "--network", "none",  # no network at all
    "--read-only", "--tmpfs", "/tmp:rw,nosuid,size=64m",  # read-only system; only a small scratch /tmp
    "--cap-drop", "ALL", "--security-opt", "no-new-privileges",  # no Linux superuser powers, ever
    "--user", SANDBOX_USER,
    "--memory", "512m", "--memory-swap", "512m", "--cpus", "1", "--pids-limit", "128",  # resource limits
]
def _identity(purpose: str) -> list[str]:
    """A readable unique name plus labels, so patchwork's containers are easy to spot and filter."""
    name = f"patchwork-{purpose}-{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:4]}"
    return ["--name", name, "--label", "app=patchwork", "--label", f"purpose={purpose}"]


SANDBOX_TEXT = f"official {IMAGE_TAG} @ {IMAGE_DIGEST[7:19]}; no network, read-only, non-root, limited"
TEST_COMMAND = ["python", "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", "tests"]
COMMAND_TEXT = " ".join(TEST_COMMAND)
ACCEPTANCE_COMMAND = ["python", "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", "/acceptance"]
REPORT_ARG = "--junitxml=/report/report.xml"
OUTPUT_LIMIT = 4000


def _skip_excluded(ws: Path):
    """copytree filter: leave secrets, Git data, dependencies and generated files out of the copy."""
    root = ws.resolve()

    def skip(folder: str, names: list[str]) -> list[str]:
        base = Path(folder).resolve().relative_to(root)
        return [name for name in names if workspace.is_excluded((base / name).as_posix())]

    return skip


class SandboxError(Exception):
    """Docker could not be used. The message is the reason."""


@dataclass
class SuiteResult:
    """The outcome of one full test-suite run."""

    status: str  # "passed", "failed" or "unverified"
    timeout: int
    exit_code: int | None = None
    passed: int = 0
    failed: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)
    reason: str = ""
    output: str = ""
    command: str = COMMAND_TEXT

    def summary(self) -> str:
        if self.status == "unverified":
            return f"UNVERIFIED ({self.reason})"
        return f"{self.status.upper()} ({self.passed} passed, {self.failed} failed)"

    def for_model(self) -> str:
        """The test output and exit status, as sent back to the model."""
        lines = [f"Test command: {self.command}", f"Exit status: {self.exit_code}"]
        if self.status == "unverified":
            lines.append(f"Result: UNVERIFIED, {self.reason}")
        else:
            lines.append(f"Result: {self.passed} passed, {self.failed} failed")
        if self.output:
            lines += ["Output:", self.output]
        return "\n".join(lines)


def _docker(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise SandboxError("docker is not installed or not on PATH") from exc


def _first_line(text: str) -> str:
    stripped = text.strip()
    return stripped.splitlines()[0] if stripped else "no output"


def ensure_image() -> None:
    """Download the pinned official image once (needs network; test runs do not)."""
    if _docker(["image", "inspect", IMAGE]).returncode == 0:
        return
    pull = _docker(["pull", IMAGE], timeout=600)
    if pull.returncode != 0:
        raise SandboxError(f"could not pull {IMAGE_TAG} at the pinned digest: {_first_line(pull.stderr)}")


def pytest_version() -> str:
    """The pytest version from the harness's own environment, which uv.lock pins."""
    return importlib.metadata.version("pytest")


def deps_dir() -> Path:
    return DEPS_ROOT / f"sandbox-pytest-{pytest_version()}-py3.13"


def ensure_deps() -> Path:
    """Install the pinned pytest once, using the official image itself, into a cache folder here.

    This one setup container has network access to download pytest; it never sees the workspace.
    """
    target = deps_dir()
    if (target / ".complete").exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    install = _docker(
        ["run", "--rm", *_identity("setup-pytest"), "-v", f"{target}:/deps", IMAGE, "pip", "install", "--quiet", "--disable-pip-version-check",
         "--no-cache-dir", "--upgrade", "--target", "/deps", f"pytest=={pytest_version()}"],
        timeout=600,
    )
    if install.returncode != 0:
        raise SandboxError(f"could not install pytest for the sandbox: {_first_line(install.stderr)}")
    (target / ".complete").touch()
    return target


def ensure_ready() -> Path:
    """Image pulled and pytest installed. Returns the folder to mount at /deps."""
    ensure_image()
    return ensure_deps()


def run_command(
    source: Path,
    command: list[str],
    timeout: int,
    report_dir: Path | None = None,
    purpose: str = "tests",
    extra_mounts: list[tuple[Path, str]] | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int | None, str, bool]:
    """Run a command on a read-only copy of `source` in a throwaway, hardened container.

    Returns (exit code, output, timed out). Only `source`, the pytest folder and an optional
    report folder are mounted; no environment variables from this computer are passed in.
    """
    deps = ensure_ready()
    identity = _identity(purpose)
    name = identity[1]
    args = ["run", "--rm", *identity, *HARDENING,
            "-e", "PYTHONPATH=/deps", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HOME=/tmp",
            "-v", f"{deps}:/deps:ro", "-v", f"{source}:/work:ro", "-w", "/work"]
    if report_dir is not None:
        args += ["-v", f"{report_dir}:/report"]
    for host, container in extra_mounts or []:
        args += ["-v", f"{host}:{container}:ro"]
    for key, value in (env or {}).items():
        args += ["-e", f"{key}={value}"]
    args += [IMAGE, *command]
    try:
        result = _docker(args, timeout=timeout)
    except subprocess.TimeoutExpired:
        _docker(["kill", name], timeout=30)  # stop the container, not just our wait for it
        return None, "", True
    return result.returncode, result.stdout + result.stderr, False


def tests_fingerprint(ws: Path) -> str:
    """Hash of every file under tests/, used to prove the tests did not change."""
    digest = hashlib.sha256()
    tests_dir = ws / "tests"
    if tests_dir.is_dir():
        for path in sorted(tests_dir.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                digest.update(path.relative_to(ws).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def _parse_report(report: Path) -> tuple[int, int, list[tuple[str, str]]]:
    """Read pytest's JUnit XML report: (passed, failed, [(test name, message)])."""
    root = ET.parse(report).getroot()
    passed = failed = 0
    failures = []
    for case in root.iter("testcase"):
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        if problem is not None:
            failed += 1
            name = f"{case.get('classname', '')}::{case.get('name', '')}".strip(":")
            failures.append((name, _first_line(problem.get("message") or problem.text or "")))
        elif case.find("skipped") is None:
            passed += 1
    return passed, failed, failures


def run_test_suite(
    ws: Path,
    timeout: int,
    command: list[str] | None = None,
    extra_mounts: list[tuple[Path, str]] | None = None,
    env: dict[str, str] | None = None,
    purpose: str = "tests",
) -> SuiteResult:
    """Run the full suite on a copy of the workspace and classify the outcome."""
    command = command or TEST_COMMAND
    try:
        ensure_ready()
    except SandboxError as exc:
        return SuiteResult("unverified", timeout, reason=f"test command could not run: {exc}")

    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "work"
        shutil.copytree(ws, copy, ignore=_skip_excluded(ws))
        report_dir = Path(tmp) / "report"
        report_dir.mkdir()
        report_dir.chmod(0o777)

        try:
            code, output, timed_out = run_command(
                copy, [*command, REPORT_ARG], timeout, report_dir, purpose, extra_mounts, env
            )
        except SandboxError as exc:
            return SuiteResult("unverified", timeout, reason=f"test command could not run: {exc}")
        output = output[-OUTPUT_LIMIT:]

        if timed_out:
            return SuiteResult("unverified", timeout, reason=f"tests timed out after {timeout}s")
        if code in (125, 126, 127):  # docker itself failed, or the command was not found
            return SuiteResult(
                "unverified", timeout, code, reason=f"test command could not run: {_first_line(output)}",
                output=output,
            )
        if code == 5:  # pytest: no tests were collected
            return SuiteResult("unverified", timeout, code, reason="no tests ran", output=output)

        report = report_dir / "report.xml"
        if not report.exists():
            return SuiteResult(
                "unverified", timeout, code,
                reason=f"test command could not run (exit status {code}): {_first_line(output)}",
                output=output,
            )
        passed, failed, failures = _parse_report(report)

    text = " ".join(command)
    if passed + failed == 0:
        return SuiteResult("unverified", timeout, code, reason="no tests ran", output=output, command=text)
    status = "passed" if code == 0 and failed == 0 else "failed"
    return SuiteResult(status, timeout, code, passed, failed, failures, output=output, command=text)


def run_acceptance(program_dir: Path, acceptance_dir: Path, timeout: int) -> SuiteResult:
    """Run the acceptance tests on a saved program, in the same hardened sandbox as the unit tests.

    The acceptance folder is mounted read-only at /acceptance; it is never copied into the program.
    """
    return run_test_suite(
        program_dir, timeout, ACCEPTANCE_COMMAND, extra_mounts=[(acceptance_dir.resolve(), "/acceptance")],
        env={"PROGRAM_DIR": "/work"}, purpose="acceptance",
    )


PROBE = Path(__file__).with_name("sandbox_probe.py")


def escape_check() -> list[dict]:
    """Run the escape attempts inside the same hardened sandbox the tests use."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        work.chmod(0o755)
        shutil.copy(PROBE, work / "probe.py")
        secret_names = sorted(
            name for name in os.environ if any(word in name.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD"))
        )
        code, output, timed_out = run_command(
            work, ["python", "probe.py", *secret_names], timeout=120, purpose="sandbox-check"
        )
    if timed_out:
        raise SandboxError("the escape check timed out")
    results = []
    for line in output.splitlines():
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not results:
        raise SandboxError(f"the escape check produced no results: {_first_line(output)}")
    return results
