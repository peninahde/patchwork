"""Run the workspace tests in a disposable Docker container with no network access and no secrets."""

import hashlib
import shutil
import subprocess
import tempfile
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from patchwork import workspace

IMAGE = "patchwork-sandbox:1"
DOCKERFILE = Path(__file__).with_name("sandbox.Dockerfile")
TEST_COMMAND = ["python", "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", "tests"]
COMMAND_TEXT = " ".join(TEST_COMMAND)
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
    """Build the sandbox image once. This step needs network access; test runs do not."""
    if _docker(["image", "inspect", IMAGE]).returncode == 0:
        return
    build = _docker(["build", "-t", IMAGE, "-f", str(DOCKERFILE), str(DOCKERFILE.parent)], timeout=600)
    if build.returncode != 0:
        raise SandboxError(f"could not build the sandbox image: {_first_line(build.stderr)}")


def run_command(
    source: Path, command: list[str], timeout: int, report_dir: Path | None = None
) -> tuple[int | None, str, bool]:
    """Run a command on a read-only copy of `source` in a throwaway container.

    Returns (exit code, output, timed out). No environment variables or files other
    than `source` are passed in, and the container has no network.
    """
    name = f"patchwork-test-{uuid.uuid4().hex[:8]}"
    args = ["run", "--rm", "--network", "none", "--name", name, "-v", f"{source}:/work:ro", "-w", "/work"]
    if report_dir is not None:
        args += ["-v", f"{report_dir}:/report"]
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


def run_test_suite(ws: Path, timeout: int) -> SuiteResult:
    """Run the full suite on a copy of the workspace and classify the outcome."""
    try:
        ensure_image()
    except SandboxError as exc:
        return SuiteResult("unverified", timeout, reason=f"test command could not run: {exc}")

    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "work"
        shutil.copytree(ws, copy, ignore=_skip_excluded(ws))
        report_dir = Path(tmp) / "report"
        report_dir.mkdir()
        report_dir.chmod(0o777)

        try:
            code, output, timed_out = run_command(copy, [*TEST_COMMAND, REPORT_ARG], timeout, report_dir)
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

    if passed + failed == 0:
        return SuiteResult("unverified", timeout, code, reason="no tests ran", output=output)
    status = "passed" if code == 0 and failed == 0 else "failed"
    return SuiteResult(status, timeout, code, passed, failed, failures, output=output)
