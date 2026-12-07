# Rules for patchwork

## Tests

- Use pytest, never unittest. The harness tests live in `tests/` and run with `pytest` from the repo root.
- Never call a real outside service in a test. The model is replaced by `FakeModel` (`tests/fakes.py`), the
  Docker sandbox by the `test_runs` fixture, and HTTP by a fake `httpx.post`. No API key, network or Docker.
- Swap dependencies with `monkeypatch` in the test. Do not change program code just to make it testable.
- Tests must be fast: the whole suite runs in well under a second. No sleeps, no real containers or downloads.
- Test logic that can break and the edge cases that matter (rejected patches, paths outside the workspace,
  limits, failure paths). Do not test trivial things such as a value equalling what was just assigned.
- Repeated setup goes in a `@pytest.fixture` (shared ones in `tests/conftest.py`), not copied into each test.
- When a test would check the same thing with more than two inputs, use `@pytest.mark.parametrize`.
- `workspace/tests/` are the demo program's tests that the agent runs; they are not harness tests.
