# patchwork usage

Options: `--auto`, `--max-calls N`, `--budget USD`, `--test-timeout S`, `--reasoning low|medium|high`.
In a session: `/undo`, `/changes`, `/model <id>`, `/apply <patch file>`, `exit`.

| Command | Run from | What it does |
|---|---|---|
| `patchwork compare -m <model>` | repo root | the same change as a whole file and as a diff: tests, tokens, time, cost |
| `patchwork find "<what the code does>"` | `workspace/` | search code by meaning (local EmbeddingGemma 2) |
| `patchwork lookup-eval` | `workspace/` | grep vs embeddings on `inputs/lookup_questions.json` |
| `patchwork model-compare -m <a> -m <b>` | repo root | two models on `inputs/feature_request.txt` from tag `compare-base`, then the acceptance test |
| `patchwork sandbox-check` | anywhere | escape attempts inside the test sandbox |

## Layout

| Path | Contents |
|---|---|
| `harness/patchwork/` | the harness (CLI, tool loop, tools, sandbox, code index, tracing) |
| `workspace/` | the demo program `wordstats` and its unit tests: the only folder the model can see |
| `inputs/` | sample input, lookup questions, the model-compare feature request, whole-file vs diff comparison files |
| `acceptance/` | the acceptance test, kept outside the workspace |
| `tests/` | unit tests for the harness, with a scripted fake model and no Docker: run `pytest` from the repo root |
