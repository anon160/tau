# tau

`tau` is a tool-calling agent harness for
[Physical-Engineering's Last Exam (PLE)](https://ple-bench.com), a benchmark of
real-world structural, civil, electrical, and mechanical engineering tasks.

The harness runs as a WebSocket server next to an isolated task container. It
gives the model four built-in tools (`bash`, `read_file`, `write_file`,
`edit_file`), exposes the task's local MCP servers, and finishes with a written
deliverable plus a closing summary when the model stops calling tools.

## Entry

```yaml
name: tau
model_api: google-cloud/gemma-4-26b   # Gemma 4 26B A4B
```

The entry contains no API keys. The evaluator supplies the model endpoint and
key through the standard `MODEL_*`, `OPENAI_*`, and `GEMINI_*` variables.

## Layout

| Path | Purpose |
| --- | --- |
| `submission.yaml` | Entry name, model, install and serve commands |
| `serve.py` | WebSocket server, conversation loop, tools, compaction |
| `taskbridge.py` | JSON protocol client used to call the task container |
| `spec_constraints.py` | Extracts and enforces constraints stated in the task |
| `optimization.py` | Post-compliance objective optimization round |
| `deliverable_extractors.py` | Validates and extracts produced deliverables |
| `test_*.py` | Unit tests (`python -m pytest`) |
| `artifacts/` | Dev-set outputs and `manifest.json` written by `eval/run.py` |

## How it works

- The model works through the task container only; it never touches the
  grader or the network beyond its declared model endpoint.
- Task constraints found in the prompt are locked in a spec gate before the
  worker starts, so a later planner cannot silently loosen them.
- A precheck runs an embedded `solution.py` under the task's time contract
  before the verifier does.
- The precheck inspects deliverable contents, not just their extensions:
  zipped bundles are expanded and every member is format-checked, non-finite
  numbers (`inf`/`nan`) are reported, and a workbook that cannot be read is a
  failure rather than a silently skipped check.
- Metrics in `/tmp/deliverable_metrics.json` that declare a `source_ref`, or
  a `reduce` (`sum`/`min`/`max`/`mean`/`count`/`product`) over input
  `source_ref`s, are recomputed from the written deliverables; disagreement is
  a precheck failure. A CSV input can name one row (`?row=&col=`) or a whole
  column (`?column=`), and relative source_ref paths resolve against the task
  workdir. An optional `cross_check` object supplies a second, independent
  derivation (a value, `source_ref`, or `reduce`+`inputs`); it must agree with
  the primary value within `rtol`/`atol` (default relative `1e-6`).
- A persistent gap ledger carries precheck failures and verifier gaps across
  fix rounds, merges identical gaps from different sources, and tracks
  open/resolved/reopened counts, so later fixes re-check earlier ones instead
  of dropping them.
- The worker and verifier prompts require range/worst-case checks, complete or
  justified case coverage (both extremes when sampling), a second independent
  derivation for headline results, fixed seeds and worst-case reporting for
  stochastic work, calibration validated on independent points, exact
  catalogue-row selection, one source of truth for parameters and outputs, and
  a generated plot inspected with `view_image` for range-dependent work.
- Known-answer checker canaries (`test_checker_canaries.py`) exercise clean
  fixtures and single-mutation deliverables (wrong value, reducer, unit,
  missing column, cross-check mismatch, non-finite values, corrupt archives)
  so a checker cannot silently stop reading an artifact.
- When the task states an optimization objective and the hard constraints are
  met, an extra round searches for a better feasible design.
- Long conversations are compacted at `COMPACT_AT_TOKENS` (45000 here) so the
  run stays inside the model's context window.

Optional environment variables: `MAX_OUTPUT_TOKENS`, `COMPACT_AT_TOKENS`,
`REASONING_EFFORT`, `OPTIMIZE_ROUND`, `SPEC_LOCK_BASELINE`.

## Running locally

This repository is an entry for the PLE kit, which provides the task
containers, graders, and dev set. From a checkout of
[`google-research/ple`](https://github.com/google-research/ple):

```bash
# Build and check the entry
uv run python -m kit check ../tau --env-file ../local.env

# Grade the committed artifacts without rerunning the harness
uv run python eval/run.py --artifacts ../tau --env-file ../local.env

# Run one dev task and export it
uv run python eval/run.py ../tau --tasks wind-diaphragm-shear \
  --attempts 1 --out runs/wind --env-file ../local.env
```

For local runs, `google-cloud/gemma-4-26b` is reached through a
`MODEL_PROXY_URL` model server. The official kit proxy uses Vertex AI; any
OpenAI-compatible relay that serves the same model name works too.

## Artifact status

`artifacts/` currently holds the results exported for 3 of the 29 dev tasks
(`data-hall-mep-routing`, `data-center-site-model`, `wind-diaphragm-shear`).
They are being regenerated under the declared Gemma 4 26B A4B model before the
final submission; the committed `manifest.json` records the model and harness
tree that produced each one.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
