# AgentHub R9 Dogfood Notes (`AgentHub_v0.5.1-preview-candidate`)

This document records concrete, observed friction points from an autonomous coding agent invoking **AgentHub R9** (`D:\AgentHub\personal-v051-r9\install\AgentHub_v0.5.1-preview-candidate\provider-setup.cmd`) to run a cross-model independent C++17 review (`claude-sonnet-5-5-medium`) on `D:\Projects\edge-vision-rtsp-cpp`.

---

## 1. Execution Ledger (Observed Timings, Tokens & Budget)

Initial owner authorization: `grant-launches 6`, `hours 8`, `provider antigravity-cli`, `lease-c9acfe947141f0b8`.

| Run | Command | Model | Status | Elapsed | Input / Output / Total Tokens | Budget Impact | Output |
| :--- | :--- | :--- | :--- | ---: | ---: | --- | :--- |
| 1a | `workflow-run` Stage 1 (`implement`) | `gemini-4-hydrogen-medium` | `RESULT_READY` | 153.92s (combined) | 63,382 / 18,994 / **82,376** | -1 spent | `outputs/concurrency_audit_dossier.md` (18,488 B) |
| 1b | `workflow-run` Stage 2 (`independent_review`) | `claude-sonnet-5-5-medium` | `REJECTED` (`ARTIFACT_MISSING`) | (part of 153.92s) | 69,974 / 6,488 / **76,462** | -1 spent | Missing (`agy.exe` headless MCP auto-deny) |
| 2 | `run` (10 `--input` files, `--timeout 240`) | `claude-sonnet-5-5-medium` | `UNCERTAIN` (`UNKNOWN_REQUIRES_RECONCILE`) | 182.48s | `null` (not reported) | 1 stuck `reserved` | Missing (`NO_TERMINAL_RESULT` at worker 180s cap) |
| 3 | `run` (4 `--input` files, `--timeout 180`) | `claude-sonnet-5-5-medium` | `RESULT_READY` | **96.51s** | 73,480 / 11,922 / **85,402** | -1 spent | `outputs/r9_claude_review_report.md` (13,861 B) |

**Totals**: 4 of 6 launches consumed (3 `spent` + 1 stuck `reserved` from `UNCERTAIN`), **244,240 reported tokens** across 3 reported calls (plus 1 uncounted timed-out call), ~433s total wall-clock wait.

---

## 2. Observed Friction Points

### P0-1: Headless `agy.exe` auto-denies MCP tools + `workflow-run` swallows the real error
- **What happened**: In Run 1b (`att-107a52b4336a6376`), `claude-sonnet-5-5-medium` read all staged files via `read_file`, then tried to invoke an MCP tool (`agy-fast`). Headless `agy.exe` (`mode: accept-edits`) aborted the turn with:
  `jetski: no output produced — a tool required the "mcp" permission that headless mode cannot prompt for, so it was auto-denied.`
- **Why it hurt**:
  1. Burned **76,462 tokens** and **1 launch** with zero usable output.
  2. `workflow-run --json` reported only `"reason_code": "ARTIFACT_MISSING"` and `"reason_detail": "declared artifact verification failed; client success is not accepted"`, hiding the `stderr` event in `.agenthub_personal/.../events.unified.jsonl`. Without manually digging into deep internal `.agenthub_personal` JSONL logs, an agent or operator cannot tell whether the model forgot to write the file, wrote to the wrong path, or crashed on MCP permissions.
- **Workaround required**: Explicitly injecting a prompt warning (`"NEVER call any mcp_* tool; use ONLY read_file and write_file"`) in a direct `run` call.

### P0-2: `workflow-run` lacks `--review-only` and hardcodes Stage 2 `rev_prompt`
- **What happened**: In `provider_cli.py:979-1033`, `workflow-run` always executes Stage 1 (`implement`) before Stage 2 (`independent_review`), and hardcodes `rev_prompt` (`"Conduct an independent senior engineering review of ... Write numbered High/Medium/Low findings to ..."`).
- **Why it hurt**:
  1. Reviewing already-implemented code required burning an extra Stage 1 `implement` launch (**82,376 tokens**) just to produce an intermediate dossier.
  2. Because Stage 2's prompt is hardcoded, `--prompt-file` cannot pass review criteria or headless tool constraints to the review model.

### P0-3: Worker profile `timeout_seconds: 180` silently overrides CLI `--timeout 240`
- **What happened**: Run 2 passed `--timeout 240` with 10 `--input` files, but `att-7c0229a2fcec8150` terminated at **182.48s** with `status: "UNCERTAIN"`, `reason_code: "UNKNOWN_REQUIRES_RECONCILE"`, `events.unified.jsonl: "NO_TERMINAL_RESULT"`, and left **`reserved: 1`** permanently locked in budget.
- **Why it hurt**:
  1. `authorize` wrote `timeout_seconds: 180` into `.agenthub_personal/workers/antigravity.json`, and passing `--timeout 240` on `run` did not extend the underlying worker timeout or warn about the mismatch.
  2. `UNCERTAIN` provides no `stderr`/`stdout` hint about *why* the child was killed (timeout vs crash) and leaves 1 launch permanently in `reserved` without a `reconcile` subcommand in `provider-setup.cmd`.

### P1-1: `TTY_REQUIRED` gate in agent subshells & no path-mismatch feedback
- **What happened**: `provider-setup.cmd authorize` failed with `TTY_REQUIRED` inside the agent's non-TTY shell even with `--yes`. When the human owner ran `authorize` manually, they initially copy-pasted a sibling project path (`D:\Projects\arm64-edge-os-lab`), requiring a second round-trip.
- **Why it hurt**: Good security intent, but there is no `authorize --print-cmd` helper or quick pre-flight check, and `lease status --json` requires scanning all historical/other-project leases without a `--project` filter.

### P1-2: Multi-file `--input` repetition & `.agenthub_personal/` repo pollution
- **What happened**: Staging 9–10 files required repeating `--input <path>` 9–10 times on the CLI (no `--input-glob`, `--input-dir`, or `--input-manifest`). Running `authorize`/`workflow-run` also created `.agenthub_personal/` (hundreds of nested state/evidence files) directly inside the target Git repository without checking `.gitignore`.
- **Why it hurt**: Without manually adding `.agenthub_personal/` to `.gitignore`, `git status` is flooded with internal broker state and risks accidental commits.

---

## 3. Signal-to-Noise & Value Assessment (Once Focused)

Once Run 3 succeeded (`96.51s`, `85,402` tokens, `4` focused files), Claude's cross-model review delivered **high signal-to-noise**:
- **Confirmed High defects caught**:
  1. **Null `sws_ctx` segfault** in `FfmpegRtspSource::read_frame()` after failed `sws_getContext()` (missed by Gemini's Stage 1 dossier!).
  2. **`stop()` self-detach UAF / deadlock** when invoked from `DetectionCallback` / `AlertCallback`.
- **Confirmed Medium defects caught**:
  - `sink_loop()` silent permanent write failure without reopen/backoff.
  - `abort_requested_` never cleared on restart (`prepare_start()`).
  - `FfmpegRtspSink::close()` setting `abort_requested_` before `av_write_trailer()`, plus `write_frame()` lacking `has_valid_frame_buffer()` stride/size validation.
  - `FfmpegRtspSource::width()`/`height()`/`fps()` non-atomic data race.
- **Over-stated dossier claims accurately filtered**: Claude correctly downgraded 4 inflated "High" items from Gemini's dossier (`start()` one-shot behavior, `width()`/`height()`/`fps()` external-only race, `SourceState::Stopped` reachability, and `av_frame_unref` behavior).

---

## 4. Prioritized Recommendations for AgentHub R10

| Priority | Area | Concrete Improvement |
| --- | --- | --- |
| **P0** | Headless `agy.exe` | Disable/disallow interactive-only MCP tools in headless worker config (or inject system instruction), and surface `stderr` / `events.unified.jsonl` error lines directly in `provider-run/1` `reason_detail`. |
| **P0** | `workflow-run` | Add `--review-only` (skip Stage 1 `implement`) and `--review-prompt-file` so custom review criteria and constraints reach the review model. |
| **P0** | Timeout & `UNCERTAIN` | Honor `--timeout` over cached `worker_profile.timeout_seconds`, and provide a `reconcile` / `budget release` recovery path for `UNKNOWN_REQUIRES_RECONCILE`. |
| **P1** | Input ergonomics | Support `--input-manifest <file>` / `--input-glob` and `--project` filtering on `lease status`. |
| **P1** | Git hygiene | Auto-append `.agenthub_personal/` to `.gitignore` (or store runtime broker state under `%LOCALAPPDATA%\AgentHub\projects\<hash>`). |
