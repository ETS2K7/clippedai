# Codebase Guardrails & Immutable Boundaries

This document establishes strict architectural and file-level guardrails to ensure that no existing, working code is accidentally touched, refactored, or broken during the implementation of the new add-on feature.

---

## 1. Protected Files & Directories — DO NOT TOUCH LIST

The following files constitute the core video intelligence and clipping engine of **ClippedAI**. They are **100% frozen and immutable** for this task.

| File / Directory | Function | Protection Status |
|------------------|----------|:-----------------:|
| `backend/src/pipeline.py` | Multi-stage clipping pipeline orchestration | **STRICTLY FROZEN** |
| `backend/src/video_processing.py` | 2D AR-safe cropping, multi-speaker split layouts | **STRICTLY FROZEN** |
| `backend/src/signal_helpers.py` | Stationary cluster locking ($\sigma < 0.06$), camera stabilization | **STRICTLY FROZEN** |
| `backend/src/subtitles.py` | Layout-aware kinetic subtitle generation (.ass) | **STRICTLY FROZEN** |
| `backend/src/downloader.py` | YouTube download & mono audio extraction | **STRICTLY FROZEN** |
| `backend/src/transcriber.py` | AssemblyAI speech diarization & word timestamps | **STRICTLY FROZEN** |
| `backend/src/virality.py` | 4-tier LLM virality & psychological hook scoring | **STRICTLY FROZEN** |
| `backend/src/thumbnails.py` | Centered CTR hook thumbnail generation | **STRICTLY FROZEN** |
| `backend/src/export_pack.py` | Social media SEO distribution packaging | **STRICTLY FROZEN** |
| `backend/fast-asd/` *(entire directory)* | TalkNet + S3FD lip-sync active speaker tracking | **STRICTLY FROZEN** |
| `backend/fast_asd_local.py` | Local Fast-ASD tracker interface | **STRICTLY FROZEN** |
| `backend/server.py` | FastAPI REST API & Server-Sent Events (SSE) server | **STRICTLY FROZEN** |
| `backend/config.py` | Core configuration, directories, and constants | **STRICTLY FROZEN** |
| `backend/fonts/` *(entire directory)* | Project fonts (`Komika_Axis.ttf`) | **STRICTLY FROZEN** |
| `docs/` *(entire directory)* | Web showcase, demo media, landing page | **STRICTLY FROZEN** |
| `DESIGN.md` | Architecture design specification | **STRICTLY FROZEN** |
| `LICENSE` | MIT License | **STRICTLY FROZEN** |

---

## 2. Permitted Files & Scopes

Modifications are strictly restricted to the following scopes:

1. **New Add-on Module(s):**
   - All new logic must live in self-contained, isolated files (e.g. `backend/src/addons/` or similar dedicated new module).
   - Zero shared state or mutable dependencies on existing modules.

2. **CLI Entry Point Hook (`cli.py`):**
   - **Only** surgical addition of optional CLI flag(s) or subcommand for the add-on.
   - **Never** modify existing default argument parsing (`--url`, `--aspect-ratio`, `--no-clip`, `--focus`) or the interactive clipping flow.

3. **New Test Suite:**
   - Dedicated test files located in `tests/` to validate the new add-on without altering any existing workflows.

4. **Tracking & Audit Files:**
   - `Review.md`
   - `diff.md`
   - `Roadmap.md`
   - `Guardrails.md`

---

## 3. Operational & Git Safety Guardrails

- **Branch Protection:**
  - Active branch MUST be `feature/new-feature` (or an explicitly named feature branch).
  - Pushing to `origin/main` is **STRICTLY FORBIDDEN**.
- **No Destructive Git Commands:**
  - Commands like `git push -f`, `git reset --hard origin/main`, or deleting remote branches are strictly disallowed.
- **Clean Tree Rule:**
  - No generated artifacts, virtual environment binaries, `.env` files, or temporary files (`.mp4`, `.wav`, `.cache`) may ever be staged or committed.
- **Zero-Regression Rule:**
  - Before any work is considered complete, the existing pipeline (`./cli.py --help` and core imports) must pass verification with zero warnings or errors.
