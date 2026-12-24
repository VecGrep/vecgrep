# Changelog

All notable changes to VecGrep are documented here.

---

## [2.0.2] — 2026-12-25

**After upgrading, run `index_codebase` with `force=True` once per project.** Indexes made
with 1.5.0 to 2.0.1 can miss code or contain duplicates, and this repairs them.

### Fixed

- **Code missing from search after an edit** — re-indexing an edited file removed its
  unchanged functions and classes from the index. This also happened with live sync. (#60)
- **Duplicates with `force=True`** — `index_codebase` added every chunk again on each
  run, and kept the chunks of deleted files. (#61)
- **Growing index folder** — old versions of the data are now cleaned up, and files
  are written in batches, so far fewer are created. An existing index shrinks the next
  time you run `index_codebase`. (#62)

---

## [2.0.1] — 2026-12-25

### Fixed

- **Search scores on projects with 256+ chunks** — results from the IVF-PQ index
  are now rescored with the full vectors, so scores match the real cosine
  similarity. Before, scores were far too low and the default `min_score` of 0.35
  removed good results from `search_code`. `hybrid_search` is fixed too. (#48)
- **`search_code` message when every result is below `min_score`** — it now shows
  the best score instead of suggesting a re-index.
- **`.gitignore` matching** — patterns are now matched the way Git does it. Before,
  `out/`, `/logs` and `!keep.txt` had no effect, so ignored build folders were
  indexed. Run `index_codebase` once to remove those files from an existing index,
  and `index_graph` with `force=True` to rebuild an existing graph. (#49)
- **Empty index folders** — `get_index_status` and `hybrid_search` no longer create
  an empty index for a project that was never indexed. They say so instead. For a
  path that does not exist, they and `search_code` return an error. (#50)
- **Relative imports in the graph** — `index_graph` no longer leaves out Python files
  with imports such as `from . import x`, and now links the two files. Run it with
  `force=True` to rebuild an existing graph. (#57)

---

## [2.0.0] — 2026-06-09

### Added

- **Knowledge graph index** — `index_graph` builds a structural code graph from
  any indexed codebase using tree-sitter AST extraction (no LLM required).
  Extracts files, functions, classes, and methods as nodes; `contains`, `calls`,
  `imports`, and `inherits` as directed edges. Graph is persisted as
  `graph.json` alongside the vector index in `~/.vecgrep/<project>/`.

- **`search_graph` MCP tool** — keyword search over node labels (function names,
  class names, file names). Returns matching nodes with kind, source location,
  and connectivity degree.

- **`graph_neighbors` MCP tool** — given a node ID or label, returns its
  direct structural neighborhood: callers, callees, imports, contains, and
  inheritance edges. Supports `depth` up to 4 hops.

- **`hybrid_search` MCP tool** — blends vector similarity and graph proximity
  into a single ranked result list. Score formula:
  `α × vector_score + (1−α) × graph_score`. Both inputs are normalised to
  `[0, 1]`. Requires both `index_codebase` and `index_graph` to have been run;
  degrades gracefully to pure vector search if the graph index is absent.

- **`networkx>=3.2` dependency** — used for graph construction, BFS traversal,
  and JSON serialisation via `networkx.readwrite.json_graph`.

- **`tree-sitter==0.21.3` pin** — pins tree-sitter to the version compatible
  with `tree-sitter-languages 1.10.x` to prevent silent extraction failures
  caused by the 0.22+ API break.

---

## [1.8.0] — 2026-05-19

### Added

- **`min_score` parameter on `search_code`** — filters out results below a
  cosine similarity threshold before returning them. Default is `0.35`, which
  cuts noise without affecting relevant results. Set to `0.0` to disable.
  Values are clamped to `[0.0, 1.0]`.
- **`Min score` field in `get_index_status`** — surfaces the default threshold
  so users know filtering is active and how to override it.

---

## [1.7.0] — 2026-03-04

### Added

- **BYOK cloud embedding providers** — bring your own API key to use OpenAI,
  Voyage AI, or Google Gemini embeddings instead of the default local model.
  Pass `provider="openai"` (or `"voyage"` / `"gemini"`) to `index_codebase`.

  | Provider | Model | Dims | API key env var | Install extra |
  |---|---|---|---|---|
  | `openai` | `text-embedding-3-small` | 1536 | `VECGREP_OPENAI_KEY` | `vecgrep[openai]` |
  | `voyage` | `voyage-code-3` | 1024 | `VECGREP_VOYAGE_KEY` | `vecgrep[voyage]` |
  | `gemini` | `gemini-embedding-exp-03-07` | 3072 | `VECGREP_GEMINI_KEY` | `vecgrep[gemini]` |

- **Strategy-pattern `EmbeddingProvider` ABC** — `LocalProvider`,
  `OpenAIProvider`, `VoyageProvider`, and `GeminiProvider` all implement the
  same `embed(texts) → np.ndarray` interface. Adding new providers only
  requires subclassing `EmbeddingProvider`.

- **Dynamic vector dimensions** — `VectorStore` now stores the embedding
  dimensionality in the meta table and creates the LanceDB schema with the
  correct dims for the chosen provider (384 / 1024 / 1536 / 3072). Backward
  compatible: existing 384-dim indexes open without migration.

- **Provider lock** — once a project index is built with a provider, re-
  indexing with a different provider requires `force=True`. This prevents
  silent dimension mismatches. The lock is stored in the per-project meta
  table; switching with `force=True` drops and recreates the chunks table.

- **`get_index_status` now reports provider metadata** — the `Provider`,
  `Model`, and `Dimensions` fields are printed in the status output.

- **Optional dependency extras in `pyproject.toml`** —
  `vecgrep[openai]`, `vecgrep[voyage]`, `vecgrep[gemini]`, `vecgrep[cloud]`
  install only the packages needed for the chosen provider.

### Changed

- **Live-sync guard for cloud providers** — `watch=True` is rejected for any
  non-local provider; live file-change sync with cloud embeddings would
  incur unbounded API costs.

- **`_get_meta` / `_set_meta` helpers on `VectorStore`** — refactored
  manual meta-table queries into reusable key/value helpers used throughout
  the store.

### Tests

- Added a full BYOK test suite (`tests/test_providers.py`) covering:
  - Provider registry (`get_provider`, unknown provider errors)
  - `LocalProvider` shape, dtype, and L2-normalization
  - Backward-compatible `embed()` free function
  - Cloud providers raising `RuntimeError` when API key or package is missing
  - `OpenAIProvider`, `VoyageProvider`, `GeminiProvider` with mocked API
    responses (shape, dtype, normalization, empty-input edge cases)

---

## [1.6.0] — 2026-03-02

### Added

- **Merkle tree change detection** — incremental re-indexing now uses a Merkle
  tree to detect file changes, reducing unnecessary re-embedding on large
  codebases with many unchanged files.
- **Auto-reindex on startup** — when `watch=True`, VecGrep detects any files
  that changed while the watcher was offline and re-indexes them automatically
  on the next startup.
- **`stop_watching` MCP tool** — new tool to stop the background file watcher
  for a project without restarting the server.
- **Watch state persistence** — watched project paths are persisted to disk so
  the watcher can be restored after a server restart.

### Fixed

- Corrected `create_index` positional argument misuse in `VectorStore` that
  could cause index builds to fail silently.
- Fixed a race condition in the Merkle tree watcher that could cause duplicate
  re-index events on rapid file saves.

### Tests

- Added full test coverage for Merkle tree edge cases, watch persistence,
  auto-reindex on startup, and `stop_watching` tool.

---

## [1.5.0] — 2026-02-28

### Breaking Changes

- **Store backend replaced**: SQLite + numpy vector store replaced with LanceDB.
  Existing indexes at `~/.vecgrep/` must be re-indexed after upgrading —
  simply run `index_codebase` again on your project.

### Added

**Performance**
- **fastembed ONNX backend** — default embedding backend switched from
  sentence-transformers (PyTorch) to fastembed (ONNX Runtime).
  MCP server startup: ~6.6s → ~1.25s. First embed call: ~2–3s → ~100ms.
- **IVF-PQ ANN index** — `build_index()` creates an approximate nearest
  neighbour index after indexing for sub-linear search on large codebases.
- **`file_stats` table** — O(files) change detection table. Incremental
  re-indexing now reads one row per file instead of scanning all chunks.
- **Auto device detection** — selects Metal (Apple Silicon), CUDA (NVIDIA),
  or CPU automatically for the torch backend.

**Configuration**
- `VECGREP_BACKEND` env var — `onnx` (default, fast) or `torch` (any HF model).
- `VECGREP_MODEL` env var — override the default HuggingFace model ID.
- Default model switched to [`isuruwijesiri/all-MiniLM-L6-v2-code-search-512`](https://huggingface.co/isuruwijesiri/all-MiniLM-L6-v2-code-search-512),
  fine-tuned for semantic code search (384-dim, ~80MB one-time download).

**MCP tools**
- `stop_watching` — new tool to explicitly stop watching a codebase path.
- Watch state persisted to `~/.vecgrep/watched.json` and restored on restart.
- Background startup sync via daemon thread — server starts immediately.

**Developer experience**
- `.githooks/pre-commit` lint check — run `git config core.hooksPath .githooks`
  once per clone to enable.

### Fixed

- `build_index()` passed `"vector"` as positional arg to `create_index()`,
  mapping to `metric` instead of `vector_column_name`.
- `list_tables()` returned `ListTablesResponse` instead of a plain list,
  causing `set()` to fail with an unhashable type error.

### Performance summary

| Metric | 1.0.0 | 1.5.0 |
|---|---|---|
| MCP server startup | ~6.6s | ~1.25s |
| Model load (first embed) | ~2–3s | ~100ms |
| Change detection | O(chunks) SHA-256 | O(files) mtime+size |

---

## [1.0.0] — 2026-02-22

First stable release.

### Added

**Core features**
- AST-based code chunking via `tree-sitter-languages` for Python, JavaScript/TypeScript, Rust, Go, Java, C/C++, Ruby, Swift, Kotlin, and C#
- Local embeddings using `all-MiniLM-L6-v2` (384-dim, ~80 MB one-time download, no API key required)
- SQLite-backed vector store at `~/.vecgrep/<project-hash>/index.db`
- Cosine similarity search with in-memory embedding cache (eliminates per-query full-table scan)
- Incremental indexing via SHA-256 file hashing — unchanged files are skipped on re-index
- Orphan cleanup — chunks for deleted files are removed on the next index run
- Three MCP tools: `index_codebase`, `search_code`, `get_index_status`

**Robustness**
- Per-path threading lock prevents concurrent indexing corruption
- Atomic file updates via `replace_file_chunks()` (DELETE + INSERT in a single transaction)
- Context-manager support on `VectorStore` guarantees connection closure on exceptions
- `top_k` clamped to `max(1, min(top_k, 20))` — negative values no longer crash
- Query validation: empty queries and queries over 500 characters return a clean error string
- `followlinks=False` in directory walk prevents symlink loops
- Try/except on all MCP tool functions — errors surface as readable strings, not tracebacks

**Tooling**
- 52 tests across `test_store`, `test_chunker`, `test_embedder`, and `test_server`
- CI with ruff lint, pytest with coverage upload to Codecov, and non-blocking pyright
- Published to PyPI — install with `pip install vecgrep` or run directly with `uvx vecgrep`

### Changed

- `pyproject.toml`: tightened dependency version ranges, added dev extras (`pytest`, `ruff`, `pyright`)

---

## [0.1.0] — 2026-02-22 *(pre-release, not published)*

Initial working prototype — basic indexing and search functional but without hardening, tests, or PyPI packaging.
