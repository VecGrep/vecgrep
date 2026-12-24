
"""LanceDB-backed vector store."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import lancedb
import numpy as np
import pyarrow as pa

_log = logging.getLogger(__name__)

# LanceDB keeps the old version of a table after every write. Clean up once a table has
# more old ones than this. Recent ones stay: another process may still be reading them.
_MAX_OLD_VERSIONS = 20
_VERSION_RETENTION = timedelta(minutes=1)

# Keeps the SQL filter small when many files are deleted at once
_DELETE_BATCH_FILES = 500

# Minimum chunks needed before building an ANN index (IVF-PQ requires enough data)
_INDEX_MIN_ROWS = 256

# IVF-PQ distances come from compressed vectors, so on their own they are far from
# the real cosine distance. Search more partitions than the default, then rescore
# this many candidates per requested result with the full vectors.
_SEARCH_NPROBES = 100
_SEARCH_REFINE_FACTOR = 30


def _chunks_schema(dims: int) -> pa.Schema:
    """Return the chunks table schema for a given embedding dimensionality."""
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("file_path", pa.string()),
        pa.field("start_line", pa.int32()),
        pa.field("end_line", pa.int32()),
        pa.field("content", pa.string()),
        pa.field("file_hash", pa.string()),
        pa.field("chunk_hash", pa.string()),
        pa.field("mtime", pa.float64()),
        pa.field("size", pa.int64()),
        pa.field("vector", pa.list_(pa.float32(), dims)),
    ])


# Backward-compatible module-level schema (384 dims, local provider default)
schema = _chunks_schema(384)

_file_stats_schema = pa.schema([
    pa.field("file_path", pa.string()),
    pa.field("file_hash", pa.string()),
    pa.field("mtime", pa.float64()),
    pa.field("size", pa.int64()),
])

_meta_schema = pa.schema([
    pa.field("key", pa.string()),
    pa.field("value", pa.string()),
])


def _sql_list(values: list[str]) -> str:
    """Return values as a quoted and escaped SQL list, for use after IN."""
    return "(" + ", ".join("'" + v.replace("'", "''") + "'" for v in values) + ")"


class VectorStore:
    def __init__(self, index_dir: Path, dims: int = 384) -> None:
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = str(self.index_dir / "lancedb")
        self._db = lancedb.connect(self.db_path)

        existing = set(self._db.list_tables().tables)

        # Open/create meta table first so we can read stored dims
        self.meta_table_name = "meta"
        if self.meta_table_name not in existing:
            self._meta_table = self._db.create_table(self.meta_table_name, schema=_meta_schema)
        else:
            self._meta_table = self._db.open_table(self.meta_table_name)

        # Use stored dims if present, otherwise use the provided param
        stored_dims = self._get_meta("dims")
        self._dims = int(stored_dims) if stored_dims is not None else dims

        self.table_name = "chunks"
        if self.table_name not in existing:
            self._table = self._db.create_table(
                self.table_name, schema=_chunks_schema(self._dims)
            )
            self._set_meta("dims", str(self._dims))
        else:
            self._table = self._db.open_table(self.table_name)

        # Per-file stats table: one row per file, O(files) reads for change detection
        self._file_stats_table_name = "file_stats"
        if self._file_stats_table_name not in existing:
            self._file_stats_table = self._db.create_table(
                self._file_stats_table_name, schema=_file_stats_schema
            )
        else:
            self._file_stats_table = self._db.open_table(self._file_stats_table_name)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> VectorStore:
        return self

    def __exit__(self, *args: object) -> None:
        pass  # LanceDB doesn't require explicit closing

    # ------------------------------------------------------------------
    # Meta helpers
    # ------------------------------------------------------------------

    def _get_meta(self, key: str) -> str | None:
        """Return the stored value for *key*, or None if not present."""
        if self._meta_table.count_rows() == 0:
            return None
        rows = self._meta_table.search().where(f"key = '{key}'").limit(1).to_list()
        return rows[0]["value"] if rows else None

    def _set_meta(self, key: str, value: str) -> None:
        """Upsert a single key/value pair in the meta table."""
        self._meta_table.delete(f"key = '{key}'")
        self._meta_table.add([{"key": key, "value": value}])

    # ------------------------------------------------------------------
    # Provider meta
    # ------------------------------------------------------------------

    def set_provider_meta(self, provider: str, model: str, dims: int) -> None:
        """Persist the provider/model/dims used to build this index."""
        self._set_meta("provider", provider)
        self._set_meta("model", model)
        self._set_meta("dims", str(dims))

    def get_provider_meta(self) -> dict:
        """Return stored provider metadata (provider, model, dims)."""
        return {
            "provider": self._get_meta("provider") or "local",
            "model": self._get_meta("model") or "unknown",
            "dims": int(self._get_meta("dims") or self._dims),
        }

    # ------------------------------------------------------------------
    # Chunks table management
    # ------------------------------------------------------------------

    def drop_and_recreate_chunks(self, dims: int) -> None:
        """Drop and recreate the chunks table with new dimensionality.

        Used when force re-indexing with a different embedding provider.
        """
        self._db.drop_table(self.table_name)
        self._table = self._db.create_table(
            self.table_name, schema=_chunks_schema(dims)
        )
        self._dims = dims
        self._set_meta("dims", str(dims))

        # Also clear file_stats so everything is re-indexed
        self._db.drop_table(self._file_stats_table_name)
        self._file_stats_table = self._db.create_table(
            self._file_stats_table_name, schema=_file_stats_schema
        )

    # ------------------------------------------------------------------
    # File stats helpers (O(files), not O(chunks))
    # ------------------------------------------------------------------

    def get_file_stats(self) -> dict[str, dict]:
        """Return {file_path: {file_hash, mtime, size}} — reads from file_stats table (O(files))."""
        if self._file_stats_table.count_rows() == 0:
            return {}
        rows = self._file_stats_table.search().limit(None).to_list()
        return {
            r["file_path"]: {
                "file_hash": r["file_hash"],
                "mtime": r["mtime"],
                "size": r["size"],
            }
            for r in rows
        }

    def _upsert_file_stats(self, stats: list[dict]) -> None:
        """Insert or replace rows in the file_stats table."""
        paths = [stat["file_path"] for stat in stats]
        self._file_stats_table.delete(f"file_path IN {_sql_list(paths)}")
        self._file_stats_table.add(stats)

    def get_file_hashes(self) -> dict[str, str]:
        """Compatibility method for legacy callers."""
        return {fp: s["file_hash"] for fp, s in self.get_file_stats().items()}

    # ------------------------------------------------------------------
    # Write helpers
    # ------------------------------------------------------------------

    def delete_file_chunks(self, file_path: str) -> None:
        """Remove all chunks and the file stat entry for a given file."""
        self.delete_files([file_path])

    def delete_files(self, file_paths: list[str]) -> None:
        """Remove all chunks and file stat entries for the given files."""
        for start in range(0, len(file_paths), _DELETE_BATCH_FILES):
            batch = _sql_list(file_paths[start : start + _DELETE_BATCH_FILES])
            self._table.delete(f"file_path IN {batch}")
            self._file_stats_table.delete(f"file_path IN {batch}")

    def add_chunks(self, rows: list[dict], vectors: np.ndarray) -> str:
        """
        Insert chunk rows with their embeddings and update the file_stats table.
        Returns the prefix shared by the IDs of the new rows.

        rows: list of dicts with keys: file_path, start_line, end_line,
              content, file_hash, chunk_hash, mtime, size
        vectors: float32 array of shape (len(rows), dims)
        """
        if len(rows) != len(vectors):
            raise ValueError("rows/vectors length mismatch")

        # IDs must be new on every write. replace_files tells old and new rows apart by ID,
        # so an unchanged chunk must not get the ID it had before.
        write_id = uuid4().hex
        data = []
        for i, r in enumerate(rows):
            data.append({
                "id": f"{write_id}_{i}",
                "file_path": r["file_path"],
                "start_line": r["start_line"],
                "end_line": r["end_line"],
                "content": r["content"],
                "file_hash": r["file_hash"],
                "chunk_hash": r["chunk_hash"],
                "mtime": r.get("mtime", 0.0),
                "size": r.get("size", 0),
                "vector": vectors[i].tolist(),
            })

        if data:
            self._table.add(data)

        # Update file_stats — one row per unique file in this batch
        stats = {
            r["file_path"]: {
                "file_path": r["file_path"],
                "file_hash": r["file_hash"],
                "mtime": r.get("mtime", 0.0),
                "size": r.get("size", 0),
            }
            for r in rows
        }
        if stats:
            self._upsert_file_stats(list(stats.values()))
        return write_id

    def replace_file_chunks(
        self, file_path: str, rows: list[dict], vectors: np.ndarray
    ) -> None:
        """Replace the chunks of one file. See replace_files."""
        self.replace_files([file_path], rows, vectors)

    def replace_files(
        self, file_paths: list[str], rows: list[dict], vectors: np.ndarray
    ) -> None:
        """Replace the chunks of some files, new or known, in as few writes as possible.

        Adds the new rows first, then deletes the old ones. A crash in between leaves
        duplicates rather than gaps. Duplicates are harmless and cleaned up on the next
        index run, whereas gaps would cause files to disappear from search.
        """
        write_id = self.add_chunks(rows, vectors)
        self._table.delete(
            f"file_path IN {_sql_list(file_paths)} AND NOT starts_with(id, '{write_id}')"
        )

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def needs_compaction(self) -> bool:
        """Return True once a table has piled up old versions that can be deleted."""
        cutoff = datetime.now() - _VERSION_RETENTION  # LanceDB reports local time
        return any(
            sum(v["timestamp"] < cutoff for v in table.list_versions()) > _MAX_OLD_VERSIONS
            for table in (self._table, self._file_stats_table, self._meta_table)
        )

    def compact(self) -> None:
        """Merge small data files and delete old table versions to free disk space."""
        for table in (self._table, self._file_stats_table, self._meta_table):
            try:
                table.optimize(cleanup_older_than=_VERSION_RETENTION)
            except Exception:
                # Another process may be writing. The index is still valid, only larger,
                # and a later run cleans it up.
                _log.warning("Could not compact table %s", table.name, exc_info=True)

    # ------------------------------------------------------------------
    # ANN index
    # ------------------------------------------------------------------

    def build_index(self) -> bool:
        """Build an IVF-PQ ANN index when the table has enough rows.

        Returns True if an index was built, False if skipped (too few rows).
        """
        n = self._table.count_rows()
        if n < _INDEX_MIN_ROWS:
            return False
        num_partitions = min(256, max(1, n // 64))
        self._table.create_index(
            metric="cosine",
            index_type="IVF_PQ",
            vector_column_name="vector",
            num_partitions=num_partitions,
            num_sub_vectors=16,
            replace=True,
        )
        return True

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query_vec: np.ndarray, top_k: int = 8) -> list[dict]:
        """
        Cosine similarity search via LanceDB natively.
        Returns list of dicts: {file_path, start_line, end_line, content, score}.
        """
        if self._table.count_rows() == 0:
            return []

        results = (
            self._table.search(query_vec.tolist())
            .metric("cosine")
            .nprobes(_SEARCH_NPROBES)
            .refine_factor(_SEARCH_REFINE_FACTOR)
            .limit(top_k)
            .to_list()
        )

        parsed_results = []
        for r in results:
            # _distance is returned by LanceDB. For cosine, smaller distance = more similar.
            # Convert to similarity score: score = 1 - distance
            score = 1.0 - r.get("_distance", 0.0)
            parsed_results.append({
                "file_path": r["file_path"],
                "start_line": r["start_line"],
                "end_line": r["end_line"],
                "content": r["content"],
                "score": float(score),
            })

        return parsed_results

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self) -> dict:
        total_chunks = self._table.count_rows()
        total_files = self._file_stats_table.count_rows()

        last_indexed = self._get_meta("last_indexed") or "never"
        provider_meta = self.get_provider_meta()

        db_path = Path(self.db_path)
        db_size = (
            sum(f.stat().st_size for f in db_path.glob("**/*") if f.is_file())
            if db_path.exists()
            else 0
        )

        return {
            "total_files": total_files,
            "total_chunks": total_chunks,
            "last_indexed": last_indexed,
            "index_size_bytes": db_size,
            "provider": provider_meta["provider"],
            "model": provider_meta["model"],
            "dims": provider_meta["dims"],
        }

    def touch_last_indexed(self) -> None:
        ts = datetime.now(UTC).isoformat()
        self._set_meta("last_indexed", ts)
