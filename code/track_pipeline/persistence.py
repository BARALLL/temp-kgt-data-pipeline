"""Small transactional file-publication helper for pipeline outputs.

The computation and serialization stages write into a private staging
directory.  ``commit`` publishes each file with ``os.replace`` and keeps a
backup of every replaced original so a failure part-way through a multi-file
operation can restore the previous state.  Staging and backups live beside the
destination, on the same filesystem.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path


class TransactionError(RuntimeError):
    """Raised when a transaction could not be fully rolled back."""


@dataclass
class _PendingFile:
    staged: Path
    destination: Path


@dataclass
class _CommitRecord:
    pending: _PendingFile
    backup: Path
    original_moved: bool = False
    installed: bool = False


class FileTransaction:
    """Stage a set of files and publish them as one rollback-capable unit.

    ``stage_directory`` is convenient for serializers that write a complete
    track tree.  ``add_tree`` registers every file below that tree for commit.
    ``stage_file`` is available for individually generated sidecar files.
    Existing files not registered by the caller are left untouched.
    """

    def __init__(self, parent: str | Path):
        self.parent = Path(parent)
        self.parent.mkdir(parents=True, exist_ok=True)
        self._temporary = Path(
            tempfile.mkdtemp(prefix=".track-pipeline-transaction-", dir=self.parent)
        )
        self._new_root = self._temporary / "new"
        self._backup_root = self._temporary / "backup"
        self._new_root.mkdir()
        self._backup_root.mkdir()
        self._items: list[_PendingFile] = []
        self._destinations: set[Path] = set()
        self._created_directories: list[Path] = []
        self._committed = False
        self._rollback_failed = False

    def __enter__(self) -> "FileTransaction":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        # If rollback itself failed, retain the private backups for recovery.
        if not self._rollback_failed:
            shutil.rmtree(self._temporary, ignore_errors=True)

    def stage_directory(self, relative_name: str) -> Path:
        """Create and return a private directory for serialized output."""
        if self._committed:
            raise RuntimeError("cannot stage files after commit")
        directory = self._new_root / relative_name
        directory.mkdir(parents=True, exist_ok=False)
        return directory

    def stage_file(self, destination: str | Path, *, filename: str | None = None) -> Path:
        """Return a private path for one destination file.

        The caller writes and closes that path before calling ``commit``.
        ``filename`` must retain an ``.npz`` suffix when NumPy is used because
        ``np.savez`` otherwise appends another suffix to extensionless paths.
        """
        if self._committed:
            raise RuntimeError("cannot stage files after commit")
        destination = Path(destination)
        name = filename or destination.name
        staged = self._new_root / "files" / f"{len(self._items):06d}" / name
        staged.parent.mkdir(parents=True, exist_ok=True)
        self._register(staged, destination)
        return staged

    def add_tree(self, source: str | Path, destination: str | Path) -> None:
        """Register all files in ``source`` under ``destination``."""
        if self._committed:
            raise RuntimeError("cannot register files after commit")
        source = Path(source)
        destination = Path(destination)
        for staged in sorted(path for path in source.rglob("*") if path.is_file()):
            self._register(staged, destination / staged.relative_to(source))

    def _register(self, staged: Path, destination: Path) -> None:
        destination = Path(destination)
        if destination in self._destinations:
            raise ValueError(f"duplicate transaction destination: {destination}")
        self._destinations.add(destination)
        self._items.append(_PendingFile(staged=staged, destination=destination))

    def _ensure_parent(self, directory: Path) -> None:
        if directory.exists():
            return
        missing = []
        current = directory
        while not current.exists() and current != current.parent:
            missing.append(current)
            current = current.parent
        directory.mkdir(parents=True, exist_ok=True)
        self._created_directories.extend(missing)

    @staticmethod
    def _exists(path: Path) -> bool:
        return os.path.lexists(path)

    def commit(self) -> None:
        """Atomically replace registered files, rolling back on any failure."""
        if self._committed:
            raise RuntimeError("transaction already committed")
        records: list[_CommitRecord] = []
        try:
            for index, pending in enumerate(self._items):
                destination = pending.destination
                self._ensure_parent(destination.parent)
                backup = self._backup_root / f"{index:06d}" / destination.name
                record = _CommitRecord(pending=pending, backup=backup)
                records.append(record)
                if self._exists(destination):
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    if destination.is_file() and not destination.is_symlink():
                        shutil.copymode(destination, pending.staged)
                    os.replace(destination, backup)
                    record.original_moved = True
                os.replace(pending.staged, destination)
                record.installed = True
        except Exception as original_error:
            rollback_errors = []
            for record in reversed(records):
                destination = record.pending.destination
                try:
                    if record.installed and self._exists(destination):
                        destination.unlink()
                    if record.original_moved and self._exists(record.backup):
                        os.replace(record.backup, destination)
                except OSError as rollback_error:
                    rollback_errors.append(rollback_error)
            for directory in sorted(
                self._created_directories, key=lambda path: len(path.parts), reverse=True
            ):
                try:
                    directory.rmdir()
                except OSError:
                    pass
            if rollback_errors:
                self._rollback_failed = True
                raise TransactionError(
                    f"output commit failed and rollback was incomplete: {rollback_errors}"
                ) from original_error
            raise
        self._committed = True
