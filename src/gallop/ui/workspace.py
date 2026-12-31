"""Filesystem workspace store: uploads, drafts, runs, presets and settings docs.

All writes stay under the configured workspace root; no server code writes to
the process working directory. Every user-supplied identifier is validated and
resolved inside the root before filesystem access.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import re
import shutil
import threading
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import TypeAdapter

import gallop
from gallop.config import RunSettings
from gallop.config.restraints import Restraint
from gallop.io.zmatrix import (
    fragment_from_zmatrix,
    read_dash_zmatrix,
    read_fragment,
    rewrite_dash_zmatrix_atom_labels,
    rewrite_dash_zmatrix_torsion_flag,
    ring_opening_torsion,
    unique_dash_zmatrix_labels,
)

from .models import (
    Draft,
    DraftEnvelope,
    ExampleSummary,
    FileRef,
    FileRole,
    Issue,
    LaunchOptions,
    Preset,
    PresetCreate,
    Program,
    SettingsDocument,
    SettingsDocumentCreate,
    SettingsImportResult,
    WorkspaceOverview,
)
from .settings_schema import (
    build_user_preset,
    builtin_presets,
    default_launch_dict,
    default_settings_dict,
    load_defaults,
)

DEFAULT_WORKSPACE_ID = "default"
ENV_WORKSPACE_ROOT = "GALLOP_UI_WORKSPACE_ROOT"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
logger = logging.getLogger(__name__)
_WORKSPACE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
_FILE_ID_RE = re.compile(r"^[a-f0-9]{12}$")


def migrate_legacy_dw_settings(settings: Any) -> None:
    """Convert persisted additive DW boost settings to positional-error sigmas.

    Early experimental drafts and run snapshots stored additive Debye-Waller
    boosts in Å². The active settings schema uses per-axis Gaussian positional
    errors in Å; this in-memory conversion preserves existing drafts and
    rerun/duplicate snapshots so they remain usable without re-entering values.
    """
    if not isinstance(settings, dict):
        return
    calculation = settings.get("calculation")
    if not isinstance(calculation, dict):
        return
    factor = 8.0 * math.pi**2
    for old_key, new_key in (
        ("dw_annealing_start_boost", "dw_annealing_start_sigma"),
        ("dw_annealing_end_boost", "dw_annealing_end_sigma"),
    ):
        if old_key not in calculation:
            continue
        old_value = calculation.pop(old_key)
        if new_key in calculation:
            continue
        try:
            boost = float(old_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(boost) and boost >= 0.0:
            calculation[new_key] = math.sqrt(boost / factor)


PROGRAM_EXTENSIONS: dict[Program, dict[str, tuple[FileRole, str]]] = {
    "DASH": {
        ".sdi": ("primary", "dash_sdi"),
        ".zmatrix": ("zmatrix", "zmatrix"),
        ".hcv": ("supporting", "dash_hcv"),
        ".pik": ("supporting", "dash_pik"),
        ".tic": ("supporting", "dash_tic"),
        ".dsl": ("supporting", "dash_dsl"),
        ".dbf": ("mdb", "dbf_mdb"),
    },
    "GSAS-II": {
        ".gpx": ("primary", "gsas_gpx_pickle"),
        ".zmatrix": ("zmatrix", "zmatrix"),
        ".dbf": ("mdb", "dbf_mdb"),
    },
    "TOPAS": {
        ".out": ("primary", "topas_out"),
        ".zmatrix": ("zmatrix", "zmatrix"),
        ".dbf": ("mdb", "dbf_mdb"),
    },
    "SHELX": {
        ".hkl": ("hkl", "shelx_hkl"),
        ".ins": ("cell", "shelx_ins"),
        ".cif": ("cell", "shelx_cif"),
        ".zmatrix": ("zmatrix", "zmatrix"),
        ".dbf": ("mdb", "dbf_mdb"),
    },
}

EXAMPLE_CATALOGUE: list[dict[str, Any]] = [
    {
        "id": "famotidine-form-b",
        "name": "Famotidine form B",
        "description": "Packaged DASH Pawley data (.sdi with .hcv/.pik/.tic/.dsl) and one flexible fragment (35 atoms, 13 displayed DoF). A small, fast example for a first run.",
        "program": "DASH",
        "primary": "Famotidine.sdi",
        "supporting": [
            "Famotidine.hcv",
            "Famotidine.pik",
            "Famotidine.tic",
            "Famotidine.dsl",
        ],
        "zmatrices": ["FOGVIG03_1.zmatrix"],
        "role": "Fast first run and restraint/plot checks",
    },
    {
        "id": "verapamil-hcl",
        "name": "Verapamil hydrochloride",
        "description": "Packaged DASH Pawley data (.sdi with .hcv/.pik/.tic/.dsl) with a chloride ion and a flexible verapamil fragment (two Z-matrices, 22 displayed DoF).",
        "program": "DASH",
        "primary": "Verap.sdi",
        "supporting": ["Verap.hcv", "Verap.pik", "Verap.tic", "Verap.dsl"],
        "zmatrices": ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"],
        "role": "Two-fragment structure with internal torsions",
    },
]


_RESTRAINT_ADAPTER: TypeAdapter[Any] = TypeAdapter(Restraint)


class StoreError(Exception):
    """Base error for workspace store operations."""


class NotFoundError(StoreError):
    """Requested entity does not exist."""


class ConflictError(StoreError):
    """Optimistic-concurrency or uniqueness conflict."""

    def __init__(self, message: str, *, current: Any | None = None) -> None:
        """Store the conflict message and optional current state."""
        super().__init__(message)
        self.current = current


class OverwriteRequired(StoreError):
    """An entity with the same name already exists and overwrite was not requested."""


class PayloadTooLarge(StoreError):
    """Upload exceeds the configured size cap."""


class UnsupportedFile(StoreError):
    """Uploaded extension or role is not supported for the selected program."""


def utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 form."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _unique_temp_path(path: Path) -> Path:
    """Return a collision-resistant temporary sibling path for atomic writes."""
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically using a unique temporary file next to the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_temp_path(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _process_environment() -> dict[str, str]:
    """Return the process environment values used by workspace-root resolution."""
    values: dict[str, str] = {}
    workspace_root = os.getenv("GALLOP_UI_WORKSPACE_ROOT")
    if workspace_root is not None:
        values[ENV_WORKSPACE_ROOT] = workspace_root
    user_profile = os.getenv("USERPROFILE")
    if user_profile is not None:
        values["USERPROFILE"] = user_profile
    xdg_documents = os.getenv("XDG_DOCUMENTS_DIR")
    if xdg_documents is not None:
        values["XDG_DOCUMENTS_DIR"] = xdg_documents
    return values


def _platform_default_workspace_root(
    environment: Mapping[str, str],
    *,
    home: Path | None = None,
    system: str | None = None,
) -> Path:
    """Return the platform default workspace root for the current user."""
    home_dir = Path(home).expanduser() if home is not None else Path.home()
    sys_name = system if system is not None else platform.system()
    if sys_name == "Windows":
        profile = environment.get("USERPROFILE")
        base = Path(profile).expanduser() if profile else home_dir
        return base / "Documents" / "gallop"
    if sys_name == "Darwin":
        return home_dir / "Documents" / "gallop"
    xdg_documents = environment.get("XDG_DOCUMENTS_DIR")
    if xdg_documents:
        xdg_path = Path(xdg_documents).expanduser()
        if xdg_path.is_dir():
            return xdg_path / "gallop"
    documents = home_dir / "Documents"
    if documents.is_dir():
        return documents / "gallop"
    return home_dir / "gallop"


def default_workspace_root(
    explicit: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    system: str | None = None,
) -> Path:
    """Resolve the workspace root: explicit flag > env var > platform default."""
    environment = _process_environment() if env is None else env
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser()
    configured = environment.get(ENV_WORKSPACE_ROOT)
    if configured and configured.strip():
        return Path(configured).expanduser()
    return _platform_default_workspace_root(environment, home=home, system=system)


def _streamlit_user_settings_dir(
    *, home: Path | None = None, system: str | None = None
) -> Path:
    """Mirror the legacy Streamlit per-user settings directory path."""
    home_dir = Path(home).expanduser() if home is not None else Path.home()
    sys_name = system if system is not None else platform.system()
    if sys_name == "Windows":
        data_root = home_dir / "AppData" / "Local"
    elif sys_name == "Darwin":
        data_root = home_dir / "Library" / "Application Support"
    else:
        data_root = home_dir / ".local" / "share"
    return data_root / "gallop" / "user_settings"


def detect_legacy_workspace_data(
    current_root: str | Path,
    *,
    home: Path | None = None,
    system: str | None = None,
) -> list[dict[str, Any]]:
    """Return non-blocking notices for legacy data left outside the active root."""
    root = Path(current_root).expanduser().resolve()
    notices: list[dict[str, Any]] = []
    legacy_settings = _streamlit_user_settings_dir(home=home, system=system)
    try:
        legacy_settings = legacy_settings.resolve()
    except OSError:
        legacy_settings = legacy_settings.absolute()
    if (
        legacy_settings.is_dir()
        and legacy_settings != root
        and not legacy_settings.is_relative_to(root)
    ):
        documents = [path for path in legacy_settings.glob("*.json") if path.is_file()]
        if documents:
            notices.append(
                {
                    "kind": "streamlit_user_settings",
                    "path": str(legacy_settings),
                    "documents": len(documents),
                    "message": (
                        f"Found {len(documents)} saved settings document(s) from the "
                        f"previous Streamlit UI at {legacy_settings}. Files were left "
                        f"untouched; import them via POST /api/v1/settings/import or copy "
                        f"them into {root / 'library' / 'settings'}."
                    ),
                }
            )
    return notices


def slugify(value: str, *, fallback: str = "structure") -> str:
    """Create a safe lowercase filesystem slug without stripping display names."""
    text = value.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return (text or fallback)[:60].strip("-") or fallback


def sanitize_filename(value: str) -> str:
    """Return a safe storage filename while preserving readable characters."""
    name = Path(value.replace("\\", "/")).name.strip()
    name = re.sub(r"[\x00-\x1f\x7f]", "_", name)
    name = re.sub(r"[^A-Za-z0-9._ ()\-]", "_", name)
    name = name.lstrip(".") or "upload"
    if len(name) > 120:
        stem, dot, suffix = name.rpartition(".")
        if dot and len(suffix) <= 12:
            name = f"{stem[: 119 - len(suffix)]}.{suffix}"
        else:
            name = name[:120]
    return name


def classify_upload(
    filename: str, program: Program, role_hint: FileRole | None = None
) -> tuple[FileRole, str]:
    """Validate extension against the program and return (role, kind)."""
    ext = Path(filename).suffix.lower()
    table = PROGRAM_EXTENSIONS[program]
    supported = ", ".join(sorted(table))
    if ext not in table:
        raise UnsupportedFile(
            f"`{ext or filename}` is not a supported input for {program}; supported extensions: {supported}."
        )
    default_role, kind = table[ext]
    if role_hint is None:
        return default_role, kind
    if role_hint != default_role:
        raise UnsupportedFile(
            f"Role `{role_hint}` is not valid for `{Path(filename).name}`; expected `{default_role}`."
        )
    return role_hint, kind


class WorkspaceStore:
    """Manage workspaces, uploads, drafts, presets, settings docs and run folders."""

    def __init__(
        self,
        root: str | Path,
        *,
        legacy_notices: list[dict[str, Any]] | None = None,
    ) -> None:
        """Prepare the root directories, sweep stale scratch dirs and ensure the default workspace."""
        self.root = Path(root).expanduser().resolve()
        self._lock = threading.RLock()
        self.workspaces_root = self.root / "workspaces"
        self.library_root = self.root / "library"
        self.settings_root = self.library_root / "settings"
        for directory in (
            self.root,
            self.workspaces_root,
            self.library_root,
            self.settings_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self._sweep_validation_scratch()
        if not (self.workspaces_root / DEFAULT_WORKSPACE_ID / "meta.json").is_file():
            self._create_workspace_record(
                "default", "Default workspace", is_default=True
            )
        self.legacy_notices = (
            list(legacy_notices)
            if legacy_notices is not None
            else detect_legacy_workspace_data(self.root)
        )
        for notice in self.legacy_notices:
            logger.warning("Legacy workspace data notice: %s", notice.get("message"))

    def _sweep_validation_scratch(self) -> None:
        """Remove validation scratch directories left by an interrupted process."""
        for entry in sorted(self.root.iterdir()):
            if not entry.name.startswith(".validate-"):
                continue
            try:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove stale validation scratch %s", entry)

    # ------------------------------------------------------------------
    # Path safety helpers
    # ------------------------------------------------------------------
    def _safe_child(self, base: Path, child: str) -> Path:
        """Resolve a child path and reject traversal outside ``base``."""
        candidate = (base / child).resolve()
        base_resolved = base.resolve()
        if candidate != base_resolved and not candidate.is_relative_to(base_resolved):
            raise StoreError("Path escapes workspace root")
        return candidate

    def _workspace_dir(self, workspace_id: str) -> Path:
        """Return a validated workspace directory containing its metadata file."""
        if not _WORKSPACE_ID_RE.fullmatch(workspace_id):
            raise NotFoundError(f"Unknown workspace {workspace_id!r}")
        directory = self._safe_child(self.workspaces_root, workspace_id)
        if not (directory / "meta.json").is_file():
            raise NotFoundError(f"Unknown workspace {workspace_id!r}")
        return directory

    def validate_run_id(self, run_id: str) -> str:
        """Validate a run identifier before using it as a directory name."""
        if not _RUN_ID_RE.fullmatch(run_id) or ".." in run_id:
            raise NotFoundError(f"Unknown run {run_id!r}")
        return run_id

    def run_dir(self, workspace_id: str, run_id: str) -> Path:
        """Return the run directory inside the workspace runs folder."""
        workspace_dir = self._workspace_dir(workspace_id)
        self.validate_run_id(run_id)
        run_path = self._safe_child(workspace_dir / "runs", run_id)
        return run_path

    def workspace_tuning_cache_dir(self, workspace_id: str) -> Path:
        """Return the deterministic tuning cache directory for one workspace."""
        workspace_dir = self._workspace_dir(workspace_id)
        return self._safe_child(workspace_dir, "tuning_cache")

    def find_run_dir(self, run_id: str) -> tuple[str, Path]:
        """Locate a run directory across workspaces and return (workspace_id, path)."""
        self.validate_run_id(run_id)
        if self.workspaces_root.is_dir():
            for workspace_dir in sorted(self.workspaces_root.iterdir()):
                if not workspace_dir.is_dir():
                    continue
                if not (workspace_dir / "meta.json").is_file():
                    continue
                candidate = workspace_dir / "runs" / run_id
                if (candidate / "snapshot.json").is_file():
                    resolved = candidate.resolve()
                    if resolved.is_relative_to(self.workspaces_root):
                        return workspace_dir.name, resolved
        raise NotFoundError(f"Unknown run {run_id!r}")

    # ------------------------------------------------------------------
    # Workspace records
    # ------------------------------------------------------------------
    def _create_workspace_record(
        self, workspace_id: str, name: str, *, is_default: bool = False
    ) -> WorkspaceOverview:
        """Create the on-disk workspace record and return its overview."""
        directory = self.workspaces_root / workspace_id
        (directory / "uploads").mkdir(parents=True, exist_ok=True)
        (directory / "runs").mkdir(parents=True, exist_ok=True)
        meta = {
            "id": workspace_id,
            "name": name,
            "created_at": utc_now(),
            "is_default": is_default,
        }
        (directory / "meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        self._write_uploads_index(directory, {})
        return self._overview_from_meta(meta)

    def _overview_from_meta(self, meta: dict[str, Any]) -> WorkspaceOverview:
        """Build a workspace overview from its stored metadata and run folders."""
        workspace_id = str(meta["id"])
        directory = self.workspaces_root / workspace_id
        runs_dir = directory / "runs"
        run_ids = (
            sorted(
                path.name
                for path in runs_dir.iterdir()
                if path.is_dir() and (path / "snapshot.json").is_file()
            )
            if runs_dir.is_dir()
            else []
        )
        active: str | None = None
        for run_id in run_ids:
            try:
                snapshot = json.loads(
                    (runs_dir / run_id / "snapshot.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                continue
            if snapshot.get("status") not in {
                "completed",
                "failed",
                "cancelled",
                "interrupted",
            }:
                active = run_id
                break
        uploads = [
            FileRef.model_validate(item)
            for item in self._read_uploads_index(directory).values()
        ]
        return WorkspaceOverview(
            id=workspace_id,
            name=str(meta["name"]),
            path=str(directory),
            is_default=bool(meta.get("is_default")),
            created_at=str(meta.get("created_at", "")),
            draft=self._read_draft_if_exists(directory),
            uploads=sorted(uploads, key=lambda item: item.original_name),
            run_count=len(run_ids),
            active_run_id=active,
        )

    def list_workspaces(self) -> list[WorkspaceOverview]:
        """Return overviews for all workspaces, default first."""
        metas: list[dict[str, Any]] = []
        for path in self.workspaces_root.iterdir():
            meta_file = path / "meta.json"
            if path.is_dir() and meta_file.is_file():
                try:
                    metas.append(json.loads(meta_file.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
        metas.sort(
            key=lambda item: (not item.get("is_default"), item.get("created_at", ""))
        )
        return [self._overview_from_meta(meta) for meta in metas]

    def get_workspace(self, workspace_id: str) -> WorkspaceOverview:
        """Return one workspace overview."""
        directory = self._workspace_dir(workspace_id)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        return self._overview_from_meta(meta)

    def create_workspace(self, name: str) -> WorkspaceOverview:
        """Create a new workspace with a sanitised unique identifier."""
        stripped = name.strip()
        if not stripped:
            raise StoreError("Workspace name must not be blank")
        with self._lock:
            base_id = slugify(stripped, fallback="workspace")
            if base_id == DEFAULT_WORKSPACE_ID or not _WORKSPACE_ID_RE.fullmatch(
                base_id
            ):
                base_id = "workspace"
            candidate = base_id[:56]
            suffix = 2
            while (self.workspaces_root / candidate).exists():
                candidate = f"{base_id[:50]}-{suffix}"
                suffix += 1
            return self._create_workspace_record(candidate, stripped)

    def delete_workspace(self, workspace_id: str) -> None:
        """Delete a non-default workspace and its runs after explicit confirmation."""
        if workspace_id == DEFAULT_WORKSPACE_ID:
            raise ConflictError("The default workspace cannot be deleted")
        with self._lock:
            directory = self._workspace_dir(workspace_id)
            shutil.rmtree(directory)

    # ------------------------------------------------------------------
    # Uploads
    # ------------------------------------------------------------------
    def _uploads_dir(self, workspace_dir: Path) -> Path:
        """Return the uploads directory, creating it when needed."""
        uploads = workspace_dir / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        return uploads

    def _read_uploads_index(self, workspace_dir: Path) -> dict[str, dict[str, Any]]:
        """Read a workspace upload index, returning an empty mapping when absent."""
        index_path = self._uploads_dir(workspace_dir) / "index.json"
        if not index_path.is_file():
            return {}
        try:
            raw = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write_uploads_index(
        self, workspace_dir: Path, records: dict[str, dict[str, Any]]
    ) -> None:
        """Atomically write a workspace upload index."""
        index_path = self._uploads_dir(workspace_dir) / "index.json"
        _atomic_write_text(index_path, json.dumps(records, indent=2) + "\n")

    def add_file(
        self,
        workspace_id: str,
        filename: str,
        data: bytes,
        program: Program,
        *,
        role_hint: FileRole | None = None,
        source: str = "upload",
        warnings: list[str] | None = None,
        auto_rename_labels: bool = True,
        derived_from: str | None = None,
    ) -> FileRef:
        """Validate and store one file under the workspace uploads directory.

        Duplicate atom labels in an incoming Z-matrix are auto-renamed against
        other stored Z-matrices and within the file itself; any rename warning
        is appended to ``warnings`` when supplied.
        """
        if len(data) > MAX_UPLOAD_BYTES:
            raise PayloadTooLarge(
                f"`{filename}` is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
            )
        safe_name = sanitize_filename(filename)
        role, kind = classify_upload(safe_name, program, role_hint)
        digest = hashlib.sha256(data).hexdigest()
        file_id = hashlib.sha256(f"{safe_name}:{digest}".encode("utf-8")).hexdigest()[
            :12
        ]
        workspace_dir = self._workspace_dir(workspace_id)
        uploads_dir = self._uploads_dir(workspace_dir)
        with self._lock:
            records = self._read_uploads_index(workspace_dir)

            def reserved_zmatrix_labels(exclude_file_id: str | None = None) -> set[str]:
                """Collect atom labels from other stored Z-matrix uploads."""
                labels: set[str] = set()
                for other in sorted(
                    records.values(),
                    key=lambda raw: (
                        str(raw.get("original_name", "")),
                        str(raw.get("file_id", "")),
                    ),
                ):
                    if other.get("kind") != "zmatrix":
                        continue
                    if other.get("file_id") == exclude_file_id:
                        continue
                    other_path = uploads_dir / (
                        f"{other.get('file_id')}__{other.get('original_name')}"
                    )
                    try:
                        labels.update(read_dash_zmatrix(str(other_path)).atom_names)
                    except Exception:
                        continue
                return labels

            def append_rename_warning(
                renamed: list[tuple[str, str]], display_name: str
            ) -> None:
                """Append a concise auto-rename warning when labels changed."""
                if warnings is None or not renamed:
                    return
                pairs = ", ".join(f"{old} → {new}" for old, new in renamed[:6])
                more = f" and {len(renamed) - 6} more" if len(renamed) > 6 else ""
                warnings.append(
                    f"Auto-renamed duplicate atom labels in `{display_name}` "
                    f"to keep labels unique: {pairs}{more}."
                )

            if file_id in records:
                existing = FileRef.model_validate(records[file_id])
                existing_stored = f"{file_id}__{existing.original_name}"
                existing_path = uploads_dir / existing_stored
                if existing_path.is_file():
                    if role == "zmatrix" and auto_rename_labels:
                        try:
                            stored_text = existing_path.read_text(encoding="utf-8")
                            rewritten_existing, renamed_existing = (
                                unique_dash_zmatrix_labels(
                                    stored_text,
                                    reserved_zmatrix_labels(exclude_file_id=file_id),
                                )
                            )
                        except (OSError, UnicodeDecodeError, ValueError):
                            rewritten_existing, renamed_existing = "", []
                        if renamed_existing:
                            updated = self.update_file_content(
                                workspace_id,
                                file_id,
                                rewritten_existing.encode("utf-8"),
                            )
                            append_rename_warning(
                                renamed_existing, existing.original_name
                            )
                            return updated
                    return existing
            if role == "zmatrix" and auto_rename_labels:
                try:
                    rewritten_text, renamed = unique_dash_zmatrix_labels(
                        data.decode("utf-8"), reserved_zmatrix_labels()
                    )
                except (UnicodeDecodeError, ValueError):
                    rewritten_text, renamed = "", []
                if renamed:
                    data = rewritten_text.encode("utf-8")
                    digest = hashlib.sha256(data).hexdigest()
                    file_id = hashlib.sha256(
                        f"{safe_name}:{digest}".encode("utf-8")
                    ).hexdigest()[:12]
                    if file_id in records:
                        existing = FileRef.model_validate(records[file_id])
                        existing_stored = f"{file_id}__{existing.original_name}"
                        if (uploads_dir / existing_stored).is_file():
                            return existing
                    append_rename_warning(renamed, safe_name)
            stored_name = f"{file_id}__{safe_name}"
            target = self._safe_child(uploads_dir, stored_name)
            target.write_bytes(data)
            record = FileRef(
                file_id=file_id,
                original_name=safe_name,
                role=role,
                size=len(data),
                sha256=digest,
                kind=kind,
                source="example" if source == "example" else "upload",
                derived_from=derived_from,
            )
            records[file_id] = record.model_dump(mode="json")
            self._write_uploads_index(workspace_dir, records)
            return record

    def update_file_content(
        self, workspace_id: str, file_id: str, data: bytes
    ) -> FileRef:
        """Replace an uploaded file's bytes in place while keeping its file id/name."""
        with self._lock:
            record = self.get_file_record(workspace_id, file_id)
            path = self.file_path(workspace_id, file_id)
            path.write_bytes(data)
            updated = record.model_copy(
                update={
                    "size": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
            workspace_dir = self._workspace_dir(workspace_id)
            records = self._read_uploads_index(workspace_dir)
            records[file_id] = updated.model_dump(mode="json")
            self._write_uploads_index(workspace_dir, records)
            return updated

    def get_file_record(self, workspace_id: str, file_id: str) -> FileRef:
        """Return the stored file record for an uploaded file."""
        if not _FILE_ID_RE.fullmatch(file_id):
            raise NotFoundError(f"Unknown file {file_id!r}")
        with self._lock:
            workspace_dir = self._workspace_dir(workspace_id)
            records = self._read_uploads_index(workspace_dir)
            if file_id not in records:
                raise NotFoundError(f"Unknown file {file_id!r}")
            return FileRef.model_validate(records[file_id])

    def file_path(self, workspace_id: str, file_id: str) -> Path:
        """Return the resolved path of a stored upload, verifying containment."""
        record = self.get_file_record(workspace_id, file_id)
        uploads_dir = self._uploads_dir(self._workspace_dir(workspace_id))
        stored_name = f"{record.file_id}__{record.original_name}"
        path = self._safe_child(uploads_dir, stored_name)
        if not path.is_file():
            raise NotFoundError(f"File record {file_id!r} has no stored content")
        return path

    def delete_file(self, workspace_id: str, file_id: str) -> DraftEnvelope:
        """Delete an upload and remove references from the current draft."""
        with self._lock:
            workspace_dir = self._workspace_dir(workspace_id)
            records = self._read_uploads_index(workspace_dir)
            if file_id not in records:
                raise NotFoundError(f"Unknown file {file_id!r}")
            path = self.file_path(workspace_id, file_id)
            path.unlink(missing_ok=True)
            records.pop(file_id, None)
            self._write_uploads_index(workspace_dir, records)
            envelope = self.read_draft(workspace_id)
            if any(ref.file_id == file_id for ref in envelope.draft.files):
                draft = envelope.draft.model_copy(deep=True)
                draft.files = [ref for ref in draft.files if ref.file_id != file_id]
                envelope = self.write_draft(workspace_id, draft)
            return envelope

    def duplicate_zmatrix(self, workspace_id: str, file_id: str) -> DraftEnvelope:
        """Duplicate a Z-matrix with unique _1/_2 atom labels and update the draft."""
        with self._lock:
            envelope = self.read_draft(workspace_id)
            draft = envelope.draft.model_copy(deep=True)
            source_ref = next(
                (
                    ref
                    for ref in draft.files
                    if ref.file_id == file_id and ref.role == "zmatrix"
                ),
                None,
            )
            if source_ref is None:
                raise NotFoundError(f"Unknown Z-matrix file {file_id!r}")
            source_path = self.file_path(workspace_id, file_id)
            source_text = source_path.read_text(encoding="utf-8")
            try:
                source_data = read_dash_zmatrix(str(source_path))
            except Exception as exc:
                raise ValueError(
                    f"Could not read `{source_ref.original_name}` as a DASH Z-matrix: {exc}"
                ) from exc
            source_labels = list(dict.fromkeys(source_data.atom_names))
            other_labels: set[str] = set()
            for ref in draft.files:
                if ref.role != "zmatrix" or ref.file_id == file_id:
                    continue
                try:
                    other_labels.update(
                        read_dash_zmatrix(
                            str(self.file_path(workspace_id, ref.file_id))
                        ).atom_names
                    )
                except Exception:
                    continue
            suffix_one, suffix_two = 1, 2
            while True:
                original_map = {
                    label: f"{label}_{suffix_one}" for label in source_labels
                }
                duplicate_map = {
                    label: f"{label}_{suffix_two}" for label in source_labels
                }
                proposed = set(original_map.values()) | set(duplicate_map.values())
                if not (proposed & other_labels):
                    break
                suffix_one += 2
                suffix_two += 2

            renamed_original = rewrite_dash_zmatrix_atom_labels(
                source_text, original_map
            )
            renamed_duplicate = rewrite_dash_zmatrix_atom_labels(
                source_text, duplicate_map
            )
            updated_source = self.update_file_content(
                workspace_id, file_id, renamed_original.encode("utf-8")
            )
            source_stem = Path(source_ref.original_name).stem
            existing_names = {ref.original_name.lower() for ref in draft.files}
            suffix = suffix_two
            candidate = f"{source_stem}_{suffix}.zmatrix"
            while candidate.lower() in existing_names:
                suffix += 1
                candidate = f"{source_stem}_{suffix}.zmatrix"
            duplicate_ref = self.add_file(
                workspace_id,
                candidate,
                renamed_duplicate.encode("utf-8"),
                draft.program,
                role_hint="zmatrix",
            )
            new_files: list[FileRef] = []
            for ref in draft.files:
                new_files.append(updated_source if ref.file_id == file_id else ref)
            new_files.append(duplicate_ref)
            draft.files = new_files

            restraints = draft.settings.get("optimiser", {}).get("restraints")
            if isinstance(restraints, list):
                for restraint in restraints:
                    if not isinstance(restraint, dict):
                        continue
                    for key in ("atom1", "atom2", "atom3", "atom4"):
                        value = restraint.get(key)
                        if isinstance(value, str) and value in original_map:
                            restraint[key] = original_map[value]
            return self.write_draft(
                workspace_id, draft, expected_version=envelope.version
            )

    def break_ring(
        self,
        workspace_id: str,
        file_id: str,
        *,
        atom1: int,
        atom2: int,
        add_restraint: bool = False,
    ) -> DraftEnvelope:
        """Open a ring-closing bond by making one ring torsion refinable.

        The selected bond must be an inferred ring-closing bond absent from the
        Z-matrix bond tree. The Z-matrix atom order, coordinates, labels and
        all other fields are preserved; the chosen torsion row's refinement
        flag is set so the ring becomes flexible and the preview closure gap
        opens. The original uploaded Z-matrix is preserved; the opened result is
        stored as a derived draft file that can be restored to the original.
        Optionally append a distance restraint between the selected ring-bond
        atoms at their current separation to help keep the ring closed.

        Args:
            workspace_id: Workspace containing the draft and Z-matrix file.
            file_id: Draft Z-matrix file ID whose ring should be opened.
            atom1: Zero-based local atom index of the first ring bond endpoint.
            atom2: Zero-based local atom index of the second ring bond endpoint.
            add_restraint: Append a distance restraint between the selected
                ring-bond atoms with their current distance and source Z-matrix
                selectors when True.

        Returns:
            Updated draft envelope with the derived opened Z-matrix file record.

        Raises:
            NotFoundError: If the workspace, file or draft Z-matrix is missing.
            ValueError: If the file is not a DASH Z-matrix or the selected bond
                cannot be opened by a non-hydrogen ring torsion.
        """
        with self._lock:
            envelope = self.read_draft(workspace_id)
            draft = envelope.draft.model_copy(deep=True)
            source_ref = next(
                (
                    ref
                    for ref in draft.files
                    if ref.file_id == file_id and ref.role == "zmatrix"
                ),
                None,
            )
            if source_ref is None:
                raise NotFoundError(f"Unknown Z-matrix file {file_id!r}")
            source_path = self.file_path(workspace_id, file_id)
            source_text = source_path.read_text(encoding="utf-8")
            try:
                source_data = read_dash_zmatrix(str(source_path))
            except Exception as exc:
                raise ValueError(
                    f"Could not read `{source_ref.original_name}` as a DASH Z-matrix: {exc}"
                ) from exc
            row_index, _torsion_atoms = ring_opening_torsion(
                source_data, int(atom1), int(atom2)
            )
            updated_text = rewrite_dash_zmatrix_torsion_flag(
                source_text, row_index, flag=1
            )
            derived_ref = self.add_file(
                workspace_id,
                source_ref.original_name,
                updated_text.encode("utf-8"),
                draft.program,
                role_hint="zmatrix",
                source="upload",
                auto_rename_labels=False,
                derived_from=source_ref.derived_from or source_ref.file_id,
            )
            draft.files = [
                derived_ref if ref.file_id == file_id else ref for ref in draft.files
            ]
            if add_restraint:
                fragment = fragment_from_zmatrix(source_data, source_ref.original_name)
                coords = np.asarray(fragment.initial_cartesian, dtype=float)
                distance = float(
                    np.linalg.norm(coords[int(atom1)] - coords[int(atom2)])
                )
                restraint = {
                    "type": "distance",
                    "atom1": int(atom1) + 1,
                    "atom2": int(atom2) + 1,
                    "zm1": derived_ref.original_name,
                    "zm2": derived_ref.original_name,
                    "value": round(distance, 4),
                    "weight": 0.5,
                }
                validated = _RESTRAINT_ADAPTER.validate_python(restraint)
                optimiser = draft.settings.setdefault("optimiser", {})
                restraints = optimiser.setdefault("restraints", [])
                if isinstance(restraints, list):
                    restraints.append(validated.model_dump(mode="json"))
            return self.write_draft(
                workspace_id, draft, expected_version=envelope.version
            )

    def restore_zmatrix(self, workspace_id: str, file_id: str) -> DraftEnvelope:
        """Restore the original uploaded Z-matrix behind a derived opened file.

        Args:
            workspace_id: Workspace containing the draft and derived file.
            file_id: Draft file ID of a ring-opened derived Z-matrix.

        Returns:
            Updated draft envelope referencing the preserved original file.

        Raises:
            NotFoundError: If the derived or original upload is missing.
            ValueError: If the file is not a ring-opened derived Z-matrix.
        """
        with self._lock:
            envelope = self.read_draft(workspace_id)
            draft = envelope.draft.model_copy(deep=True)
            derived_ref = next(
                (ref for ref in draft.files if ref.file_id == file_id),
                None,
            )
            if derived_ref is None:
                raise NotFoundError(f"Unknown draft file {file_id!r}")
            original_id = derived_ref.derived_from
            if not original_id:
                raise ValueError("this Z-matrix is not a derived ring-opened file")
            original_ref = self.get_file_record(workspace_id, original_id)
            draft.files = [
                original_ref if ref.file_id == file_id else ref for ref in draft.files
            ]
            return self.write_draft(
                workspace_id, draft, expected_version=envelope.version
            )

    # ------------------------------------------------------------------
    # Drafts
    # ------------------------------------------------------------------
    def _draft_path(self, workspace_dir: Path) -> Path:
        """Return the draft document path inside a workspace directory."""
        return workspace_dir / "draft.json"

    def _read_draft_if_exists(self, workspace_dir: Path) -> DraftEnvelope | None:
        """Read a persisted draft envelope, returning None when absent or invalid."""
        path = self._draft_path(workspace_dir)
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw_draft = raw["draft"]
            if isinstance(raw_draft, dict):
                migrate_legacy_dw_settings(raw_draft.get("settings"))
            return DraftEnvelope(
                draft=Draft.model_validate(raw_draft),
                version=int(raw.get("version", 1)),
                updated_at=str(raw.get("updated_at", "")),
            )
        except (OSError, ValueError, KeyError):
            return None

    def read_draft(self, workspace_id: str) -> DraftEnvelope:
        """Return the persisted draft or an unpersisted default envelope when absent."""
        workspace_dir = self._workspace_dir(workspace_id)
        with self._lock:
            envelope = self._read_draft_if_exists(workspace_dir)
        if envelope is not None:
            return envelope
        _settings, launch = load_defaults()
        draft = Draft(settings=default_settings_dict(), launch=launch)
        return DraftEnvelope(draft=draft, version=1, updated_at="")

    def _write_draft_envelope(
        self, workspace_dir: Path, draft: Draft, *, version: int
    ) -> DraftEnvelope:
        """Atomically persist a validated draft envelope and return it."""
        validated = Draft.model_validate(draft.model_dump(mode="json"))
        envelope = DraftEnvelope(draft=validated, version=version, updated_at=utc_now())
        path = self._draft_path(workspace_dir)
        _atomic_write_text(path, envelope.model_dump_json(indent=2) + "\n")
        return envelope

    def write_draft(
        self,
        workspace_id: str,
        draft: Draft,
        *,
        expected_version: int | None = None,
    ) -> DraftEnvelope:
        """Persist a draft with optional optimistic-concurrency version check."""
        workspace_dir = self._workspace_dir(workspace_id)
        with self._lock:
            current = self.read_draft(workspace_id)
            if expected_version is not None and expected_version != current.version:
                raise ConflictError(
                    "This draft changed in another tab or request.", current=current
                )
            return self._write_draft_envelope(
                workspace_dir, draft, version=current.version + 1
            )

    def set_draft_from_example(
        self, workspace_id: str, example_id: str
    ) -> DraftEnvelope:
        """Copy a packaged example into uploads and set it as the workspace draft."""
        entry = next(
            (item for item in EXAMPLE_CATALOGUE if item["id"] == example_id), None
        )
        if entry is None:
            raise NotFoundError(f"Unknown example {example_id!r}")
        example_dir = Path(gallop.__file__).resolve().parent / "example_data"
        files: list[FileRef] = []
        primary_path = example_dir / entry["primary"]
        files.append(
            self.add_file(
                workspace_id,
                entry["primary"],
                primary_path.read_bytes(),
                entry["program"],
                role_hint="primary",
                source="example",
            )
        )
        for support_name in entry.get("supporting", []):
            support_path = example_dir / support_name
            files.append(
                self.add_file(
                    workspace_id,
                    support_name,
                    support_path.read_bytes(),
                    entry["program"],
                    role_hint="supporting",
                    source="example",
                )
            )
        for zm_name in entry["zmatrices"]:
            zm_path = example_dir / zm_name
            files.append(
                self.add_file(
                    workspace_id,
                    zm_name,
                    zm_path.read_bytes(),
                    entry["program"],
                    role_hint="zmatrix",
                    source="example",
                )
            )
        _settings, launch = load_defaults()
        draft = Draft(
            source="example",
            example_id=example_id,
            program=entry["program"],
            files=files,
            settings=default_settings_dict(),
            launch=launch,
        )
        workspace_dir = self._workspace_dir(workspace_id)
        with self._lock:
            current = self.read_draft(workspace_id)
            return self._write_draft_envelope(
                workspace_dir, draft, version=current.version + 1
            )

    # ------------------------------------------------------------------
    # Examples
    # ------------------------------------------------------------------
    def list_examples(self) -> list[ExampleSummary]:
        """Return the packaged example catalogue with parsed fragment facts."""
        example_dir = Path(gallop.__file__).resolve().parent / "example_data"
        summaries: list[ExampleSummary] = []
        for entry in EXAMPLE_CATALOGUE:
            files: list[dict[str, Any]] = []
            fragments: list[dict[str, Any]] = []
            total_dof = 0
            total_atoms = 0
            primary_path = example_dir / entry["primary"]
            primary_bytes = primary_path.read_bytes()
            files.append(
                {
                    "filename": entry["primary"],
                    "role": "primary",
                    "size": len(primary_bytes),
                    "sha256": hashlib.sha256(primary_bytes).hexdigest(),
                }
            )
            for support_name in entry.get("supporting", []):
                support_path = example_dir / support_name
                support_bytes = support_path.read_bytes()
                files.append(
                    {
                        "filename": support_name,
                        "role": "supporting",
                        "size": len(support_bytes),
                        "sha256": hashlib.sha256(support_bytes).hexdigest(),
                    }
                )
            for zm_name in entry["zmatrices"]:
                zm_path = example_dir / zm_name
                zm_bytes = zm_path.read_bytes()
                files.append(
                    {
                        "filename": zm_name,
                        "role": "zmatrix",
                        "size": len(zm_bytes),
                        "sha256": hashlib.sha256(zm_bytes).hexdigest(),
                    }
                )
                fragment = read_fragment(str(zm_path))
                dof = int(fragment.degrees_of_freedom)
                if int(fragment.rotation_degrees_of_freedom) == 4:
                    dof -= 1
                atoms = len(fragment.elements)
                total_dof += dof
                total_atoms += atoms
                fragments.append(
                    {
                        "filename": zm_name,
                        "atoms": atoms,
                        "dof": dof,
                        "h_atom_torsion_defs": bool(fragment.H_atom_torsion_defs),
                    }
                )
            summaries.append(
                ExampleSummary(
                    id=entry["id"],
                    name=entry["name"],
                    description=entry["description"],
                    program=entry["program"],
                    files=files,
                    zmatrices=entry["zmatrices"],
                    fragments=fragments,
                    total_dof=total_dof,
                    total_atoms=total_atoms,
                )
            )
        return summaries

    # ------------------------------------------------------------------
    # Presets
    # ------------------------------------------------------------------
    def _user_presets_path(self) -> Path:
        """Return the path of the user preset library document."""
        return self.library_root / "presets.json"

    def _read_user_presets(self) -> list[dict[str, Any]]:
        """Read saved user presets, returning an empty list when absent or invalid."""
        path = self._user_presets_path()
        if not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return raw if isinstance(raw, list) else []

    def _write_user_presets(self, presets: list[dict[str, Any]]) -> None:
        """Atomically write the user preset library document."""
        path = self._user_presets_path()
        _atomic_write_text(path, json.dumps(presets, indent=2) + "\n")

    def list_presets(self) -> list[Preset]:
        """Return built-in presets followed by saved user presets."""
        builtins = builtin_presets()
        users: list[Preset] = []
        for raw in self._read_user_presets():
            try:
                users.append(Preset.model_validate(raw))
            except ValueError:
                continue
        return [*builtins, *users]

    def get_preset(self, preset_id: str) -> Preset:
        """Return one preset by identifier."""
        for preset in self.list_presets():
            if preset.id == preset_id:
                return preset
        raise NotFoundError(f"Unknown preset {preset_id!r}")

    def create_preset(self, payload: PresetCreate) -> Preset:
        """Save a user preset; require overwrite confirmation for duplicate names."""
        name = payload.name.strip()
        if not name:
            raise StoreError("Preset name must not be blank")
        with self._lock:
            return self._create_preset_locked(payload, name)

    def _create_preset_locked(self, payload: PresetCreate, name: str) -> Preset:
        """Create or overwrite a user preset while holding the store lock."""
        existing = self._read_user_presets()
        match = next(
            (
                item
                for item in existing
                if str(item.get("name", "")).lower() == name.lower()
            ),
            None,
        )
        if match is not None and not payload.overwrite:
            raise OverwriteRequired(
                f"A preset named `{name}` already exists. Confirm overwrite to replace it."
            )
        now = utc_now()
        preset_id = (
            str(match["id"])
            if match is not None
            else f"user-{slugify(name, fallback='preset')}-{uuid.uuid4().hex[:4]}"
        )
        created = str(match.get("created_at", now)) if match is not None else now
        preset = build_user_preset(preset_id, payload)
        preset = preset.model_copy(update={"created_at": created, "updated_at": now})
        remaining = [item for item in existing if item.get("id") != preset_id]
        remaining.append(preset.model_dump(mode="json"))
        self._write_user_presets(remaining)
        return preset

    def delete_preset(self, preset_id: str) -> None:
        """Delete a user preset; built-in presets are read-only."""
        if preset_id in {preset.id for preset in builtin_presets()}:
            raise ConflictError("Built-in presets are read-only")
        with self._lock:
            existing = self._read_user_presets()
            remaining = [item for item in existing if item.get("id") != preset_id]
            if len(remaining) == len(existing):
                raise NotFoundError(f"Unknown user preset {preset_id!r}")
            self._write_user_presets(remaining)

    # ------------------------------------------------------------------
    # Settings documents
    # ------------------------------------------------------------------
    def _builtin_settings_document(self) -> SettingsDocument:
        """Return the read-only settings document built from canonical defaults."""
        settings, launch = load_defaults()
        return SettingsDocument(
            id="default",
            name="Default.json",
            source="builtin",
            schema_version=2,
            settings=settings,
            launch=launch,
            legacy=False,
            saved_at=None,
        )

    def list_settings_documents(self) -> list[SettingsDocument]:
        """List the built-in Default.json plus saved user documents."""
        documents = [self._builtin_settings_document()]
        for path in sorted(self.settings_root.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                documents.append(
                    SettingsDocument(
                        id=path.stem,
                        name=str(raw.get("name", path.name)),
                        source="user",
                        schema_version=int(raw.get("schema_version", 2)),
                        settings=RunSettings.model_validate(raw["run_settings"]),
                        launch=LaunchOptions.model_validate(
                            raw.get("launch_options", default_launch_dict())
                        ),
                        legacy=bool(raw.get("legacy", False)),
                        saved_at=raw.get("saved_at"),
                    )
                )
            except (OSError, ValueError, KeyError):
                continue
        return documents

    def get_settings_document(self, document_id: str) -> SettingsDocument:
        """Return one settings document by identifier."""
        for document in self.list_settings_documents():
            if document.id == document_id:
                return document
        raise NotFoundError(f"Unknown settings document {document_id!r}")

    def save_settings_document(
        self, payload: SettingsDocumentCreate
    ) -> SettingsDocument:
        """Save a user settings document in the library."""
        name = payload.name.strip()
        if not name:
            raise StoreError("Settings document name must not be blank")
        if not name.endswith(".json"):
            name = f"{name}.json"
        document_id = (
            f"doc-{slugify(name[:-5], fallback='settings')}-{uuid.uuid4().hex[:4]}"
        )
        existing = [
            doc for doc in self.list_settings_documents() if doc.source == "user"
        ]
        match = next(
            (doc for doc in existing if doc.name.lower() == name.lower()), None
        )
        if match is not None:
            if not payload.overwrite:
                raise OverwriteRequired(
                    f"A settings document named `{name}` already exists. Confirm overwrite to replace it."
                )
            document_id = match.id
        now = utc_now()
        saved = SettingsDocument(
            id=document_id,
            name=name,
            source="user",
            schema_version=2,
            settings=RunSettings.model_validate(
                payload.settings.model_dump(mode="json")
            ),
            launch=payload.launch,
            legacy=False,
            saved_at=now,
        )
        document = {
            "schema_version": 2,
            "name": saved.name,
            "saved_at": saved.saved_at,
            "run_settings": saved.settings.model_dump(mode="json"),
            "launch_options": saved.launch.model_dump(mode="json"),
        }
        target = self._safe_child(self.settings_root, f"{document_id}.json")
        _atomic_write_text(target, json.dumps(document, indent=2) + "\n")
        return saved

    def delete_settings_document(self, document_id: str) -> None:
        """Delete a user settings document; the packaged default is read-only."""
        if document_id == "default":
            raise ConflictError("Built-in settings documents are read-only")
        target = self._safe_child(self.settings_root, f"{document_id}.json")
        if not target.is_file():
            raise NotFoundError(f"Unknown settings document {document_id!r}")
        target.unlink()

    def parse_settings_document(
        self, document: dict[str, Any], current: Draft | None = None
    ) -> SettingsImportResult:
        """Parse a new or legacy settings document and diff it against current."""
        if not isinstance(document, dict):
            raise StoreError("Settings document must be a JSON object")
        issues: list[Issue] = []
        migrated_legacy = False
        launch = LaunchOptions()
        if "run_settings" in document:
            raw_settings = document["run_settings"]
            try:
                settings = RunSettings.model_validate(raw_settings)
            except ValueError as exc:
                raise StoreError(f"Settings do not match this version: {exc}") from exc
            if "launch_options" in document:
                try:
                    launch = LaunchOptions.model_validate(document["launch_options"])
                except ValueError as exc:
                    raise StoreError(f"Launch options are invalid: {exc}") from exc
            elif "ui_state" in document:
                migrated_legacy = True
                ui_state = document["ui_state"]
                if not isinstance(ui_state, dict):
                    raise StoreError("Legacy ui_state must be an object")
                launch = LaunchOptions(
                    structure_name=str(ui_state.get("structure_name", "") or ""),
                    profile=bool(ui_state.get("profile", False)),
                    step=max(1, int(ui_state.get("step", 1) or 1)),
                    save_trajectories=bool(ui_state.get("animate_structure", False)),
                    memory_opt=bool(ui_state.get("memory_opt", False)),
                )
                legacy_restraints: list[Restraint] = []
                groups = (
                    (
                        "distance",
                        ui_state.get("use_distance_restraints"),
                        ui_state.get("distance_restraints"),
                    ),
                    (
                        "angle",
                        ui_state.get("use_angle_restraints"),
                        ui_state.get("angle_restraints"),
                    ),
                    (
                        "torsion",
                        ui_state.get("use_torsion_restraints"),
                        ui_state.get("torsion_restraints"),
                    ),
                )
                counts = {"distance": 4, "angle": 6, "torsion": 6}
                for restraint_type, enabled, rows in groups:
                    if not enabled or not isinstance(rows, dict):
                        continue
                    for key in sorted(rows):
                        raw_row = str(rows[key])
                        fields = [
                            part.strip() for part in raw_row.replace(" ", "").split(",")
                        ]
                        if not fields or fields == [""]:
                            continue
                        expected = counts[restraint_type]
                        if len(fields) != expected:
                            raise StoreError(
                                f"Legacy {restraint_type} restraint row {key} requires {expected} fields; got {len(fields)}"
                            )
                        try:
                            value = float(fields[-2])
                            weight = float(fields[-1])
                            spec: dict[str, Any] = {
                                "type": restraint_type,
                                "value": value,
                                "weight": weight,
                            }
                            for index in range(expected - 2):
                                spec[f"atom{index + 1}"] = fields[index]
                            legacy_restraints.append(
                                _RESTRAINT_ADAPTER.validate_python(spec)
                            )
                        except ValueError as exc:
                            raise StoreError(
                                f"Legacy {restraint_type} restraint row {key} is invalid: {exc}"
                            ) from exc
                if legacy_restraints:
                    settings = settings.model_copy(
                        update={
                            "optimiser": settings.optimiser.model_copy(
                                update={"restraints": legacy_restraints}
                            )
                        }
                    )
                issues.append(
                    Issue(
                        path="run_settings",
                        severity="warning",
                        code="legacy_settings_migrated",
                        message=(
                            "Legacy run_settings + ui_state document migrated: launch options and "
                            "restraint strings were converted to typed launch options and Restraint entries."
                        ),
                    )
                )
        else:
            raise StoreError(
                "Settings document must contain 'run_settings' (new or legacy format)."
            )
        baseline = (
            current.settings
            if current is not None and current.settings
            else default_settings_dict()
        )
        new_flat = settings.model_dump(mode="json")
        from .settings_schema import (  # local import avoids cycle
            flatten_settings,
            values_equal,
        )

        old_flat = flatten_settings(baseline)
        fresh_flat = flatten_settings(new_flat)
        from .settings_schema import FIELD_META, FIELD_ORDER

        changed: list[dict[str, Any]] = []
        for path in FIELD_ORDER:
            if not values_equal(old_flat.get(path), fresh_flat.get(path)):
                changed.append(
                    {
                        "path": path,
                        "label": FIELD_META[path]["label"],
                        "current": old_flat.get(path),
                        "imported": fresh_flat.get(path),
                    }
                )
        return SettingsImportResult(
            settings=settings,
            launch=launch,
            migrated_legacy=migrated_legacy,
            issues=issues,
            changed_fields=changed,
        )
