"""FastAPI application and launcher for the GALLOP browser UI.

Run with the console entry point:

    gallop-ui --port 8765

The server binds loopback by default, serves ``/api/v1`` plus SSE and static
frontend assets from package data, and never writes to the process CWD.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import logging
import threading
import time
import webbrowser
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from starlette.responses import Response

from gallop.api.particle_tuning import ParticleTuningValidationError

from . import UI_VERSION
from .capabilities import gather_resource_stats, gather_system
from .models import (
    CompareRequest,
    Draft,
    DraftEnvelope,
    DraftPut,
    Issue,
    Preset,
    PresetCreate,
    RerunRequest,
    ResourceStats,
    RingBreakRequest,
    RunLaunchRequest,
    RunLaunchResponse,
    RunListResponse,
    RunSnapshot,
    SettingsDocument,
    SettingsDocumentCreate,
    SettingsImportRequest,
    SettingsImportResult,
    TuningEstimateRequest,
    TuningEstimateResponse,
    UploadResult,
    ValidationResult,
    WorkspaceCreate,
    WorkspaceOverview,
)
from .runs import TERMINAL_EVENT_TYPES, RunManager
from .settings_schema import settings_schema
from .tuning import estimate_tuning as run_tuning_estimate
from .validation import validate_draft
from .workspace import (
    DEFAULT_WORKSPACE_ID,
    MAX_UPLOAD_BYTES,
    PROGRAM_EXTENSIONS,
    ConflictError,
    NotFoundError,
    OverwriteRequired,
    PayloadTooLarge,
    StoreError,
    UnsupportedFile,
    WorkspaceStore,
    default_workspace_root,
)

logger = logging.getLogger(__name__)

_PACKAGE_DIR = Path(__file__).resolve().parent
_STATIC_DIR = _PACKAGE_DIR / "static"
_MULTIPART_OVERHEAD_ALLOWANCE = 64 * 1024
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _host_from_header(value: str) -> str | None:
    """Return a lower-case host name from a Host/Origin value, or None if malformed."""
    text = value.strip()
    if not text:
        return None
    authority = text if text.startswith("//") else f"//{text}"
    try:
        parsed = urlsplit(authority)
        hostname = parsed.hostname
    except ValueError:
        return None
    if not hostname:
        return None
    return hostname.lower()


def _allowed_host_checker(configured_host: str) -> Callable[[str | None], bool]:
    """Build a predicate accepting loopback names, the configured host and bind-all IPs."""
    allowed = set(_LOOPBACK_HOSTS)
    normalised = configured_host.strip().strip("[]").lower()
    wildcard = normalised in {"", "0.0.0.0", "::"}
    if normalised and not wildcard:
        allowed.add(normalised)

    def is_allowed(hostname: str | None) -> bool:
        """Return whether a request host name is allowed by the bind policy."""
        if hostname is None:
            return False
        if hostname in allowed:
            return True
        if wildcard:
            try:
                ipaddress.ip_address(hostname)
            except ValueError:
                return False
            return True
        return False

    return is_allowed


def format_server_url(host: str, port: int) -> str:
    """Format the browser-facing URL, bracketing IPv6 literals and mapping bind-all hosts."""
    if host in {"127.0.0.1", "0.0.0.0", "::", "localhost"}:
        url_host = "localhost"
    elif ":" in host and not host.startswith("["):
        url_host = f"[{host}]"
    else:
        url_host = host
    return f"http://{url_host}:{port}/"


def _origin_host(origin: str) -> str | None:
    """Return the host name from an HTTP Origin header, rejecting opaque origins."""
    text = origin.strip()
    if not text or text.lower() == "null":
        return None
    parsed = urlsplit(text)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return None
    return parsed.hostname.lower()


def _is_loopback_host(host: str) -> bool:
    """Return whether a bind host is one of the local loopback names."""
    return host.strip().strip("[]").lower() in _LOOPBACK_HOSTS


class ApiError(Exception):
    """Structured HTTP error returned as JSON with field-addressable issues."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        issues: list[Issue] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Store status, message, issues and optional extra payload fields."""
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.issues = issues or []
        self.extra = extra or {}


def create_app(
    workspace_root: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    static_dir: str | Path | None = None,
) -> FastAPI:
    """Create the API application with an isolated workspace root."""
    root = default_workspace_root(workspace_root).resolve()
    store = WorkspaceStore(root)
    manager = RunManager(store)
    frontend_dist = (
        Path(static_dir).expanduser().resolve()
        if static_dir is not None
        else _STATIC_DIR
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """Shut down active worker processes when the app stops."""
        yield
        manager.shutdown()

    app = FastAPI(
        title="GALLOP UI API",
        version=UI_VERSION,
        description="Typed local API around gallop.api.Runner for the browser UI.",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.manager = manager
    app.state.host = host
    app.state.port = port
    app.state.estimate_lock = threading.Lock()
    allowed_host = _allowed_host_checker(host)

    @app.middleware("http")
    async def _request_guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Validate Host/Origin, bound upload Content-Length and add nosniff."""
        host = _host_from_header(request.headers.get("host", ""))
        rejection: JSONResponse | None = None
        if not allowed_host(host):
            rejection = JSONResponse(
                status_code=403,
                content={
                    "message": "Request Host is not allowed for this server.",
                    "issues": [],
                },
            )
        elif request.method.upper() not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin is not None and not allowed_host(_origin_host(origin)):
                rejection = JSONResponse(
                    status_code=403,
                    content={
                        "message": "Cross-origin state-changing requests are not allowed.",
                        "issues": [],
                    },
                )
            elif (
                request.method.upper() == "POST"
                and request.url.path.startswith("/api/v1/workspaces/")
                and request.url.path.endswith("/files")
            ):
                raw_length = request.headers.get("content-length")
                if raw_length is not None:
                    try:
                        declared = int(raw_length)
                    except ValueError:
                        declared = -1
                    if declared > MAX_UPLOAD_BYTES + _MULTIPART_OVERHEAD_ALLOWANCE:
                        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
                        rejection = JSONResponse(
                            status_code=413,
                            content={
                                "message": (
                                    "Upload request is larger than the "
                                    f"{limit_mb} MB per-file upload limit."
                                ),
                                "issues": [],
                            },
                        )
        if rejection is not None:
            rejection.headers["X-Content-Type-Options"] = "nosniff"
            return rejection
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response

    @app.exception_handler(ApiError)
    async def _api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
        """Render a structured API error with its issues and extra payload fields."""
        payload: dict[str, Any] = {
            "message": exc.message,
            "issues": [issue.model_dump(mode="json") for issue in exc.issues],
        }
        payload.update(exc.extra)
        return JSONResponse(status_code=exc.status_code, content=payload)

    @app.exception_handler(RequestValidationError)
    async def _request_validation_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Convert FastAPI request validation errors into field-addressable issues."""
        issues: list[dict[str, Any]] = []
        for error in exc.errors():
            loc = [
                str(part)
                for part in error.get("loc", ())
                if part not in {"body", "query", "path"}
            ]
            path = ".".join(loc) or "request"
            issues.append(
                Issue(
                    path=path,
                    severity="error",
                    code=str(error.get("type", "validation_error")),
                    message=str(error.get("msg", "Invalid value")),
                ).model_dump(mode="json")
            )
        return JSONResponse(
            status_code=422,
            content={"message": "Request validation failed", "issues": issues},
        )

    @app.exception_handler(NotFoundError)
    async def _not_found_handler(_request: Request, exc: NotFoundError) -> JSONResponse:
        """Render a missing resource as a JSON 404 response."""
        return JSONResponse(
            status_code=404, content={"message": str(exc), "issues": []}
        )

    @app.exception_handler(ConflictError)
    async def _conflict_handler(_request: Request, exc: ConflictError) -> JSONResponse:
        """Render a state conflict with the current entity when available."""
        payload: dict[str, Any] = {"message": str(exc), "issues": []}
        if exc.current is not None:
            payload["current"] = (
                exc.current.model_dump(mode="json")
                if hasattr(exc.current, "model_dump")
                else exc.current
            )
        return JSONResponse(status_code=409, content=payload)

    @app.exception_handler(OverwriteRequired)
    async def _overwrite_handler(
        _request: Request, exc: OverwriteRequired
    ) -> JSONResponse:
        """Render an overwrite-confirmation requirement as a JSON 409 response."""
        return JSONResponse(
            status_code=409,
            content={"message": str(exc), "issues": [], "code": "overwrite_required"},
        )

    @app.exception_handler(UnsupportedFile)
    async def _unsupported_file_handler(
        _request: Request, exc: UnsupportedFile
    ) -> JSONResponse:
        """Render an unsupported-file error as a structured validation issue."""
        return JSONResponse(
            status_code=422,
            content={
                "message": str(exc),
                "issues": [
                    Issue(
                        path="files",
                        severity="error",
                        code="unsupported_file",
                        message=str(exc),
                    ).model_dump(mode="json")
                ],
            },
        )

    @app.exception_handler(PayloadTooLarge)
    async def _too_large_handler(
        _request: Request, exc: PayloadTooLarge
    ) -> JSONResponse:
        """Render an oversized upload as a JSON 413 response."""
        return JSONResponse(
            status_code=413, content={"message": str(exc), "issues": []}
        )

    @app.exception_handler(StoreError)
    async def _store_error_handler(_request: Request, exc: StoreError) -> JSONResponse:
        """Render a workspace store error as a JSON 422 response."""
        return JSONResponse(
            status_code=422, content={"message": str(exc), "issues": []}
        )

    @app.exception_handler(FileNotFoundError)
    async def _file_not_found_handler(
        _request: Request, exc: FileNotFoundError
    ) -> JSONResponse:
        """Render a missing file error as a JSON 404 response."""
        return JSONResponse(
            status_code=404,
            content={"message": str(exc), "issues": []},
        )

    @app.exception_handler(Exception)
    async def _unhandled_handler(_request: Request, exc: Exception) -> JSONResponse:
        """Log an unexpected server failure and return a generic JSON 500 response."""
        logger.exception("Unhandled server error")
        return JSONResponse(
            status_code=500,
            content={
                "message": "Internal server error",
                "issues": [],
                "error": type(exc).__name__,
            },
        )

    # ------------------------------------------------------------------
    # System, metadata and library
    # ------------------------------------------------------------------
    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        """Liveness endpoint reporting the API version."""
        return {"status": "ok", "version": UI_VERSION}

    @app.get("/api/v1/system")
    def system() -> dict[str, Any]:
        """Return host capabilities, resolved backend preview and diagnostics."""
        return gather_system(
            store.root,
            DEFAULT_WORKSPACE_ID,
            host,
            port,
            workspace_notices=store.legacy_notices,
        )

    @app.get("/api/v1/system/resources")
    def system_resources() -> ResourceStats:
        """Return a best-effort host CPU, memory, load and GPU resource sample."""
        return gather_resource_stats()

    @app.get("/api/v1/meta/settings")
    def meta_settings() -> dict[str, Any]:
        """Return schema-derived settings metadata and canonical defaults."""
        schema = settings_schema()
        schema["app"] = {"name": "GALLOP UI", "version": UI_VERSION}
        return schema

    @app.get("/api/v1/examples")
    def examples() -> dict[str, Any]:
        """Return packaged example dataset cards."""
        return {
            "examples": [item.model_dump(mode="json") for item in store.list_examples()]
        }

    @app.get("/api/v1/presets")
    def list_presets() -> dict[str, Any]:
        """Return built-in and saved user presets."""
        return {
            "presets": [item.model_dump(mode="json") for item in store.list_presets()]
        }

    @app.post("/api/v1/presets", status_code=201)
    def create_preset(payload: PresetCreate) -> Preset:
        """Save a user preset (overwrite requires explicit confirmation)."""
        return store.create_preset(payload)

    @app.delete("/api/v1/presets/{preset_id}")
    def delete_preset(preset_id: str) -> dict[str, Any]:
        """Delete a user preset."""
        store.delete_preset(preset_id)
        return {"deleted": True}

    @app.get("/api/v1/presets/{preset_id}/export")
    def export_preset(preset_id: str) -> JSONResponse:
        """Export a preset as a versioned settings document."""
        preset = store.get_preset(preset_id)
        document = {
            "schema_version": 2,
            "kind": "gallop_preset",
            "name": preset.name,
            "description": preset.description,
            "run_settings": preset.settings.model_dump(mode="json"),
            "launch_options": preset.launch.model_dump(mode="json"),
        }
        filename = f"{preset.id}.json"
        return JSONResponse(
            content=document,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/v1/settings/documents")
    def list_settings_documents() -> dict[str, Any]:
        """List built-in and saved settings documents."""
        return {
            "documents": [
                item.model_dump(mode="json") for item in store.list_settings_documents()
            ]
        }

    @app.post("/api/v1/settings/documents", status_code=201)
    def create_settings_document(payload: SettingsDocumentCreate) -> SettingsDocument:
        """Save the current settings as a user settings document."""
        return store.save_settings_document(payload)

    @app.delete("/api/v1/settings/documents/{document_id}")
    def delete_settings_document(document_id: str) -> dict[str, Any]:
        """Delete a user settings document."""
        store.delete_settings_document(document_id)
        return {"deleted": True}

    @app.get("/api/v1/settings/documents/{document_id}/export")
    def export_settings_document(document_id: str) -> JSONResponse:
        """Export a settings document as JSON."""
        document = store.get_settings_document(document_id)
        body = {
            "schema_version": 2,
            "name": document.name,
            "saved_at": document.saved_at,
            "run_settings": document.settings.model_dump(mode="json"),
            "launch_options": document.launch.model_dump(mode="json"),
        }
        filename = f"{document.id}.json"
        return JSONResponse(
            content=body,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/v1/settings/import")
    def import_settings(payload: SettingsImportRequest) -> SettingsImportResult:
        """Parse a settings document (new or legacy) and return a diff preview."""
        try:
            return store.parse_settings_document(payload.document, payload.current)
        except StoreError as exc:
            issue = Issue(
                path="document",
                severity="error",
                code="settings_import_invalid",
                message=str(exc),
            )
            raise ApiError(422, str(exc), issues=[issue]) from exc

    # ------------------------------------------------------------------
    # Workspaces, drafts, uploads and validation
    # ------------------------------------------------------------------
    @app.get("/api/v1/workspaces")
    def list_workspaces() -> dict[str, Any]:
        """List workspaces."""
        return {
            "workspaces": [
                item.model_dump(mode="json") for item in store.list_workspaces()
            ]
        }

    @app.post("/api/v1/workspaces", status_code=201)
    def create_workspace(payload: WorkspaceCreate) -> WorkspaceOverview:
        """Create a new workspace."""
        return store.create_workspace(payload.name)

    @app.get("/api/v1/workspaces/{workspace_id}")
    def get_workspace(workspace_id: str) -> WorkspaceOverview:
        """Return a workspace overview."""
        return store.get_workspace(workspace_id)

    @app.delete("/api/v1/workspaces/{workspace_id}")
    def delete_workspace(workspace_id: str) -> dict[str, Any]:
        """Delete a non-default workspace when it has no active runs."""
        store.get_workspace(workspace_id)
        active = manager.list_runs(workspace_id=workspace_id, status="active")
        if active:
            raise ApiError(
                409,
                "Cancel or wait for active runs in this workspace before deleting it.",
            )
        store.delete_workspace(workspace_id)
        return {"deleted": True}

    @app.get("/api/v1/workspaces/{workspace_id}/draft")
    def get_draft(workspace_id: str) -> DraftEnvelope:
        """Read the persisted draft for a workspace."""
        return store.read_draft(workspace_id)

    @app.put("/api/v1/workspaces/{workspace_id}/draft")
    def put_draft(workspace_id: str, payload: DraftPut) -> DraftEnvelope:
        """Persist a draft with optional optimistic-concurrency check."""
        return store.write_draft(
            workspace_id, payload.draft, expected_version=payload.expected_version
        )

    @app.post("/api/v1/workspaces/{workspace_id}/files", status_code=201)
    async def upload_file(
        workspace_id: str,
        file: UploadFile = File(...),
        program: str = Form("DASH"),
        role: str | None = Form(None),
    ) -> UploadResult:
        """Store an uploaded input file under the workspace uploads directory."""
        if program not in PROGRAM_EXTENSIONS:
            raise ApiError(
                422,
                f"Unknown program {program!r}",
                issues=[
                    Issue(
                        path="program",
                        severity="error",
                        code="unknown_program",
                        message=f"Program must be one of {', '.join(PROGRAM_EXTENSIONS)}.",
                    )
                ],
            )
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        await file.close()
        if len(data) > MAX_UPLOAD_BYTES:
            limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
            raise ApiError(
                413,
                f"Upload is larger than the {limit_mb} MB per-file upload limit.",
                issues=[
                    Issue(
                        path="files",
                        severity="error",
                        code="payload_too_large",
                        message=f"Upload is larger than the {limit_mb} MB per-file upload limit.",
                    )
                ],
            )
        role_value = role if role else None
        upload_warnings: list[str] = []
        try:
            record = store.add_file(
                workspace_id,
                file.filename or "upload",
                data,
                program,
                role_hint=role_value,  # type: ignore[arg-type]
                source="upload",
                warnings=upload_warnings,
            )
        except UnsupportedFile as exc:
            raise ApiError(
                422,
                str(exc),
                issues=[
                    Issue(
                        path="files",
                        severity="error",
                        code="unsupported_file",
                        message=str(exc),
                        action=f"Use a supported input for {program}.",
                    )
                ],
            ) from exc
        except PayloadTooLarge as exc:
            raise ApiError(
                413,
                str(exc),
                issues=[
                    Issue(
                        path="files",
                        severity="error",
                        code="payload_too_large",
                        message=str(exc),
                    )
                ],
            ) from exc
        return UploadResult(file=record, warnings=upload_warnings)

    @app.delete("/api/v1/workspaces/{workspace_id}/files/{file_id}")
    def delete_file(workspace_id: str, file_id: str) -> DraftEnvelope:
        """Delete an upload and remove its draft references."""
        return store.delete_file(workspace_id, file_id)

    @app.post("/api/v1/workspaces/{workspace_id}/files/{file_id}/duplicate-zmatrix")
    def duplicate_zmatrix(workspace_id: str, file_id: str) -> DraftEnvelope:
        """Duplicate a Z-matrix with unique atom labels in the current draft."""
        try:
            return store.duplicate_zmatrix(workspace_id, file_id)
        except NotFoundError as exc:
            raise ApiError(404, str(exc)) from exc
        except ValueError as exc:
            raise ApiError(422, str(exc)) from exc

    @app.post("/api/v1/workspaces/{workspace_id}/files/{file_id}/break-ring")
    def break_ring(
        workspace_id: str,
        file_id: str,
        payload: RingBreakRequest,
    ) -> DraftEnvelope:
        """Open a ring-closing bond in a draft Z-matrix and optionally add a torsion restraint."""
        try:
            return store.break_ring(
                workspace_id,
                file_id,
                atom1=payload.atom1,
                atom2=payload.atom2,
                add_restraint=payload.add_restraint,
            )
        except NotFoundError as exc:
            raise ApiError(404, str(exc)) from exc
        except ValueError as exc:
            raise ApiError(422, str(exc)) from exc

    @app.post("/api/v1/workspaces/{workspace_id}/files/{file_id}/restore-zmatrix")
    def restore_zmatrix(workspace_id: str, file_id: str) -> DraftEnvelope:
        """Restore the original Z-matrix behind a derived ring-opened file."""
        try:
            return store.restore_zmatrix(workspace_id, file_id)
        except NotFoundError as exc:
            raise ApiError(404, str(exc)) from exc
        except ValueError as exc:
            raise ApiError(422, str(exc)) from exc

    @app.post("/api/v1/workspaces/{workspace_id}/examples/{example_id}")
    def load_example(workspace_id: str, example_id: str) -> DraftEnvelope:
        """Load a packaged example into uploads and set it as the current draft."""
        return store.set_draft_from_example(workspace_id, example_id)

    @app.post("/api/v1/workspaces/{workspace_id}/validate")
    def validate(
        workspace_id: str, draft: Draft | None = Body(default=None)
    ) -> ValidationResult:
        """Validate the draft (or supplied draft) and return readiness and structure facts."""
        store.get_workspace(workspace_id)
        active = draft if draft is not None else store.read_draft(workspace_id).draft
        try:
            plan = validate_draft(store, workspace_id, active)
        except Exception as exc:  # noqa: BLE001 - structured validation boundary
            logger.exception("Validation failed unexpectedly")
            return ValidationResult(
                ready=False,
                issues=[
                    Issue(
                        path="files",
                        severity="error",
                        code="validation_failed",
                        message=f"Could not validate the setup: {type(exc).__name__}: {exc}",
                        action="Check the inputs and try again.",
                    )
                ],
                derived_name=active.launch.structure_name or "",
                slug="",
            )
        return plan.validation

    def _gpu_run_conflict(run: RunSnapshot) -> ApiError:
        """Build the structured 409 error returned while a GPU run is active."""
        message = (
            f"A GPU run ({run.id}) is {run.status}. Wait for it to finish or cancel "
            "it before estimating performance tuning."
        )
        issue = Issue(
            path="run.device",
            severity="error",
            code="gpu_run_active",
            message=message,
            action=(
                "Wait for the active or queued GPU run to finish or cancel it, then "
                "estimate again."
            ),
        )
        return ApiError(
            409,
            message,
            issues=[issue],
            extra={
                "code": "gpu_run_active",
                "active_run_id": run.id,
                "active_run_status": run.status,
            },
        )

    def _estimate_in_progress_error() -> ApiError:
        """Build the structured 409 error returned while an estimate holds the GPU."""
        message = (
            "A performance tuning estimate is in progress. Wait for it to finish "
            "before launching a run."
        )
        issue = Issue(
            path="run.device",
            severity="error",
            code="estimate_in_progress",
            message=message,
            action="Wait for the estimate to finish, then launch the run.",
        )
        return ApiError(
            409,
            message,
            issues=[issue],
            extra={"code": "estimate_in_progress"},
        )

    @app.post("/api/v1/workspaces/{workspace_id}/tuning/estimate")
    def estimate_tuning(
        workspace_id: str,
        payload: TuningEstimateRequest = Body(default_factory=TuningEstimateRequest),
    ) -> TuningEstimateResponse:
        """Preflight tuning resolution without creating a run or mutating the draft.

        Estimates are single-flight and never probe the GPU while another
        active or queued GPU run exists across any workspace.
        """
        store.get_workspace(workspace_id)
        active_gpu_run = manager.active_gpu_run()
        if active_gpu_run is not None:
            raise _gpu_run_conflict(active_gpu_run)
        with app.state.estimate_lock:
            active_gpu_run = manager.active_gpu_run()
            if active_gpu_run is not None:
                raise _gpu_run_conflict(active_gpu_run)
            draft = (
                payload.draft
                if payload.draft is not None
                else store.read_draft(workspace_id).draft
            )
            plan = validate_draft(store, workspace_id, draft)
            if not plan.validation.ready:
                raise ApiError(
                    422,
                    "Draft has blocking issues. Resolve them before estimating tuning.",
                    issues=plan.validation.issues,
                )
            try:
                return run_tuning_estimate(
                    store,
                    workspace_id,
                    plan,
                    force_refresh=payload.force_refresh,
                )
            except ParticleTuningValidationError as exc:
                issue = Issue(
                    path="pso.particle_count_mode",
                    severity="error",
                    code="particle_tuning_unsupported",
                    message=str(exc),
                    action=(
                        "Use Manual particle count mode, or select a single CUDA "
                        "device for this run."
                    ),
                )
                raise ApiError(422, str(exc), issues=[issue]) from exc

    @app.post("/api/v1/workspaces/{workspace_id}/runs", status_code=201)
    def launch_run(workspace_id: str, payload: RunLaunchRequest) -> RunLaunchResponse:
        """Validate the draft, snapshot inputs/settings and launch or queue a run.

        Launches are mutually exclusive with an in-flight tuning estimate probe;
        launching while the estimate lock is held returns a structured 409.
        """
        store.get_workspace(workspace_id)
        draft = (
            payload.draft
            if payload.draft is not None
            else store.read_draft(workspace_id).draft
        )
        plan = validate_draft(store, workspace_id, draft)
        if not plan.validation.ready:
            raise ApiError(
                422,
                "Draft has blocking issues. Resolve them before launching.",
                issues=plan.validation.issues,
            )
        estimate_lock = app.state.estimate_lock
        if not estimate_lock.acquire(blocking=False):
            raise _estimate_in_progress_error()
        try:
            return manager.create_run(workspace_id, draft, plan)
        finally:
            estimate_lock.release()

    # ------------------------------------------------------------------
    # Runs, SSE and artifacts
    # ------------------------------------------------------------------
    @app.post("/api/v1/runs/compare")
    def compare_runs(payload: CompareRequest) -> Any:
        """Compare 2–4 runs: metrics, settings diff and input compatibility."""
        return manager.compare_runs(payload)

    @app.get("/api/v1/runs")
    def list_runs(
        workspace: str | None = Query(default=None),
        status: str | None = Query(default=None),
        search: str | None = Query(default=None),
    ) -> RunListResponse:
        """List run history with optional workspace, status and text filters."""
        return RunListResponse(
            runs=manager.list_runs(workspace_id=workspace, status=status, search=search)
        )

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str) -> RunSnapshot:
        """Return the current run snapshot."""
        return manager.get_snapshot(run_id)

    @app.get("/api/v1/runs/{run_id}/events")
    async def run_events(
        run_id: str,
        request: Request,
        last_event_id: int = Query(default=0, alias="last_event_id"),
        after: int = Query(default=0),
    ) -> StreamingResponse:
        """Stream run events as SSE with replay from ``Last-Event-ID`` or after id."""
        store.find_run_dir(run_id)
        header_id = request.headers.get("last-event-id")
        start_after = last_event_id
        if after:
            start_after = after
        if header_id is not None:
            try:
                start_after = max(start_after, int(header_id))
            except ValueError:
                pass

        async def event_stream() -> AsyncIterator[str]:
            """Yield SSE frames with event replay, local progress and heartbeats."""
            current = start_after
            local_seq = 0
            idle = 0
            while True:
                if await request.is_disconnected():
                    break
                events, terminal = await asyncio.to_thread(
                    manager.read_events_since, run_id, current
                )
                local_event, local_seq = await asyncio.to_thread(
                    manager.read_local_progress_since, run_id, local_seq
                )
                terminal_sent = False
                for event in events:
                    current = int(event["id"])
                    payload = {
                        "id": event["id"],
                        "type": event["type"],
                        "data": event.get("data", {}),
                        "timestamp": event.get("timestamp"),
                    }
                    yield f"id: {current}\ndata: {json.dumps(payload)}\n\n"
                    if event.get("type") in TERMINAL_EVENT_TYPES:
                        terminal_sent = True
                    idle = 0
                if local_event is not None and not terminal_sent:
                    transient_payload = {
                        "type": "local.progress",
                        "data": local_event.get("data", {}),
                        "timestamp": local_event.get("timestamp"),
                    }
                    yield f"data: {json.dumps(transient_payload)}\n\n"
                    idle = 0
                if terminal_sent or (terminal and not events):
                    break
                if not events and local_event is None:
                    idle += 1
                    if idle % 20 == 0:
                        yield ": heartbeat\n\n"
                    await asyncio.sleep(0.15)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @app.post("/api/v1/runs/{run_id}/cancel")
    def cancel_run(run_id: str) -> RunSnapshot:
        """Request cancellation of a queued or active run."""
        return manager.cancel_run(run_id)

    @app.post("/api/v1/runs/{run_id}/rerun", status_code=201)
    def rerun(run_id: str, payload: RerunRequest) -> RunLaunchResponse:
        """Start a new run using the exact stored snapshot."""
        store.find_run_dir(run_id)
        estimate_lock = app.state.estimate_lock
        if not estimate_lock.acquire(blocking=False):
            raise _estimate_in_progress_error()
        try:
            return manager.rerun_from_snapshot(run_id)
        except ValueError as exc:
            raise ApiError(422, str(exc)) from exc
        finally:
            estimate_lock.release()

    @app.post("/api/v1/runs/{run_id}/duplicate")
    def duplicate_run(run_id: str) -> dict[str, Any]:
        """Copy a run snapshot back into a workspace draft for editing."""
        store.find_run_dir(run_id)
        try:
            workspace_id, envelope = manager.duplicate_to_draft(run_id)
        except ValueError as exc:
            raise ApiError(422, str(exc)) from exc
        return {
            "workspace_id": workspace_id,
            "draft": envelope.model_dump(mode="json"),
        }

    @app.delete("/api/v1/runs/{run_id}")
    def delete_run(run_id: str) -> dict[str, Any]:
        """Delete a finished run and its artifacts."""
        store.find_run_dir(run_id)
        try:
            manager.delete_run(run_id)
        except RuntimeError as exc:
            raise ApiError(409, str(exc)) from exc
        return {"deleted": True}

    @app.get("/api/v1/runs/{run_id}/artifacts/{key}")
    def download_artifact(run_id: str, key: str) -> FileResponse:
        """Stream a run artifact listed in the run manifest/snapshot."""
        path, descriptor = manager.get_artifact_path(run_id, key)
        media_types = {
            "cif": "chemical/x-cif",
            "json": "application/json",
            "log": "text/plain; charset=utf-8",
            "zip": "application/zip",
            "csv": "text/csv; charset=utf-8",
        }
        return FileResponse(
            path,
            filename=descriptor.filename,
            media_type=media_types.get(descriptor.kind, "application/octet-stream"),
        )

    @app.get("/api/v1/runs/{run_id}/series/convergence")
    def convergence_series(run_id: str) -> dict[str, Any]:
        """Return the convergence series (best χ² per iteration)."""
        store.find_run_dir(run_id)
        return manager.read_series(run_id, "convergence")

    @app.get("/api/v1/runs/{run_id}/series/swarm")
    def swarm_series(
        run_id: str, index: int = Query(ge=0), full: bool = False
    ) -> dict[str, Any]:
        """Return the swarm distribution (sampled summary or full particle list)."""
        store.find_run_dir(run_id)
        return manager.read_series(run_id, "swarm_full" if full else "swarm", index)

    @app.get("/api/v1/runs/{run_id}/series/profile")
    def profile_series(run_id: str, index: int = Query(ge=0)) -> dict[str, Any]:
        """Return observed/calculated profile and residual data for DASH or GSAS-II runs."""
        store.find_run_dir(run_id)
        return manager.read_series(run_id, "profile", index)

    @app.get("/api/v1/runs/{run_id}/structure")
    def structure_cif(
        run_id: str,
        index: int | None = Query(default=None, ge=0),
        hide_h: bool = Query(default=True),
    ) -> dict[str, Any]:
        """Return CIF text for the best or a selected iteration."""
        store.find_run_dir(run_id)
        return manager.get_structure_cif(run_id, index, hide_h)

    @app.get("/api/v1/runs/{run_id}/log")
    def run_log(run_id: str) -> PlainTextResponse:
        """Return the text run log."""
        store.find_run_dir(run_id)
        return PlainTextResponse(manager.read_log(run_id))

    # ------------------------------------------------------------------
    # Static frontend hosting (single origin)
    # ------------------------------------------------------------------
    def _fallback_index() -> HTMLResponse:
        """Return the SPA index or a setup message when assets are missing."""
        index = frontend_dist / "index.html"
        if index.is_file():
            return HTMLResponse(index.read_text(encoding="utf-8"))
        return HTMLResponse(
            """<!doctype html><html><body style="font-family: system-ui; padding: 2rem">
            <h1>GALLOP UI</h1>
            <p>The API is running, but the frontend assets are missing.</p>
            <pre>cd ui/frontend &amp;&amp; npm install &amp;&amp; npm run build</pre>
            <p>API docs: <a href="/api/docs">/api/docs</a></p>
            </body></html>"""
        )

    @app.get("/")
    def serve_index() -> Any:
        """Serve the SPA shell."""
        index = frontend_dist / "index.html"
        if index.is_file():
            return FileResponse(index)
        return _fallback_index()

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> Any:
        """Serve static assets or fall back to the SPA index for client routes."""
        if full_path == "api" or full_path.startswith("api/"):
            raise ApiError(404, "Not found")
        candidate = (frontend_dist / full_path).resolve()
        if (
            frontend_dist.is_dir()
            and candidate.is_relative_to(frontend_dist)
            and candidate.is_file()
        ):
            return FileResponse(candidate)
        return _fallback_index()

    return app


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: start the local server and optionally open the browser."""
    parser = argparse.ArgumentParser(
        description="Run the GALLOP browser UI (loopback by default)."
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)"
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="Bind port (default 8765)"
    )
    parser.add_argument(
        "--workspace-root",
        default=None,
        help=(
            "Workspace storage root. Precedence: --workspace-root > GALLOP_UI_WORKSPACE_ROOT "
            "> platform default (Windows %%USERPROFILE%%/Documents/gallop; macOS "
            "~/Documents/gallop; Linux ~/Documents/gallop when Documents exists, else ~/gallop)."
        ),
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not open a browser window"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    import uvicorn

    app = create_app(
        workspace_root=args.workspace_root,
        host=args.host,
        port=args.port,
    )
    resolved_root = app.state.store.root
    url = format_server_url(args.host, args.port)
    loopback = _is_loopback_host(args.host)
    if not loopback:
        logger.warning(
            "Binding to non-loopback host %s. The UI has no authentication token; "
            "use an SSH tunnel or a trusted network only.",
            args.host,
        )
    logger.info("GALLOP UI: %s", url)
    logger.info("Workspace root: %s", resolved_root)
    if not args.no_browser and loopback:

        def _open() -> None:
            """Open the local UI URL after Uvicorn has started listening."""
            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=_open, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
