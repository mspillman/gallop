"""Typed request/response contracts for the GALLOP browser UI API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gallop.config import RunSettings

Program = Literal["DASH", "GSAS-II", "TOPAS", "SHELX"]
FileRole = Literal["primary", "zmatrix", "hkl", "cell", "mdb", "settings", "supporting"]
IssueSeverity = Literal["error", "warning", "info"]
RunStatus = Literal[
    "queued",
    "preparing",
    "learning_rate",
    "running",
    "finalising",
    "completed",
    "failed",
    "cancelled",
    "interrupted",
]


class ApiModel(BaseModel):
    """Base API model with strict extra-field rejection."""

    model_config = ConfigDict(extra="forbid")


class Issue(ApiModel):
    """Field-addressable validation or runtime issue."""

    path: str | None = None
    severity: IssueSeverity
    code: str
    message: str
    action: str | None = None
    requires_ack: bool = False
    file_id: str | None = None
    restraint_index: int | None = None
    ack_token: str | None = None


class FileRef(ApiModel):
    """Immutable uploaded or example input file stored in the workspace."""

    file_id: str
    original_name: str
    role: FileRole
    size: int
    sha256: str
    kind: str
    source: Literal["upload", "example"] = "upload"
    derived_from: str | None = None


class LaunchOptions(ApiModel):
    """Draft-level options that map to RunRequest fields or launch helpers."""

    structure_name: str = ""
    profile: bool = False
    step: int = Field(default=1, ge=1)
    save_trajectories: bool = False
    memory_opt: bool = False


class Draft(ApiModel):
    """Persisted editable setup that becomes a Run."""

    source: Literal["upload", "example"] = "upload"
    example_id: str | None = None
    program: Program = "DASH"
    files: list[FileRef] = Field(default_factory=list)
    settings: dict[str, Any] = Field(default_factory=dict)
    launch: LaunchOptions = Field(default_factory=LaunchOptions)
    h_torsion_choice: Literal["include_h", "cancel"] | None = None
    acknowledgements: list[str] = Field(default_factory=list)
    preset_id: str | None = None


class DraftEnvelope(ApiModel):
    """Draft plus optimistic-concurrency version and update timestamp."""

    draft: Draft
    version: int
    updated_at: str


class DraftPut(ApiModel):
    """Draft save payload with optional expected version for conflict detection."""

    draft: Draft
    expected_version: int | None = None


class RingBreakRequest(ApiModel):
    """Request to open one ring-closing bond in a Z-matrix file."""

    atom1: int
    atom2: int
    add_restraint: bool = False


class UploadResult(ApiModel):
    """Result of one uploaded file stored in the workspace."""

    file: FileRef
    warnings: list[str] = Field(default_factory=list)


class PreviewAtom(ApiModel):
    """One atom in the setup structure preview used for restraint picking."""

    serial: int
    local_index: int
    label: str
    element: str
    is_hydrogen: bool = False
    x: float
    y: float
    z: float
    in_no_h_model: bool = True


class PreviewFragment(ApiModel):
    """One parsed Z-matrix/fragment in initial coordinates."""

    fragment_index: int
    filename: str
    file_id: str | None = None
    atoms: list[PreviewAtom] = Field(default_factory=list)
    bonds: list[list[int]] = Field(default_factory=list)
    ring_bonds: list[list[int]] = Field(default_factory=list)


class StructurePreview(ApiModel):
    """Parsed structure geometry available before any optimisation run."""

    ignore_h: bool = True
    labels_unique: bool = True
    fragments: list[PreviewFragment] = Field(default_factory=list)


class DataPreview(ApiModel):
    """Observed diffraction data preview available from the validated input."""

    program: str
    x_label: str = "2θ (°)"
    x: list[float] = Field(default_factory=list)
    observed: list[float] = Field(default_factory=list)
    x_min: float | None = None
    x_max: float | None = None
    n_points: int | None = None
    wavelength: float | None = None
    resolution: float | None = None
    reflections_available: int | None = None
    reflections_selected: int | None = None
    pawley_chi_sq: float | None = None
    profile_available: bool = False


class ResourceStats(ApiModel):
    """Best-effort host resource usage sample for the monitor header."""

    timestamp: str
    cpu_percent: float | None = None
    memory_used_bytes: int | None = None
    memory_total_bytes: int | None = None
    load_average: list[float] | None = None
    gpus: list[dict[str, Any]] = Field(default_factory=list)


class LocalProgress(ApiModel):
    """Live inner local-optimisation progress for one outer iteration."""

    phase: str = "optimise"
    run_index: int = 0
    local_iteration: int = 0
    local_total_iterations: int = 0
    min_chisqd: float | None = None
    elapsed_seconds: float | None = None
    updated_at: str | None = None


class LearningRateResult(ApiModel):
    """Learning-rate search trial values, losses and selected result."""

    trial_values: list[float] = Field(default_factory=list)
    losses: list[float] = Field(default_factory=list)
    multiplication_factor: float | None = None
    learning_rate: float | None = None


class StructureSummary(ApiModel):
    """Parse-only structure facts displayed in the Setup readiness rail."""

    name: str
    slug: str
    program: Program
    source: str
    space_group_symbol: str | None = None
    space_group_number: int | None = None
    space_group_setting: str | None = None
    space_group_hermann_mauguin: str | None = None
    cell: dict[str, float] | None = None
    wavelength: float | None = None
    reflections_available: int | None = None
    reflections_selected: int | None = None
    resolution: float | None = None
    pawley_chi_sq: float | None = None
    fragments: list[dict[str, Any]] = Field(default_factory=list)
    total_dof: int | None = None
    total_external_dof: int | None = None
    total_internal_dof: int | None = None
    atom_labels: list[str] = Field(default_factory=list)
    profile_available: bool = False
    effective_ignore_h_atoms: bool = True
    h_torsion_conflict: bool = False
    preview: StructurePreview | None = None


class BackendPreview(ApiModel):
    """Requested versus resolved execution backend for the current host."""

    requested: str
    resolved: str | None = None
    geometry_backend: str | None = None
    intensities_backend: str | None = None
    device: str | None = None
    fused_available: bool = False
    compile_available: bool = False
    notes: list[str] = Field(default_factory=list)
    error: str | None = None
    error_kind: Literal["device", "backend"] | None = None


class ValidationResult(ApiModel):
    """Structured draft validation result used by the readiness rail and Review."""

    ready: bool
    issues: list[Issue] = Field(default_factory=list)
    structure: StructureSummary | None = None
    derived_name: str = ""
    slug: str = ""
    backend_preview: BackendPreview | None = None
    planned: dict[str, Any] = Field(default_factory=dict)
    changed_fields: list[str] = Field(default_factory=list)
    data_preview: DataPreview | None = None


class ExampleSummary(ApiModel):
    """Packaged example dataset card."""

    id: str
    name: str
    description: str
    program: Program
    files: list[dict[str, Any]] = Field(default_factory=list)
    zmatrices: list[str] = Field(default_factory=list)
    fragments: list[dict[str, Any]] = Field(default_factory=list)
    total_dof: int | None = None
    total_atoms: int | None = None


class WorkspaceOverview(ApiModel):
    """Workspace summary returned by the API."""

    id: str
    name: str
    path: str
    is_default: bool
    created_at: str
    draft: DraftEnvelope | None = None
    uploads: list[FileRef] = Field(default_factory=list)
    run_count: int = 0
    active_run_id: str | None = None


class WorkspaceCreate(ApiModel):
    """Create-workspace payload."""

    name: str = Field(min_length=1, max_length=64)

    @field_validator("name", mode="before")
    @classmethod
    def _strip_name(cls, value: Any) -> Any:
        """Strip surrounding whitespace and reject blank workspace names."""
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("Workspace name must not be blank")
            return stripped
        return value


class Preset(ApiModel):
    """Built-in or user-saved settings preset."""

    id: str
    name: str
    description: str = ""
    source: Literal["builtin", "user"] = "user"
    settings: RunSettings
    launch: LaunchOptions = Field(default_factory=LaunchOptions)
    changed_count: int = 0
    changed_fields: list[str] = Field(default_factory=list)
    illustrative: bool = False
    created_at: str | None = None
    updated_at: str | None = None


class PresetCreate(ApiModel):
    """Save-preset payload."""

    name: str = Field(min_length=1, max_length=80)
    description: str = ""
    settings: RunSettings
    launch: LaunchOptions = Field(default_factory=LaunchOptions)
    overwrite: bool = False


class SettingsDocument(ApiModel):
    """Saved settings document in the library."""

    id: str
    name: str
    source: Literal["builtin", "user"]
    schema_version: int = 2
    settings: RunSettings
    launch: LaunchOptions = Field(default_factory=LaunchOptions)
    legacy: bool = False
    saved_at: str | None = None


class SettingsDocumentCreate(ApiModel):
    """Save-settings-document payload."""

    name: str = Field(min_length=1, max_length=80)
    settings: RunSettings
    launch: LaunchOptions = Field(default_factory=LaunchOptions)
    overwrite: bool = False


class SettingsImportRequest(ApiModel):
    """Import a settings document (new or legacy) and compute a diff against current."""

    document: dict[str, Any]
    current: Draft | None = None


class SettingsImportResult(ApiModel):
    """Parsed import result with grouped diff information."""

    settings: RunSettings
    launch: LaunchOptions
    migrated_legacy: bool = False
    issues: list[Issue] = Field(default_factory=list)
    changed_fields: list[dict[str, Any]] = Field(default_factory=list)


class RunLaunchRequest(ApiModel):
    """Launch the workspace draft; a run queues automatically when one is active."""

    draft: Draft | None = None


class RunLaunchResponse(ApiModel):
    """Response after a run is queued or started."""

    run_id: str
    status: RunStatus
    queued: bool
    position: int | None = None


class TuningEstimateRequest(ApiModel):
    """Preflight tuning-estimate payload for the workspace draft or a supplied draft."""

    draft: Draft | None = None
    force_refresh: bool = False


class TuningEstimateResponse(ApiModel):
    """Resolved tuning estimate with provenance and effective settings summary."""

    resolution: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    settings_summary: dict[str, Any] = Field(default_factory=dict)


class ArtifactDescriptor(ApiModel):
    """Artifact available for download for one run."""

    key: str
    label: str
    filename: str
    kind: str
    size: int = 0
    iteration_index: int | None = None
    is_best: bool = False


class Marker(ApiModel):
    """Scheduled PSO event marker for an iteration."""

    iteration_index: int
    run_index: int
    iteration: int
    kinds: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)


class RunError(ApiModel):
    """Structured runtime error with recovery guidance."""

    code: str
    message: str
    phase: str
    recovery: list[str] = Field(default_factory=list)
    raw: str | None = None


class RunProvenance(ApiModel):
    """Provenance summary recorded for a run."""

    program: str | None = None
    structure_name: str | None = None
    structure: dict[str, Any] = Field(default_factory=dict)
    slug: str | None = None
    source: str | None = None
    input_files: list[dict[str, Any]] = Field(default_factory=list)
    request: dict[str, Any] = Field(default_factory=dict)
    settings: dict[str, Any] = Field(default_factory=dict)
    launch: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    h_torsion_override: bool = False
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class IterationSeriesPoint(ApiModel):
    """One completed iteration in the convergence series."""

    index: int
    run_index: int
    iteration: int
    best_chisqd: float | None = None
    mean_chisqd: float | None = None
    best_chisqd_with_h: float | None = None
    profile_chisqd: float | None = None
    profile_ratio: float | None = None
    elapsed_seconds: float | None = None
    iteration_seconds: float | None = None
    markers: list[str] = Field(default_factory=list)
    marker_labels: list[str] = Field(default_factory=list)
    best_so_far: float | None = None
    best_iteration_index: int | None = None
    cif_key: str | None = None
    series: dict[str, Any] = Field(default_factory=dict)


class RunSnapshot(ApiModel):
    """Full run state snapshot used by monitor, history and Results."""

    id: str
    workspace_id: str
    name: str
    slug: str
    status: RunStatus = "queued"
    phase: str = "queued"
    queue_position: int | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    run_index: int = 0
    total_runs: int = 1
    iteration: int = 0
    total_iterations: int = 1
    best_chisqd: float | None = None
    best_chisqd_with_h: float | None = None
    profile_chisqd: float | None = None
    profile_ratio: float | None = None
    best_iteration_index: int | None = None
    elapsed_seconds: float = 0.0
    iteration_seconds: float | None = None
    eta_seconds: float | None = None
    progress_fraction: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    markers: list[Marker] = Field(default_factory=list)
    artifacts: list[ArtifactDescriptor] = Field(default_factory=list)
    error: RunError | None = None
    events_revision: int = 0
    cancel_requested: bool = False
    provenance: RunProvenance = Field(default_factory=RunProvenance)
    series: list[IterationSeriesPoint] = Field(default_factory=list)
    selected_lr: float | None = None
    local_progress: LocalProgress | None = None
    learning_rate: LearningRateResult | None = None
    settings_summary: dict[str, Any] = Field(default_factory=dict)
    input_hashes: dict[str, str] = Field(default_factory=dict)
    program: str | None = None
    resolved_backend: str | None = None
    device: str | None = None
    seed: int | None = None


class RunListResponse(ApiModel):
    """Run history listing response."""

    runs: list[RunSnapshot] = Field(default_factory=list)


class RerunRequest(ApiModel):
    """Rerun-from-snapshot payload (empty; runs queue automatically when active)."""


class CompareRequest(ApiModel):
    """Compare two to four runs side by side."""

    run_ids: list[str] = Field(min_length=2, max_length=4)


class CompareResponse(ApiModel):
    """Metrics, settings diff and compatibility notes for run comparison."""

    runs: list[RunSnapshot] = Field(default_factory=list)
    metrics: list[dict[str, Any]] = Field(default_factory=list)
    settings_diff: list[dict[str, Any]] = Field(default_factory=list)
    compatible_inputs: bool = True
    notice: str | None = None
