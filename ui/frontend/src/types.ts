/** TypeScript contracts mirroring src/gallop/ui/models.py and metadata endpoints. */

export type Program = 'DASH' | 'GSAS-II' | 'TOPAS' | 'SHELX';
export type FileRole =
  | 'primary'
  | 'zmatrix'
  | 'hkl'
  | 'cell'
  | 'mdb'
  | 'settings'
  | 'supporting';

export type IssueSeverity = 'error' | 'warning' | 'info';

export interface Issue {
  path?: string | null;
  severity: IssueSeverity;
  code: string;
  message: string;
  action?: string | null;
  requires_ack?: boolean;
  file_id?: string | null;
  restraint_index?: number | null;
}

export interface FileRef {
  file_id: string;
  original_name: string;
  role: FileRole;
  size: number;
  sha256: string;
  kind: string;
  source: 'upload' | 'example';
  derived_from?: string | null;
}

export interface LaunchOptions {
  structure_name: string;
  profile: boolean;
  step: number;
  save_trajectories: boolean;
  memory_opt: boolean;
}

export interface Draft {
  source: 'upload' | 'example';
  example_id?: string | null;
  program: Program;
  files: FileRef[];
  settings: Record<string, any>;
  launch: LaunchOptions;
  h_torsion_choice?: 'include_h' | 'cancel' | null;
  acknowledgements: string[];
  preset_id?: string | null;
}

export interface DraftEnvelope {
  draft: Draft;
  version: number;
  updated_at: string;
}

export interface FragmentSummary {
  filename: string;
  file_id?: string;
  atoms: number;
  atoms_no_h?: number;
  dof: number;
  raw_dof?: number;
  internal_dof?: number;
  h_atom_torsion_defs: boolean;
  atom_labels?: string[];
  derived_from?: string | null;
}

export interface PreviewAtom {
  serial: number;
  local_index: number;
  label: string;
  element: string;
  is_hydrogen: boolean;
  x: number;
  y: number;
  z: number;
  in_no_h_model: boolean;
}

export interface PreviewFragment {
  fragment_index: number;
  filename: string;
  file_id?: string | null;
  atoms: PreviewAtom[];
  bonds: number[][];
  ring_bonds?: number[][];
}

export interface StructurePreview {
  ignore_h: boolean;
  labels_unique: boolean;
  fragments: PreviewFragment[];
}

export interface LocalProgress {
  phase: string;
  run_index: number;
  local_iteration: number;
  local_total_iterations: number;
  min_chisqd?: number | null;
  elapsed_seconds?: number | null;
  updated_at?: string | null;
}

export interface LearningRateResult {
  trial_values: number[];
  losses: number[];
  multiplication_factor?: number | null;
  learning_rate?: number | null;
}

export interface DataPreview {
  program: string;
  x_label: string;
  x: number[];
  observed: number[];
  x_min?: number | null;
  x_max?: number | null;
  n_points?: number | null;
  wavelength?: number | null;
  resolution?: number | null;
  reflections_available?: number | null;
  reflections_selected?: number | null;
  pawley_chi_sq?: number | null;
  profile_available: boolean;
}

export interface StructureSummary {
  name: string;
  slug: string;
  program: Program;
  source: string;
  space_group_symbol?: string | null;
  space_group_number?: number | null;
  space_group_setting?: string | null;
  space_group_hermann_mauguin?: string | null;
  cell?: Record<string, number> | null;
  wavelength?: number | null;
  reflections_available?: number | null;
  reflections_selected?: number | null;
  resolution?: number | null;
  pawley_chi_sq?: number | null;
  fragments: FragmentSummary[];
  total_dof?: number | null;
  total_external_dof?: number | null;
  total_internal_dof?: number | null;
  atom_labels: string[];
  profile_available: boolean;
  effective_ignore_h_atoms: boolean;
  h_torsion_conflict: boolean;
  preview?: StructurePreview | null;
}

export interface BackendPreview {
  requested: string;
  resolved?: string | null;
  geometry_backend?: string | null;
  intensities_backend?: string | null;
  device?: string | null;
  fused_available: boolean;
  compile_available: boolean;
  notes: string[];
  error?: string | null;
}

export interface ValidationResult {
  ready: boolean;
  issues: Issue[];
  structure?: StructureSummary | null;
  derived_name: string;
  slug: string;
  backend_preview?: BackendPreview | null;
  planned: Record<string, any>;
  changed_fields: string[];
  data_preview?: DataPreview | null;
}

export interface ExampleSummary {
  id: string;
  name: string;
  description: string;
  program: Program;
  files: { filename: string; role: string; size: number; sha256: string }[];
  zmatrices: string[];
  fragments: FragmentSummary[];
  total_dof?: number | null;
  total_atoms?: number | null;
}

export interface DeviceInfo {
  index: number | null;
  name: string;
  total_memory_bytes: number | null;
  capability: string | null;
  available: boolean;
  reason?: string | null;
}

export interface ResourceGpu {
  index: number;
  name: string;
  memory_used_bytes?: number | null;
  memory_total_bytes?: number | null;
  utilization_percent?: number | null;
}

export interface ResourceStats {
  timestamp: string;
  cpu_percent?: number | null;
  memory_used_bytes?: number | null;
  memory_total_bytes?: number | null;
  load_average?: number[] | null;
  gpus: ResourceGpu[];
}

export interface SystemInfo {
  app: { name: string; version: string; ui_version: string };
  runtime: { python: string; platform: string; torch: string; gallop: string };
  cuda_available: boolean;
  device_count: number;
  devices: DeviceInfo[];
  triton: { available: boolean; version: string };
  compile: { available: boolean; disabled_in_process: boolean };
  default_device: string | null;
  default_backend: BackendPreview;
  env_overrides: Record<string, string>;
  workspace_root: string;
  default_workspace: string;
  workspace_notices?: { kind?: string; path?: string; message?: string; [key: string]: unknown }[];
  server: { host: string; port: number; loopback: boolean; bind_host: string };
  ui_limits: Record<string, boolean>;
}

export interface SettingsFieldMeta {
  path: string;
  section: string;
  key: string;
  label: string;
  description: string;
  level: 'standard' | 'advanced' | 'expert';
  kind: string;
  unit?: string | null;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  options?: (string | null)[] | null;
  option_labels?: Record<string, string> | null;
  default: any;
}

export interface SettingsSectionMeta {
  id: string;
  title: string;
  description: string;
  fields: SettingsFieldMeta[];
}

export interface SettingsSchema {
  sections: SettingsSectionMeta[];
  defaults: Record<string, any>;
  launch_defaults: LaunchOptions;
  field_order: string[];
  app?: { name: string; version: string };
}

/** How a resolved tuning value was obtained (mirrors gallop.tuning.TuningSource). */
export type TuningSource = 'default' | 'manual' | 'cache' | 'probe' | 'fallback';

export interface TuningRequestedModes {
  particle_count_mode: string;
  triton_block_mode: string;
  intensity_triton_blocks: string;
}

export interface TuningMeasurement {
  candidate: number;
  throughput: number | null;
  step_time_seconds: number | null;
  predicted_iteration_seconds: number | null;
  peak_memory_bytes: number | null;
  sample_count?: number | null;
  step_time_mad_seconds?: number | null;
  step_time_range_seconds?: number | null;
  succeeded: boolean;
  failure_reason: string | null;
}

export interface TuningMeasurementsSummary {
  count: number;
  succeeded: number;
  failed: number;
  candidates: TuningMeasurement[];
}

/** CUDA kernel block configuration used during a particle probe or the actual run. */
export interface TuningKernelConfig {
  triton_block_s: number | null;
  intensity_blocks: number[] | null;
  fast_trig: boolean | null;
}

/** Effective resolved particle population with provenance for one estimate or run. */
export interface TuningParticleSummary {
  requested_mode: string;
  source: TuningSource;
  n_swarms: number;
  swarm_size: number;
  total_particles: number;
  cache_key: string | null;
  cache_age_seconds: number | null;
  fallback_reason: string | null;
  predicted_iteration_seconds: number | null;
  predicted_iteration_scope?: string | null;
  predicted_throughput: number | null;
  peak_memory_bytes: number | null;
  stop_reason: string | null;
  probe_elapsed_seconds: number | null;
  probe_triton: TuningKernelConfig | null;
  run_triton: TuningKernelConfig | null;
  triton_config_matches_run: boolean | null;
  selected_measurement: TuningMeasurement | null;
  measurements: TuningMeasurementsSummary;
}

export interface TuningTritonFamilySummary {
  kernel: string | null;
  block_sizes: Record<string, number>;
  source: TuningSource;
  requested_mode: string | null;
  cache_key: string | null;
  cache_age_seconds: number | null;
  fallback_reason: string | null;
  selected_candidate: number | null;
  selected_step_seconds: number | null;
  predicted_step_seconds: number | null;
  predicted_iteration_seconds: number | null;
  predicted_throughput: number | null;
  measurements: TuningMeasurementsSummary;
}

export interface TuningTritonSummary {
  requested_modes: {
    triton_block_mode: string;
    intensity_triton_blocks: string;
  };
  triton_block_s: number;
  intensity_blocks: number[];
  fast_trig: boolean;
  families: Record<string, TuningTritonFamilySummary>;
}

export interface TuningProbeBudgets {
  particle_probe_seconds?: number | null;
  cuda_kernel_candidate_timeout_seconds?: number | null;
  cuda_kernel_family_probe_time_budget_seconds?: number | null;
  cuda_kernel_probe_warmup?: number | null;
  cuda_kernel_probe_repeats?: number | null;
}

export interface TuningResolution {
  requested_modes: TuningRequestedModes;
  cache_dir_present: boolean;
  cache_dir: string | null;
  tuning_performed: boolean;
  particle: TuningParticleSummary;
  triton: TuningTritonSummary;
  probe_budgets?: TuningProbeBudgets | null;
  warnings: string[];
}

export interface TuningEstimateRequest {
  draft: Draft | null;
  force_refresh: boolean;
}

export interface TuningEstimateResponse {
  resolution: TuningResolution;
  warnings: string[];
  settings_summary: Record<string, any>;
}

export interface Preset {
  id: string;
  name: string;
  description: string;
  source: 'builtin' | 'user';
  settings: Record<string, any>;
  launch: LaunchOptions;
  changed_count: number;
  changed_fields: string[];
  illustrative: boolean;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface SettingsDocument {
  id: string;
  name: string;
  source: 'builtin' | 'user';
  schema_version: number;
  settings: Record<string, any>;
  launch: LaunchOptions;
  legacy: boolean;
  saved_at?: string | null;
}

export interface SettingsImportResult {
  settings: Record<string, any>;
  launch: LaunchOptions;
  migrated_legacy: boolean;
  issues: Issue[];
  changed_fields: { path: string; label: string; current: any; imported: any }[];
}

export interface WorkspaceOverview {
  id: string;
  name: string;
  path: string;
  is_default: boolean;
  created_at: string;
  draft?: DraftEnvelope | null;
  uploads: FileRef[];
  run_count: number;
  active_run_id?: string | null;
}

export interface ArtifactDescriptor {
  key: string;
  label: string;
  filename: string;
  kind: string;
  size: number;
  iteration_index?: number | null;
  is_best: boolean;
}

export interface Marker {
  iteration_index: number;
  run_index: number;
  iteration: number;
  kinds: string[];
  labels: string[];
}

export interface RunError {
  code: string;
  message: string;
  phase: string;
  recovery: string[];
  raw?: string | null;
}

export interface RunProvenance {
  program?: string | null;
  structure_name?: string | null;
  structure?: Record<string, any> | null;
  slug?: string | null;
  source?: string | null;
  input_files: { role?: string; original_name?: string; snapshot_name?: string; sha256?: string; size?: number; file_id?: string; source?: string }[];
  request: Record<string, any>;
  settings: Record<string, any>;
  launch: Record<string, any>;
  metadata: Record<string, any>;
  warnings: string[];
  h_torsion_override: boolean;
  created_at?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface SeriesPoint {
  index: number;
  run_index: number;
  iteration: number;
  best_chisqd: number;
  mean_chisqd: number;
  best_chisqd_with_h?: number | null;
  profile_chisqd?: number | null;
  profile_ratio?: number | null;
  elapsed_seconds: number;
  iteration_seconds?: number | null;
  markers: string[];
  marker_labels: string[];
  best_so_far?: number | null;
  best_iteration_index?: number | null;
  cif_key?: string | null;
  series?: { swarm?: string | null; profile?: string | null };
}

export type RunStatus =
  | 'queued'
  | 'preparing'
  | 'learning_rate'
  | 'running'
  | 'finalising'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'interrupted';

export interface RunSnapshot {
  id: string;
  workspace_id: string;
  name: string;
  slug: string;
  status: RunStatus;
  phase: string;
  queue_position?: number | null;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  run_index: number;
  total_runs: number;
  iteration: number;
  total_iterations: number;
  best_chisqd?: number | null;
  best_chisqd_with_h?: number | null;
  profile_chisqd?: number | null;
  profile_ratio?: number | null;
  best_iteration_index?: number | null;
  elapsed_seconds: number;
  iteration_seconds?: number | null;
  eta_seconds?: number | null;
  progress_fraction?: number | null;
  metadata: Record<string, any>;
  warnings: string[];
  markers: Marker[];
  artifacts: ArtifactDescriptor[];
  error?: RunError | null;
  events_revision: number;
  cancel_requested: boolean;
  provenance: RunProvenance;
  series: SeriesPoint[];
  selected_lr?: number | null;
  local_progress?: LocalProgress | null;
  learning_rate?: LearningRateResult | null;
  settings_summary: Record<string, any>;
  input_hashes: Record<string, string>;
  program?: string | null;
  resolved_backend?: string | null;
  device?: string | null;
  seed?: number | null;
}

export interface SwarmPerSwarmStat {
  swarm: number;
  count: number;
  min: number;
  p25?: number;
  median: number;
  p75?: number;
  p90?: number;
  max: number;
  best_chisqd?: number;
  best_particle?: number;
}

export interface SwarmDensity {
  method: 'kde';
  space: 'log10';
  bandwidth: number | null;
  x: number[];
  per_swarm: number[][];
  totals: number[];
}

export interface SwarmSeries {
  iteration_index: number;
  n_swarms: number;
  swarm_size: number;
  total_particles: number;
  sampled: boolean;
  sampling?: string | null;
  per_swarm_sample?: number | null;
  best_particle: number;
  best_chisqd: number;
  percentiles: Record<string, number>;
  markers: string[];
  elapsed_seconds: number;
  iteration_seconds?: number | null;
  points: { particle: number; swarm: number; chisqd: number }[];
  per_swarm?: SwarmPerSwarmStat[] | null;
  density?: SwarmDensity | null;
  full_available?: boolean;
}

export interface SwarmFullSeries {
  iteration_index: number;
  total_particles: number;
  particles: [number, number, number][];
}

export interface ProfileSeries {
  iteration_index: number;
  program: string;
  x: number[];
  observed: number[];
  calculated: number[];
  residual: number[];
  downsampled: boolean;
  stride: number;
  x_label: string;
  stats: {
    chisqd_int?: number | null;
    profile_chisqd?: number | null;
    pawley_chisqd?: number | null;
    ratio?: number | null;
  };
}

export interface CompareResponse {
  runs: RunSnapshot[];
  metrics: Record<string, any>[];
  settings_diff: { path: string; section: string; label: string; values: any[]; default: any }[];
  compatible_inputs: boolean;
  notice?: string | null;
}

export interface StructureResponse {
  run_id: string;
  index: number;
  best_iteration_index?: number | null;
  filename: string;
  is_best: boolean;
  hide_hydrogens: boolean;
  cif: string;
}

export interface ApiErrorPayload {
  message: string;
  issues?: Issue[];
  current?: DraftEnvelope;
  code?: string;
}
