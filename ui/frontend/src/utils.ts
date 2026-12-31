import type { Draft, FileRef, Issue, LaunchOptions, Program, RunStatus, SettingsFieldMeta } from './types';

export type DetailLevel = 'standard' | 'advanced' | 'expert';

export const DETAIL_LEVELS: DetailLevel[] = ['standard', 'advanced', 'expert'];

/** Return the disclosure level of a schema field, defaulting to Standard. */
export function fieldLevel(meta: SettingsFieldMeta | null | undefined): DetailLevel {
  return meta?.level ?? 'standard';
}

/** Return a numeric rank for comparing detail levels. */
export function detailLevelRank(level: DetailLevel): number {
  return DETAIL_LEVELS.indexOf(level);
}

/** Read the persisted Setup detail level from localStorage when available. */
export function readStoredDetailLevel(): DetailLevel {
  try {
    const stored = localStorage.getItem('gallop-detail-level');
    if (stored === 'standard' || stored === 'advanced' || stored === 'expert') return stored;
  } catch {
    /* ignore storage failures */
  }
  return 'standard';
}

/** Return the friendly label for an enum option, preferring schema option_labels metadata. */
export function enumOptionLabel(
  meta: SettingsFieldMeta | null | undefined,
  option: string | null | undefined,
): string {
  const key = option == null ? 'null' : String(option);
  const labels = meta?.option_labels ?? null;
  if (labels && Object.prototype.hasOwnProperty.call(labels, key)) return labels[key];
  if (option == null) return 'Auto (inherit)';
  return String(option);
}

export function deepClone<T>(value: T): T {
  return structuredClone(value);
}

export function getPath(settings: Record<string, any>, path: string): any {
  const parts = path.split('.');
  let cursor: any = settings;
  for (const part of parts) {
    if (cursor == null || typeof cursor !== 'object') return undefined;
    cursor = cursor[part];
  }
  return cursor;
}

export function setPath(settings: Record<string, any>, path: string, value: any): Record<string, any> {
  const next = deepClone(settings);
  const parts = path.split('.');
  let cursor: any = next;
  for (let i = 0; i < parts.length - 1; i += 1) {
    const part = parts[i];
    if (cursor[part] == null || typeof cursor[part] !== 'object') cursor[part] = {};
    cursor = cursor[part];
  }
  cursor[parts[parts.length - 1]] = deepClone(value);
  return next;
}

export function valuesEqual(left: any, right: any): boolean {
  if (typeof left === 'boolean' || typeof right === 'boolean') return left === right;
  if (typeof left === 'number' && typeof right === 'number') return Math.abs(left - right) < 1e-9;
  if (Array.isArray(left) && Array.isArray(right)) {
    return left.length === right.length && left.every((item, i) => valuesEqual(item, right[i]));
  }
  if (left && right && typeof left === 'object' && typeof right === 'object') {
    const leftKeys = Object.keys(left);
    const rightKeys = Object.keys(right);
    return (
      leftKeys.length === rightKeys.length &&
      leftKeys.every((key) => valuesEqual(left[key], right[key]))
    );
  }
  return left === right;
}

export function clamp(value: number, meta?: Pick<SettingsFieldMeta, 'min' | 'max'> | null): number {
  let result = value;
  if (meta?.min != null && result < meta.min) result = meta.min;
  if (meta?.max != null && result > meta.max) result = meta.max;
  return result;
}

export function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value == null || Number.isNaN(value)) return '—';
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 0.001 || abs >= 1_000_000)) return value.toExponential(2);
  return value.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatChi(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) return '—';
  return value.toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
}

export function formatCompact(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) return '—';
  if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return String(Number(value.toFixed(4)));
}

export const DW_SIGMA_TO_BOOST_FACTOR = 8 * Math.PI ** 2;

/** Convert a per-axis Gaussian positional error in Å to an additive DW boost in Å². */
export function dwBoostFromSigma(sigma: number | null | undefined): number {
  const value = Number(sigma ?? 0);
  if (!Number.isFinite(value) || value <= 0) return 0;
  return DW_SIGMA_TO_BOOST_FACTOR * value * value;
}

/** Format a Gaussian positional error and its additive DW-boost equivalent. */
export function formatDwSigmaBoost(sigma: number | null | undefined): string {
  const value = Number.isFinite(Number(sigma)) ? Number(sigma) : 0;
  return `${value.toFixed(2)} Å ≈ ${dwBoostFromSigma(value).toFixed(1)} Å²`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || Number.isNaN(seconds)) return '—';
  if (seconds < 60) return `${seconds < 10 ? seconds.toFixed(1) : Math.round(seconds)}s`;
  const whole = Math.round(seconds);
  const minutes = Math.floor(whole / 60);
  const secs = whole % 60;
  if (minutes < 60) return `${minutes}m ${String(secs).padStart(2, '0')}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${String(minutes % 60).padStart(2, '0')}m`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function formatRelative(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const diff = Date.now() - date.getTime();
  if (diff < 60_000) return 'just now';
  if (diff < 3_600_000) return `${Math.floor(diff / 60_000)}m ago`;
  if (diff < 86_400_000) return `${Math.floor(diff / 3_600_000)}h ago`;
  return formatDateTime(iso);
}

export function formatValue(value: any): string {
  if (value == null) return 'null';
  if (typeof value === 'boolean') return value ? 'on' : 'off';
  if (typeof value === 'number') return Number.isInteger(value) ? String(value) : String(Number(value.toFixed(6)));
  if (Array.isArray(value)) return `[${value.map(formatValue).join(', ')}]`;
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

export const STATUS_META: Record<RunStatus, { label: string; tone: string }> = {
  queued: { label: 'Queued', tone: 'neutral' },
  preparing: { label: 'Preparing', tone: 'primary' },
  learning_rate: { label: 'Learning rate', tone: 'primary' },
  running: { label: 'Running', tone: 'primary' },
  finalising: { label: 'Finalising', tone: 'primary' },
  completed: { label: 'Completed', tone: 'success' },
  failed: { label: 'Failed', tone: 'danger' },
  cancelled: { label: 'Cancelled', tone: 'neutral' },
  interrupted: { label: 'Interrupted', tone: 'warning' },
};

export const ACTIVE_STATUSES: RunStatus[] = [
  'queued',
  'preparing',
  'learning_rate',
  'running',
  'finalising',
];

export function isActiveStatus(status: RunStatus | string): boolean {
  return (ACTIVE_STATUSES as string[]).includes(status);
}

export const TERMINAL_STATUSES: RunStatus[] = ['completed', 'failed', 'cancelled', 'interrupted'];

export function isTerminalStatus(status: RunStatus | string): boolean {
  return (TERMINAL_STATUSES as string[]).includes(status);
}

export function issueStep(issue: Issue): 'data' | 'structure' | 'settings' | 'review' {
  const path = issue.path || '';
  if (path.startsWith('files') || path === 'program' || issue.file_id) return 'data';
  if (path === 'ack.gsas_pickle') return 'data';
  if (
    path.startsWith('structure') ||
    path.startsWith('optimiser.restraints') ||
    path === 'optimiser.restraint_weight_type' ||
    path === 'launch.structure_name'
  ) {
    return 'structure';
  }
  if (path.startsWith('launch.')) return 'settings';
  if (path === 'review') return 'review';
  return 'settings';
}

export const FIELD_SECTION_STEP: Record<string, 'data' | 'structure' | 'settings'> = {
  run: 'settings',
  structure: 'structure',
  calculation: 'settings',
  optimiser: 'settings',
  pso: 'settings',
  backend: 'settings',
};

export function issueStepForField(issue: Issue): 'data' | 'structure' | 'settings' | 'review' {
  const path = issue.path || '';
  if (path === 'ack.gsas_pickle' || path.startsWith('files')) return 'data';
  const first = path.split('.')[0];
  if (path.startsWith('optimiser.restraints') || path === 'optimiser.restraint_weight_type') {
    return 'structure';
  }
  if (path.startsWith('optimiser.')) return 'settings';
  if (path === 'launch.structure_name') return 'structure';
  if (path.startsWith('launch.')) return 'settings';
  if (path === 'program') return 'data';
  if (first === 'structure') return 'structure';
  if (path === 'settings') return 'settings';
  return FIELD_SECTION_STEP[first] ?? issueStep(issue);
}

export function programRequiredFiles(program: Program): { required: string[]; optional: string[]; extensions: string[] } {
  switch (program) {
    case 'DASH':
      return {
        required: ['.sdi Pawley data', '.hcv, .pik, .tic and .dsl companion files', '.zmatrix fragment files'],
        optional: ['.dbf MDB torsion distributions'],
        extensions: ['.sdi', '.hcv', '.pik', '.tic', '.dsl', '.zmatrix', '.dbf'],
      };
    case 'GSAS-II':
      return {
        required: ['.gpx project file (Python pickle — trusted sources only)', '.zmatrix fragment files'],
        optional: ['.dbf MDB torsion distributions'],
        extensions: ['.gpx', '.zmatrix', '.dbf'],
      };
    case 'TOPAS':
      return {
        required: ['.out Pawley output (experimental)', '.zmatrix fragment files'],
        optional: ['.dbf MDB torsion distributions'],
        extensions: ['.out', '.zmatrix', '.dbf'],
      };
    case 'SHELX':
      return {
        required: ['.hkl HKLF 4 reflections', '.cif or .ins cell/space group (experimental)', '.zmatrix fragment files'],
        optional: ['.dbf MDB torsion distributions'],
        extensions: ['.hkl', '.ins', '.cif', '.zmatrix', '.dbf'],
      };
  }
}

export function programExtensions(program: Program): string[] {
  return programRequiredFiles(program).extensions;
}

export const ROLE_LABELS: Record<string, string> = {
  primary: 'Primary data',
  zmatrix: 'Z-matrix',
  hkl: 'HKL reflections',
  cell: 'Cell / space group',
  mdb: 'MDB distribution',
  settings: 'Settings JSON',
  supporting: 'DASH supporting data',
};

export function roleLabel(role: string): string {
  return ROLE_LABELS[role] ?? role;
}

export function changedSettingsPaths(
  schema: Record<string, any> | null,
  settings: Record<string, any>,
  defaults: Record<string, any>,
): string[] {
  if (!schema) return [];
  const result: string[] = [];
  const paths: string[] = schema.field_order ?? [];
  for (const path of paths) {
    if (!valuesEqual(getPath(settings, path), getPath(defaults, path))) result.push(path);
  }
  return result;
}

export function mergeSelectedPaths(
  current: Record<string, any>,
  imported: Record<string, any>,
  selectedPaths: string[],
): Record<string, any> {
  let next = deepClone(current);
  for (const path of selectedPaths) {
    next = setPath(next, path, getPath(imported, path));
  }
  return next;
}

export function draftSummary(draft: Draft | null): string {
  if (!draft) return 'No draft run';
  const name = draft.launch.structure_name || draft.files.find((f) => f.role === 'primary' || (draft.program === 'SHELX' && f.role === 'cell'))?.original_name.replace(/\.[^.]+$/, '') || 'Untitled';
  return name.replace(/_/g, ' ');
}

export function classNames(...values: (string | false | null | undefined)[]): string {
  return values.filter(Boolean).join(' ');
}

export function pluralize(count: number, singular: string, plural?: string): string {
  return `${count} ${count === 1 ? singular : plural ?? `${singular}s`}`;
}

export function truncateMiddle(value: string, max = 28): string {
  if (value.length <= max) return value;
  const head = Math.ceil((max - 1) / 2);
  const tail = Math.floor((max - 1) / 2);
  return `${value.slice(0, head)}…${value.slice(-tail)}`;
}

export function markerLabel(kind: string): string {
  switch (kind) {
    case 'global_update':
      return 'Global update';
    case 'torsion_shadowing_removed':
      return 'Torsion shadowing removed';
    case 'randomise_worst':
      return 'Randomise worst';
    default:
      return kind.replace(/_/g, ' ');
  }
}


export function formatSpaceGroupSetting(structure: {
  space_group_symbol?: string | null;
  space_group_number?: number | null;
  space_group_setting?: string | null;
  space_group_hermann_mauguin?: string | null;
} | null | undefined): { symbol: string; detail: string } {
  if (!structure) return { symbol: '—', detail: '' };
  const symbol = structure.space_group_hermann_mauguin || structure.space_group_symbol || '—';
  const parts: string[] = [];
  if (structure.space_group_number) parts.push(`No. ${structure.space_group_number}`);
  if (structure.space_group_setting) parts.push(`setting ${structure.space_group_setting}`);
  return { symbol, detail: parts.join(' · ') };
}

export const MAX_COMPARE_RUNS = 4;

export function isEditableTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== 'object') return false;
  const element = target as {
    tagName?: string;
    isContentEditable?: boolean;
    closest?: (selector: string) => Element | null;
  };
  const tag = element.tagName?.toUpperCase();
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (element.isContentEditable) return true;
  return typeof element.closest === 'function' && Boolean(element.closest('[contenteditable="true"]'));
}

export function hasOpenDialog(): boolean {
  return typeof document !== 'undefined' && Boolean(document.querySelector('[role="dialog"][aria-modal="true"]'));
}

export const GSAS_PICKLE_ACK_PREFIX = 'gsas_pickle';

export function isGsasGpxFile(file: FileRef): boolean {
  return file.kind === 'gsas_gpx_pickle';
}

export function gsasGpxFiles(files: FileRef[]): FileRef[] {
  return files.filter(isGsasGpxFile);
}

export function gsasPickleAckToken(sha256: string): string {
  return `${GSAS_PICKLE_ACK_PREFIX}:${sha256}`;
}

export function isGsasPickleAckToken(token: string): boolean {
  return token === GSAS_PICKLE_ACK_PREFIX || token.startsWith(`${GSAS_PICKLE_ACK_PREFIX}:`);
}

export function gsasPickleAckTokens(files: FileRef[]): string[] {
  return Array.from(new Set(gsasGpxFiles(files).map((file) => gsasPickleAckToken(file.sha256))));
}

export function isGsasPickleAcknowledged(acknowledgements: string[], files: FileRef[]): boolean {
  const tokens = gsasPickleAckTokens(files);
  return tokens.length > 0 && tokens.every((token) => acknowledgements.includes(token));
}

export function setGsasPickleAcknowledgement(
  acknowledgements: string[],
  files: FileRef[],
  checked: boolean,
): string[] {
  const retained = acknowledgements.filter((token) => !isGsasPickleAckToken(token));
  if (!checked) return retained;
  return Array.from(new Set([...retained, ...gsasPickleAckTokens(files)]));
}

export function pruneGsasPickleAcknowledgements(acknowledgements: string[], files: FileRef[]): string[] {
  const current = new Set(gsasPickleAckTokens(files));
  return acknowledgements.filter((token) => !isGsasPickleAckToken(token) || current.has(token));
}

export const LAUNCH_OPTION_KEYS: (keyof LaunchOptions)[] = [
  'structure_name',
  'profile',
  'step',
  'save_trajectories',
  'memory_opt',
];

export const LAUNCH_OPTION_LABELS: Record<string, string> = {
  structure_name: 'Structure name',
  profile: 'Profile χ² optimisation',
  step: 'Profile step size',
  save_trajectories: 'Save trajectory animation',
  memory_opt: 'Memory warm-up',
};

export const LAUNCH_OPTION_LEVELS: Record<string, DetailLevel> = {
  structure_name: 'standard',
  profile: 'standard',
  step: 'standard',
  save_trajectories: 'advanced',
  memory_opt: 'expert',
};

/** List launch option paths that differ from the library launch defaults. */
export function changedLaunchPaths(
  launch: Partial<LaunchOptions> | null | undefined,
  launchDefaults: Partial<LaunchOptions> | null | undefined,
): string[] {
  const defaults = launchDefaults ?? {};
  const current = launch ?? {};
  return LAUNCH_OPTION_KEYS.filter((key) => {
    const defaultValue = defaults[key];
    const currentValue = current[key];
    return !valuesEqual(currentValue ?? defaultValue, defaultValue);
  }).map((key) => `launch.${key}`);
}

/** List changed settings paths followed by changed launch-option paths. */
export function allChangedPaths(
  schema: Record<string, any> | null,
  settings: Record<string, any>,
  launch: Partial<LaunchOptions> | null | undefined,
  defaults: Record<string, any>,
  launchDefaults: Partial<LaunchOptions> | null | undefined,
): string[] {
  return [...changedSettingsPaths(schema, settings, defaults), ...changedLaunchPaths(launch, launchDefaults)];
}

export function launchOptionChanges(
  presetLaunch: Partial<LaunchOptions> | null | undefined,
  launchDefaults: Partial<LaunchOptions> | null | undefined,
): (keyof LaunchOptions)[] {
  const defaults = launchDefaults ?? {};
  return LAUNCH_OPTION_KEYS.filter((key) => {
    const presetValue = presetLaunch?.[key];
    if (key === 'structure_name' && !presetValue) return false;
    return !valuesEqual(presetValue, defaults[key]);
  });
}

export function mergeLaunchOptions<T extends LaunchOptions>(
  current: T,
  presetLaunch: Partial<LaunchOptions> | null | undefined,
  launchDefaults: Partial<LaunchOptions> | null | undefined,
): T {
  const next = deepClone(current) as Record<string, any>;
  for (const key of launchOptionChanges(presetLaunch, launchDefaults)) {
    next[key] = deepClone((presetLaunch as Record<string, any>)[key]);
  }
  return next as T;
}

/**
 * Apply conservative memory-load reductions to a duplicated draft after an OOM.
 *
 * Switches particle count to Manual so Auto cannot re-select an equal or larger
 * population, caps the new population at up to half of the previous effective
 * count where it can be reduced (a 1-particle population cannot be halved;
 * falling back to configured counts when no effective snapshot is given),
 * halves and caps reflections at 50% without raising lower valid values, lowers
 * the Auto memory and particle caps without raising existing lower limits, and
 * enables the memory-friendly warm-up. If the previous effective population is
 * supplied (from the run's resolved tuning), it wins over the draft's requested
 * fallback counts.
 */
export function applyOutOfMemoryReductions(
  draft: Draft,
  effective?: { nSwarms?: number | null; swarmSize?: number | null },
): void {
  const pso = (draft.settings.pso ??= {});
  const configuredSwarms = Math.max(1, Math.floor(Number(pso.n_swarms ?? 1)));
  const configuredSwarmSize = Math.max(1, Math.floor(Number(pso.swarm_size ?? 1)));
  const effectiveSwarms = Number(effective?.nSwarms);
  const effectiveSwarmSize = Number(effective?.swarmSize);
  const baseSwarms = Number.isFinite(effectiveSwarms) && effectiveSwarms > 0 ? Math.floor(effectiveSwarms) : configuredSwarms;
  const baseSwarmSize =
    Number.isFinite(effectiveSwarmSize) && effectiveSwarmSize > 0 ? Math.floor(effectiveSwarmSize) : configuredSwarmSize;
  const baseTotal = baseSwarms * baseSwarmSize;
  let nextSwarms = baseSwarms;
  let nextSwarmSize = baseSwarmSize;
  if (baseSwarms >= 2) {
    nextSwarms = Math.max(1, Math.floor(baseSwarms / 2));
  } else {
    nextSwarmSize = Math.max(1, Math.floor(baseSwarmSize / 2));
  }
  const nextTotal = nextSwarms * nextSwarmSize;
  const halvedTarget = Math.max(1, Math.floor(baseTotal / 2));
  pso.particle_count_mode = 'manual';
  pso.n_swarms = nextSwarms;
  pso.swarm_size = nextSwarmSize;
  const existingCap = Number(pso.auto_max_particles ?? 0);
  const cappedHalf = Number.isFinite(existingCap) && existingCap > 0 ? Math.min(Math.floor(existingCap), halvedTarget) : halvedTarget;
  pso.auto_max_particles = Math.max(1, Math.min(cappedHalf, nextTotal));
  const rawFraction = Number(pso.auto_memory_fraction ?? 0.8);
  const currentFraction = Number.isFinite(rawFraction) && rawFraction > 0 ? rawFraction : 0.8;
  const loweredFraction = Math.min(currentFraction, Math.max(0.01, currentFraction * 0.75));
  pso.auto_memory_fraction = Number(loweredFraction.toFixed(2));
  const calculation = (draft.settings.calculation ??= {});
  const rawReflections = Number(calculation.reflection_percentage ?? 100);
  const currentReflections = Number.isFinite(rawReflections) && rawReflections > 0 ? rawReflections : 100;
  calculation.reflection_percentage = Number(Math.max(0.1, Math.min(currentReflections * 0.5, 50)).toFixed(2));
  draft.launch.memory_opt = true;
}
