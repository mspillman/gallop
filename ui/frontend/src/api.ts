import type {
  CompareResponse,
  Draft,
  DraftEnvelope,
  ExampleSummary,
  Issue,
  Preset,
  ProfileSeries,
  RunSnapshot,
  SettingsDocument,
  SettingsImportResult,
  SettingsSchema,
  StructureResponse,
  SwarmSeries,
  SystemInfo,
  TuningEstimateRequest,
  TuningEstimateResponse,
  ValidationResult,
  WorkspaceOverview,
} from './types';

export class ApiError extends Error {
  status: number;
  issues: Issue[];
  extra: Record<string, any>;

  constructor(message: string, status: number, issues: Issue[] = [], extra: Record<string, any> = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.issues = issues;
    this.extra = extra;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

async function parseError(response: Response): Promise<ApiError> {
  let payload: unknown = {};
  try {
    payload = await response.json();
  } catch {
    payload = {};
  }
  const record = isRecord(payload) ? payload : {};
  const detail = record.detail;
  const detailRecord = isRecord(detail) ? detail : {};
  const message =
    (typeof record.message === 'string' && record.message) ||
    (typeof detail === 'string' && detail) ||
    (typeof detailRecord.message === 'string' && detailRecord.message) ||
    `${response.status} ${response.statusText}`;
  const issues: Issue[] = Array.isArray(record.issues)
    ? (record.issues as Issue[])
    : Array.isArray(detailRecord.issues)
      ? (detailRecord.issues as Issue[])
      : [];
  return new ApiError(message, response.status, issues, record);
}

async function request<T>(
  method: string,
  path: string,
  body?: unknown,
  options?: { signal?: AbortSignal },
): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body !== undefined) {
    init.headers = { 'Content-Type': 'application/json' };
    init.body = JSON.stringify(body);
  }
  if (options?.signal) init.signal = options.signal;
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (isRecord(error) && error.name === 'AbortError') throw error;
    if (error instanceof Error && error.name === 'AbortError') throw error;
    throw new ApiError(
      'Could not reach the local GALLOP server. Check that it is still running and try again.',
      0,
      [],
      { cause: String(error) },
    );
  }
  if (!response.ok) {
    throw await parseError(response);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export const api = {
  getSystem: () => request<SystemInfo>('GET', '/api/v1/system'),
  getSettingsSchema: () => request<SettingsSchema>('GET', '/api/v1/meta/settings'),
  getExamples: () =>
    request<{ examples: ExampleSummary[] }>('GET', '/api/v1/examples').then((r) => r.examples),

  listWorkspaces: () =>
    request<{ workspaces: WorkspaceOverview[] }>('GET', '/api/v1/workspaces').then((r) => r.workspaces),
  createWorkspace: (name: string) => request<WorkspaceOverview>('POST', '/api/v1/workspaces', { name }),
  getWorkspace: (id: string) => request<WorkspaceOverview>('GET', `/api/v1/workspaces/${encodeURIComponent(id)}`),
  deleteWorkspace: (id: string) =>
    request<{ deleted: boolean }>('DELETE', `/api/v1/workspaces/${encodeURIComponent(id)}`),

  getDraft: (workspaceId: string) =>
    request<DraftEnvelope>('GET', `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/draft`),
  putDraft: (workspaceId: string, draft: Draft, expectedVersion?: number | null) =>
    request<DraftEnvelope>('PUT', `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/draft`, {
      draft,
      expected_version: expectedVersion ?? null,
    }),
  validate: (workspaceId: string, draft?: Draft) =>
    request<ValidationResult>('POST', `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/validate`, draft ?? null),
  estimateTuning: (
    workspaceId: string,
    draft?: Draft | null,
    forceRefresh = false,
    signal?: AbortSignal,
  ) => {
    const payload: TuningEstimateRequest = {
      draft: draft ?? null,
      force_refresh: forceRefresh,
    };
    return request<TuningEstimateResponse>(
      'POST',
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/tuning/estimate`,
      payload,
      { signal },
    );
  },
  loadExample: (workspaceId: string, exampleId: string) =>
    request<DraftEnvelope>(
      'POST',
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/examples/${encodeURIComponent(exampleId)}`,
    ),
  uploadFile: async (
    workspaceId: string,
    program: string,
    file: File,
  ): Promise<{ file: Draft['files'][number]; warnings?: string[] }> => {
    const form = new FormData();
    form.append('file', file, file.name);
    form.append('program', program);
    let response: Response;
    try {
      response = await fetch(`/api/v1/workspaces/${encodeURIComponent(workspaceId)}/files`, {
        method: 'POST',
        body: form,
      });
    } catch {
      throw new ApiError('Upload failed: could not reach the local GALLOP server.', 0);
    }
    if (!response.ok) {
      throw await parseError(response);
    }
    return (await response.json()) as { file: Draft['files'][number]; warnings?: string[] };
  },
  deleteFile: (workspaceId: string, fileId: string) =>
    request<DraftEnvelope>(
      'DELETE',
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/files/${encodeURIComponent(fileId)}`,
    ),
  duplicateZmatrix: (workspaceId: string, fileId: string) =>
    request<DraftEnvelope>(
      'POST',
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/files/${encodeURIComponent(fileId)}/duplicate-zmatrix`,
    ),
  restoreZmatrix: (workspaceId: string, fileId: string) =>
    request<DraftEnvelope>(
      'POST',
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/files/${encodeURIComponent(fileId)}/restore-zmatrix`,
    ),
  breakRing: (
    workspaceId: string,
    fileId: string,
    payload: { atom1: number; atom2: number; add_restraint?: boolean },
  ) =>
    request<DraftEnvelope>(
      'POST',
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/files/${encodeURIComponent(fileId)}/break-ring`,
      payload,
    ),
  launchRun: (workspaceId: string, draft?: Draft) =>
    request<{ run_id: string; status: string; queued: boolean; position?: number | null }>(
      'POST',
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/runs`,
      { draft: draft ?? null },
    ),

  listPresets: () => request<{ presets: Preset[] }>('GET', '/api/v1/presets').then((r) => r.presets),
  createPreset: (payload: {
    name: string;
    description: string;
    settings: Record<string, any>;
    launch: Draft['launch'];
    overwrite: boolean;
  }) => request<Preset>('POST', '/api/v1/presets', payload),
  deletePreset: (id: string) => request<{ deleted: boolean }>('DELETE', `/api/v1/presets/${encodeURIComponent(id)}`),

  listSettingsDocuments: () =>
    request<{ documents: SettingsDocument[] }>('GET', '/api/v1/settings/documents').then((r) => r.documents),
  createSettingsDocument: (payload: {
    name: string;
    settings: Record<string, any>;
    launch: Draft['launch'];
    overwrite: boolean;
  }) => request<SettingsDocument>('POST', '/api/v1/settings/documents', payload),
  deleteSettingsDocument: (id: string) =>
    request<{ deleted: boolean }>('DELETE', `/api/v1/settings/documents/${encodeURIComponent(id)}`),
  importSettings: (document: Record<string, any>, current?: Draft) =>
    request<SettingsImportResult>('POST', '/api/v1/settings/import', { document, current: current ?? null }),

  listRuns: (params?: { workspace?: string; status?: string; search?: string }) => {
    const query = new URLSearchParams();
    if (params?.workspace) query.set('workspace', params.workspace);
    if (params?.status) query.set('status', params.status);
    if (params?.search) query.set('search', params.search);
    const suffix = query.toString() ? `?${query.toString()}` : '';
    return request<{ runs: RunSnapshot[] }>('GET', `/api/v1/runs${suffix}`).then((r) => r.runs);
  },
  getRun: (runId: string) => request<RunSnapshot>('GET', `/api/v1/runs/${encodeURIComponent(runId)}`),
  cancelRun: (runId: string) =>
    request<RunSnapshot>('POST', `/api/v1/runs/${encodeURIComponent(runId)}/cancel`),
  rerun: (runId: string) =>
    request<{ run_id: string; status: string; queued: boolean }>(
      'POST',
      `/api/v1/runs/${encodeURIComponent(runId)}/rerun`,
      {},
    ),
  duplicateRun: (runId: string) =>
    request<{ workspace_id: string; draft: DraftEnvelope }>(
      'POST',
      `/api/v1/runs/${encodeURIComponent(runId)}/duplicate`,
    ),
  deleteRun: (runId: string) =>
    request<{ deleted: boolean }>('DELETE', `/api/v1/runs/${encodeURIComponent(runId)}`),
  compareRuns: (runIds: string[]) =>
    request<CompareResponse>('POST', '/api/v1/runs/compare', { run_ids: runIds }),
  getSwarmSeries: (runId: string, index: number) =>
    request<SwarmSeries>(
      'GET',
      `/api/v1/runs/${encodeURIComponent(runId)}/series/swarm?index=${index}`,
    ),
  getSwarmSeriesFull: (runId: string, index: number) =>
    request<{ iteration_index: number; total_particles: number; particles: [number, number, number][] }>(
      'GET',
      `/api/v1/runs/${encodeURIComponent(runId)}/series/swarm?index=${index}&full=true`,
    ),
  getProfileSeries: (runId: string, index: number) =>
    request<ProfileSeries>(
      'GET',
      `/api/v1/runs/${encodeURIComponent(runId)}/series/profile?index=${index}`,
    ),
  getStructure: (runId: string, index?: number | null, hideH = true) => {
    const query = new URLSearchParams();
    if (index !== undefined && index !== null) query.set('index', String(index));
    query.set('hide_h', hideH ? 'true' : 'false');
    return request<StructureResponse>(
      'GET',
      `/api/v1/runs/${encodeURIComponent(runId)}/structure?${query.toString()}`,
    );
  },
  getLog: (runId: string) =>
    fetch(`/api/v1/runs/${encodeURIComponent(runId)}/log`).then(async (response) => {
      if (!response.ok) throw await parseError(response);
      return response.text();
    }),

  artifactUrl: (runId: string, key: string) =>
    `/api/v1/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(key)}`,
  eventsUrl: (runId: string, after = 0) =>
    `/api/v1/runs/${encodeURIComponent(runId)}/events?after=${after}`,
};

export function triggerDownload(url: string, filename?: string): void {
  const anchor = document.createElement('a');
  anchor.href = url;
  if (filename) anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

export function downloadJson(filename: string, payload: unknown): void {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  triggerDownload(url, filename);
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
