import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { api, ApiError } from './api';
import type {
  Draft,
  DraftEnvelope,
  ExampleSummary,
  Issue,
  Preset,
  RunSnapshot,
  SettingsSchema,
  SystemInfo,
  TuningEstimateResponse,
  ValidationResult,
  WorkspaceOverview,
} from './types';
import { tuningDraftKey, type StoredTuningEstimate } from './tuning';
import { changedSettingsPaths, deepClone, valuesEqual } from './utils';

export interface ToastItem {
  id: number;
  message: string;
  tone: 'success' | 'error' | 'info' | 'warning';
  action?: { label: string; onClick: () => void };
  persistent?: boolean;
}

/**
 * True when the draft holds anything a user would lose by loading an example or resetting it:
 * files, an example/preset selection, acknowledgements, or settings/launch values that differ
 * from the packaged defaults.
 */
export function draftHasContent(draft: Draft | null, schema: SettingsSchema | null): boolean {
  if (!draft) return false;
  if (draft.files.length > 0) return true;
  if (draft.example_id) return true;
  if (draft.preset_id) return true;
  if (draft.acknowledgements.length > 0) return true;
  if (draft.h_torsion_choice) return true;
  if (!schema) return false;
  if (changedSettingsPaths(schema, draft.settings, schema.defaults).length > 0) return true;
  const launchDefaults = schema.launch_defaults as unknown as Record<string, any>;
  const launch = draft.launch as unknown as Record<string, any>;
  return Object.keys(launchDefaults).some((key) => !valuesEqual(launch[key], launchDefaults[key]));
}

interface AppStateValue {
  bootstrapping: boolean;
  bootstrapError: string | null;
  retryBootstrap: () => void;
  system: SystemInfo | null;
  schema: SettingsSchema | null;
  examples: ExampleSummary[];
  presets: Preset[];
  reloadPresets: () => Promise<void>;
  theme: 'light' | 'dark';
  toggleTheme: () => void;
  toasts: ToastItem[];
  pushToast: (message: string, tone?: ToastItem['tone'], options?: { action?: ToastItem['action']; persistent?: boolean }) => void;
  dismissToast: (id: number) => void;

  workspaces: WorkspaceOverview[];
  workspaceId: string | null;
  workspace: WorkspaceOverview | null;
  setWorkspaceId: (id: string) => void;
  reloadWorkspaces: () => Promise<void>;
  createWorkspace: (name: string) => Promise<WorkspaceOverview>;

  draft: Draft | null;
  version: number | null;
  validation: ValidationResult | null;
  validating: boolean;
  savingState: 'idle' | 'saving' | 'saved' | 'error';
  saveError: string | null;
  saveIssues: Issue[];
  conflict: DraftEnvelope | null;
  reloadWorkspace: () => Promise<void>;
  resolveConflictReload: () => void;
  resolveConflictKeepLocal: () => Promise<void>;
  updateDraft: (mutator: (draft: Draft) => void) => void;
  applyDraft: (envelope: DraftEnvelope, options?: { validate?: boolean }) => Promise<void>;
  loadExample: (exampleId: string) => Promise<void>;
  quickSolve: (exampleId?: string | null) => Promise<string>;
  resetDraft: () => Promise<boolean>;
  refreshValidation: () => Promise<void>;
  flushSave: () => Promise<void>;

  tuningEstimate: StoredTuningEstimate | null;
  tuningEstimateLoading: boolean;
  tuningEstimateError: string | null;
  tuningEstimateErrorStatus: number | null;
  tuningEstimateIssues: Issue[];
  estimateTuning: (forceRefresh?: boolean) => Promise<void>;
  cancelTuningEstimate: () => void;

  /** Active or queued run anywhere on the host (the compute worker queue is host-wide). */
  activeRun: RunSnapshot | null;
  refreshActiveRun: () => Promise<void>;
}

const AppStateContext = createContext<AppStateValue | null>(null);

function readTheme(): 'light' | 'dark' {
  const attr = document.documentElement.getAttribute('data-theme');
  return attr === 'dark' ? 'dark' : 'light';
}

export function AppStateProvider({ children }: { children: ReactNode }) {
  const [bootstrapping, setBootstrapping] = useState(true);
  const [bootstrapError, setBootstrapError] = useState<string | null>(null);
  const [bootstrapNonce, setBootstrapNonce] = useState(0);
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [schema, setSchema] = useState<SettingsSchema | null>(null);
  const [examples, setExamples] = useState<ExampleSummary[]>([]);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [workspaces, setWorkspaces] = useState<WorkspaceOverview[]>([]);
  const [workspaceId, setWorkspaceIdState] = useState<string | null>(null);
  const [workspace, setWorkspace] = useState<WorkspaceOverview | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [version, setVersion] = useState<number | null>(null);
  const [validation, setValidation] = useState<ValidationResult | null>(null);
  const [validating, setValidating] = useState(false);
  const [savingState, setSavingState] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle');
  const [saveError, setSaveError] = useState<string | null>(null);
  const [saveIssues, setSaveIssues] = useState<Issue[]>([]);
  const [conflict, setConflict] = useState<DraftEnvelope | null>(null);
  const [theme, setTheme] = useState<'light' | 'dark'>(readTheme);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [activeRun, setActiveRun] = useState<RunSnapshot | null>(null);
  const [tuningEstimate, setTuningEstimate] = useState<StoredTuningEstimate | null>(null);
  const [tuningEstimateLoading, setTuningEstimateLoading] = useState(false);
  const [tuningEstimateError, setTuningEstimateError] = useState<string | null>(null);
  const [tuningEstimateErrorStatus, setTuningEstimateErrorStatus] = useState<number | null>(null);
  const [tuningEstimateIssues, setTuningEstimateIssues] = useState<Issue[]>([]);

  const draftRef = useRef<Draft | null>(null);
  const versionRef = useRef<number | null>(null);
  const workspaceIdRef = useRef<string | null>(null);
  const saveTimer = useRef<number | null>(null);
  const validateTimer = useRef<number | null>(null);
  const toastCounter = useRef(1);
  const validationSeq = useRef(0);
  const validatedDraftRef = useRef<Draft | null>(null);
  const draftWorkspaceRef = useRef<string | null>(null);
  const workspaceLoadSeq = useRef(0);
  const workspaceSwitchSeq = useRef(0);
  const activeRunSeq = useRef(0);
  const tuningEstimateSeq = useRef(0);
  const tuningEstimateAbort = useRef<AbortController | null>(null);
  const tuningEstimateInFlight = useRef(false);

  const dismissToast = useCallback((id: number) => {
    setToasts((current) => current.filter((item) => item.id !== id));
  }, []);

  const pushToast = useCallback<AppStateValue['pushToast']>(
    (message, tone = 'info', options) => {
      const id = toastCounter.current;
      toastCounter.current += 1;
      setToasts((current) => [...current.slice(-2), { id, message, tone, ...options }]);
      if (!options?.persistent) {
        window.setTimeout(() => {
          setToasts((current) => current.filter((item) => item.id !== id));
        }, tone === 'error' ? 9000 : 6000);
      }
    },
    [],
  );

  /**
   * Stop waiting for the in-flight estimate request and discard its response.
   *
   * This aborts only the browser request: a server-side probe already in flight may
   * finish and fill the tuning cache, and a later estimate may wait behind it.
   */
  const cancelTuningEstimate = useCallback(() => {
    tuningEstimateSeq.current += 1;
    if (tuningEstimateAbort.current) {
      tuningEstimateAbort.current.abort();
      tuningEstimateAbort.current = null;
    }
    tuningEstimateInFlight.current = false;
    setTuningEstimateLoading(false);
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme((current) => {
      const next = current === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try {
        localStorage.setItem('gallop-theme', next);
      } catch {
        /* ignore storage failures */
      }
      return next;
    });
  }, []);

  const setDraftBoth = useCallback((next: Draft | null) => {
    draftRef.current = next;
    setDraft(next);
  }, []);

  const setVersionBoth = useCallback((next: number | null) => {
    versionRef.current = next;
    setVersion(next);
  }, []);

  const applyValidation = useCallback((result: ValidationResult) => {
    setValidation(result);
  }, []);

  const invalidateValidation = useCallback(() => {
    validationSeq.current += 1;
    validatedDraftRef.current = null;
    setValidating(false);
  }, []);

  const validateDraft = useCallback(
    async (ws: string, current: Draft) => {
      const seq = validationSeq.current + 1;
      validationSeq.current = seq;
      setValidating(true);
      try {
        const result = await api.validate(ws, current);
        if (validationSeq.current === seq && workspaceIdRef.current === ws) {
          validatedDraftRef.current = current;
          applyValidation(result);
        }
      } catch (error) {
        if (validationSeq.current === seq && workspaceIdRef.current === ws) {
          const message = error instanceof Error ? error.message : 'Validation failed';
          applyValidation({
            ready: false,
            issues: [
              {
                path: 'files',
                severity: 'error',
                code: 'validation_request_failed',
                message,
                action: 'Check that the local server is running, then retry.',
              },
            ],
            structure: null,
            derived_name: current.launch.structure_name || '',
            slug: '',
            backend_preview: null,
            planned: {},
            changed_fields: [],
          });
        }
      } finally {
        if (validationSeq.current === seq) setValidating(false);
      }
    },
    [applyValidation],
  );

  const reloadWorkspaces = useCallback(async () => {
    const list = await api.listWorkspaces();
    setWorkspaces(list);
  }, []);

  const loadWorkspace = useCallback(
    async (id: string) => {
      const loadSeq = workspaceLoadSeq.current + 1;
      workspaceLoadSeq.current = loadSeq;
      if (saveTimer.current !== null) {
        window.clearTimeout(saveTimer.current);
        saveTimer.current = null;
      }
      if (validateTimer.current !== null) {
        window.clearTimeout(validateTimer.current);
        validateTimer.current = null;
      }
      invalidateValidation();
      cancelTuningEstimate();
      setTuningEstimate(null);
      setTuningEstimateError(null);
      setTuningEstimateErrorStatus(null);
      setTuningEstimateIssues([]);
      setSavingState('idle');
      setSaveError(null);
      setSaveIssues([]);
      setConflict(null);
      if (draftWorkspaceRef.current !== id) {
        draftWorkspaceRef.current = null;
        setDraftBoth(null);
        setVersionBoth(null);
        setValidation(null);
        setWorkspace(null);
      }
      const [overview, envelope] = await Promise.all([api.getWorkspace(id), api.getDraft(id)]);
      if (workspaceLoadSeq.current !== loadSeq || workspaceIdRef.current !== id) return;
      draftWorkspaceRef.current = id;
      setWorkspace(overview);
      setDraftBoth(envelope.draft);
      setVersionBoth(envelope.version);
      setSavingState('saved');
      await validateDraft(id, envelope.draft);
    },
    [cancelTuningEstimate, invalidateValidation, setDraftBoth, setVersionBoth, validateDraft],
  );

  // Bootstrap system/schema/examples/presets/workspaces.
  useEffect(() => {
    let cancelled = false;
    setBootstrapping(true);
    setBootstrapError(null);
    (async () => {
      try {
        const [systemData, schemaData, exampleData, presetData, workspaceList] = await Promise.all([
          api.getSystem(),
          api.getSettingsSchema(),
          api.getExamples(),
          api.listPresets(),
          api.listWorkspaces(),
        ]);
        if (cancelled) return;
        setSystem(systemData);
        setSchema(schemaData);
        setExamples(exampleData);
        setPresets(presetData);
        setWorkspaces(workspaceList);
        let stored: string | null = null;
        try {
          stored = localStorage.getItem('gallop-workspace');
        } catch {
          stored = null;
        }
        const chosen = workspaceList.find((item) => item.id === stored) ?? workspaceList[0];
        const id = chosen?.id ?? workspaceList[0]?.id ?? null;
        workspaceIdRef.current = id;
        setWorkspaceIdState(id);
        if (id) {
          await loadWorkspace(id);
        }
      } catch (error) {
        if (!cancelled) {
          setBootstrapError(error instanceof Error ? error.message : 'Could not initialise the app.');
        }
      } finally {
        if (!cancelled) setBootstrapping(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [bootstrapNonce, loadWorkspace]);

  const retryBootstrap = useCallback(() => setBootstrapNonce((n) => n + 1), []);

  const refreshActiveRun = useCallback(async () => {
    if (!workspaceIdRef.current) return;
    const seq = activeRunSeq.current + 1;
    activeRunSeq.current = seq;
    try {
      // The compute-worker queue is host-wide, so gating and queue wording use all
      // active/queued runs rather than only the selected workspace's runs.
      const runs = await api.listRuns({ status: 'active' });
      if (activeRunSeq.current !== seq) return;
      const running = runs.find((run) => run.status !== 'queued');
      setActiveRun(running ?? runs[0] ?? null);
    } catch {
      /* keep previous active pill on transient errors */
    }
  }, []);

  useEffect(() => {
    if (!workspaceId) return;
    let cancelled = false;
    refreshActiveRun();
    const timer = window.setInterval(() => {
      if (!cancelled) refreshActiveRun();
    }, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [workspaceId, refreshActiveRun]);

  useEffect(() => {
    document.title = activeRun
      ? `GALLOP — ${activeRun.status} ${Math.round((activeRun.progress_fraction ?? 0) * 100)}%`
      : 'GALLOP';
  }, [activeRun]);

  const flushSave = useCallback(async () => {
    if (saveTimer.current !== null) {
      window.clearTimeout(saveTimer.current);
      saveTimer.current = null;
    }
    const currentDraft = draftRef.current;
    const ws = workspaceIdRef.current;
    if (!currentDraft || !ws || draftWorkspaceRef.current !== ws) return;
    setSavingState('saving');
    try {
      const envelope = await api.putDraft(ws, currentDraft, versionRef.current);
      if (workspaceIdRef.current !== ws) return;
      setVersionBoth(envelope.version);
      setConflict(null);
      setSaveError(null);
      setSaveIssues([]);
      setSavingState('saved');
      if (draftRef.current === currentDraft && validatedDraftRef.current !== currentDraft) {
        await validateDraft(ws, currentDraft);
      }
    } catch (error) {
      if (workspaceIdRef.current !== ws) return;
      setSavingState('error');
      if (error instanceof ApiError && error.status === 409 && error.extra?.current) {
        setConflict(error.extra.current as DraftEnvelope);
      } else if (error instanceof ApiError) {
        setSaveError(error.message);
        setSaveIssues(error.issues);
      } else {
        setSaveError(error instanceof Error ? error.message : 'Could not save the draft run.');
      }
    }
  }, [setVersionBoth, validateDraft]);

  useEffect(() => {
    const onPageHide = () => {
      if (saveTimer.current !== null) {
        saveTimer.current = null;
        void flushSave();
      }
    };
    window.addEventListener('pagehide', onPageHide);
    return () => window.removeEventListener('pagehide', onPageHide);
  }, [flushSave]);

  const scheduleSave = useCallback(() => {
    if (saveTimer.current !== null) window.clearTimeout(saveTimer.current);
    saveTimer.current = window.setTimeout(() => {
      saveTimer.current = null;
      void flushSave();
    }, 450);
  }, [flushSave]);

  const scheduleValidation = useCallback(
    (ws: string, current: Draft) => {
      if (validateTimer.current !== null) window.clearTimeout(validateTimer.current);
      validateTimer.current = window.setTimeout(() => {
        validateTimer.current = null;
        if (workspaceIdRef.current === ws && draftRef.current === current) {
          void validateDraft(ws, current);
        }
      }, 300);
    },
    [validateDraft],
  );

  const updateDraft = useCallback(
    (mutator: (draft: Draft) => void) => {
      const current = draftRef.current;
      if (!current) return;
      if (draftWorkspaceRef.current !== workspaceIdRef.current) return;
      const next = deepClone(current);
      mutator(next);
      if (tuningEstimateInFlight.current && tuningDraftKey(current) !== tuningDraftKey(next)) {
        cancelTuningEstimate();
      }
      draftRef.current = next;
      setDraft(next);
      invalidateValidation();
      setSavingState('saving');
      scheduleSave();
      const ws = workspaceIdRef.current;
      if (ws) scheduleValidation(ws, next);
    },
    [cancelTuningEstimate, invalidateValidation, scheduleSave, scheduleValidation],
  );

  const applyDraft = useCallback(
    async (envelope: DraftEnvelope, options?: { validate?: boolean }) => {
      if (saveTimer.current !== null) {
        window.clearTimeout(saveTimer.current);
        saveTimer.current = null;
      }
      if (validateTimer.current !== null) {
        window.clearTimeout(validateTimer.current);
        validateTimer.current = null;
      }
      invalidateValidation();
      cancelTuningEstimate();
      setTuningEstimate(null);
      setTuningEstimateError(null);
      setTuningEstimateErrorStatus(null);
      setTuningEstimateIssues([]);
      setConflict(null);
      setSaveError(null);
      setSaveIssues([]);
      const ws = workspaceIdRef.current;
      draftWorkspaceRef.current = ws;
      setDraftBoth(envelope.draft);
      setVersionBoth(envelope.version);
      setSavingState('saved');
      if (ws && options?.validate !== false) {
        await validateDraft(ws, envelope.draft);
      }
    },
    [cancelTuningEstimate, invalidateValidation, setDraftBoth, setVersionBoth, validateDraft],
  );

  const loadExample = useCallback(
    async (exampleId: string) => {
      const ws = workspaceIdRef.current;
      if (!ws) return;
      if (saveTimer.current !== null) {
        window.clearTimeout(saveTimer.current);
        saveTimer.current = null;
      }
      if (validateTimer.current !== null) {
        window.clearTimeout(validateTimer.current);
        validateTimer.current = null;
      }
      const envelope = await api.loadExample(ws, exampleId);
      if (workspaceIdRef.current !== ws) return;
      await applyDraft(envelope);
      if (workspaceIdRef.current !== ws) return;
      const overview = await api.getWorkspace(ws);
      if (workspaceIdRef.current !== ws) return;
      setWorkspace(overview);
      const name = examples.find((item) => item.id === exampleId)?.name ?? 'Example';
      pushToast(`Loaded ${name} into the workspace draft run.`, 'success');
    },
    [applyDraft, examples, pushToast],
  );

  /**
   * Load (optionally) a packaged example, then launch the draft with the server-side defaults,
   * skipping the Review step. Returns the new run id so callers can navigate to the monitor.
   */
  const quickSolve = useCallback(
    async (exampleId?: string | null): Promise<string> => {
      const ws = workspaceIdRef.current;
      if (!ws) throw new Error('No workspace is selected.');
      let targetDraft = draftRef.current;
      if (exampleId) {
        const envelope = await api.loadExample(ws, exampleId);
        if (workspaceIdRef.current !== ws) throw new Error('Workspace changed before launch.');
        targetDraft = envelope.draft;
        await applyDraft(envelope, { validate: false });
        const overview = await api.getWorkspace(ws);
        if (workspaceIdRef.current !== ws) throw new Error('Workspace changed before launch.');
        setWorkspace(overview);
      }
      if (!targetDraft) throw new Error('There is no draft run to launch yet.');
      const result = await api.validate(ws, targetDraft);
      if (workspaceIdRef.current !== ws) throw new Error('Workspace changed before launch.');
      applyValidation(result);
      const blocking = result.issues.filter(
        (issue) => issue.severity === 'error' || issue.requires_ack,
      );
      if (!result.ready || blocking.length > 0) {
        throw new Error(
          'This draft run is not ready to launch — resolve the blocking issues in Setup first.',
        );
      }
      const response = await api.launchRun(ws, targetDraft);
      await refreshActiveRun();
      pushToast('Run launched with default settings.', 'success');
      return response.run_id;
    },
    [applyDraft, applyValidation, pushToast, refreshActiveRun],
  );

  const resetDraft = useCallback(async (): Promise<boolean> => {
    const ws = workspaceIdRef.current;
    if (!ws || !schema) return false;
    if (saveTimer.current !== null) {
      window.clearTimeout(saveTimer.current);
      saveTimer.current = null;
    }
    if (validateTimer.current !== null) {
      window.clearTimeout(validateTimer.current);
      validateTimer.current = null;
    }
    const fresh: Draft = {
      source: 'upload',
      example_id: null,
      program: 'DASH',
      files: [],
      settings: deepClone(schema.defaults),
      launch: deepClone(schema.launch_defaults),
      h_torsion_choice: null,
      acknowledgements: [],
      preset_id: null,
    };
    try {
      const envelope = await api.putDraft(ws, fresh, versionRef.current);
      if (workspaceIdRef.current !== ws) return false;
      await applyDraft(envelope);
      pushToast('Started a fresh draft run with library defaults.', 'info');
      return true;
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not reset the draft run.', 'error');
      return false;
    }
  }, [applyDraft, pushToast, schema]);

  const refreshValidation = useCallback(async () => {
    const ws = workspaceIdRef.current;
    const current = draftRef.current;
    if (ws && current) await validateDraft(ws, current);
  }, [validateDraft]);

  /**
   * Request a preflight tuning estimate for the current workspace draft.
   *
   * Only one probe request may be in flight at a time. Responses are ignored and
   * requests are aborted when the workspace changes or the draft is replaced
   * (`applyDraft`, reset, example load) or edited in a performance-relevant way,
   * and a structured 409 from the server active-run guard is surfaced cleanly.
   * The estimate call never mutates or saves the draft.
   */
  const estimateTuning = useCallback(
    async (forceRefresh = false): Promise<void> => {
      const ws = workspaceIdRef.current;
      const current = draftRef.current;
      if (!ws || !current) return;
      if (tuningEstimateInFlight.current) return;
      const seq = tuningEstimateSeq.current + 1;
      tuningEstimateSeq.current = seq;
      const controller = new AbortController();
      tuningEstimateAbort.current = controller;
      tuningEstimateInFlight.current = true;
      const draftKey = tuningDraftKey(current);
      setTuningEstimateLoading(true);
      setTuningEstimateError(null);
      setTuningEstimateErrorStatus(null);
      setTuningEstimateIssues([]);
      try {
        const response: TuningEstimateResponse = await api.estimateTuning(ws, current, forceRefresh, controller.signal);
        if (controller.signal.aborted || tuningEstimateSeq.current !== seq) return;
        if (workspaceIdRef.current !== ws) return;
        const latest = draftRef.current;
        if (!latest || tuningDraftKey(latest) !== draftKey) return;
        setTuningEstimate({ workspaceId: ws, draftKey, response });
      } catch (error) {
        if (controller.signal.aborted || tuningEstimateSeq.current !== seq) return;
        const aborted =
          (error instanceof Error && error.name === 'AbortError') ||
          (Boolean(error) && typeof error === 'object' && (error as { name?: string }).name === 'AbortError');
        if (aborted) return;
        if (workspaceIdRef.current !== ws) return;
        if (error instanceof ApiError) {
          const message =
            error.status === 409 && (!error.message || /^409\b/.test(error.message))
              ? 'Performance estimation is unavailable while a run is active or another estimate is already running.'
              : error.message;
          setTuningEstimateError(message);
          setTuningEstimateErrorStatus(error.status);
          setTuningEstimateIssues(error.issues ?? []);
          if (error.status === 409) void refreshActiveRun();
        } else {
          setTuningEstimateError(error instanceof Error ? error.message : 'Could not estimate tuning.');
          setTuningEstimateErrorStatus(0);
          setTuningEstimateIssues([]);
        }
      } finally {
        if (tuningEstimateSeq.current === seq) {
          tuningEstimateInFlight.current = false;
          if (tuningEstimateAbort.current === controller) tuningEstimateAbort.current = null;
          setTuningEstimateLoading(false);
        }
      }
    },
    [refreshActiveRun],
  );

  const setWorkspaceId = useCallback(
    (id: string) => {
      if (id === workspaceIdRef.current) {
        // Cancel any pending switch away from the current workspace.
        workspaceSwitchSeq.current += 1;
        return;
      }
      const switchSeq = workspaceSwitchSeq.current + 1;
      workspaceSwitchSeq.current = switchSeq;
      activeRunSeq.current += 1;
      setActiveRun(null);
      cancelTuningEstimate();
      setTuningEstimate(null);
      setTuningEstimateError(null);
      setTuningEstimateErrorStatus(null);
      setTuningEstimateIssues([]);
      void (async () => {
        try {
          await flushSave();
        } catch {
          /* flushSave handles its own errors */
        }
        if (workspaceSwitchSeq.current !== switchSeq) return;
        if (id === workspaceIdRef.current) return;
        if (saveTimer.current !== null) {
          window.clearTimeout(saveTimer.current);
          saveTimer.current = null;
        }
        if (validateTimer.current !== null) {
          window.clearTimeout(validateTimer.current);
          validateTimer.current = null;
        }
        workspaceIdRef.current = id;
        setWorkspaceIdState(id);
        try {
          localStorage.setItem('gallop-workspace', id);
        } catch {
          /* ignore */
        }
        void loadWorkspace(id).catch((error) => {
          pushToast(error instanceof Error ? error.message : 'Could not load workspace.', 'error');
        });
      })();
    },
    [cancelTuningEstimate, flushSave, loadWorkspace, pushToast],
  );

  const createWorkspace = useCallback(
    async (name: string) => {
      const switchSeq = workspaceSwitchSeq.current + 1;
      workspaceSwitchSeq.current = switchSeq;
      const created = await api.createWorkspace(name);
      if (workspaceSwitchSeq.current !== switchSeq) return created;
      activeRunSeq.current += 1;
      setActiveRun(null);
      try {
        await flushSave();
      } catch {
        /* flushSave handles its own errors */
      }
      if (saveTimer.current !== null) {
        window.clearTimeout(saveTimer.current);
        saveTimer.current = null;
      }
      if (validateTimer.current !== null) {
        window.clearTimeout(validateTimer.current);
        validateTimer.current = null;
      }
      await reloadWorkspaces();
      if (workspaceSwitchSeq.current !== switchSeq) return created;
      workspaceIdRef.current = created.id;
      setWorkspaceIdState(created.id);
      try {
        localStorage.setItem('gallop-workspace', created.id);
      } catch {
        /* ignore */
      }
      await loadWorkspace(created.id);
      pushToast(`Workspace “${created.name}” created.`, 'success');
      return created;
    },
    [flushSave, loadWorkspace, pushToast, reloadWorkspaces],
  );

  const reloadPresets = useCallback(async () => {
    const list = await api.listPresets();
    setPresets(list);
  }, []);

  const reloadWorkspace = useCallback(async () => {
    const ws = workspaceIdRef.current;
    if (!ws) return;
    await loadWorkspace(ws);
  }, [loadWorkspace]);

  const resolveConflictReload = useCallback(() => {
    const ws = workspaceIdRef.current;
    const current = conflict;
    setConflict(null);
    if (current) {
      invalidateValidation();
      cancelTuningEstimate();
      setTuningEstimate(null);
      setTuningEstimateError(null);
      setTuningEstimateErrorStatus(null);
      setTuningEstimateIssues([]);
      draftWorkspaceRef.current = ws;
      setDraftBoth(current.draft);
      setVersionBoth(current.version);
      setSavingState('saved');
      if (ws) void validateDraft(ws, current.draft);
    } else if (ws) {
      void loadWorkspace(ws);
    }
  }, [cancelTuningEstimate, conflict, invalidateValidation, loadWorkspace, setDraftBoth, setVersionBoth, validateDraft]);

  const resolveConflictKeepLocal = useCallback(async () => {
    setConflict(null);
    const ws = workspaceIdRef.current;
    const current = draftRef.current;
    if (!ws || !current || draftWorkspaceRef.current !== ws) return;
    try {
      const latest = await api.getDraft(ws);
      if (workspaceIdRef.current !== ws) return;
      const envelope = await api.putDraft(ws, current, latest.version);
      if (workspaceIdRef.current !== ws) return;
      setVersionBoth(envelope.version);
      setSavingState('saved');
      pushToast('Kept local changes and saved over the remote draft run.', 'success');
    } catch (error) {
      if (workspaceIdRef.current !== ws) return;
      pushToast(error instanceof Error ? error.message : 'Could not save local changes.', 'error');
    }
  }, [pushToast, setVersionBoth]);

  const value = useMemo<AppStateValue>(
    () => ({
      bootstrapping,
      bootstrapError,
      retryBootstrap,
      system,
      schema,
      examples,
      presets,
      reloadPresets,
      theme,
      toggleTheme,
      toasts,
      pushToast,
      dismissToast,
      workspaces,
      workspaceId,
      workspace,
      setWorkspaceId,
      reloadWorkspaces,
      createWorkspace,
      draft,
      version,
      validation,
      validating,
      savingState,
      saveError,
      saveIssues,
      conflict,
      reloadWorkspace,
      resolveConflictReload,
      resolveConflictKeepLocal,
      updateDraft,
      applyDraft,
      loadExample,
      quickSolve,
      resetDraft,
      refreshValidation,
      flushSave,
      tuningEstimate,
      tuningEstimateLoading,
      tuningEstimateError,
      tuningEstimateErrorStatus,
      tuningEstimateIssues,
      estimateTuning,
      cancelTuningEstimate,
      activeRun,
      refreshActiveRun,
    }),
    [
      bootstrapping,
      bootstrapError,
      retryBootstrap,
      system,
      schema,
      examples,
      presets,
      reloadPresets,
      theme,
      toggleTheme,
      toasts,
      pushToast,
      dismissToast,
      workspaces,
      workspaceId,
      workspace,
      setWorkspaceId,
      reloadWorkspaces,
      createWorkspace,
      draft,
      version,
      validation,
      validating,
      savingState,
      saveError,
      saveIssues,
      conflict,
      reloadWorkspace,
      resolveConflictReload,
      resolveConflictKeepLocal,
      updateDraft,
      applyDraft,
      loadExample,
      quickSolve,
      resetDraft,
      refreshValidation,
      flushSave,
      tuningEstimate,
      tuningEstimateLoading,
      tuningEstimateError,
      tuningEstimateErrorStatus,
      tuningEstimateIssues,
      estimateTuning,
      cancelTuningEstimate,
      activeRun,
      refreshActiveRun,
    ],
  );

  return <AppStateContext.Provider value={value}>{children}</AppStateContext.Provider>;
}

export function useApp(): AppStateValue {
  const value = useContext(AppStateContext);
  if (!value) throw new Error('useApp must be used inside AppStateProvider');
  return value;
}
