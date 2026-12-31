import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api, triggerDownload } from '../api';
import { formatSpaceGroupSetting } from '../utils';
import { useApp } from '../state';
import { Link, useRoute } from '../router';
import {
  Badge,
  Banner,
  Button,
  Card,
  Drawer,
  EmptyState,
  IconButton,
  IssueList,
  SelectInput,
  Skeleton,
  StatTile,
  StatusPill,
  Tabs,
  Toggle,
} from '../components/ui';
import { Icon } from '../components/Icon';
import {
  alignProfileSeries,
  LearningRateChart,
  LineChart,
  ProfileChart,
  SwarmPlot,
  summariseSwarms,
} from '../components/Charts';
import { StructureViewer, type ViewerStyle } from '../components/StructureViewer';
import { IterationsTable } from '../components/IterationsTable';
import type { ProfileSeries, RunSnapshot, StructureResponse, SwarmSeries } from '../types';
import {
  formatBytes,
  formatChi,
  formatCompact,
  formatDateTime,
  formatDuration,
  formatNumber,
  formatValue,
  getPath,
  isActiveStatus,
  markerLabel,
} from '../utils';

type ResultTab = 'structure' | 'convergence' | 'swarms' | 'profile' | 'iterations' | 'files';

const HIDE_H_PREFERENCE_KEY = 'gallop-results-hide-h';

function readHideHPreference(): boolean {
  try {
    const stored = localStorage.getItem(HIDE_H_PREFERENCE_KEY);
    return stored == null ? true : stored !== '0';
  } catch {
    return true;
  }
}

function downloadProfileCsv(data: ProfileSeries, filename: string): void {
  if (typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') return;
  const rows = ['two_theta_deg,observed,calculated,residual'];
  for (const point of alignProfileSeries(data)) {
    rows.push([point.x, point.observed, point.calculated, point.residual].join(','));
  }
  const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

const RESULT_TABS: { id: ResultTab; label: string; icon: any }[] = [
  { id: 'structure', label: 'Structure', icon: 'cube' },
  { id: 'convergence', label: 'Convergence', icon: 'chart' },
  { id: 'swarms', label: 'Swarms', icon: 'list' },
  { id: 'profile', label: 'Profile', icon: 'chart' },
  { id: 'iterations', label: 'Iterations', icon: 'list' },
  { id: 'files', label: 'Files', icon: 'download' },
];

export function ResultsScreen({ runId }: { runId: string }) {
  const { pushToast, applyDraft, setWorkspaceId, workspaceId, refreshActiveRun } = useApp();
  const { navigate, params } = useRoute();
  const [run, setRun] = useState<RunSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<ResultTab>(() => {
    const raw = params.get('tab') as ResultTab | null;
    return raw && RESULT_TABS.some((item) => item.id === raw) ? raw : 'structure';
  });
  const initialIteration = (() => {
    const raw = params.get('iteration');
    if (raw == null || raw.trim() === '') return null;
    const parsed = Number(raw);
    return Number.isInteger(parsed) && parsed >= 0 ? parsed : null;
  })();
  const [selectedIndex, setSelectedIndex] = useState<number | null>(initialIteration);
  const [followLatest, setFollowLatest] = useState(initialIteration == null);
  const [provenanceOpen, setProvenanceOpen] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const swarmCache = useRef(new Map<number, SwarmSeries>());
  const profileCache = useRef(new Map<number, ProfileSeries>());
  const structureCache = useRef(new Map<string, StructureResponse>());

  const loadRun = useCallback(async () => {
    try {
      const snapshot = await api.getRun(runId);
      setRun(snapshot);
      setError(null);
      return snapshot;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load this run.');
      return null;
    }
  }, [runId]);

  useEffect(() => {
    setRun(null);
    const rawIteration = params.get('iteration');
    const requested =
      rawIteration != null && rawIteration.trim() !== '' && Number.isInteger(Number(rawIteration)) && Number(rawIteration) >= 0
        ? Number(rawIteration)
        : null;
    setSelectedIndex(requested);
    setFollowLatest(requested == null);
    setError(null);
    swarmCache.current.clear();
    profileCache.current.clear();
    structureCache.current.clear();
    try {
      localStorage.setItem('gallop-last-run', runId);
    } catch {
      /* ignore */
    }
    void loadRun();
  }, [loadRun, runId]);

  // Poll only while the run is still active and the user is watching Results.
  useEffect(() => {
    if (!run || !isActiveStatus(run.status)) return;
    const timer = window.setInterval(() => void loadRun(), 2000);
    return () => window.clearInterval(timer);
  }, [run, loadRun]);

  useEffect(() => {
    if (!run || run.series.length === 0) return;
    const latestIndex = run.series[run.series.length - 1].index;
    if (isActiveStatus(run.status) && followLatest) {
      if (selectedIndex !== latestIndex) setSelectedIndex(latestIndex);
      return;
    }
    if (selectedIndex != null && run.series.some((point) => point.index === selectedIndex)) return;
    if (run.best_iteration_index != null && run.series.some((point) => point.index === run.best_iteration_index)) {
      setSelectedIndex(run.best_iteration_index);
    } else {
      setSelectedIndex(latestIndex);
    }
  }, [run, selectedIndex, followLatest]);

  const selectIndex = useCallback((index: number) => {
    setFollowLatest(false);
    setSelectedIndex(index);
  }, []);

  const changeTab = (next: ResultTab) => {
    setTab(next);
    try {
      const url = new URL(window.location.href);
      url.searchParams.set('tab', next);
      window.history.replaceState(null, '', url);
    } catch {
      /* ignore */
    }
  };

  const duplicateRun = async () => {
    if (!run) return;
    setBusyAction('duplicate');
    try {
      const result = await api.duplicateRun(run.id);
      if (result.workspace_id !== workspaceId) {
        setWorkspaceId(result.workspace_id);
        pushToast(`Duplicated into workspace ${result.workspace_id}.`, 'success');
      } else {
        await applyDraft(result.draft);
        pushToast('Duplicated run into a new editable draft run.', 'success');
      }
      navigate('/setup/settings');
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Could not duplicate the run.', 'error');
    } finally {
      setBusyAction(null);
    }
  };

  const rerun = async () => {
    if (!run) return;
    setBusyAction('rerun');
    try {
      const response = await api.rerun(run.id);
      pushToast(
        response.queued
          ? 'Queued a new run behind the active run from the stored snapshot.'
          : 'Started a new run from the stored snapshot.',
        'success',
      );
      await refreshActiveRun();
      navigate(`/runs/${response.run_id}`);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Could not rerun from snapshot.', 'error');
    } finally {
      setBusyAction(null);
    }
  };

  if (error && !run) {
    return (
      <div className="screen">
        <Banner severity="danger" title="Could not open results">
          {error}
        </Banner>
        <Button variant="secondary" icon="arrow-left" onClick={() => navigate('/runs')}>
          Back to runs
        </Button>
      </div>
    );
  }

  if (!run) {
    return (
      <div className="screen">
        <div className="stack-md">
          <Skeleton height={36} width="45%" />
          <div className="metrics-grid">
            {Array.from({ length: 4 }).map((_, index) => (
              <Skeleton key={index} height={86} />
            ))}
          </div>
          <Skeleton height={380} />
        </div>
      </div>
    );
  }

  const artifacts = run.artifacts ?? [];
  const bestCif = artifacts.find((item) => item.key === 'best_cif');
  const archive = artifacts.find((item) => item.key === 'archive');
  const manifest = artifacts.find((item) => item.key === 'manifest');
  const active = isActiveStatus(run.status);
  const hasResults = run.series.length > 0;
  const profileAvailable = run.program === 'DASH' || run.program === 'GSAS-II';
  const profileChiAvailable = run.program === 'DASH';
  const settings = run.provenance?.settings ?? {};
  const bestIterationEntry =
    run.series.find((point) => point.index === run.best_iteration_index) ?? run.series[run.series.length - 1];

  return (
    <div className="screen results-screen">
      <nav className="breadcrumb-row breadcrumb-trail" aria-label="Breadcrumb">
        <Link to="/runs?tab=history" className="text-link">
          <Icon name="arrow-left" size={14} /> Runs
        </Link>
        <span className="breadcrumb-sep" aria-hidden="true">
          /
        </span>
        <Link to={`/runs/${run.id}`} className="text-link">
          {run.name}
        </Link>
        <span className="breadcrumb-sep" aria-hidden="true">
          /
        </span>
        <span className="breadcrumb-current" aria-current="page">
          Results
        </span>
      </nav>
      <header className="screen-head">
        <div>
          <div className="title-row">
            <h1>{run.name}</h1>
            <StatusPill status={run.status} />
            {run.provenance?.h_torsion_override && <Badge tone="warning">H override recorded</Badge>}
          </div>
          <p className="screen-sub">
            <span className="mono">{run.id}</span> · {run.program} program ·{' '}
            {run.finished_at ? 'finished' : 'created'} {formatDateTime(run.finished_at ?? run.created_at)} ·{' '}
            {run.series.length} iteration{run.series.length === 1 ? '' : 's'}
          </p>
        </div>
        <div className="head-actions wrap">
          {bestCif && (
            <Button
              variant="primary"
              icon="download"
              onClick={() => triggerDownload(api.artifactUrl(run.id, bestCif.key), bestCif.filename)}
            >
              Download best CIF
            </Button>
          )}
          {archive && (
            <Button
              variant="secondary"
              icon="download"
              onClick={() => triggerDownload(api.artifactUrl(run.id, archive.key), archive.filename)}
            >
              Download archive
            </Button>
          )}
          <Button variant="ghost" icon="copy" loading={busyAction === 'duplicate'} onClick={() => void duplicateRun()}>
            Duplicate run
          </Button>
          {!active && (
            <Button variant="ghost" icon="refresh" loading={busyAction === 'rerun'} onClick={() => void rerun()}>
              Rerun
            </Button>
          )}
          <Button variant="ghost" icon="compare" onClick={() => navigate(`/compare?ids=${run.id}`)}>
            Compare
          </Button>
          <Button variant="ghost" icon="shield" onClick={() => setProvenanceOpen(true)}>
            Provenance
          </Button>
        </div>
      </header>

      {active && (
        <Banner
          severity="info"
          title="This run is still in progress"
          action={
            <Button variant="secondary" icon="play" onClick={() => navigate(`/runs/${run.id}`)}>
              Open live monitor
            </Button>
          }
        >
          Partial results appear here as iterations complete. The live monitor shows phase, ETA, event markers and the
          streamed log.
        </Banner>
      )}
      {active && run.series.length > 0 && (
        <div className="results-live-row">
          <Toggle
            checked={followLatest}
            onChange={setFollowLatest}
            label="Follow latest iteration"
            description="Select the newest completed iteration automatically as the run progresses."
          />
          <span className="muted mono">latest #{run.series[run.series.length - 1].index + 1}</span>
        </div>
      )}
      {run.status === 'failed' && run.error && (
        <Banner
          severity="danger"
          title={`Run failed · ${run.error.message}`}
          action={
            <Button variant="secondary" icon="play" onClick={() => navigate(`/runs/${run.id}`)}>
              Open run error panel
            </Button>
          }
        >
          {run.series.length} completed iteration{run.series.length === 1 ? '' : 's'} and artifacts are preserved below.
          Raw detail: {run.error.raw ? run.error.raw.slice(0, 200) : 'see run monitor/log'}.
        </Banner>
      )}
      {run.status === 'cancelled' && (
        <Banner severity="info" title="Run cancelled">
          Completed iterations are preserved; structure, convergence and downloads reflect only completed work.
        </Banner>
      )}
      {run.status === 'interrupted' && (
        <Banner severity="warning" title="Run interrupted by server restart">
          Completed iterations are preserved. Use Duplicate run or Rerun to start again; compute cannot be resumed
          in-process.
        </Banner>
      )}
      {run.warnings.length > 0 && (
        <div className="stack-sm">
          {run.warnings.map((warning) => (
            <Banner key={warning} severity="warning" title="Run warning">
              {warning}
            </Banner>
          ))}
        </div>
      )}

      <div className="metrics-grid">
        <StatTile
          label="Best χ²"
          value={formatChi(run.best_chisqd)}
          sub={run.best_iteration_index != null ? `global iteration ${run.best_iteration_index + 1}` : 'no iterations yet'}
          tone="primary"
          help="Lowest χ² found across all completed iterations in this run."
        />
        <StatTile
          label="Best χ² with H"
          value={formatChi(run.best_chisqd_with_h)}
          sub={settings.structure?.ignore_H_atoms ? 'H included in reference stats' : 'H included in refinement'}
          help="Reference intensity χ² with all hydrogens included in the reference calculation."
        />
        <StatTile
          label="Profile χ²"
          value={run.profile_chisqd != null ? formatNumber(run.profile_chisqd, 2) : '—'}
          sub={
            run.profile_ratio != null
              ? `ratio to Pawley ≈ ${formatNumber(run.profile_ratio, 2)}`
              : run.program === 'DASH'
                ? 'profile optimisation off'
                : run.program === 'GSAS-II'
                  ? 'DASH only; static .gpx profile in Profile tab'
                  : 'DASH only'
          }
          tone={profileChiAvailable ? 'default' : 'warning'}
          help="DASH profile χ² of the best iteration. Profile χ² optimisation and ratio to Pawley are DASH-only; GSAS-II runs display a static profile extracted from the input .gpx in the Profile tab."
        />
        <StatTile
          label="Best iteration"
          value={run.best_iteration_index != null ? `#${run.best_iteration_index + 1}` : '—'}
          sub={
            bestIterationEntry
              ? `run ${bestIterationEntry.run_index} · interval ${bestIterationEntry.iteration}`
              : 'pending'
          }
        />
        <StatTile
          label="Elapsed"
          value={formatDuration(run.elapsed_seconds)}
          sub={`${run.series.length} completed iteration${run.series.length === 1 ? '' : 's'}`}
        />
        <StatTile
          label="Backend / device"
          value={<span className="mono stat-mono">{run.resolved_backend ?? '—'}</span>}
          sub={`${run.device ?? '—'} · seed ${run.seed ?? '—'}`}
          help="Resolved execution backend and device recorded by Runner metadata; seed -1 randomises."
        />
      </div>

      <Tabs
        ariaLabel="Results sections"
        value={tab}
        onChange={(id) => changeTab(id as ResultTab)}
        tabs={RESULT_TABS.map((item) => ({
          ...item,
          title:
            item.id === 'profile' && !profileAvailable
              ? `Profile views are available for DASH data and GSAS-II projects (this run used ${run.program}).`
              : undefined,
        }))}
      />

      {!hasResults && tab !== 'files' ? (
        <Card>
          <EmptyState
            icon="chart"
            title="Waiting for the first completed iteration"
            action={
              active ? (
                <Button variant="primary" icon="play" onClick={() => navigate(`/runs/${run.id}`)}>
                  Open live monitor
                </Button>
              ) : undefined
            }
          >
            Structure, convergence, swarm and profile views appear as soon as results are available.
          </EmptyState>
        </Card>
      ) : (
        <div role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`}>
          {tab === 'structure' && (
            <StructureTab
              run={run}
              selectedIndex={selectedIndex}
              onSelectIndex={selectIndex}
              structureCache={structureCache.current}
            />
          )}
          {tab === 'convergence' && (
            <ConvergenceTab
              run={run}
              active={active}
              selectedIndex={selectedIndex}
              onSelectIndex={selectIndex}
            />
          )}
          {tab === 'swarms' && (
            <SwarmsTab
              run={run}
              selectedIndex={selectedIndex}
              onSelectIndex={selectIndex}
              cache={swarmCache.current}
            />
          )}
          {tab === 'profile' && (
            <ProfileTab
              run={run}
              selectedIndex={selectedIndex}
              onSelectIndex={selectIndex}
              cache={profileCache.current}
            />
          )}
          {tab === 'iterations' && (
            <IterationsTab
              run={run}
              onViewStructure={(index) => {
                selectIndex(index);
                changeTab('structure');
              }}
            />
          )}
          {tab === 'files' && <FilesTab run={run} />}
        </div>
      )}

      <Drawer
        open={provenanceOpen}
        onClose={() => setProvenanceOpen(false)}
        title="Run provenance"
        subtitle={`Immutable snapshot for ${run.id}`}
        width={560}
        footer={
          <div className="row-gap-sm">
            {manifest && (
              <Button
                variant="secondary"
                icon="download"
                onClick={() => triggerDownload(api.artifactUrl(run.id, manifest.key), manifest.filename)}
              >
                Download manifest
              </Button>
            )}
            <Button variant="ghost" icon="terminal" onClick={() => navigate(`/runs/${run.id}`)}>
              Open run log
            </Button>
          </div>
        }
      >
        <ProvenanceContent run={run} />
      </Drawer>
    </div>
  );
}

function StructureTab({
  run,
  selectedIndex,
  onSelectIndex,
  structureCache,
}: {
  run: RunSnapshot;
  selectedIndex: number | null;
  onSelectIndex: (index: number) => void;
  structureCache: Map<string, StructureResponse>;
}) {
  const { theme, pushToast } = useApp();
  const [hideH, setHideH] = useState<boolean>(readHideHPreference);
  const [showCell, setShowCell] = useState(true);
  const [styleMode, setStyleMode] = useState<ViewerStyle>('sphere-stick');
  const [resetSignal, setResetSignal] = useState(0);
  const structureSummary = run.provenance?.structure ?? {};
  const structureSettings = run.provenance?.settings?.structure as Record<string, any> | undefined;
  const hydrogensRemoved = Boolean(
    structureSettings?.ignore_H_atoms ?? structureSummary?.effective_ignore_h_atoms ?? true,
  );
  const effectiveHideH = hydrogensRemoved || hideH;
  const structureCacheKey = (index: number) =>
    `${run.id}:${index}:${hydrogensRemoved ? 'noh' : 'all'}`;
  const initialStructure =
    selectedIndex != null ? structureCache.get(structureCacheKey(selectedIndex)) ?? null : null;
  const [structure, setStructure] = useState<StructureResponse | null>(initialStructure);
  const [loading, setLoading] = useState(Boolean(selectedIndex != null && !initialStructure));
  const [loadError, setLoadError] = useState<string | null>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const viewerStageRef = useRef<HTMLDivElement | null>(null);
  const bestIndex = run.best_iteration_index ?? null;
  const entry = run.series.find((point) => point.index === selectedIndex) ?? null;

  useEffect(() => {
    try {
      localStorage.setItem(HIDE_H_PREFERENCE_KEY, hideH ? '1' : '0');
    } catch {
      /* ignore storage failures */
    }
  }, [hideH]);

  useEffect(() => {
    const handleFullscreenChange = () => {
      setFullscreen(Boolean(document.fullscreenElement && document.fullscreenElement === viewerStageRef.current));
    };
    document.addEventListener('fullscreenchange', handleFullscreenChange);
    return () => document.removeEventListener('fullscreenchange', handleFullscreenChange);
  }, []);

  useEffect(() => {
    if (selectedIndex == null) return;
    const cacheKey = structureCacheKey(selectedIndex);
    const cached = structureCache.get(cacheKey);
    if (cached) {
      setStructure(cached);
      setLoading(false);
      setLoadError(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setLoadError(null);
    api
      .getStructure(run.id, selectedIndex, hydrogensRemoved)
      .then((response) => {
        structureCache.set(cacheKey, response);
        if (!cancelled) setStructure(response);
      })
      .catch((err) => {
        if (!cancelled) {
          setStructure(null);
          setLoadError(err instanceof Error ? err.message : 'Structure CIF is unavailable for this iteration.');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [run.id, selectedIndex, hydrogensRemoved, structureCache]);

  const toggleFullscreen = async () => {
    const node = viewerStageRef.current;
    if (!node) return;
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else if (typeof node.requestFullscreen === 'function') {
        await node.requestFullscreen();
      } else {
        pushToast('Fullscreen is not available in this browser.', 'warning');
      }
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Could not enter fullscreen.', 'error');
    }
  };

  const saveSnapshot = () => {
    const stage = viewerStageRef.current;
    const canvases = stage ? (Array.from(stage.querySelectorAll('canvas')) as HTMLCanvasElement[]) : [];
    const canvas = canvases
      .filter((item) => item.width > 0 && item.height > 0)
      .sort((a, b) => b.width * b.height - a.width * a.height)[0];
    if (!canvas) {
      pushToast('The structure canvas is not ready for a snapshot yet.', 'warning');
      return;
    }
    try {
      const dataUrl = canvas.toDataURL('image/png');
      if (!dataUrl || dataUrl === 'data:,') throw new Error('empty canvas');
      const link = document.createElement('a');
      link.href = dataUrl;
      link.download = `${run.slug || run.id}_iteration_${(selectedIndex ?? 0) + 1}${effectiveHideH ? '_noH' : ''}.png`;
      document.body.appendChild(link);
      link.click();
      link.remove();
    } catch {
      pushToast('Could not capture the 3D canvas. Use the CIF download for offline snapshots.', 'error');
    }
  };

  const viewerHeight = fullscreen
    ? Math.max(420, (typeof window !== 'undefined' ? window.innerHeight : 900) - 180)
    : 440;

  const artifact = (run.artifacts ?? []).find(
    (item) =>
      (item.key === 'best_cif' && selectedIndex === bestIndex) ||
      (item.key !== 'best_cif' && item.iteration_index === selectedIndex),
  );

  return (
    <div className="tab-layout">
      <Card
        title="Structure viewer"
        subtitle={
          selectedIndex != null
            ? `Global iteration ${selectedIndex + 1}${selectedIndex === bestIndex ? ' · best overall' : ''}`
            : 'Select an iteration'
        }
        actions={
          <div className="row-gap-sm">
            <SelectInput
              aria-label="Select iteration to view"
              value={String(selectedIndex ?? '')}
              onChange={(value) => onSelectIndex(Number(value))}
              options={run.series.map((point) => ({
                value: String(point.index),
                label: `Run ${point.run_index} · iter ${point.iteration} · χ² ${formatChi(point.best_chisqd)}${point.index === bestIndex ? ' · best' : ''}`,
              }))}
              style={{ minWidth: 240 }}
            />
          </div>
        }
      >
        <div
          className={`viewer-stage${fullscreen ? ' viewer-stage-fullscreen' : ''}`}
          ref={viewerStageRef}
        >
          <div className="viewer-toolbar">
            <div className="row-gap-sm wrap">
              <Toggle checked={showCell} onChange={setShowCell} label="Unit cell" />
              <SelectInput
                aria-label="Atom style"
                value={styleMode}
                onChange={(value) => setStyleMode(value as ViewerStyle)}
                options={[
                  { value: 'sphere-stick', label: 'Spheres + sticks' },
                  { value: 'stick', label: 'Sticks' },
                  { value: 'line', label: 'Lines' },
                ]}
                style={{ width: 170 }}
              />
              {loading && structure && (
                <span className="chart-updating" role="status">
                  Updating structure…
                </span>
              )}
            </div>
            <div className="row-gap-sm wrap">
              <Button size="sm" variant="secondary" icon="refresh" onClick={() => setResetSignal((n) => n + 1)}>
                Reset view
              </Button>
              <Button
                size="sm"
                variant="secondary"
                icon="maximize"
                aria-pressed={fullscreen}
                onClick={() => void toggleFullscreen()}
              >
                {fullscreen ? 'Exit fullscreen' : 'Fullscreen'}
              </Button>
              <Button
                size="sm"
                variant="secondary"
                icon="eye"
                disabled={!structure?.cif}
                onClick={saveSnapshot}
              >
                Snapshot PNG
              </Button>
              {artifact && (
                <Button
                  size="sm"
                  variant="secondary"
                  icon="download"
                  onClick={() => triggerDownload(api.artifactUrl(run.id, artifact.key), artifact.filename)}
                >
                  {selectedIndex === bestIndex ? 'Best CIF' : 'Iteration CIF'}
                </Button>
              )}
            </div>
          </div>
          <StructureViewer
            cif={structure?.cif ?? null}
            loading={loading && !structure}
            error={loadError}
            showCell={showCell}
            styleMode={styleMode}
            height={viewerHeight}
            theme={theme}
            resetSignal={resetSignal}
            viewKey={`${run.id}:structure`}
            ignoreHydrogens={hydrogensRemoved}
            hideHydrogens={effectiveHideH}
            onHideHydrogensChange={setHideH}
            ariaLabel={`3D structure for ${run.name}, iteration ${(selectedIndex ?? 0) + 1}`}
            emptyMessage="Iteration CIF is not available for this run state."
          />
          <p className="field-hint">
            {hydrogensRemoved
              ? 'Hydrogens are removed for this run, so they are hidden in the viewer.'
              : effectiveHideH
                ? 'Hydrogens are hidden for clarity. Use the viewer button to show them.'
                : 'All atoms including hydrogens are shown. Use the viewer button to hide them.'}{' '}
            Canvas is not keyboard-trapped; all controls are regular accessible buttons and toggles.
          </p>
        </div>
      </Card>

      <div className="stack-md">
        <Card title="Iteration & structure summary" subtitle="Accessible text alternative to the 3D canvas.">
          {entry ? (
            <dl className="review-dl">
              <div>
                <dt>Selected iteration</dt>
                <dd>
                  Global #{entry.index + 1} · run {entry.run_index} · iteration {entry.iteration}
                  {entry.index === bestIndex && <> <Badge tone="success">Best</Badge></>}
                </dd>
              </div>
              <div>
                <dt>Iteration best χ²</dt>
                <dd className="mono">{formatChi(entry.best_chisqd)}</dd>
              </div>
              <div>
                <dt>Best so far</dt>
                <dd className="mono">{formatChi(entry.best_so_far)}</dd>
              </div>
              <div>
                <dt>With H / profile</dt>
                <dd className="mono">
                  {formatChi(entry.best_chisqd_with_h)} · {entry.profile_chisqd != null ? formatNumber(entry.profile_chisqd, 2) : '—'}
                </dd>
              </div>
              {structureSummary && (
                <>
                  <div>
                    <dt>Space group</dt>
                    <dd>
                      {formatSpaceGroupSetting(structureSummary).symbol}{' '}
                      {formatSpaceGroupSetting(structureSummary).detail ? (
                        <span className="muted">{formatSpaceGroupSetting(structureSummary).detail}</span>
                      ) : null}
                    </dd>
                  </div>
                  {structureSummary.cell && (
                    <div>
                      <dt>Unit cell</dt>
                      <dd className="mono">
                        {formatNumber(structureSummary.cell.a, 3)}, {formatNumber(structureSummary.cell.b, 3)},{' '}
                        {formatNumber(structureSummary.cell.c, 3)} Å · {formatNumber(structureSummary.cell.alpha, 2)}°,{' '}
                        {formatNumber(structureSummary.cell.beta, 2)}°, {formatNumber(structureSummary.cell.gamma, 2)}°
                      </dd>
                    </div>
                  )}
                  <div>
                    <dt>Fragments / DoF</dt>
                    <dd>
                      {(structureSummary.fragments ?? []).length} fragment(s) · {structureSummary.total_dof ?? '—'} DoF
                    </dd>
                  </div>
                </>
              )}
              <div>
                <dt>Seed / backend</dt>
                <dd className="mono">
                  seed {run.seed ?? '—'} · {run.resolved_backend ?? '—'} on {run.device ?? '—'}
                </dd>
              </div>
              {structure?.filename && (
                <div>
                  <dt>CIF filename</dt>
                  <dd className="mono">{structure.filename}</dd>
                </div>
              )}
            </dl>
          ) : (
            <p className="muted">Select a completed iteration.</p>
          )}
        </Card>
        {!artifact && (
          <Banner severity="warning" title="No CIF artifact for this iteration">
            This run state did not retain a CIF for the selected iteration. Choose another iteration or check the Files
            tab.
          </Banner>
        )}
      </div>
    </div>
  );
}

function ConvergenceTab({
  run,
  active,
  selectedIndex,
  onSelectIndex,
}: {
  run: RunSnapshot;
  active: boolean;
  selectedIndex: number | null;
  onSelectIndex: (index: number) => void;
}) {
  const [logY, setLogY] = useState(false);
  const [xMode, setXMode] = useState<'iteration' | 'elapsed'>('iteration');
  const [showTable, setShowTable] = useState(false);
  const series = run.series;
  const seriesKey = series
    .map((point) => `${point.index}:${point.elapsed_seconds}:${point.best_chisqd}:${point.best_so_far ?? ''}`)
    .join('|');
  const markersKey = run.markers
    .map((marker) => `${marker.iteration_index}:${marker.kinds.join(',')}`)
    .join('|');
  const xFor = useCallback(
    (point: (typeof series)[number]) => (xMode === 'iteration' ? point.index + 1 : point.elapsed_seconds),
    [xMode],
  );
  const chartSeries = useMemo(
    () => [
      {
        name: 'Best χ² so far',
        color: 'var(--chart-observed)',
        points: series.map((point) => ({ x: xFor(point), y: Number(point.best_so_far ?? point.best_chisqd) })),
        area: true,
      },
      {
        name: 'Iteration best',
        color: 'var(--chart-calculated)',
        points: series.map((point) => ({ x: xFor(point), y: Number(point.best_chisqd) })),
        dashed: true,
      },
    ],
    // seriesKey captures the plotted values; poll snapshots replace the array identity.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [seriesKey, xFor],
  );
  const markers = useMemo(
    () =>
      run.markers.flatMap((marker) => {
        const point = series.find((item) => item.index === marker.iteration_index);
        if (!point) return [];
        return marker.kinds.map((kind) => ({
          x: xFor(point),
          label: markerLabel(kind),
          color: 'var(--chart-marker)',
          dashed: true,
        }));
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [markersKey, seriesKey, xFor],
  );
  const onSelectX = useCallback(
    (value: number) => {
      const point = series.find((item) => item.index + 1 === Math.round(value));
      if (point) onSelectIndex(point.index);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [seriesKey, onSelectIndex],
  );
  const selectedPoint = series.find((point) => point.index === selectedIndex);
  const settings = run.provenance?.settings ?? {};
  const findLr = Boolean(settings.optimiser?.find_lr);
  const convergenceCsv = (run.artifacts ?? []).find((item) => item.key === 'convergence_csv');
  const lrResult = run.learning_rate ?? null;
  const selectedLr = run.selected_lr ?? lrResult?.learning_rate ?? null;
  const hasSweep = Boolean(lrResult && lrResult.trial_values.length > 0 && lrResult.losses.length > 0);

  return (
    <div className="stack-md">
      <Card
        title="Convergence"
        subtitle="Best χ² over global iterations, with scheduled PSO event markers."
        actions={
          <div className="row-gap-sm wrap">
            <SelectInput
              aria-label="X axis"
              value={xMode}
              onChange={(value) => setXMode(value as 'iteration' | 'elapsed')}
              options={[
                { value: 'iteration', label: 'X: global iteration' },
                { value: 'elapsed', label: 'X: elapsed in run (s)' },
              ]}
              style={{ width: 190 }}
            />
            <Toggle checked={logY} onChange={setLogY} label="Log Y" />
            <Toggle checked={showTable} onChange={setShowTable} label="Show table" />
            {convergenceCsv && (
              <Button
                size="sm"
                variant="secondary"
                icon="download"
                onClick={() => triggerDownload(api.artifactUrl(run.id, convergenceCsv.key), convergenceCsv.filename)}
              >
                CSV
              </Button>
            )}
          </div>
        }
      >
        <LineChart
          series={chartSeries}
          markers={markers}
          height={320}
          xLabel={xMode === 'iteration' ? 'Global iteration' : 'Elapsed in GALLOP run (s)'}
          yLabel="χ²"
          logY={logY}
          selectedX={selectedPoint ? xFor(selectedPoint) : null}
          onSelectX={xMode === 'iteration' ? onSelectX : undefined}
          ariaLabel="Convergence chart of best chi-squared per iteration"
        />
        <p className="field-hint">
          Click a point (iteration x-axis) to select that iteration for Structure, Swarms and Profile views. Event
          markers: {run.markers.length > 0 ? `${run.markers.length} triggered` : 'none triggered yet'}.
        </p>
        {showTable && (
          <div className="table-scroll table-inline">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Global #</th>
                  <th>Run / iter</th>
                  <th className="numeric">Iteration best</th>
                  <th className="numeric">Best so far</th>
                  <th className="numeric">With H</th>
                  <th className="numeric">Profile χ²</th>
                  <th className="numeric">Iteration time (s)</th>
                  <th className="numeric">Elapsed (s)</th>
                  <th>Markers</th>
                </tr>
              </thead>
              <tbody>
                {series.map((point) => (
                  <tr key={point.index}>
                    <td className="mono">{point.index + 1}</td>
                    <td className="mono">
                      {point.run_index} / {point.iteration}
                    </td>
                    <td className="numeric mono">{formatChi(point.best_chisqd)}</td>
                    <td className="numeric mono">{formatChi(point.best_so_far)}</td>
                    <td className="numeric mono">{formatChi(point.best_chisqd_with_h)}</td>
                    <td className="numeric mono">{point.profile_chisqd != null ? formatNumber(point.profile_chisqd, 2) : '—'}</td>
                    <td className="numeric mono">
                      {point.iteration_seconds != null ? formatNumber(point.iteration_seconds, 2) : '—'}
                    </td>
                    <td className="numeric mono">{formatNumber(point.elapsed_seconds, 2)}</td>
                    <td>{point.markers.length ? point.markers.map(markerLabel).join(', ') : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Card title="Learning rate" subtitle="Search status, sweep curve and selected value recorded for this run.">
        <div className="lr-card">
          <div className="lr-summary">
            {findLr ? (
              <>
                <StatTile
                  label="Selected learning rate"
                  value={selectedLr != null ? formatNumber(selectedLr, 5) : '—'}
                  sub={selectedLr != null ? 'chosen by pre-run search' : 'search result not recorded'}
                  tone={selectedLr != null ? 'success' : 'default'}
                />
                <div className="lr-notes">
                  <p>
                    The selected rate was chosen by the pre-run sweep; the curve below plots raw loss and loss / min loss
                    for each trial learning rate.
                  </p>
                  <p className="field-hint">
                    Auto multiplication: {settings.optimiser?.find_lr_auto_mult ? 'on' : 'off'} · configured mult{' '}
                    {settings.optimiser?.mult ?? '—'} · schedule {settings.optimiser?.learning_rate_schedule ?? '—'} ·
                    cooldown {settings.optimiser?.n_cooldown ?? '—'}.
                  </p>
                </div>
              </>
            ) : (
              <>
                <StatTile
                  label="Manual learning rate"
                  value={formatNumber(settings.optimiser?.lr, 5)}
                  sub={`schedule ${settings.optimiser?.learning_rate_schedule ?? '—'} · cooldown ${settings.optimiser?.n_cooldown ?? '—'}`}
                />
                <div className="lr-notes">
                  <p>
                    Learning-rate search was off for this run. The configured manual learning rate was used for every
                    local-optimisation step.
                  </p>
                </div>
              </>
            )}
          </div>
          {hasSweep && lrResult ? (
            <LearningRateChart
              data={lrResult}
              selectedLr={selectedLr}
              height={260}
              ariaLabel="Learning-rate sweep: raw and normalised loss per trial learning rate"
            />
          ) : findLr ? (
            <p className="field-hint">
              {active
                ? 'Per-trial sweep samples will appear here once the learning-rate phase completes.'
                : 'No per-trial sweep samples were recorded for this run; only the selected rate is available.'}
            </p>
          ) : null}
        </div>
      </Card>
    </div>
  );
}

function IterationSelector({
  run,
  selectedIndex,
  onSelectIndex,
}: {
  run: RunSnapshot;
  selectedIndex: number | null;
  onSelectIndex: (index: number) => void;
}) {
  return (
    <SelectInput
      aria-label="Select iteration"
      value={String(selectedIndex ?? '')}
      onChange={(value) => onSelectIndex(Number(value))}
      options={run.series.map((point) => ({
        value: String(point.index),
        label: `Run ${point.run_index} · iter ${point.iteration} · χ² ${formatChi(point.best_chisqd)}${point.index === run.best_iteration_index ? ' · best' : ''}`,
      }))}
      style={{ minWidth: 240 }}
    />
  );
}

function SwarmsTab({
  run,
  selectedIndex,
  onSelectIndex,
  cache,
}: {
  run: RunSnapshot;
  selectedIndex: number | null;
  onSelectIndex: (index: number) => void;
  cache: Map<number, SwarmSeries>;
}) {
  const initialCached = selectedIndex != null ? cache.get(selectedIndex) ?? null : null;
  const [data, setData] = useState<SwarmSeries | null>(initialCached);
  const [dataIndex, setDataIndex] = useState<number | null>(initialCached ? selectedIndex : null);
  const [loading, setLoading] = useState(Boolean(selectedIndex != null && !initialCached));
  const [error, setError] = useState<string | null>(null);
  const [logScale, setLogScale] = useState(false);
  const [sortByBest, setSortByBest] = useState(true);
  const [view, setView] = useState<'strip' | 'density' | 'full'>('strip');
  const [fullData, setFullData] = useState<SwarmSeries | null>(null);
  const [fullLoading, setFullLoading] = useState(false);
  const [fullError, setFullError] = useState<string | null>(null);

  useEffect(() => {
    if (selectedIndex == null) return;
    const cached = cache.get(selectedIndex);
    if (cached) {
      setData(cached);
      setDataIndex(selectedIndex);
      setLoading(false);
      setError(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getSwarmSeries(run.id, selectedIndex)
      .then((series) => {
        cache.set(selectedIndex, series);
        if (cancelled) return;
        setData(series);
        setDataIndex(selectedIndex);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Swarm data unavailable.');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [run.id, selectedIndex, cache]);

  useEffect(() => {
    setFullData(null);
    setFullError(null);
    if (view !== 'full') return;
    if (selectedIndex == null || !data) return;
    let cancelled = false;
    setFullLoading(true);
    api
      .getSwarmSeriesFull(run.id, selectedIndex)
      .then((full) => {
        if (cancelled) return;
        setFullData({
          ...data,
          sampled: false,
          total_particles: full.total_particles,
          points: full.particles.map(([particle, swarm, chisqd]) => ({ particle, swarm, chisqd })),
        });
      })
      .catch((err) => {
        if (!cancelled) setFullError(err instanceof Error ? err.message : 'Full swarm data unavailable.');
      })
      .finally(() => {
        if (!cancelled) setFullLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [view, selectedIndex, data, run.id]);

  const summary = useMemo(() => (data ? summariseSwarms(data) : []), [data]);
  const displayedIndex = dataIndex ?? selectedIndex;
  const updating = loading && data != null && dataIndex !== selectedIndex;
  const chartData = view === 'full' && fullData ? fullData : data;

  return (
    <Card
      title="Swarm distribution"
      subtitle="Particle χ² grouped by sub-swarm for the selected iteration. Global percentiles and best χ² always use the full particle swarm."
      actions={<IterationSelector run={run} selectedIndex={selectedIndex} onSelectIndex={onSelectIndex} />}
    >
      {!data && loading ? (
        <Skeleton height={320} />
      ) : !data ? (
        <EmptyState icon="list" title="Swarm series unavailable">
          {error ?? 'No swarm distribution was retained for this iteration. It may have been cancelled before the first completed iteration.'}
        </EmptyState>
      ) : (
        <>
          <div className="row-gap-sm wrap swarm-controls">
            <Button
              size="sm"
              variant="secondary"
              icon="download"
              onClick={() =>
                triggerDownload(
                  `/api/v1/runs/${encodeURIComponent(run.id)}/series/swarm?index=${displayedIndex ?? 0}`,
                  `swarm_iter_${(displayedIndex ?? 0) + 1}.json`,
                )
              }
            >
              Download series JSON
            </Button>
            <div className="chart-controls">
              <button
                type="button"
                className={`chart-toggle${view === 'strip' ? ' is-on' : ''}`}
                aria-pressed={view === 'strip'}
                onClick={() => setView('strip')}
              >
                Strip (sampled)
              </button>
              <button
                type="button"
                className={`chart-toggle${view === 'density' ? ' is-on' : ''}`}
                aria-pressed={view === 'density'}
                onClick={() => setView('density')}
              >
                Density
              </button>
              <button
                type="button"
                className={`chart-toggle${view === 'full' ? ' is-on' : ''}`}
                aria-pressed={view === 'full'}
                onClick={() => setView('full')}
                disabled={data.full_available === false}
              >
                All particles
              </button>
            </div>
            <Badge tone={chartData?.sampled ? 'warning' : 'neutral'}>
              {chartData?.sampled
                ? `Quantile sample: ${chartData.points.length.toLocaleString()} of ${chartData.total_particles.toLocaleString()} particles`
                : `All ${data.total_particles.toLocaleString()} particles shown`}
            </Badge>
            {updating && (
              <span className="chart-updating" role="status">
                Loading iteration #{selectedIndex != null ? selectedIndex + 1 : '…'}… currently showing #
                {(dataIndex ?? 0) + 1}
              </span>
            )}
          </div>
          {(error || fullError) && (
            <Banner severity="warning" title="Could not refresh swarm data">
              {error ?? fullError}
            </Banner>
          )}
          <div className="mini-stats">
            <StatTile label="Best particle χ²" value={formatChi(data.best_chisqd)} sub={`particle ${data.best_particle + 1}`} tone="primary" />
            <StatTile label="Median (p50)" value={formatChi(data.percentiles.p50)} sub={`p25 ${formatChi(data.percentiles.p25)}`} />
            <StatTile label="p90" value={formatChi(data.percentiles.p90)} sub={`max ${formatChi(data.percentiles.max)}`} />
            <StatTile label="Swarm layout" value={`${data.n_swarms} × ${data.swarm_size}`} sub="swarms × particles" />
          </div>
          {view === 'full' && fullLoading ? (
            <Skeleton height={320} />
          ) : (
            <SwarmPlot
              data={chartData ?? data}
              view={view === 'density' ? 'density' : 'strip'}
              logScale={logScale}
              onLogScaleChange={setLogScale}
              sortByBest={sortByBest}
              onSortByBestChange={setSortByBest}
              height={320}
              maxHeight={520}
              ariaLabel={`Swarm χ² distribution for iteration ${(displayedIndex ?? 0) + 1}`}
            />
          )}
          {view === 'density' && (
            <p className="field-hint">
              KDE density curves are computed from the full particle swarm on a log-spaced χ² grid, with one line per
              sub-swarm (aggregated to all swarms above 8). Toggle the χ² axis between log and linear and use box zoom
              or Ctrl+scroll to inspect the tails.
            </p>
          )}
          {view === 'full' && fullData && (
            <p className="field-hint">
              Showing all {fullData.total_particles.toLocaleString()} particles for this iteration. This view is fetched
              on demand and is heavier than the sampled strip.
            </p>
          )}
          {view === 'strip' && data.sampled && (
            <p className="field-hint">
              Quantile sample: {data.points.length.toLocaleString()} representative particles of {data.total_particles.toLocaleString()} across {data.n_swarms} swarms (chosen at evenly spaced quantile ranks, plus each swarm's best). Switch to Density or All particles for the full swarm.
            </p>
          )}
          <details className="chart-details">
            <summary>
              Per-swarm summary ({summary.length} swarm{summary.length === 1 ? '' : 's'})
            </summary>
            <div className="table-scroll table-inline">
              <table className="data-table chart-summary-table">
                <thead>
                  <tr>
                    <th>Swarm</th>
                    <th className="numeric">Particles</th>
                    <th className="numeric">Best χ²</th>
                    <th className="numeric">p25</th>
                    <th className="numeric">Median χ²</th>
                    <th className="numeric">p75</th>
                    <th className="numeric">p90</th>
                    <th className="numeric">Max χ²</th>
                  </tr>
                </thead>
                <tbody>
                  {summary.slice(0, 50).map((row) => (
                    <tr key={row.swarm}>
                      <td className="mono">S{row.swarm}</td>
                      <td className="numeric mono">{row.count.toLocaleString()}</td>
                      <td className="numeric mono">{row.count ? formatNumber(row.best, 2) : '—'}</td>
                      <td className="numeric mono">{row.count ? formatNumber(row.p25, 2) : '—'}</td>
                      <td className="numeric mono">{row.count ? formatNumber(row.median, 2) : '—'}</td>
                      <td className="numeric mono">{row.count ? formatNumber(row.p75, 2) : '—'}</td>
                      <td className="numeric mono">{row.count ? formatNumber(row.p90, 2) : '—'}</td>
                      <td className="numeric mono">{row.count ? formatNumber(row.max, 2) : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {summary.length > 50 && (
                <p className="field-hint">Showing the first 50 of {summary.length} swarms.</p>
              )}
              <p className="field-hint">
                Per-swarm statistics are computed from the full particle swarm; the strip view may show a sampled subset.
              </p>
            </div>
          </details>
        </>
      )}
    </Card>
  );
}

function ProfileTab({
  run,
  selectedIndex,
  onSelectIndex,
  cache,
}: {
  run: RunSnapshot;
  selectedIndex: number | null;
  onSelectIndex: (index: number) => void;
  cache: Map<number, ProfileSeries>;
}) {
  const profileProgram = run.program === 'DASH' || run.program === 'GSAS-II';
  const initialCached =
    profileProgram && selectedIndex != null ? cache.get(selectedIndex) ?? null : null;
  const [data, setData] = useState<ProfileSeries | null>(initialCached);
  const [dataIndex, setDataIndex] = useState<number | null>(initialCached ? selectedIndex : null);
  const [loading, setLoading] = useState(Boolean(profileProgram && selectedIndex != null && !initialCached));
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!profileProgram || selectedIndex == null) return;
    const cached = cache.get(selectedIndex);
    if (cached) {
      setData(cached);
      setDataIndex(selectedIndex);
      setLoading(false);
      setError(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getProfileSeries(run.id, selectedIndex)
      .then((series) => {
        cache.set(selectedIndex, series);
        if (cancelled) return;
        setData(series);
        setDataIndex(selectedIndex);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Profile data unavailable.');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [run.id, profileProgram, selectedIndex, cache]);

  if (!profileProgram) {
    return (
      <Card title="Profile">
        <EmptyState icon="chart" title="Profile plots are unavailable for this program">
          This run used {run.program}. Observed/calculated profile plots are available for DASH data and GSAS-II
          projects; intensity-based χ² results remain in Convergence and Iterations.
        </EmptyState>
      </Card>
    );
  }

  const displayedIndex = dataIndex ?? selectedIndex;
  const updating = loading && data != null && dataIndex !== selectedIndex;

  return (
    <Card
      title={run.program === 'GSAS-II' ? 'Profile' : 'Profile χ²'}
      subtitle={
        run.program === 'GSAS-II'
          ? 'Observed vs calculated profile stored in the input GSAS-II project (.gpx), with normalised residual (ΔI/σ).'
          : 'Observed vs calculated DASH profile with normalised residual (ΔI/σ).'
      }
      actions={
        <div className="row-gap-sm wrap">
          <IterationSelector run={run} selectedIndex={selectedIndex} onSelectIndex={onSelectIndex} />
          {data && (
            <>
              <Button
                size="sm"
                variant="secondary"
                icon="download"
                onClick={() => downloadProfileCsv(data, `profile_iter_${(displayedIndex ?? 0) + 1}.csv`)}
              >
                Download CSV
              </Button>
              <Button
                size="sm"
                variant="secondary"
                icon="download"
                onClick={() =>
                  triggerDownload(
                    `/api/v1/runs/${encodeURIComponent(run.id)}/series/profile?index=${displayedIndex ?? 0}`,
                    `profile_iter_${(displayedIndex ?? 0) + 1}.json`,
                  )
                }
              >
                Download series JSON
              </Button>
            </>
          )}
        </div>
      }
    >
      {!data && loading ? (
        <Skeleton height={380} />
      ) : !data ? (
        <EmptyState icon="chart" title="Profile data unavailable for this iteration">
          {error ??
            (run.program === 'GSAS-II'
              ? 'No profile could be extracted from the GSAS-II project file for this run.'
              : 'This run state did not retain profile series data. Profile plots are generated for completed DASH iterations.')}
        </EmptyState>
      ) : (
        <>
          {run.program === 'GSAS-II' && (
            <Banner severity="info" title="Profile extracted from the input .gpx">
              GSAS-II runs optimise integrated intensities, so this chart shows the observed and calculated profile stored
              in the project file rather than a per-iteration profile. It does not change when you select another
              iteration.
            </Banner>
          )}
          {updating && (
            <p className="chart-updating" role="status">
              Loading iteration #{selectedIndex != null ? selectedIndex + 1 : '…'}… currently showing #
              {(dataIndex ?? 0) + 1}
            </p>
          )}
          {error && (
            <Banner severity="warning" title="Could not refresh profile data">
              {error}
            </Banner>
          )}
          {run.program === 'GSAS-II' ? (
            <div className="mini-stats">
              <StatTile
                label="Profile source"
                value="GSAS-II .gpx"
                sub="static observed/calculated profile"
                help="Extracted from the input GSAS-II project file. GSAS-II runs optimise integrated intensities and do not compute profile χ² or a Pawley ratio."
              />
              <StatTile label="Points" value={data.x.length.toLocaleString()} sub="full profile plotted" />
              <StatTile
                label="2θ range"
                value={
                  data.x.length
                    ? `${formatNumber(data.x[0], 3)}–${formatNumber(data.x[data.x.length - 1], 3)}`
                    : '—'
                }
                unit="°"
              />
              <StatTile label="Residual" value="ΔI/σ" sub="normalised observed − calculated" />
            </div>
          ) : (
            <div className="mini-stats">
              <StatTile
                label="χ² intensity"
                value={formatChi(data.stats.chisqd_int)}
                sub="with H included in reference stats"
                help="Intensity χ² of the best particle with all hydrogens included in the reference calculation."
              />
              <StatTile
                label="χ² profile"
                value={data.stats.profile_chisqd != null ? formatNumber(data.stats.profile_chisqd, 2) : '—'}
                sub="rescaled observed vs calculated profile"
                help="Rescaled DASH profile χ² for the best particle."
              />
              <StatTile
                label="Ratio to Pawley"
                value={data.stats.ratio != null ? formatNumber(data.stats.ratio, 2) : '—'}
                sub={`Pawley χ² ${data.stats.pawley_chisqd != null ? formatNumber(data.stats.pawley_chisqd, 2) : '—'}`}
                help="χ² profile divided by the Pawley refinement χ² from the input .sdi."
              />
              <StatTile label="Points" value={data.x.length.toLocaleString()} sub="full profile plotted" />
            </div>
          )}
          <ProfileChart
            data={data}
            height={400}
            ariaLabel={`Observed and calculated profile with residual for iteration ${(displayedIndex ?? 0) + 1}`}
          />
        </>
      )}
    </Card>
  );
}

function IterationsTab({
  run,
  onViewStructure,
}: {
  run: RunSnapshot;
  onViewStructure: (index: number) => void;
}) {
  return <IterationsTable run={run} onViewStructure={onViewStructure} />;
}

function FilesTab({ run }: { run: RunSnapshot }) {
  const artifacts = run.artifacts ?? [];
  const archive = artifacts.find((item) => item.key === 'archive');
  return (
    <div className="stack-md">
      <Card
        title="Files & downloads"
        subtitle="Normal HTTP downloads served from the run folder — no base64 links or CWD files."
        actions={
          archive && (
            <Button
              variant="primary"
              icon="download"
              onClick={() => triggerDownload(api.artifactUrl(run.id, archive.key), archive.filename)}
            >
              Download all (ZIP)
            </Button>
          )
        }
      >
        {artifacts.length === 0 ? (
          <EmptyState icon="download" title="No artifacts yet">
            Artifacts are written after the first completed iteration and when the run reaches a terminal state.
          </EmptyState>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Artifact</th>
                  <th>Filename</th>
                  <th>Kind</th>
                  <th className="numeric">Size</th>
                  <th className="actions-col">Download</th>
                </tr>
              </thead>
              <tbody>
                {artifacts.map((artifact) => (
                  <tr key={artifact.key}>
                    <td>
                      {artifact.label}
                      {artifact.is_best && <Badge tone="success">Best</Badge>}
                    </td>
                    <td className="mono">{artifact.filename}</td>
                    <td>
                      <Badge tone="neutral">{artifact.kind}</Badge>
                    </td>
                    <td className="numeric mono">{formatBytes(artifact.size)}</td>
                    <td className="actions-col">
                      <Button
                        size="sm"
                        variant="secondary"
                        icon="download"
                        onClick={() => triggerDownload(api.artifactUrl(run.id, artifact.key), artifact.filename)}
                      >
                        Download
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="field-hint">
          The archive contains <code>cifs/</code> per-iteration CIFs, the best CIF, settings and request snapshots,
          manifest, log and series. Provenance records input hashes and resolved backend.
        </p>
      </Card>
    </div>
  );
}

function ProvenanceContent({ run }: { run: RunSnapshot }) {
  const provenance = run.provenance;
  return (
    <div className="stack-md">
      <div className="table-scroll">
        <table className="data-table">
          <tbody>
            <tr>
              <th>Run ID</th>
              <td className="mono">{run.id}</td>
            </tr>
            <tr>
              <th>Status</th>
              <td>
                <StatusPill status={run.status} />
              </td>
            </tr>
            <tr>
              <th>Created</th>
              <td>{formatDateTime(run.created_at)}</td>
            </tr>
            <tr>
              <th>Started</th>
              <td>{formatDateTime(run.started_at)}</td>
            </tr>
            <tr>
              <th>Finished</th>
              <td>{formatDateTime(run.finished_at)}</td>
            </tr>
            <tr>
              <th>Program / source</th>
              <td>
                {provenance.program ?? run.program} · {provenance.source ?? '—'}
              </td>
            </tr>
            <tr>
              <th>Backend</th>
              <td className="mono">
                requested {run.metadata?.requested_backend ?? '—'} → resolved {run.resolved_backend ?? '—'} on {run.device ?? '—'}
              </td>
            </tr>
            <tr>
              <th>Seed / selected lr</th>
              <td className="mono">
                {run.seed ?? '—'} · {run.selected_lr != null ? formatNumber(run.selected_lr, 6) : '—'}
              </td>
            </tr>
            {run.metadata?.torch_version && (
              <tr>
                <th>Versions</th>
                <td className="mono">
                  torch {run.metadata.torch_version} · triton {run.metadata.triton_version ?? '—'} · {run.metadata.cuda_arch ?? '—'}
                </td>
              </tr>
            )}
            <tr>
              <th>H-torsion override</th>
              <td>{provenance.h_torsion_override ? <Badge tone="warning">Recorded override</Badge> : 'None'}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <section>
        <h3 className="subhead">Snapshot inputs</h3>
        <ul className="review-file-list">
          {(provenance.input_files ?? []).map((file) => (
            <li key={`${file.snapshot_name}-${file.sha256}`}>
              <div>
                <span className="mono">{file.original_name}</span>
                <Badge tone="neutral">{file.role}</Badge>
              </div>
              <div className="review-file-meta">
                <span className="mono" title={file.sha256}>
                  sha256 {file.sha256}
                </span>
                <span>{formatBytes(file.size ?? null)}</span>
              </div>
            </li>
          ))}
        </ul>
      </section>

      {run.warnings.length > 0 && (
        <section>
          <h3 className="subhead">Warnings</h3>
          <IssueList
            issues={run.warnings.map((message) => ({
              severity: 'warning',
              code: 'run_warning',
              message,
            }))}
            compact
          />
        </section>
      )}

      {run.error && (
        <section>
          <h3 className="subhead">Error</h3>
          <Banner severity="danger" title={`${run.error.code} · ${run.error.phase}`}>
            <div>{run.error.message}</div>
            {run.error.raw && <pre className="raw-pre">{run.error.raw}</pre>}
          </Banner>
        </section>
      )}

      <section>
        <h3 className="subhead">Launch options</h3>
        <pre className="code-block">{JSON.stringify(provenance.launch ?? {}, null, 2)}</pre>
      </section>
      <section>
        <h3 className="subhead">Request snapshot</h3>
        <pre className="code-block">{JSON.stringify(provenance.request ?? {}, null, 2)}</pre>
      </section>
      <section>
        <h3 className="subhead">Effective settings snapshot</h3>
        <details>
          <summary>Show settings JSON</summary>
          <pre className="code-block">{JSON.stringify(provenance.settings ?? {}, null, 2)}</pre>
        </details>
      </section>
    </div>
  );
}
