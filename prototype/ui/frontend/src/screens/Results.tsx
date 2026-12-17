import { useCallback, useEffect, useMemo, useState } from 'react';
import { api, triggerDownload } from '../api';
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
import { LineChart, ProfileChart, SwarmPlot } from '../components/Charts';
import { StructureViewer, type ViewerStyle } from '../components/StructureViewer';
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
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [provenanceOpen, setProvenanceOpen] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);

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
    setSelectedIndex(null);
    setError(null);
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
    if (!run) return;
    if (selectedIndex != null && run.series.some((point) => point.index === selectedIndex)) return;
    if (run.best_iteration_index != null && run.series.some((point) => point.index === run.best_iteration_index)) {
      setSelectedIndex(run.best_iteration_index);
    } else if (run.series.length > 0) {
      setSelectedIndex(run.series[run.series.length - 1].index);
    }
  }, [run, selectedIndex]);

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
        pushToast('Duplicated run into a new editable draft.', 'success');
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
      const response = await api.rerun(run.id, false);
      pushToast('Started a new run from the stored snapshot.', 'success');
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
  const profileAvailable = run.programme === 'DASH';
  const settings = run.provenance?.settings ?? {};
  const bestIterationEntry =
    run.series.find((point) => point.index === run.best_iteration_index) ?? run.series[run.series.length - 1];

  return (
    <div className="screen results-screen">
      <div className="breadcrumb-row">
        <Link to="/runs?tab=history" className="text-link">
          <Icon name="arrow-left" size={14} /> Runs
        </Link>
      </div>
      <header className="screen-head">
        <div>
          <div className="title-row">
            <h1>{run.name}</h1>
            <StatusPill status={run.status} />
            {run.provenance?.h_torsion_override && <Badge tone="warning">H override recorded</Badge>}
          </div>
          <p className="screen-sub">
            <span className="mono">{run.id}</span> · {run.programme} · {run.finished_at ? 'finished' : 'created'}{' '}
            {formatDateTime(run.finished_at ?? run.created_at)} · {run.series.length} iteration
            {run.series.length === 1 ? '' : 's'}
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
          help="Reference χ² with all hydrogens included, matching the existing app's profile statistics."
        />
        <StatTile
          label="Profile χ²"
          value={run.profile_chisqd != null ? formatNumber(run.profile_chisqd, 2) : '—'}
          sub={
            run.profile_ratio != null
              ? `ratio to Pawley ≈ ${formatNumber(run.profile_ratio, 2)}`
              : profileAvailable
                ? 'profile optimisation off'
                : 'DASH only'
          }
          tone={profileAvailable ? 'default' : 'warning'}
          help="DASH profile χ² of the best iteration. Ratio compares profile χ² to the Pawley refinement χ²."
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
          disabled: item.id === 'profile' && !profileAvailable ? false : false,
          title:
            item.id === 'profile' && !profileAvailable
              ? `Profile plots are available for DASH data only (this run used ${run.programme}).`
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
              onSelectIndex={setSelectedIndex}
            />
          )}
          {tab === 'convergence' && (
            <ConvergenceTab
              run={run}
              selectedIndex={selectedIndex}
              onSelectIndex={setSelectedIndex}
            />
          )}
          {tab === 'swarms' && <SwarmsTab run={run} selectedIndex={selectedIndex} onSelectIndex={setSelectedIndex} />}
          {tab === 'profile' && <ProfileTab run={run} selectedIndex={selectedIndex} />}
          {tab === 'iterations' && (
            <IterationsTab
              run={run}
              onViewStructure={(index) => {
                setSelectedIndex(index);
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
}: {
  run: RunSnapshot;
  selectedIndex: number | null;
  onSelectIndex: (index: number) => void;
}) {
  const { theme, pushToast } = useApp();
  const [hideH, setHideH] = useState(true);
  const [showCell, setShowCell] = useState(true);
  const [styleMode, setStyleMode] = useState<ViewerStyle>('sphere-stick');
  const [resetSignal, setResetSignal] = useState(0);
  const [structure, setStructure] = useState<StructureResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const bestIndex = run.best_iteration_index ?? null;
  const entry = run.series.find((point) => point.index === selectedIndex) ?? null;
  const structureSummary = run.provenance?.structure ?? {};

  useEffect(() => {
    if (selectedIndex == null) return;
    let cancelled = false;
    setLoading(true);
    setLoadError(null);
    api
      .getStructure(run.id, selectedIndex, hideH)
      .then((response) => {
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
  }, [run.id, selectedIndex, hideH]);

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
        <div className="viewer-toolbar">
          <div className="row-gap-sm wrap">
            <Toggle checked={hideH} onChange={setHideH} label="Hide hydrogens" />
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
          </div>
          <div className="row-gap-sm">
            <Button size="sm" variant="secondary" icon="refresh" onClick={() => setResetSignal((n) => n + 1)}>
              Reset view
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
          loading={loading}
          error={loadError}
          showCell={showCell}
          styleMode={styleMode}
          height={440}
          theme={theme}
          resetSignal={resetSignal}
          ariaLabel={`3D structure for ${run.name}, iteration ${(selectedIndex ?? 0) + 1}`}
          emptyMessage="Iteration CIF is not available for this run state."
        />
        <p className="field-hint">
          {hideH
            ? 'Hydrogens are hidden for clarity (matching the existing app default). Toggle Hide hydrogens to show them.'
            : 'All atoms including hydrogens are shown.'}{' '}
          Canvas is not keyboard-trapped; all controls are regular accessible buttons and toggles.
        </p>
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
                      {structureSummary.space_group_symbol ?? '—'}{' '}
                      {structureSummary.space_group_number ? <span className="muted">No. {structureSummary.space_group_number}</span> : null}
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
  selectedIndex,
  onSelectIndex,
}: {
  run: RunSnapshot;
  selectedIndex: number | null;
  onSelectIndex: (index: number) => void;
}) {
  const [logY, setLogY] = useState(false);
  const [xMode, setXMode] = useState<'iteration' | 'elapsed'>('iteration');
  const [showTable, setShowTable] = useState(false);
  const series = run.series;
  const xFor = (point: (typeof series)[number]) => (xMode === 'iteration' ? point.index + 1 : point.elapsed_seconds);
  const chartSeries = [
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
  ];
  const markers = run.markers.flatMap((marker) => {
    const point = series.find((item) => item.index === marker.iteration_index);
    if (!point) return [];
    return marker.kinds.map((kind) => ({
      x: xFor(point),
      label: markerLabel(kind),
      color: 'var(--chart-marker)',
      dashed: true,
    }));
  });
  const selectedPoint = series.find((point) => point.index === selectedIndex);
  const settings = run.provenance?.settings ?? {};
  const findLr = Boolean(settings.optimiser?.find_lr);
  const convergenceCsv = (run.artifacts ?? []).find((item) => item.key === 'convergence_csv');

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
          onSelectX={
            xMode === 'iteration'
              ? (value) => {
                  const point = series.find((item) => item.index + 1 === Math.round(value));
                  if (point) onSelectIndex(point.index);
                }
              : undefined
          }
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
                    <td className="numeric mono">{formatNumber(point.elapsed_seconds, 2)}</td>
                    <td>{point.markers.length ? point.markers.map(markerLabel).join(', ') : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Card title="Learning rate" subtitle="Search status and selected value recorded for this run.">
        <div className="lr-summary">
          {findLr ? (
            <>
              <StatTile
                label="Selected learning rate"
                value={run.selected_lr != null ? formatNumber(run.selected_lr, 5) : '—'}
                sub={run.selected_lr != null ? 'chosen by pre-run search' : 'search result not recorded'}
                tone={run.selected_lr != null ? 'success' : 'default'}
              />
              <div className="lr-notes">
                <p>
                  The prototype Executes the learning-rate search inside <code>Runner</code> as a real pre-run phase and
                  records the selected rate in provenance.
                </p>
                <Banner severity="info" title="Learning-rate sweep curve is deferred">
                  The current <code>Runner</code> does not expose per-trial sweep samples through the Reporter protocol,
                  so the diagnostic sweep plot (raw/normalised loss vs lr) is a documented placeholder rather than
                  fabricated data. Manual learning rate is available in Run settings.
                </Banner>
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
}: {
  run: RunSnapshot;
  selectedIndex: number | null;
  onSelectIndex: (index: number) => void;
}) {
  const [data, setData] = useState<SwarmSeries | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [logScale, setLogScale] = useState(false);
  const [showTable, setShowTable] = useState(false);

  useEffect(() => {
    if (selectedIndex == null) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setData(null);
    api
      .getSwarmSeries(run.id, selectedIndex)
      .then((series) => {
        if (!cancelled) setData(series);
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
  }, [run.id, selectedIndex]);

  return (
    <Card
      title="Swarm distribution"
      subtitle="Particle χ² grouped by sub-swarm for the selected iteration. Large runs are deterministically downsampled."
      actions={<IterationSelector run={run} selectedIndex={selectedIndex} onSelectIndex={onSelectIndex} />}
    >
      {loading ? (
        <Skeleton height={320} />
      ) : error || !data ? (
        <EmptyState icon="list" title="Swarm series unavailable">
          {error ?? 'No swarm distribution was retained for this iteration. It may have been cancelled before the first completed iteration.'}
        </EmptyState>
      ) : (
        <>
          <div className="row-gap-sm wrap swarm-controls">
            <Toggle checked={logScale} onChange={setLogScale} label="Log χ² scale" />
            <Toggle checked={showTable} onChange={setShowTable} label="Show table" />
            <Button
              size="sm"
              variant="secondary"
              icon="download"
              onClick={() =>
                triggerDownload(
                  `/api/v1/runs/${encodeURIComponent(run.id)}/series/swarm?index=${selectedIndex}`,
                  `swarm_iter_${(selectedIndex ?? 0) + 1}.json`,
                )
              }
            >
              Download series JSON
            </Button>
            <Badge tone={data.sampled ? 'warning' : 'neutral'}>
              {data.sampled ? `sampled ${data.points.length} of ${data.total_particles}` : `${data.total_particles} particles`}
            </Badge>
          </div>
          <div className="mini-stats">
            <StatTile label="Best particle χ²" value={formatChi(data.best_chisqd)} sub={`particle ${data.best_particle + 1}`} tone="primary" />
            <StatTile label="Median (p50)" value={formatChi(data.percentiles.p50)} sub={`p25 ${formatChi(data.percentiles.p25)}`} />
            <StatTile label="p90" value={formatChi(data.percentiles.p90)} sub={`max ${formatChi(data.percentiles.max)}`} />
            <StatTile label="Swarm layout" value={`${data.n_swarms} × ${data.swarm_size}`} sub="swarms × particles" />
          </div>
          <SwarmPlot data={data} logScale={logScale} height={320} />
          {data.sampled && (
            <p className="field-hint">
              Showing a deterministic sample of {data.points.length} particles across {data.n_swarms} swarms (full
              distribution is retained in the optimiser; the series file notes the sampling).
            </p>
          )}
          {showTable && (
            <div className="table-scroll table-inline" style={{ maxHeight: 280 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Swarm</th>
                    <th>Particle</th>
                    <th className="numeric">χ²</th>
                  </tr>
                </thead>
                <tbody>
                  {data.points.map((point) => (
                    <tr key={`${point.swarm}-${point.particle}`}>
                      <td className="mono">{point.swarm}</td>
                      <td className="mono">{point.particle + 1}</td>
                      <td className="numeric mono">{formatNumber(point.chisqd, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </Card>
  );
}

function ProfileTab({ run, selectedIndex }: { run: RunSnapshot; selectedIndex: number | null }) {
  const [data, setData] = useState<ProfileSeries | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showTable, setShowTable] = useState(false);

  useEffect(() => {
    if (run.programme !== 'DASH' || selectedIndex == null) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setData(null);
    api
      .getProfileSeries(run.id, selectedIndex)
      .then((series) => {
        if (!cancelled) setData(series);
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
  }, [run.id, run.programme, selectedIndex]);

  if (run.programme !== 'DASH') {
    return (
      <Card title="Profile">
        <EmptyState icon="chart" title="Profile χ² and plots are DASH-only">
          This run used {run.programme}. Profile χ² and observed/calculated profile plots are available for DASH data
          only; intensity-based χ² results remain in Convergence and Iterations.
        </EmptyState>
      </Card>
    );
  }

  return (
    <Card
      title="Profile χ²"
      subtitle="Observed vs calculated DASH profile with normalised residual (ΔI/σ)."
      actions={
        <div className="row-gap-sm">
          {data && (
            <>
              <Toggle checked={showTable} onChange={setShowTable} label="Show table" />
              <Button
                size="sm"
                variant="secondary"
                icon="download"
                onClick={() =>
                  triggerDownload(
                    `/api/v1/runs/${encodeURIComponent(run.id)}/series/profile?index=${selectedIndex}`,
                    `profile_iter_${(selectedIndex ?? 0) + 1}.json`,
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
      {loading ? (
        <Skeleton height={380} />
      ) : error || !data ? (
        <EmptyState icon="chart" title="Profile data unavailable for this iteration">
          {error ?? 'This run state did not retain profile series data. Profile plots are generated for completed DASH iterations.'}
        </EmptyState>
      ) : (
        <>
          <div className="mini-stats">
            <StatTile
              label="χ² intensity"
              value={formatChi(data.stats.chisqd_int)}
              sub="with H included in reference stats"
              help="Intensity χ² of the best particle with hydrogens included, matching current app statistics."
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
            <StatTile label="Points" value={data.x.length} sub={data.downsampled ? `downsampled ×${data.stride}` : 'full profile'} />
          </div>
          <ProfileChart data={data} height={400} ariaLabel="Observed and calculated profile with residual" />
          {data.downsampled && (
            <p className="field-hint">
              Displayed profile is downsampled ×{data.stride} for responsiveness; statistics are computed server-side
              from the full profile.
            </p>
          )}
          {showTable && (
            <div className="table-scroll table-inline" style={{ maxHeight: 280 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th className="numeric">2θ (°)</th>
                    <th className="numeric">Observed</th>
                    <th className="numeric">Calculated</th>
                    <th className="numeric">ΔI/σ</th>
                  </tr>
                </thead>
                <tbody>
                  {data.x.slice(0, 200).map((x, index) => (
                    <tr key={index}>
                      <td className="numeric mono">{formatNumber(x, 3)}</td>
                      <td className="numeric mono">{formatNumber(data.observed[index], 2)}</td>
                      <td className="numeric mono">{formatNumber(data.calculated[index], 2)}</td>
                      <td className="numeric mono">{formatNumber(data.residual[index], 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {data.x.length > 200 && <p className="field-hint">Showing first 200 of {data.x.length} plotted points.</p>}
            </div>
          )}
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
  const convergenceCsv = (run.artifacts ?? []).find((item) => item.key === 'convergence_csv');
  return (
    <Card
      title="Iterations"
      subtitle="Completed iteration summaries with per-iteration CIF downloads."
      actions={
        convergenceCsv && (
          <Button
            size="sm"
            variant="secondary"
            icon="download"
            onClick={() => triggerDownload(api.artifactUrl(run.id, convergenceCsv.key), convergenceCsv.filename)}
          >
            Download CSV
          </Button>
        )
      }
    >
      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>Global #</th>
              <th>Run / iteration</th>
              <th className="numeric">Best χ²</th>
              <th className="numeric">With H</th>
              <th className="numeric">Profile χ²</th>
              <th className="numeric">Ratio</th>
              <th className="numeric">Elapsed</th>
              <th>Events</th>
              <th className="actions-col">Structure / CIF</th>
            </tr>
          </thead>
          <tbody>
            {run.series.map((point) => {
              const artifact = (run.artifacts ?? []).find(
                (item) =>
                  item.kind === 'cif' &&
                  item.key !== 'best_cif' &&
                  item.iteration_index === point.index,
              );
              return (
                <tr key={point.index} className={point.index === run.best_iteration_index ? 'best-row' : ''}>
                  <td className="mono">
                    {point.index + 1}
                    {point.index === run.best_iteration_index && <Badge tone="success">Best</Badge>}
                  </td>
                  <td className="mono">
                    {point.run_index} / {point.iteration}
                  </td>
                  <td className="numeric mono">{formatChi(point.best_chisqd)}</td>
                  <td className="numeric mono">{formatChi(point.best_chisqd_with_h)}</td>
                  <td className="numeric mono">{point.profile_chisqd != null ? formatNumber(point.profile_chisqd, 2) : '—'}</td>
                  <td className="numeric mono">{point.profile_ratio != null ? formatNumber(point.profile_ratio, 2) : '—'}</td>
                  <td className="numeric mono">{formatNumber(point.elapsed_seconds, 2)}s</td>
                  <td>
                    {point.markers.length > 0 ? (
                      <div className="marker-chips">
                        {point.markers.map((kind) => (
                          <Badge key={kind} tone="warning">
                            {markerLabel(kind)}
                          </Badge>
                        ))}
                      </div>
                    ) : (
                      '—'
                    )}
                  </td>
                  <td className="actions-col">
                    <div className="row-actions">
                      <Button size="sm" variant="ghost" icon="cube" onClick={() => onViewStructure(point.index)}>
                        View
                      </Button>
                      {artifact && (
                        <IconButton
                          icon="download"
                          label={`Download CIF for iteration ${point.index + 1}`}
                          size="sm"
                          onClick={() => triggerDownload(api.artifactUrl(run.id, artifact.key), artifact.filename)}
                        />
                      )}
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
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
          manifest, log and downsampled series. Provenance records input hashes and resolved backend.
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
              <th>Programme / source</th>
              <td>
                {provenance.programme ?? run.programme} · {provenance.source ?? '—'}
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
