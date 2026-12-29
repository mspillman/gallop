import { useCallback, useEffect, useMemo, useState } from 'react';
import { api, ApiError } from '../api';
import { useApp } from '../state';
import { Link, useRoute } from '../router';
import {
  Badge,
  Banner,
  Button,
  Card,
  EmptyState,
  IconButton,
  Modal,
  ProgressBar,
  SelectInput,
  Skeleton,
  StatusPill,
  Tabs,
  TextInput,
} from '../components/ui';
import { Icon } from '../components/Icon';
import type { RunSnapshot } from '../types';
import {
  ACTIVE_STATUSES,
  formatChi,
  formatCompact,
  formatDateTime,
  formatDuration,
  isActiveStatus,
} from '../utils';
import { RunMonitorScreen } from './RunMonitor';

export function RunsScreen() {
  const { segments } = useRoute();
  if (segments[1]) return <RunMonitorScreen runId={segments[1]} />;
  return <RunsIndex />;
}

function RunsIndex() {
  const {
    workspaceId,
    workspace,
    applyDraft,
    setWorkspaceId,
    pushToast,
    refreshActiveRun,
  } = useApp();
  const { navigate, params } = useRoute();
  const [runs, setRuns] = useState<RunSnapshot[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<'active' | 'history' | null>(() => {
    const raw = params.get('tab');
    return raw === 'active' || raw === 'history' ? raw : null;
  });
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [selected, setSelected] = useState<string[]>([]);
  const [cancelTarget, setCancelTarget] = useState<RunSnapshot | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<RunSnapshot | null>(null);
  const [busy, setBusy] = useState(false);

  const selectTab = (next: 'active' | 'history') => {
    setTab(next);
    try {
      const url = new URL(window.location.href);
      url.searchParams.set('tab', next);
      window.history.replaceState(null, '', url);
    } catch {
      /* ignore */
    }
  };

  const loadRuns = useCallback(async () => {
    if (!workspaceId) return;
    try {
      const list = await api.listRuns({ workspace: workspaceId });
      setRuns(list);
      setError(null);
      return list;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load runs.');
      return null;
    }
  }, [workspaceId]);

  useEffect(() => {
    setRuns(null);
    setSelected([]);
    void loadRuns().then((list) => {
      if (list && tab === null) {
        setTab(list.some((run) => ACTIVE_STATUSES.includes(run.status)) ? 'active' : 'history');
      }
    });
  }, [loadRuns, tab]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void loadRuns();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [loadRuns]);

  const activeRuns = useMemo(
    () => (runs ?? []).filter((run) => ACTIVE_STATUSES.includes(run.status)).sort((a, b) => {
      if (a.status === 'queued' && b.status !== 'queued') return 1;
      if (b.status === 'queued' && a.status !== 'queued') return -1;
      return (a.queue_position ?? 0) - (b.queue_position ?? 0);
    }),
    [runs],
  );
  const historyRuns = useMemo(() => {
    const needle = search.trim().toLowerCase();
    return (runs ?? [])
      .filter((run) => !ACTIVE_STATUSES.includes(run.status))
      .filter((run) => {
        if (statusFilter === 'all') return true;
        return run.status === statusFilter;
      })
      .filter((run) => {
        if (!needle) return true;
        return (
          run.name.toLowerCase().includes(needle) ||
          run.id.toLowerCase().includes(needle) ||
          (run.programme ?? '').toLowerCase().includes(needle) ||
          (run.resolved_backend ?? '').toLowerCase().includes(needle)
        );
      });
  }, [runs, search, statusFilter]);

  const toggleSelected = (runId: string) => {
    setSelected((current) => {
      if (current.includes(runId)) return current.filter((id) => id !== runId);
      if (current.length >= 4) {
        pushToast('You can compare at most 4 runs at a time.', 'info');
        return current;
      }
      return [...current, runId];
    });
  };

  const confirmCancel = async () => {
    if (!cancelTarget) return;
    setBusy(true);
    try {
      const next = await api.cancelRun(cancelTarget.id);
      pushToast(
        cancelTarget.status === 'queued'
          ? 'Queued run cancelled.'
          : next.status === 'cancelled'
            ? 'Run cancelled. Completed iterations are preserved.'
            : 'Cancellation requested; waiting for the iteration boundary.',
        'info',
      );
      setCancelTarget(null);
      await loadRuns();
      await refreshActiveRun();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Could not cancel the run.', 'error');
    } finally {
      setBusy(false);
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    setBusy(true);
    try {
      await api.deleteRun(deleteTarget.id);
      pushToast(`Deleted run ${deleteTarget.id}.`, 'info');
      setSelected((current) => current.filter((id) => id !== deleteTarget.id));
      setDeleteTarget(null);
      await loadRuns();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Could not delete the run.', 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleRerun = async (run: RunSnapshot) => {
    try {
      const response = await api.rerun(run.id, false);
      pushToast('Started a new run from the stored snapshot.', 'success');
      await refreshActiveRun();
      navigate(`/runs/${response.run_id}`);
    } catch (err) {
      pushToast(err instanceof ApiError ? err.message : 'Could not rerun from snapshot.', 'error');
    }
  };

  const handleDuplicate = async (run: RunSnapshot) => {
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
    }
  };

  return (
    <div className="screen runs-screen">
      <header className="screen-head">
        <div>
          <h1>Runs</h1>
          <p className="screen-sub">
            Active runs, queue and run history for <strong>{workspace?.name ?? workspaceId}</strong>. Runs continue
            server-side when you navigate away or refresh.
          </p>
        </div>
        <div className="head-actions">
          <Button variant="primary" icon="play" onClick={() => navigate('/setup/data')}>
            New run
          </Button>
        </div>
      </header>

      {error && (
        <Banner severity="danger" title="Could not load runs">
          {error}
        </Banner>
      )}

      <div className="runs-tabs-row">
        <Tabs
          ariaLabel="Runs view"
          value={tab ?? 'history'}
          onChange={(id) => selectTab(id as 'active' | 'history')}
          tabs={[
            { id: 'active', label: 'Active & queue', icon: 'play', count: activeRuns.length },
            { id: 'history', label: 'History', icon: 'list', count: historyRuns.length },
          ]}
        />
        {tab === 'history' && selected.length > 0 && (
          <div className="compare-cart">
            <Badge tone="primary">{selected.length} selected</Badge>
            <Button
              size="sm"
              variant="primary"
              icon="compare"
              disabled={selected.length < 2}
              onClick={() => navigate(`/compare?ids=${selected.join(',')}`)}
            >
              Compare selected
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setSelected([])}>
              Clear
            </Button>
          </div>
        )}
      </div>

      {tab !== 'history' ? (
        <div className="stack-md">
          {runs === null ? (
            <Skeleton height={170} />
          ) : activeRuns.length === 0 ? (
            <Card>
              <EmptyState
                icon="play"
                title="No active or queued runs"
                action={
                  <Button variant="primary" icon="play" onClick={() => navigate('/setup/data')}>
                    Open Setup
                  </Button>
                }
              >
                Launch a run from Setup; while it executes you can navigate anywhere in the app, refresh the page, or
                queue another run. One compute worker runs at a time by default.
              </EmptyState>
            </Card>
          ) : (
            activeRuns.map((run) => {
              const fraction = run.progress_fraction;
              const indeterminate = ['preparing', 'learning_rate', 'finalising'].includes(run.status);
              return (
                <Card key={run.id} className="active-run-card">
                  <div className="active-run-head">
                    <div>
                      <div className="title-row">
                        <h2>{run.name}</h2>
                        <StatusPill status={run.status} />
                        {run.cancel_requested && <Badge tone="warning">Cancellation requested</Badge>}
                      </div>
                      <p className="screen-sub mono">{run.id}</p>
                    </div>
                    <div className="row-gap-sm">
                      <Button variant="secondary" icon="play" onClick={() => navigate(`/runs/${run.id}`)}>
                        Open monitor
                      </Button>
                      <Button variant="ghost" icon="chart" onClick={() => navigate(`/results/${run.id}`)}>
                        View results
                      </Button>
                      <Button variant="danger-ghost" icon="stop" onClick={() => setCancelTarget(run)}>
                        Cancel
                      </Button>
                    </div>
                  </div>
                  {run.status === 'queued' ? (
                    <div className="queued-line">
                      <Icon name="queue" size={16} />
                      <span>
                        Queued{run.queue_position ? ` at position ${run.queue_position}` : ''} — inputs and settings are
                        already snapshotted.
                      </span>
                    </div>
                  ) : (
                    <>
                      <ProgressBar
                        value={fraction}
                        indeterminate={indeterminate}
                        label="Run progress"
                        height={10}
                        tone="primary"
                      />
                      <div className="active-run-meta">
                        <span>
                          {run.status === 'running'
                            ? `GALLOP run ${Math.max(1, run.run_index)} of ${run.total_runs} · iteration ${run.iteration || 1} of ${run.total_iterations}`
                            : run.phase.replace(/_/g, ' ')}
                        </span>
                        <span className="mono">best χ² {formatChi(run.best_chisqd)}</span>
                        <span className="mono">{formatDuration(run.elapsed_seconds)} elapsed</span>
                        <span className="mono">
                          {run.resolved_backend ?? 'resolving…'} · {run.device ?? '—'}
                        </span>
                        {run.eta_seconds != null && <span>ETA ≈ {formatDuration(run.eta_seconds)}</span>}
                      </div>
                    </>
                  )}
                </Card>
              );
            })
          )}
        </div>
      ) : (
        <Card
          title="Run history"
          subtitle="Open a run's results, monitor, or reuse its inputs and settings."
          actions={
            runs && runs.length > 0 ? (
              <div className="history-filters">
                <div className="search-field">
                  <Icon name="search" size={15} />
                  <TextInput
                    value={search}
                    onChange={setSearch}
                    placeholder="Search name, id, program, backend…"
                    aria-label="Search run history"
                  />
                </div>
                <SelectInput
                  aria-label="Filter by status"
                  value={statusFilter}
                  onChange={setStatusFilter}
                  options={[
                    { value: 'all', label: 'All statuses' },
                    { value: 'completed', label: 'Completed' },
                    { value: 'failed', label: 'Failed' },
                    { value: 'cancelled', label: 'Cancelled' },
                    { value: 'interrupted', label: 'Interrupted' },
                  ]}
                  style={{ width: 160 }}
                />
              </div>
            ) : null
          }
        >
          {runs === null ? (
            <div className="stack-sm">
              <Skeleton height={46} />
              <Skeleton height={46} />
              <Skeleton height={46} />
            </div>
          ) : runs.length === 0 ? (
            <EmptyState
              icon="list"
              title="No runs yet"
              action={
                <Button variant="primary" icon="play" onClick={() => navigate('/setup/data')}>
                  Open Setup
                </Button>
              }
            >
              New runs and completed archives will appear here with status, best χ², backend, settings and downloads.
            </EmptyState>
          ) : historyRuns.length === 0 ? (
            <EmptyState icon="search" compact title="No runs match these filters">
              Clear the search or status filter to see all {runs.length} run{runs.length === 1 ? '' : 's'}.
              <div className="empty-action">
                <Button
                  variant="secondary"
                  onClick={() => {
                    setSearch('');
                    setStatusFilter('all');
                  }}
                >
                  Clear filters
                </Button>
              </div>
            </EmptyState>
          ) : (
            <>
              <div className="table-scroll">
                <table className="data-table history-table">
                  <thead>
                    <tr>
                      <th className="select-col">
                        <span className="sr-only">Compare selection</span>
                      </th>
                      <th>Structure / run</th>
                      <th>Status</th>
                      <th className="numeric">Best χ²</th>
                      <th className="numeric">Elapsed</th>
                      <th>Program</th>
                      <th>Backend</th>
                      <th>Created</th>
                      <th className="actions-col">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {historyRuns.map((run) => (
                      <tr key={run.id}>
                        <td className="select-col">
                          <input
                            type="checkbox"
                            checked={selected.includes(run.id)}
                            onChange={() => toggleSelected(run.id)}
                            aria-label={`Select ${run.name} ${run.id} for comparison`}
                          />
                        </td>
                        <td>
                          <Link to={`/results/${run.id}`} className="cell-title cell-title-link">
                            {run.name}
                          </Link>
                          <div className="cell-sub mono">{run.id}</div>
                        </td>
                        <td>
                          <StatusPill status={run.status} />
                        </td>
                        <td className="numeric mono">{formatChi(run.best_chisqd)}</td>
                        <td className="numeric mono">{formatDuration(run.elapsed_seconds)}</td>
                        <td>{run.programme ?? '—'}</td>
                        <td className="mono">{run.resolved_backend ?? '—'}</td>
                        <td>{formatDateTime(run.created_at)}</td>
                        <td className="actions-col">
                          <div className="row-actions">
                            <Button
                              size="sm"
                              variant="secondary"
                              icon="chart"
                              onClick={() => navigate(`/results/${run.id}`)}
                            >
                              View results
                            </Button>
                            <IconButton
                              icon="terminal"
                              label={`Open monitor for ${run.name}`}
                              size="sm"
                              onClick={() => navigate(`/runs/${run.id}`)}
                            />
                            <IconButton
                              icon="copy"
                              label={`Duplicate ${run.name} into a draft`}
                              size="sm"
                              onClick={() => void handleDuplicate(run)}
                            />
                            <IconButton
                              icon="refresh"
                              label={`Rerun ${run.name} from snapshot`}
                              size="sm"
                              onClick={() => void handleRerun(run)}
                            />
                            <IconButton
                              icon="trash"
                              label={`Delete run ${run.id}`}
                              size="sm"
                              onClick={() => setDeleteTarget(run)}
                            />
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="field-hint">
                Select 2–4 runs to compare metrics, settings diffs and convergence. {formatCompact(historyRuns.length)}{' '}
                run{historyRuns.length === 1 ? '' : 's'} shown.
              </p>
            </>
          )}
        </Card>
      )}

      <Modal
        open={Boolean(cancelTarget)}
        onClose={() => setCancelTarget(null)}
        title={cancelTarget?.status === 'queued' ? 'Cancel queued run?' : 'Cancel active run?'}
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setCancelTarget(null)}>
              Keep {cancelTarget?.status === 'queued' ? 'queued' : 'running'}
            </Button>
            <Button variant="danger" icon="stop" loading={busy} onClick={() => void confirmCancel()}>
              Cancel run
            </Button>
          </>
        }
      >
        {cancelTarget?.status === 'queued' ? (
          <p>The queued run will be removed from the queue. Its snapshot remains inspectable.</p>
        ) : (
          <p>
            Completed iterations and their CIFs will be kept. The current iteration may be lost, and the compute worker
            stops cleanly within a few seconds. The draft and inputs are untouched.
          </p>
        )}
      </Modal>

      <Modal
        open={Boolean(deleteTarget)}
        onClose={() => setDeleteTarget(null)}
        title="Delete run and artifacts?"
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setDeleteTarget(null)}>
              Cancel
            </Button>
            <Button variant="danger" icon="trash" loading={busy} onClick={() => void confirmDelete()}>
              Delete permanently
            </Button>
          </>
        }
      >
        <p>
          This permanently removes the run record, snapshotted inputs, CIFs, archive, settings and logs for{' '}
          <span className="mono">{deleteTarget?.id}</span>. Export the manifest or archive first if you need a record.
        </p>
      </Modal>
    </div>
  );
}
