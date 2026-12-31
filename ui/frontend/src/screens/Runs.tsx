import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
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
import type { RunSnapshot, SettingsSchema } from '../types';
import {
  ACTIVE_STATUSES,
  formatChi,
  formatDateTime,
  formatDuration,
  MAX_COMPARE_RUNS,
} from '../utils';
import { RunMonitorScreen } from './RunMonitor';


type SortKey = 'created' | 'name' | 'status' | 'chi' | 'elapsed' | 'program' | 'backend';
type SortDirection = 'asc' | 'desc';
type PageSize = '10' | '25' | '50' | 'all';

function flattenForSearch(value: any, prefix: string, out: string[]): void {
  if (value == null) {
    out.push(`${prefix} ${String(value)}`);
    return;
  }
  if (Array.isArray(value)) {
    value.forEach((item, index) => flattenForSearch(item, prefix ? `${prefix}.${index}` : String(index), out));
    return;
  }
  if (typeof value === 'object') {
    for (const [key, item] of Object.entries(value)) {
      flattenForSearch(item, prefix ? `${prefix}.${key}` : key, out);
    }
    return;
  }
  out.push(`${prefix} ${String(value)}`);
}

function buildRunSearchText(run: RunSnapshot, schema: SettingsSchema | null): string {
  const parts: string[] = [
    run.name,
    run.id,
    run.slug,
    run.program ?? '',
    run.resolved_backend ?? '',
    run.device ?? '',
    run.status,
    run.phase,
    run.provenance?.program ?? '',
    run.provenance?.structure_name ?? '',
    run.provenance?.source ?? '',
    run.provenance?.slug ?? '',
    run.provenance?.h_torsion_override != null ? `h_torsion_override ${run.provenance.h_torsion_override}` : '',
    ...(run.warnings ?? []),
    ...(run.provenance?.warnings ?? []),
    ...Object.keys(run.input_hashes ?? {}),
  ];
  for (const entry of run.provenance?.input_files ?? []) {
    parts.push(entry.original_name ?? '', entry.snapshot_name ?? '', entry.role ?? '', entry.sha256 ?? '');
  }
  const settingsParts: string[] = [];
  flattenForSearch(run.settings_summary, 'summary', parts);
  flattenForSearch(run.provenance?.settings, 'settings', settingsParts);
  flattenForSearch(run.provenance?.launch, 'launch', parts);
  flattenForSearch(run.provenance?.request, 'request', parts);
  flattenForSearch(run.provenance?.structure, 'structure', parts);
  flattenForSearch(run.metadata, 'metadata', parts);
  parts.push(...settingsParts);
  const settingsText = settingsParts.join('\n');
  for (const section of schema?.sections ?? []) {
    for (const field of section.fields) {
      if (settingsText.includes(`${field.path} `)) {
        parts.push(`${field.path} ${field.label} ${field.description}`);
      }
    }
  }
  return parts.join('\n').toLowerCase();
}

function runMatchesSearch(text: string, needle: string): boolean {
  const tokens = needle.trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return true;
  if (tokens.some((token) => token.includes('_'))) {
    // Keep setting key/value searches such as "ignore_H_atoms false" on one flattened line.
    return text.split('\n').some((line) => tokens.every((token) => line.includes(token)));
  }
  return tokens.every((token) => text.includes(token));
}

function compareNumbers(left: number | null | undefined, right: number | null | undefined, factor: number): number {
  if (left == null && right == null) return 0;
  if (left == null) return 1;
  if (right == null) return -1;
  return (left - right) * factor;
}

function sortRuns(list: RunSnapshot[], key: SortKey, direction: SortDirection): RunSnapshot[] {
  const factor = direction === 'asc' ? 1 : -1;
  const text = (value: string | null | undefined) => (value ?? '').toLowerCase();
  const time = (iso: string | null | undefined) => {
    const parsed = iso ? Date.parse(iso) : NaN;
    return Number.isNaN(parsed) ? 0 : parsed;
  };
  return [...list].sort((left, right) => {
    if (key === 'created') return compareNumbers(time(left.created_at), time(right.created_at), factor);
    if (key === 'chi') return compareNumbers(left.best_chisqd, right.best_chisqd, factor);
    if (key === 'elapsed') return compareNumbers(left.elapsed_seconds, right.elapsed_seconds, factor);
    if (key === 'name') return text(left.name).localeCompare(text(right.name)) * factor;
    if (key === 'status') return text(left.status).localeCompare(text(right.status)) * factor;
    if (key === 'program') return text(left.program).localeCompare(text(right.program)) * factor;
    return text(left.resolved_backend).localeCompare(text(right.resolved_backend)) * factor;
  });
}

function defaultSortDirection(key: SortKey): SortDirection {
  return key === 'created' || key === 'status' ? 'desc' : 'asc';
}

export function RunsScreen() {
  const { segments } = useRoute();
  if (segments[1]) return <RunMonitorScreen runId={segments[1]} />;
  return <RunsIndex />;
}

function RunsIndex() {
  const {
    workspaceId,
    workspace,
    schema,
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
  const [sort, setSort] = useState<{ key: SortKey; direction: SortDirection }>({
    key: 'created',
    direction: 'desc',
  });
  const [pageSize, setPageSize] = useState<PageSize>('25');
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<string[]>([]);
  const [cancelTarget, setCancelTarget] = useState<RunSnapshot | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<RunSnapshot | null>(null);
  const [bulkDeleteOpen, setBulkDeleteOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const selectAllRef = useRef<HTMLInputElement | null>(null);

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
      if (list) {
        setTab((current) =>
          current ?? (list.some((run) => ACTIVE_STATUSES.includes(run.status)) ? 'active' : 'history'),
        );
      }
    });
  }, [loadRuns]);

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
  const searchTextByRun = useMemo(() => {
    const map = new Map<string, string>();
    for (const run of runs ?? []) map.set(run.id, buildRunSearchText(run, schema));
    return map;
  }, [runs, schema]);

  const historyRuns = useMemo(() => {
    return (runs ?? [])
      .filter((run) => !ACTIVE_STATUSES.includes(run.status))
      .filter((run) => (statusFilter === 'all' ? true : run.status === statusFilter))
      .filter((run) => runMatchesSearch(searchTextByRun.get(run.id) ?? '', search));
  }, [runs, search, statusFilter, searchTextByRun]);

  const sortedHistoryRuns = useMemo(
    () => sortRuns(historyRuns, sort.key, sort.direction),
    [historyRuns, sort],
  );

  const pageSizeNumber = pageSize === 'all' ? sortedHistoryRuns.length : Number(pageSize);
  const totalPages = pageSize === 'all' ? 1 : Math.max(1, Math.ceil(sortedHistoryRuns.length / pageSizeNumber));
  const currentPage = Math.min(page, totalPages);
  const visibleHistoryRuns =
    pageSize === 'all'
      ? sortedHistoryRuns
      : sortedHistoryRuns.slice((currentPage - 1) * pageSizeNumber, currentPage * pageSizeNumber);

  useEffect(() => {
    setPage(1);
  }, [search, statusFilter, sort.key, sort.direction, pageSize]);

  useEffect(() => {
    if (page !== currentPage) setPage(currentPage);
  }, [page, currentPage]);

  const filteredIds = useMemo(() => historyRuns.map((run) => run.id), [historyRuns]);
  const allFilteredSelected = filteredIds.length > 0 && filteredIds.every((id) => selected.includes(id));
  const someFilteredSelected = filteredIds.some((id) => selected.includes(id));

  useEffect(() => {
    if (selectAllRef.current) selectAllRef.current.indeterminate = someFilteredSelected && !allFilteredSelected;
  }, [someFilteredSelected, allFilteredSelected]);

  const toggleSelectAll = () => {
    setSelected((current) => {
      if (allFilteredSelected) return current.filter((id) => !filteredIds.includes(id));
      const merged = new Set([...current, ...filteredIds]);
      return Array.from(merged);
    });
  };

  const toggleSort = (key: SortKey) => {
    setSort((current) =>
      current.key === key
        ? { key, direction: current.direction === 'asc' ? 'desc' : 'asc' }
        : { key, direction: defaultSortDirection(key) },
    );
  };

  const ariaSort = (key: SortKey): 'ascending' | 'descending' | 'none' =>
    sort.key === key ? (sort.direction === 'asc' ? 'ascending' : 'descending') : 'none';

  const sortHeader = (key: SortKey, label: string, numeric = false) => (
    <th aria-sort={ariaSort(key)} className={numeric ? 'numeric' : undefined}>
      <button
        type="button"
        className="sort-btn"
        onClick={() => toggleSort(key)}
        title={`Sort by ${label} (${ariaSort(key) === 'none' ? defaultSortDirection(key) : ariaSort(key) === 'ascending' ? 'ascending' : 'descending'})`}
      >
        {label}
        <span className="sort-indicator" aria-hidden="true">
          {sort.key === key ? (sort.direction === 'asc' ? '↑' : '↓') : '↕'}
        </span>
      </button>
    </th>
  );

  const toggleSelected = (runId: string) => {
    setSelected((current) =>
      current.includes(runId) ? current.filter((id) => id !== runId) : [...current, runId],
    );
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

  const confirmBulkDelete = async () => {
    if (selected.length === 0) return;
    setBusy(true);
    const failed: string[] = [];
    try {
      for (const runId of selected) {
        try {
          await api.deleteRun(runId);
        } catch {
          failed.push(runId);
        }
      }
      const deletedCount = selected.length - failed.length;
      if (deletedCount > 0) {
        pushToast(`Deleted ${deletedCount} run${deletedCount === 1 ? '' : 's'}.`, 'info');
      }
      if (failed.length > 0) {
        pushToast(`Could not delete ${failed.length} selected run${failed.length === 1 ? '' : 's'}.`, 'error');
      }
      setSelected(failed);
      setBulkDeleteOpen(false);
      await loadRuns();
    } finally {
      setBusy(false);
    }
  };

  const handleRerun = async (run: RunSnapshot) => {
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
        pushToast('Duplicated run into a new editable draft run.', 'success');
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
        {tab === 'history' && (
          <div className="compare-cart">
            <Badge tone={selected.length > 0 ? 'primary' : 'neutral'}>{selected.length} selected</Badge>
            <Button
              size="sm"
              variant="primary"
              icon="compare"
              disabled={selected.length < 2 || selected.length > MAX_COMPARE_RUNS}
              onClick={() => navigate(`/compare?ids=${selected.join(',')}`)}
            >
              {selected.length === 0
                ? 'Select items to compare'
                : selected.length === 1
                  ? 'Select at least 2 runs'
                  : selected.length > MAX_COMPARE_RUNS
                    ? `Select 2–${MAX_COMPARE_RUNS} runs`
                    : `Compare ${selected.length} runs`}
            </Button>
            <Button
              size="sm"
              variant="danger-ghost"
              icon="trash"
              disabled={selected.length === 0}
              onClick={() => setBulkDeleteOpen(true)}
            >
              Delete selected
            </Button>
            <Button size="sm" variant="ghost" disabled={selected.length === 0} onClick={() => setSelected([])}>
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
                launch another run. Only one run computes at a time; additional launches queue automatically behind
                the active run.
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
                    placeholder="Search name, id, settings, inputs (e.g. ignore_H_atoms false)"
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
                        <input
                          ref={selectAllRef}
                          type="checkbox"
                          checked={allFilteredSelected}
                          onChange={toggleSelectAll}
                          aria-label="Select all filtered runs"
                        />
                      </th>
                      {sortHeader('name', 'Structure / run')}
                      {sortHeader('status', 'Status')}
                      {sortHeader('chi', 'Best χ²', true)}
                      {sortHeader('elapsed', 'Elapsed', true)}
                      {sortHeader('program', 'Program')}
                      {sortHeader('backend', 'Backend')}
                      {sortHeader('created', 'Created')}
                      <th className="actions-col">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleHistoryRuns.map((run) => {
                      return (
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
                          <td>{run.program ?? '—'}</td>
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
                                label={`Duplicate ${run.name} into a draft run`}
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
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="runs-table-footer">
                <span className="runs-count">
                  {pageSize === 'all'
                    ? `Showing all ${sortedHistoryRuns.length} run${sortedHistoryRuns.length === 1 ? '' : 's'}`
                    : `Showing ${sortedHistoryRuns.length === 0 ? 0 : (currentPage - 1) * pageSizeNumber + 1}–${Math.min(
                        currentPage * pageSizeNumber,
                        sortedHistoryRuns.length,
                      )} of ${sortedHistoryRuns.length} run${sortedHistoryRuns.length === 1 ? '' : 's'}`}
                </span>
                <div className="runs-pagination">
                  <label className="page-size-control" htmlFor="runs-page-size">
                    <span>Rows per page</span>
                    <SelectInput
                      id="runs-page-size"
                      aria-label="Rows per page"
                      value={pageSize}
                      onChange={(value) => setPageSize(value as PageSize)}
                      options={[
                        { value: '10', label: '10' },
                        { value: '25', label: '25' },
                        { value: '50', label: '50' },
                        { value: 'all', label: 'All runs' },
                      ]}
                    />
                  </label>
                  {pageSize !== 'all' && (
                    <>
                      <Button
                        size="sm"
                        variant="secondary"
                        icon="chevron-left"
                        disabled={currentPage <= 1}
                        onClick={() => setPage((current) => Math.max(1, current - 1))}
                      >
                        Previous
                      </Button>
                      <span className="page-status">
                        Page {currentPage} of {totalPages}
                      </span>
                      <Button
                        size="sm"
                        variant="secondary"
                        iconAfter="chevron-right"
                        disabled={currentPage >= totalPages}
                        onClick={() => setPage((current) => Math.min(totalPages, current + 1))}
                      >
                        Next
                      </Button>
                    </>
                  )}
                </div>
              </div>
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
            stops cleanly within a few seconds. The draft run and inputs are untouched.
          </p>
        )}
      </Modal>

      <Modal
        open={bulkDeleteOpen}
        onClose={() => setBulkDeleteOpen(false)}
        title={`Delete ${selected.length} selected run${selected.length === 1 ? '' : 's'}?`}
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setBulkDeleteOpen(false)}>
              Cancel
            </Button>
            <Button variant="danger" icon="trash" loading={busy} onClick={() => void confirmBulkDelete()}>
              Delete {selected.length} run{selected.length === 1 ? '' : 's'}
            </Button>
          </>
        }
      >
        <p>
          Permanently delete the selected run records and their artifacts? Active runs cannot be deleted until they are
          cancelled or finished.
        </p>
        {selected.length > 0 && (
          <p className="mono muted">{selected.join(', ')}</p>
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
