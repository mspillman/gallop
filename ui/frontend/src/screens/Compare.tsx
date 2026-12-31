import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api, downloadJson } from '../api';
import { useApp } from '../state';
import { useRoute, Link } from '../router';
import {
  Badge,
  Banner,
  Button,
  Card,
  EmptyState,
  SelectInput,
  Skeleton,
  StatTile,
  Toggle,
} from '../components/ui';
import { Icon } from '../components/Icon';
import { LineChart } from '../components/Charts';
import { StructureViewer } from '../components/StructureViewer';
import type { CompareResponse, RunSnapshot, StructureResponse } from '../types';
import {
  formatChi,
  formatCompact,
  formatDateTime,
  formatDuration,
  formatNumber,
  formatValue,
  isActiveStatus,
  MAX_COMPARE_RUNS,
} from '../utils';

const RUN_COLORS = ['var(--chart-observed)', 'var(--chart-calculated)', 'var(--chart-run-3)', 'var(--chart-run-4)'];
const runColor = (index: number) => RUN_COLORS[index % RUN_COLORS.length];

export function CompareScreen() {
  const { workspaceId, theme } = useApp();
  const { params, navigate } = useRoute();
  const initialIds = useMemo(() => {
    const raw = params.get('ids') ?? '';
    return raw.split(',').map((item) => item.trim()).filter(Boolean);
  }, [params]);
  const [selectedIds, setSelectedIds] = useState<string[]>(initialIds);
  const [allRuns, setAllRuns] = useState<RunSnapshot[] | null>(null);
  const [compare, setCompare] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [logY, setLogY] = useState(false);
  const compareSeries = useMemo(
    () =>
      compare
        ? compare.runs.map((run, index) => ({
            name: `Run ${String.fromCharCode(65 + index)} · ${run.name}`,
            color: runColor(index),
            points: run.series.map((point) => ({
              x: point.index + 1,
              y: Number(point.best_so_far ?? point.best_chisqd),
            })),
            dashed: index % 2 === 1,
          }))
        : [],
    [compare],
  );

  useEffect(() => {
    if (!workspaceId) return;
    api
      .listRuns({ workspace: workspaceId })
      .then((runs) => setAllRuns(runs.filter((run) => !isActiveStatus(run.status))))
      .catch(() => setAllRuns([]));
  }, [workspaceId]);

  const syncUrl = (ids: string[]) => {
    try {
      const url = new URL(window.location.href);
      if (ids.length) url.searchParams.set('ids', ids.join(','));
      else url.searchParams.delete('ids');
      window.history.replaceState(null, '', url);
    } catch {
      /* ignore */
    }
  };

  const compareSeq = useRef(0);
  const loadCompare = useCallback(async (ids: string[]) => {
    if (ids.length < 2) {
      setCompare(null);
      setError(null);
      setLoading(false);
      return;
    }
    if (ids.length > MAX_COMPARE_RUNS) {
      setCompare(null);
      setError(`Compare supports between 2 and ${MAX_COMPARE_RUNS} runs. Remove runs to continue.`);
      setLoading(false);
      return;
    }
    const seq = compareSeq.current + 1;
    compareSeq.current = seq;
    setLoading(true);
    setError(null);
    try {
      const result = await api.compareRuns(ids);
      if (compareSeq.current !== seq) return;
      setCompare(result);
    } catch (err) {
      if (compareSeq.current !== seq) return;
      setCompare(null);
      setError(err instanceof Error ? err.message : 'Could not compare runs.');
    } finally {
      if (compareSeq.current === seq) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCompare(selectedIds);
  }, [selectedIds, loadCompare]);

  const addRun = (id: string) => {
    if (!id || selectedIds.includes(id) || selectedIds.length >= MAX_COMPARE_RUNS) return;
    const next = [...selectedIds, id];
    setSelectedIds(next);
    syncUrl(next);
  };

  const removeRun = (id: string) => {
    const next = selectedIds.filter((item) => item !== id);
    setSelectedIds(next);
    syncUrl(next);
  };

  const clearAll = () => {
    setSelectedIds([]);
    setCompare(null);
    syncUrl([]);
  };

  const atCompareLimit = selectedIds.length >= MAX_COMPARE_RUNS;
  const availableToAdd = (allRuns ?? []).filter((run) => !selectedIds.includes(run.id));
  const runNames = new Map((allRuns ?? []).map((run) => [run.id, run.name]));

  return (
    <div className="screen compare-screen">
      <div className="breadcrumb-row">
        <Link to="/runs?tab=history" className="text-link">
          <Icon name="arrow-left" size={14} /> Runs
        </Link>
      </div>
      <header className="screen-head">
        <div>
          <h1>Compare runs</h1>
          <p className="screen-sub">
            Compare two to four runs across metrics, settings diffs, convergence and structures. Different inputs are
            allowed for settings/performance review with a clear notice.
          </p>
        </div>
        <div className="head-actions wrap">
          <div className="compare-add">
            <SelectInput
              aria-label="Add run to comparison"
              value=""
              onChange={(value) => addRun(value)}
              disabled={availableToAdd.length === 0 || atCompareLimit}
              options={[
                {
                  value: '',
                  label: atCompareLimit
                    ? `Maximum ${MAX_COMPARE_RUNS} runs selected`
                    : availableToAdd.length === 0
                      ? 'No more runs available'
                      : 'Add a run…',
                },
                ...availableToAdd.map((run) => ({
                  value: run.id,
                  label: `${run.name} · ${run.status} · ${formatDateTime(run.created_at)}`,
                })),
              ]}
              style={{ minWidth: 280 }}
            />
          </div>
          {selectedIds.length > 0 && (
            <Button variant="ghost" icon="x" onClick={clearAll}>
              Clear ({selectedIds.length})
            </Button>
          )}
          {compare && (
            <Button
              variant="secondary"
              icon="download"
              onClick={() => downloadJson('gallop_compare_summary.json', compare)}
            >
              Export summary JSON
            </Button>
          )}
        </div>
      </header>

      {selectedIds.length > 0 && (
        <div className="selected-runs-row">
          {selectedIds.map((id, index) => (
            <span key={id} className="selected-run-chip" style={{ borderLeftColor: runColor(index) }}>
              <span>
                <strong>Run {String.fromCharCode(65 + index)}</strong> · {runNames.get(id) ?? id}
              </span>
              <button type="button" aria-label={`Remove ${id} from comparison`} onClick={() => removeRun(id)}>
                <Icon name="x" size={13} />
              </button>
            </span>
          ))}
        </div>
      )}

      {error && (
        <Banner severity="danger" title="Could not compare these runs">
          {error}
        </Banner>
      )}

      {selectedIds.length < 2 ? (
        <Card>
          <EmptyState
            icon="compare"
            title={selectedIds.length === 0 ? 'Select at least two runs to compare' : 'Add one more run to compare'}
            action={
              <div className="row-gap-sm wrap" style={{ justifyContent: 'center' }}>
                {availableToAdd.slice(0, 4).map((run) => (
                  <Button key={run.id} variant="secondary" icon="plus" onClick={() => addRun(run.id)}>
                    {run.name} · {formatDateTime(run.created_at)}
                  </Button>
                ))}
                <Button variant="ghost" icon="list" onClick={() => navigate('/runs?tab=history')}>
                  Open run history
                </Button>
              </div>
            }
          >
            Pick 2–4 finished runs from history or add them here. Comparison works across different structures with a
            clear compatibility notice.
          </EmptyState>
        </Card>
      ) : loading && !compare ? (
        <div className="stack-md">
          <Skeleton height={220} />
          <Skeleton height={240} />
        </div>
      ) : compare ? (
        <div className="stack-md">
          {!compare.compatible_inputs && (
            <Banner severity="warning" title="These runs used different inputs or data programs">
              {compare.notice}
            </Banner>
          )}

          <Card title="Metrics" subtitle="Side-by-side outcome and execution facts from each run snapshot.">
            <div className="table-scroll">
              <table className="data-table compare-table">
                <thead>
                  <tr>
                    <th>Metric</th>
                    {compare.runs.map((run, index) => (
                      <th key={run.id}>
                        <span className="compare-run-head">
                          <span className="color-dot" style={{ background: runColor(index) }} />
                          Run {String.fromCharCode(65 + index)} · {run.name}
                        </span>
                        <span className="cell-sub mono">{run.id}</span>
                      </th>
                    ))}
                    {compare.runs.length === 2 && <th>Δ (B − A)</th>}
                  </tr>
                </thead>
                <tbody>
                  {[
                    { key: 'status', label: 'Status', format: (v: any) => v },
                    { key: 'best_chisqd', label: 'Best χ²', numeric: true, format: (v: any) => formatChi(v) },
                    { key: 'best_chisqd_with_h', label: 'Best χ² with H', numeric: true, format: (v: any) => formatChi(v) },
                    { key: 'profile_chisqd', label: 'Profile χ² (DASH only)', numeric: true, format: (v: any) => (v != null ? formatNumber(v, 2) : '—') },
                    { key: 'profile_ratio', label: 'Ratio to Pawley (DASH only)', numeric: true, format: (v: any) => (v != null ? formatNumber(v, 2) : '—') },
                    { key: 'elapsed_seconds', label: 'Elapsed', numeric: true, format: (v: any) => formatDuration(v) },
                    { key: 'iterations_completed', label: 'Iterations completed', numeric: true, format: (v: any) => String(v ?? '—') },
                    { key: 'total_particles', label: 'Total particles', numeric: true, format: (v: any) => formatCompact(v) },
                    { key: 'program', label: 'Program', format: (v: any) => v ?? '—' },
                    { key: 'resolved_backend', label: 'Resolved backend', format: (v: any) => <span className="mono">{v ?? '—'}</span> },
                    { key: 'device', label: 'Device', format: (v: any) => <span className="mono">{v ?? '—'}</span> },
                    { key: 'seed', label: 'Seed', format: (v: any) => <span className="mono">{v ?? '—'}</span> },
                    { key: 'selected_lr', label: 'Selected learning rate', format: (v: any) => (v != null ? formatNumber(v, 5) : '—') },
                    { key: 'created_at', label: 'Created', format: (v: any) => formatDateTime(v) },
                  ].map((row) => {
                    const values = compare.metrics.map((item) => item[row.key as keyof typeof item]);
                    const numeric =
                      row.numeric &&
                      compare.runs.length === 2 &&
                      typeof values[0] === 'number' &&
                      typeof values[1] === 'number';
                    const delta = numeric ? (values[1] as number) - (values[0] as number) : null;
                    return (
                      <tr key={row.key}>
                        <td>
                          <strong>{row.label}</strong>
                        </td>
                        {values.map((value, index) => (
                          <td key={compare.runs[index].id}>
                            {row.key === 'status' ? (
                              <Badge
                                tone={
                                  value === 'completed'
                                    ? 'success'
                                    : value === 'failed'
                                      ? 'danger'
                                      : value === 'cancelled'
                                        ? 'neutral'
                                        : 'warning'
                                }
                              >
                                {String(value)}
                              </Badge>
                            ) : (
                              row.format(value)
                            )}
                          </td>
                        ))}
                        {compare.runs.length === 2 && (
                          <td className="mono">
                            {delta != null
                              ? row.key === 'elapsed_seconds'
                                ? formatDuration(Math.abs(delta))
                                : formatNumber(delta, row.key === 'best_chisqd' || row.key === 'best_chisqd_with_h' ? 1 : 2)
                              : '—'}
                          </td>
                        )}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>

          <Card
            title="Settings diff"
            subtitle={`${compare.settings_diff.length} field${compare.settings_diff.length === 1 ? '' : 's'} differ across these runs (only differing fields shown).`}
          >
            {compare.settings_diff.length === 0 ? (
              <EmptyState icon="sliders" compact title="Settings are identical">
                Every effective setting matches across the selected runs.
              </EmptyState>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Field</th>
                      {compare.runs.map((run, index) => (
                        <th key={run.id}>
                          <span className="compare-run-head">
                            <span className="color-dot" style={{ background: runColor(index) }} />
                            Run {String.fromCharCode(65 + index)}
                          </span>
                        </th>
                      ))}
                      <th>Default</th>
                    </tr>
                  </thead>
                  <tbody>
                    {compare.settings_diff.map((row) => (
                      <tr key={row.path}>
                        <td>
                          <strong>{row.label}</strong>
                          <div className="cell-sub mono">
                            {row.section} · {row.path}
                          </div>
                        </td>
                        {row.values.map((value, index) => (
                          <td key={index} className="mono">
                            <strong>{formatValue(value)}</strong>
                          </td>
                        ))}
                        <td className="mono muted">{formatValue(row.default)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>

          <Card
            title="Convergence overlay"
            subtitle="Best χ² so far per global iteration, same axis and legend colours as the metrics/history selection."
            actions={<Toggle checked={logY} onChange={setLogY} label="Log Y" />}
          >
            {compare.runs.every((run) => run.series.length === 0) ? (
              <EmptyState icon="chart" compact title="No iteration series available">
                None of the selected runs completed an iteration.
              </EmptyState>
            ) : (
              <LineChart
                series={compareSeries}
                height={320}
                xLabel="Global iteration"
                yLabel="Best χ² so far"
                logY={logY}
                ariaLabel="Overlaid convergence curves for compared runs"
              />
            )}
            {!compare.compatible_inputs && (
              <p className="field-hint">
                Runs used different inputs; convergence overlays compare optimisation behaviour, not identical structures.
                Profile overlays are disabled for incompatible inputs.
              </p>
            )}
          </Card>

          <Card
            title="Structures side by side"
            subtitle={
              compare.compatible_inputs
                ? 'Best structure CIF from each run in the shared viewer.'
                : 'Different inputs or datasets: structures are shown for inspection but are not directly comparable.'
            }
          >
            <div className="compare-structures">
              {compare.runs.map((run, index) => (
                <CompareStructure key={run.id} run={run} index={index} theme={theme} />
              ))}
            </div>
          </Card>

          <Card title="Profile comparison">
            {!compare.compatible_inputs ? (
              <Banner severity="info" title="Profile overlay hidden">
                Runs used different datasets or programs. Open each run's Results › Profile for its own observed vs
                calculated profile.
              </Banner>
            ) : compare.runs.every((run) => run.program === 'DASH') ? (
              <Banner severity="info" title="Profile overlay not yet available">
                The metrics table compares profile χ² and ratio to Pawley (DASH-only) for each run. A synced multi-run
                profile overlay is deferred; open each run's Results › Profile for its full observed/calculated profile.
              </Banner>
            ) : compare.runs.every((run) => run.program === 'DASH' || run.program === 'GSAS-II') ? (
              <Banner severity="info" title="Multi-run profile overlay deferred">
                Profile χ² optimisation and ratio to Pawley are DASH-only. Open each run's Results › Profile for its own
                profile: observed vs calculated DASH profiles, or the static profile extracted from a GSAS-II .gpx
                input.
              </Banner>
            ) : (
              <Banner severity="info" title="Profile views not available for every program">
                Profile views are available for DASH data and GSAS-II projects; at least one selected run used another
                program. Open each DASH or GSAS-II run's Results › Profile individually.
              </Banner>
            )}
          </Card>
        </div>
      ) : null}
    </div>
  );
}

function CompareStructure({
  run,
  index,
  theme,
}: {
  run: RunSnapshot;
  index: number;
  theme: 'light' | 'dark';
}) {
  const [structure, setStructure] = useState<StructureResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getStructure(run.id, undefined, true)
      .then((response) => {
        if (!cancelled) setStructure(response);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'No structure CIF available.');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [run.id]);

  return (
    <div className="compare-structure-card">
      <div className="compare-structure-head">
        <span className="compare-run-head">
          <span className="color-dot" style={{ background: runColor(index) }} />
          Run {String.fromCharCode(65 + index)} · {run.name}
        </span>
        <Badge tone="neutral">best χ² {formatChi(run.best_chisqd)}</Badge>
      </div>
      <StructureViewer
        cif={structure?.cif ?? null}
        loading={loading}
        error={error}
        showCell
        styleMode="sphere-stick"
        height={300}
        theme={theme}
        emptyMessage="No completed structure CIF for this run."
        ariaLabel={`Structure for run ${String.fromCharCode(65 + index)} ${run.name}`}
      />
      <div className="compare-structure-meta">
        <span className="mono">
          {run.program} · {run.resolved_backend ?? '—'} · {run.device ?? '—'}
        </span>
        <Link to={`/results/${run.id}`} className="text-link">
          Open results <Icon name="arrow-right" size={13} />
        </Link>
      </div>
    </div>
  );
}
