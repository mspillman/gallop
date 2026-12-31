import { memo, useEffect, useRef, useState } from 'react';
import { api } from '../api';
import { ProfileChart, SwarmPlot } from './Charts';
import { StructureViewer } from './StructureViewer';
import { Badge, Card, EmptyState, Spinner, Tabs } from './ui';
import type { ProfileSeries, StructureResponse, SwarmSeries } from '../types';
import { formatChi, formatNumber } from '../utils';
import './live-plots.css';

interface LoadState<T> {
  data: T | null;
  index: number | null;
  loading: boolean;
  error: string | null;
}

function emptyLoad<T>(): LoadState<T> {
  return { data: null, index: null, loading: false, error: null };
}

function cacheKey(runId: string, index: number): string {
  return `${runId}:${index}`;
}

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

type LivePlotTab = 'live-swarm' | 'live-profile' | 'live-structure';

const MemoSwarmPlot = memo(SwarmPlot);
const MemoProfileChart = memo(ProfileChart);
const MemoStructureViewer = memo(StructureViewer);

export interface LivePlotsProps {
  runId: string;
  program?: string | null;
  latestIndex: number | null;
  bestIndex: number | null;
  bestChisqd?: number | null;
  theme: 'light' | 'dark';
  isActive: boolean;
  hideHydrogens?: boolean;
}

function PanelMeta({
  state,
  targetIndex,
  loadingText,
  noun,
}: {
  state: LoadState<unknown>;
  targetIndex: number;
  loadingText: string;
  noun: string;
}) {
  const shownIndex = state.index ?? targetIndex;
  return (
    <>
      <div className="live-plots-meta">
        <span className="live-plot-index">Iteration #{shownIndex + 1}</span>
        {state.loading && (
          <span className="live-plot-updating" role="status">
            <Spinner size={12} />
            {state.data && state.index != null && state.index !== targetIndex
              ? `Updating to iteration #${targetIndex + 1}…`
              : loadingText}
          </span>
        )}
      </div>
      {state.error && state.data && (
        <p className="live-plot-error" role="status">
          {state.error} Showing the previous {noun} (iteration #{shownIndex + 1}).
        </p>
      )}
    </>
  );
}

function SwarmPanel({
  state,
  targetIndex,
  logScale,
  onLogScaleChange,
  view,
  onViewChange,
  sortByBest,
  onSortByBestChange,
}: {
  state: LoadState<SwarmSeries>;
  targetIndex: number | null;
  logScale: boolean;
  onLogScaleChange: (log: boolean) => void;
  view: 'strip' | 'density';
  onViewChange: (view: 'strip' | 'density') => void;
  sortByBest: boolean;
  onSortByBestChange: (sort: boolean) => void;
}) {
  if (targetIndex == null) {
    return (
      <EmptyState icon="list" compact title="Waiting for the first completed iteration">
        Swarm distributions are written after each iteration completes.
      </EmptyState>
    );
  }
  if (!state.data) {
    if (state.error && !state.loading) {
      return (
        <EmptyState icon="list" compact title="Swarm series unavailable">
          {state.error}
        </EmptyState>
      );
    }
    return (
      <div className="live-plot-waiting" role="status">
        <Spinner size={16} label="Loading swarm plot" />
        <span>Loading swarm distribution for iteration #{targetIndex + 1}…</span>
      </div>
    );
  }
  const data = state.data;
  return (
    <>
      <PanelMeta
        state={state}
        targetIndex={targetIndex}
        loadingText={`Loading swarm distribution for iteration #${targetIndex + 1}…`}
        noun="swarm distribution"
      />
      <div className="live-plot-facts">
        <div>
          <dt>Best χ²</dt>
          <dd className="mono">{formatChi(data.best_chisqd)}</dd>
        </div>
        <div>
          <dt>Median (p50)</dt>
          <dd className="mono">{formatChi(data.percentiles?.p50)}</dd>
        </div>
        <div>
          <dt>Particles</dt>
          <dd className="mono">
            {data.sampled
              ? `Showing ${data.points.length.toLocaleString()} of ${data.total_particles.toLocaleString()} particles (sampled view)`
              : `${data.total_particles.toLocaleString()} particles`}
            {' · '}
            {data.n_swarms} swarm{data.n_swarms === 1 ? '' : 's'}
          </dd>
        </div>
      </div>
      <div className="chart-controls live-swarm-view">
        <button
          type="button"
          className={`chart-toggle${view === 'strip' ? ' is-on' : ''}`}
          aria-pressed={view === 'strip'}
          onClick={() => onViewChange('strip')}
        >
          Strip (sampled)
        </button>
        <button
          type="button"
          className={`chart-toggle${view === 'density' ? ' is-on' : ''}`}
          aria-pressed={view === 'density'}
          onClick={() => onViewChange('density')}
        >
          Density (full)
        </button>
      </div>
      {view === 'strip' && data.sampled && (
        <p className="field-hint">
          Quantile sample: {data.points.length.toLocaleString()} representative particles of {data.total_particles.toLocaleString()}{' '}
          are plotted. Best χ² and percentiles use the full swarm; switch to Density for the full-swarm KDE.
        </p>
      )}
      {view === 'density' && (
        <p className="field-hint">
          Gaussian KDE curves are computed from the full particle swarm in log₁₀ χ² space, one line per
          sub-swarm (aggregated to all swarms above 8 swarms). Use Log χ² scale to switch the density x-axis
          between linear and log χ².
        </p>
      )}
      <MemoSwarmPlot
        data={data}
        view={view}
        logScale={logScale}
        onLogScaleChange={onLogScaleChange}
        sortByBest={sortByBest}
        onSortByBestChange={onSortByBestChange}
        height={270}
        maxHeight={360}
        ariaLabel={`Live swarm distribution for iteration ${(state.index ?? targetIndex) + 1}`}
      />
    </>
  );
}

function ProfilePanel({
  state,
  targetIndex,
}: {
  state: LoadState<ProfileSeries>;
  targetIndex: number | null;
}) {
  if (targetIndex == null) {
    return (
      <EmptyState icon="chart" compact title="Waiting for the first completed iteration">
        DASH observed/calculated profile plots appear after the first reflected iteration completes.
      </EmptyState>
    );
  }
  if (!state.data) {
    if (state.error && !state.loading) {
      return (
        <EmptyState icon="chart" compact title="Profile series unavailable">
          {state.error}
        </EmptyState>
      );
    }
    return (
      <div className="live-plot-waiting" role="status">
        <Spinner size={16} label="Loading profile plot" />
        <span>Loading profile for iteration #{targetIndex + 1}…</span>
      </div>
    );
  }
  const data = state.data;
  return (
    <>
      <PanelMeta
        state={state}
        targetIndex={targetIndex}
        loadingText={`Loading profile for iteration #${targetIndex + 1}…`}
        noun="profile"
      />
      <div className="live-plot-facts">
        <div>
          <dt>Profile χ²</dt>
          <dd className="mono">
            {data.stats.profile_chisqd != null ? formatNumber(data.stats.profile_chisqd, 2) : '—'}
          </dd>
        </div>
        <div>
          <dt>Intensity χ²</dt>
          <dd className="mono">{formatChi(data.stats.chisqd_int)}</dd>
        </div>
        <div>
          <dt>Ratio to Pawley</dt>
          <dd className="mono">{data.stats.ratio != null ? formatNumber(data.stats.ratio, 2) : '—'}</dd>
        </div>
        <div>
          <dt>Profile points</dt>
          <dd className="mono">{data.x.length.toLocaleString()}</dd>
        </div>
      </div>
      <MemoProfileChart
        data={data}
        height={300}
        ariaLabel={`Live observed and calculated profile for iteration ${(state.index ?? targetIndex) + 1}`}
      />
    </>
  );
}

function StructurePanel({
  state,
  targetIndex,
  bestChisqd,
  theme,
  viewKey,
}: {
  state: LoadState<StructureResponse>;
  targetIndex: number | null;
  bestChisqd?: number | null;
  theme: 'light' | 'dark';
  viewKey: string;
}) {
  if (targetIndex == null) {
    return (
      <EmptyState icon="cube" compact title="Waiting for the first structure">
        The best-structure CIF is written when the first iteration completes.
      </EmptyState>
    );
  }
  if (!state.data?.cif) {
    if (state.error && !state.loading) {
      return (
        <EmptyState icon="cube" compact title="Best structure unavailable">
          {state.error}
        </EmptyState>
      );
    }
    return (
      <div className="live-plot-waiting" role="status">
        <Spinner size={16} label="Loading best structure" />
        <span>Loading best structure CIF for iteration #{targetIndex + 1}…</span>
      </div>
    );
  }
  const shownIndex = state.index ?? targetIndex;
  return (
    <>
      <PanelMeta
        state={state}
        targetIndex={targetIndex}
        loadingText={`Loading best structure for iteration #${targetIndex + 1}…`}
        noun="structure"
      />
      <div className="live-plot-facts">
        <div>
          <dt>Best iteration</dt>
          <dd className="mono">#{shownIndex + 1}</dd>
        </div>
        <div>
          <dt>Best χ²</dt>
          <dd className="mono">{formatChi(bestChisqd)}</dd>
        </div>
        <div>
          <dt>CIF</dt>
          <dd className="mono">{state.data.filename}</dd>
        </div>
      </div>
      <MemoStructureViewer
        cif={state.data.cif}
        loading={false}
        error={null}
        showCell
        styleMode="sphere-stick"
        height={300}
        theme={theme}
        viewKey={viewKey}
        ariaLabel={`Live best structure for iteration ${shownIndex + 1}`}
        emptyMessage="Best structure CIF is not available yet."
      />
    </>
  );
}

export const LivePlots = memo(function LivePlots({
  runId,
  program,
  latestIndex,
  bestIndex,
  bestChisqd,
  theme,
  isActive,
  hideHydrogens = true,
}: LivePlotsProps) {
  const [tab, setTab] = useState<LivePlotTab>('live-swarm');
  const [swarmLogScale, setSwarmLogScale] = useState(false);
  const [swarmView, setSwarmView] = useState<'strip' | 'density'>('strip');
  const [swarmSort, setSwarmSort] = useState(true);
  const [swarmState, setSwarmState] = useState<LoadState<SwarmSeries>>(() => emptyLoad());
  const [profileState, setProfileState] = useState<LoadState<ProfileSeries>>(() => emptyLoad());
  const [structureState, setStructureState] = useState<LoadState<StructureResponse>>(() => emptyLoad());
  const swarmCache = useRef(new Map<string, SwarmSeries>());
  const profileCache = useRef(new Map<string, ProfileSeries>());
  const structureCache = useRef(new Map<string, StructureResponse>());
  const profileAvailable = program === 'DASH';

  useEffect(() => {
    if (!profileAvailable && tab === 'live-profile') setTab('live-swarm');
  }, [profileAvailable, tab]);

  // api.ts is frozen and exposes no AbortSignal: cleanup flags discard stale
  // in-flight responses so only the newest iteration request can update state.
  useEffect(() => {
    if (latestIndex == null) {
      setSwarmState(emptyLoad());
      return;
    }
    const key = cacheKey(runId, latestIndex);
    const cached = swarmCache.current.get(key);
    if (cached) {
      setSwarmState({ data: cached, index: latestIndex, loading: false, error: null });
      return;
    }
    let cancelled = false;
    setSwarmState((current) => ({ ...current, loading: true, error: null }));
    api
      .getSwarmSeries(runId, latestIndex)
      .then((data) => {
        if (cancelled) return;
        swarmCache.current.set(key, data);
        setSwarmState({ data, index: latestIndex, loading: false, error: null });
      })
      .catch((error) => {
        if (cancelled) return;
        setSwarmState((current) => ({
          ...current,
          loading: false,
          error: errorMessage(error, 'Swarm series is unavailable for this iteration.'),
        }));
      });
    return () => {
      cancelled = true;
    };
  }, [runId, latestIndex]);

  const profileIndex = profileAvailable ? latestIndex : null;
  useEffect(() => {
    if (profileIndex == null) {
      setProfileState(emptyLoad());
      return;
    }
    const key = cacheKey(runId, profileIndex);
    const cached = profileCache.current.get(key);
    if (cached) {
      setProfileState({ data: cached, index: profileIndex, loading: false, error: null });
      return;
    }
    let cancelled = false;
    setProfileState((current) => ({ ...current, loading: true, error: null }));
    api
      .getProfileSeries(runId, profileIndex)
      .then((data) => {
        if (cancelled) return;
        profileCache.current.set(key, data);
        setProfileState({ data, index: profileIndex, loading: false, error: null });
      })
      .catch((error) => {
        if (cancelled) return;
        setProfileState((current) => ({
          ...current,
          loading: false,
          error: errorMessage(error, 'Profile series is unavailable for this iteration.'),
        }));
      });
    return () => {
      cancelled = true;
    };
  }, [runId, profileIndex]);

  useEffect(() => {
    if (bestIndex == null) {
      setStructureState(emptyLoad());
      return;
    }
    const key = `${cacheKey(runId, bestIndex)}:${hideHydrogens ? 'noh' : 'all'}`;
    const cached = structureCache.current.get(key);
    if (cached) {
      setStructureState({ data: cached, index: bestIndex, loading: false, error: null });
      return;
    }
    let cancelled = false;
    setStructureState((current) => ({ ...current, loading: true, error: null }));
    api
      .getStructure(runId, bestIndex, hideHydrogens)
      .then((data) => {
        if (cancelled) return;
        structureCache.current.set(key, data);
        setStructureState({ data, index: bestIndex, loading: false, error: null });
      })
      .catch((error) => {
        if (cancelled) return;
        setStructureState((current) => ({
          ...current,
          loading: false,
          error: errorMessage(error, 'Best structure CIF is unavailable for this iteration.'),
        }));
      });
    return () => {
      cancelled = true;
    };
  }, [runId, bestIndex, hideHydrogens]);

  const tabs = [
    { id: 'live-swarm', label: 'Swarm', icon: 'list' as const },
    ...(profileAvailable ? [{ id: 'live-profile', label: 'Profile', icon: 'chart' as const }] : []),
    { id: 'live-structure', label: 'Best structure', icon: 'cube' as const },
  ];
  const activeTab: LivePlotTab = tab === 'live-profile' && !profileAvailable ? 'live-swarm' : tab;
  const updating = swarmState.loading || profileState.loading || structureState.loading;

  return (
    <Card
      title={isActive ? 'Live plots' : 'Latest plots'}
      subtitle={
        latestIndex != null
          ? `Latest completed iteration #${latestIndex + 1}. Swarm, profile and best-structure views refresh as iterations complete.`
          : 'Swarm, profile and best-structure views appear after the first completed iteration.'
      }
      className="live-plots-card"
      actions={
        <div className="live-plots-actions">
          {updating && (
            <span className="live-plot-updating" role="status">
              <Spinner size={12} /> Updating…
            </span>
          )}
          <Badge tone={isActive && latestIndex != null ? 'primary' : 'neutral'}>
            {latestIndex != null ? `Iteration ${latestIndex + 1}` : 'Waiting'}
          </Badge>
        </div>
      }
    >
      {latestIndex == null ? (
        <EmptyState icon="chart" compact title="Waiting for the first completed iteration">
          Live plots are fetched from completed iteration outputs and stay cached by iteration index.
        </EmptyState>
      ) : (
        <>
          <Tabs
            ariaLabel="Live plot views"
            value={activeTab}
            onChange={(id) => setTab(id as LivePlotTab)}
            tabs={tabs}
          />
          <div
            role="tabpanel"
            id={`panel-${activeTab}`}
            aria-labelledby={`tab-${activeTab}`}
            className="live-plots-panel"
          >
            {activeTab === 'live-swarm' && (
              <SwarmPanel
                state={swarmState}
                targetIndex={latestIndex}
                logScale={swarmLogScale}
                onLogScaleChange={setSwarmLogScale}
                view={swarmView}
                onViewChange={setSwarmView}
                sortByBest={swarmSort}
                onSortByBestChange={setSwarmSort}
              />
            )}
            {activeTab === 'live-profile' && <ProfilePanel state={profileState} targetIndex={latestIndex} />}
            {activeTab === 'live-structure' && (
              <StructurePanel
                state={structureState}
                targetIndex={bestIndex ?? latestIndex}
                bestChisqd={bestChisqd}
                theme={theme}
                viewKey={`${runId}:structure`}
              />
            )}
          </div>
        </>
      )}
    </Card>
  );
});
