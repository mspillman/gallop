import { api, triggerDownload } from '../api';
import type { RunSnapshot } from '../types';
import { Badge, Button, Card, IconButton } from './ui';
import { formatChi, formatNumber, markerLabel } from '../utils';

/**
 * Shared iteration summary table used by the Results viewer and the live run
 * monitor so both surfaces show the same columns and CIF actions.
 */
export function IterationsTable({
  run,
  onViewStructure,
}: {
  run: RunSnapshot;
  onViewStructure?: (index: number) => void;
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
            onClick={() =>
              triggerDownload(api.artifactUrl(run.id, convergenceCsv.key), convergenceCsv.filename)
            }
          >
            Download CSV
          </Button>
        )
      }
    >
      {(run.series ?? []).length === 0 ? (
        <p className="muted">No completed iterations yet.</p>
      ) : (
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
                <th className="numeric">Iteration time</th>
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
                    <td className="numeric mono">
                      {point.profile_chisqd != null ? formatNumber(point.profile_chisqd, 2) : '—'}
                    </td>
                    <td className="numeric mono">
                      {point.profile_ratio != null ? formatNumber(point.profile_ratio, 2) : '—'}
                    </td>
                    <td className="numeric mono">{formatNumber(point.elapsed_seconds, 2)}s</td>
                    <td className="numeric mono">
                      {point.iteration_seconds != null
                        ? `${formatNumber(point.iteration_seconds, 2)}s`
                        : '—'}
                    </td>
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
                        {onViewStructure && (
                          <Button
                            size="sm"
                            variant="ghost"
                            icon="cube"
                            onClick={() => onViewStructure(point.index)}
                          >
                            View
                          </Button>
                        )}
                        {artifact && (
                          <IconButton
                            icon="download"
                            label={`Download CIF for iteration ${point.index + 1}`}
                            size="sm"
                            onClick={() =>
                              triggerDownload(api.artifactUrl(run.id, artifact.key), artifact.filename)
                            }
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
      )}
    </Card>
  );
}
