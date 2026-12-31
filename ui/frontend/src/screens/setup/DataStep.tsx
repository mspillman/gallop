import { useRef, useState } from 'react';
import { api } from '../../api';
import { useApp } from '../../state';
import { Link } from '../../router';
import { Badge, Banner, Button, Card, EmptyState, IconButton, StatTile } from '../../components/ui';
import { Icon } from '../../components/Icon';
import { PatternPreviewChart } from '../../components/Charts';
import type { DataPreview, FileRef, Issue, Program } from '../../types';
import {
  formatBytes,
  formatCompact,
  formatNumber,
  gsasGpxFiles,
  isGsasPickleAcknowledged,
  programExtensions,
  programRequiredFiles,
  pruneGsasPickleAcknowledgements,
  roleLabel,
  setGsasPickleAcknowledgement,
} from '../../utils';

const PROGRAMS: { id: Program; tag?: string; description: string }[] = [
  { id: 'DASH', description: 'Pawley refinement from DASH (.sdi with .hcv, .pik, .tic and .dsl).' },
  { id: 'GSAS-II', description: 'GSAS-II project file (.gpx). Python pickle — trusted sources only.' },
  { id: 'TOPAS', tag: 'Experimental', description: 'TOPAS Pawley output (.out).' },
  { id: 'SHELX', tag: 'Experimental', description: 'Single-crystal HKLF 4 reflections (.hkl) with .cif or .ins cell/space group.' },
];

const KIND_BY_PROGRAM: Record<Program, Set<string>> = {
  DASH: new Set(['dash_sdi', 'zmatrix', 'dash_hcv', 'dash_pik', 'dash_tic', 'dash_dsl', 'dbf_mdb', 'settings_json']),
  'GSAS-II': new Set(['gsas_gpx_pickle', 'zmatrix', 'dbf_mdb', 'settings_json']),
  TOPAS: new Set(['topas_out', 'zmatrix', 'dbf_mdb', 'settings_json']),
  SHELX: new Set(['shelx_hkl', 'shelx_ins', 'shelx_cif', 'zmatrix', 'dbf_mdb', 'settings_json']),
};

export function DataStep({ onNext }: { onNext: () => void }) {
  const { draft, updateDraft, validation, workspaceId, pushToast, flushSave, applyDraft } = useApp();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState<string[]>([]);
  const [uploadErrors, setUploadErrors] = useState<string[]>([]);
  const [uploadWarnings, setUploadWarnings] = useState<string[]>([]);

  if (!draft) return null;
  const required = programRequiredFiles(draft.program);
  const extensions = programExtensions(draft.program);
  const issues: Issue[] = validation?.issues ?? [];
  const dataPreview: DataPreview | null = validation?.data_preview ?? null;
  const previewX = dataPreview?.x ?? [];
  const previewObserved = dataPreview?.observed ?? [];
  const hasProfileData = Boolean(
    dataPreview &&
      dataPreview.profile_available !== false &&
      previewX.length > 0 &&
      previewObserved.length > 0,
  );
  const twoThetaStart = dataPreview?.x_min ?? previewX[0] ?? null;
  const twoThetaEnd = dataPreview?.x_max ?? previewX[previewX.length - 1] ?? null;
  const pointCount = dataPreview?.n_points ?? (previewX.length || null);
  const wavelength = dataPreview?.wavelength ?? validation?.structure?.wavelength ?? null;
  const resolution = dataPreview?.resolution ?? validation?.structure?.resolution ?? null;
  const reflectionsSelected =
    dataPreview?.reflections_selected ??
    validation?.structure?.reflections_selected ??
    validation?.planned?.reflections_selected ??
    null;
  const reflectionsAvailable =
    dataPreview?.reflections_available ??
    validation?.structure?.reflections_available ??
    validation?.planned?.reflections_available ??
    null;
  const pawleyChiSq = dataPreview?.pawley_chi_sq ?? validation?.structure?.pawley_chi_sq ?? null;
  const gpxFiles = gsasGpxFiles(draft.files);
  const gsasAcknowledged = isGsasPickleAcknowledged(draft.acknowledgements, draft.files);
  const hasGpx = gpxFiles.length > 0;
  const showTrust = draft.program === 'GSAS-II' || hasGpx;

  const handleFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (!files.length || !workspaceId) return;
    setUploadErrors([]);
    for (const file of files) {
      setUploading((current) => [...current, file.name]);
      try {
        const { file: stored, warnings = [] } = await api.uploadFile(workspaceId, draft.program, file);
        if (warnings.length > 0) {
          setUploadWarnings((current) => Array.from(new Set([...current, ...warnings])));
          for (const warning of warnings) pushToast(warning, 'warning');
        }
        const singleRoles = ['primary', 'hkl', 'cell', 'mdb', 'settings'];
        updateDraft((next) => {
          if (next.files.some((item) => item.file_id === stored.file_id)) {
            next.files = next.files.map((item) =>
              item.file_id === stored.file_id ? stored : item,
            );
          } else if (singleRoles.includes(stored.role)) {
            next.files = next.files.filter((item) => item.role !== stored.role);
            next.files.push(stored);
          } else {
            next.files.push(stored);
          }
          next.acknowledgements = pruneGsasPickleAcknowledgements(next.acknowledgements, next.files);
        });
      } catch (error: any) {
        setUploadErrors((current) => [
          ...current,
          `${file.name}: ${error?.message ?? 'Upload failed.'}`,
        ]);
      } finally {
        setUploading((current) => current.filter((name) => name !== file.name));
      }
    }
  };

  const handleProgramChange = (program: Program) => {
    if (!draft || program === draft.program) return;
    const allowed = KIND_BY_PROGRAM[program];
    const removed = draft.files.filter((file) => !allowed.has(file.kind)).length;
    updateDraft((next) => {
      next.program = program;
      next.files = next.files.filter((file) => KIND_BY_PROGRAM[program].has(file.kind));
      next.h_torsion_choice = null;
      next.acknowledgements = pruneGsasPickleAcknowledgements(next.acknowledgements, next.files);
      if (program !== 'DASH') next.launch.profile = false;
    });
    if (removed > 0) {
      pushToast(
        `Switched to ${program}; removed ${removed} file${removed === 1 ? '' : 's'} that do not apply to this program.`,
        'info',
      );
    }
  };

  const handleRemove = async (file: FileRef) => {
    if (!workspaceId) return;
    try {
      await flushSave();
      const envelope = await api.deleteFile(workspaceId, file.file_id);
      const acknowledgements = pruneGsasPickleAcknowledgements(
        envelope.draft.acknowledgements,
        envelope.draft.files,
      );
      await applyDraft({
        ...envelope,
        draft:
          acknowledgements.length === envelope.draft.acknowledgements.length
            ? envelope.draft
            : { ...envelope.draft, acknowledgements },
      });
      pushToast(`Removed ${file.original_name}. Past runs keep their own snapshots.`, 'info');
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not remove the file.', 'error');
    }
  };

  const fileStatus = (file: FileRef): { tone: 'error' | 'warning' | 'ok'; text: string } => {
    const fileIssues = issues.filter((issue) => issue.file_id === file.file_id);
    if (fileIssues.some((issue) => issue.severity === 'error')) {
      return { tone: 'error', text: fileIssues.find((issue) => issue.severity === 'error')!.message };
    }
    if (fileIssues.some((issue) => issue.severity === 'warning')) {
      return { tone: 'warning', text: fileIssues.find((issue) => issue.severity === 'warning')!.message };
    }
    return { tone: 'ok', text: 'Parsed / ready' };
  };

  return (
    <div className="step-content">
      <Card
        title="Pawley refinement program"
        subtitle="Choose the source of the Pawley refinement or single-crystal data. Required files and accepted formats adapt to the selection."
      >
        <div className="program-grid" role="radiogroup" aria-label="Pawley refinement program">
          {PROGRAMS.map((program) => {
            const active = draft.program === program.id;
            const info = programRequiredFiles(program.id);
            return (
              <button
                key={program.id}
                type="button"
                role="radio"
                aria-checked={active}
                className={`program-card ${active ? 'is-active' : ''}`}
                onClick={() => handleProgramChange(program.id)}
              >
                <div className="program-head">
                  <span className="program-radio" aria-hidden="true" />
                  <strong>{program.id}</strong>
                  {program.tag && <Badge tone="warning">{program.tag}</Badge>}
                </div>
                <p>{program.description}</p>
                <div className="program-required">
                  {info.required.slice(0, 2).map((item) => (
                    <span key={item}>
                      <Icon name="check" size={12} /> {item}
                    </span>
                  ))}
                </div>
              </button>
            );
          })}
        </div>
        {showTrust && (
          <div className="trust-notice">
            <Banner
              severity="warning"
              title="GSAS-II .gpx is a Python pickle stream"
            >
              <p>
                Opening a <code>.gpx</code> file can execute arbitrary Python code. Only continue with files from a
                trusted source. Structure preview is skipped until this notice is acknowledged.
              </p>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={gsasAcknowledged}
                  disabled={gpxFiles.length === 0}
                  onChange={(event) => {
                    const checked = event.target.checked;
                    updateDraft((next) => {
                      next.acknowledgements = setGsasPickleAcknowledgement(
                        next.acknowledgements,
                        next.files,
                        checked,
                      );
                    });
                  }}
                />
                <span>
                  I trust {gpxFiles.length > 1 ? 'these .gpx sources' : 'this .gpx source'} and accept the pickle
                  security notice for this run
                  {gpxFiles.length > 0 ? ` (${gpxFiles.map((item) => item.original_name).join(', ')})` : ''}.
                </span>
              </label>
            </Banner>
          </div>
        )}
      </Card>

      <Card
        title="Input files"
        subtitle={`Accepted for ${draft.program}: ${extensions.join(', ')}`}
        actions={
          <Button
            variant="secondary"
            icon="upload"
            onClick={() => inputRef.current?.click()}
            disabled={uploading.length > 0}
          >
            Browse files
          </Button>
        }
      >
        <div
          className={`dropzone ${dragging ? 'is-dragging' : ''}`}
          role="button"
          tabIndex={0}
          aria-label={`Drop or select ${draft.program} files to upload`}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(event) => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault();
              inputRef.current?.click();
            }
          }}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            void handleFiles(event.dataTransfer.files);
          }}
        >
          <label htmlFor="file-upload-input" className="sr-only">
            Upload {draft.program} files
          </label>
          <input
            ref={inputRef}
            id="file-upload-input"
            type="file"
            multiple
            accept={extensions.join(',')}
            className="sr-only"
            onChange={(event) => {
              if (event.target.files) void handleFiles(event.target.files);
              event.target.value = '';
            }}
          />
          <div className="dropzone-icon">
            <Icon name="upload" size={22} />
          </div>
          <div className="dropzone-text">
            <strong>Drop files here or use Browse files</strong>
            <span>
              Required: {required.required.join(' · ')}
            </span>
            <span className="dropzone-optional">
              Optional: {required.optional.join(' · ')} — .dbf seeds torsions from MDB distributions.
            </span>
          </div>
        </div>

        {uploading.length > 0 && (
          <div className="upload-progress" role="status">
            <Icon name="upload" size={14} /> Uploading {uploading.join(', ')}…
          </div>
        )}
        {uploadErrors.length > 0 && (
          <Banner severity="danger" title="Some files were not accepted">
            <ul className="plain-list">
              {uploadErrors.map((message) => (
                <li key={message}>{message}</li>
              ))}
            </ul>
          </Banner>
        )}
        {uploadWarnings.length > 0 && (
          <Banner severity="warning" title="Atom labels auto-renamed">
            <ul className="plain-list">
              {uploadWarnings.map((message) => (
                <li key={message}>{message}</li>
              ))}
            </ul>
          </Banner>
        )}

        {draft.files.length === 0 ? (
          <EmptyState
            icon="file"
            compact
            title="No files in this draft run yet"
            action={
              <Button variant="secondary" icon="upload" onClick={() => inputRef.current?.click()}>
                Browse files
              </Button>
            }
          >
            Drop a {draft.program} dataset and at least one <code>.zmatrix</code> fragment, or pick a packaged
            example from <Link to="/" className="text-link">Start</Link>. DASH datasets need the <code>.sdi</code> plus
            its <code>.hcv</code>, <code>.pik</code>, <code>.tic</code> and <code>.dsl</code> companions.
          </EmptyState>
        ) : (
          <div className="table-scroll">
            <table className="data-table file-table">
              <thead>
                <tr>
                  <th>File</th>
                  <th>Role</th>
                  <th className="numeric">Size</th>
                  <th>Status</th>
                  <th>Source</th>
                  <th className="actions-col">
                    <span className="sr-only">Remove</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {draft.files.map((file) => {
                  const status = fileStatus(file);
                  return (
                    <tr key={file.file_id}>
                      <td>
                        <div className="file-cell">
                          <Icon name="file" size={15} />
                          <span className="mono">{file.original_name}</span>
                        </div>
                        <div className="cell-sub mono" title={file.sha256}>
                          sha256 {file.sha256.slice(0, 12)}…
                        </div>
                      </td>
                      <td>
                        <Badge tone={file.role === 'primary' || file.role === 'hkl' || file.role === 'cell' ? 'primary' : 'neutral'}>
                          {roleLabel(file.role)}
                        </Badge>
                      </td>
                      <td className="numeric mono">{formatBytes(file.size)}</td>
                      <td>
                        <span className={`file-status file-status-${status.tone}`} title={status.text}>
                          <Icon
                            name={status.tone === 'ok' ? 'check-circle' : status.tone === 'warning' ? 'alert' : 'error'}
                            size={14}
                          />
                          {status.tone === 'ok' ? 'Ready' : status.tone === 'warning' ? 'Warning' : 'Error'}
                        </span>
                      </td>
                      <td>
                        <Badge tone={file.source === 'example' ? 'teal' : 'neutral'}>{file.source}</Badge>
                      </td>
                      <td className="actions-col">
                        <IconButton
                          icon="trash"
                          label={`Remove ${file.original_name}`}
                          size="sm"
                          onClick={() => void handleRemove(file)}
                        />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {draft.files.some((file) => file.role === 'supporting') && (
          <p className="field-hint">
            DASH companion files (.hcv/.pik/.tic/.dsl) are stored with the primary <code>.sdi</code> and restored under
            their original names inside each run snapshot.
          </p>
        )}
      </Card>

      <Card
        title="Data preview"
        subtitle="Observed PXRD pattern and dataset statistics parsed from the primary input. Inspect data quality here before refinement."
        actions={dataPreview?.program ? <Badge tone="neutral">{dataPreview.program}</Badge> : undefined}
      >
        {!dataPreview ? (
          <EmptyState icon="chart" compact title="Data preview pending">
            Upload and parse the primary data file to inspect the observed pattern, 2θ range, wavelength, reflection
            counts and Pawley χ².
          </EmptyState>
        ) : (
          <>
            <div className="mini-stats">
              <StatTile label="2θ start" value={formatNumber(twoThetaStart, 3)} unit="°" />
              <StatTile label="2θ end" value={formatNumber(twoThetaEnd, 3)} unit="°" />
              <StatTile label="Data points" value={formatCompact(pointCount)} />
              <StatTile
                label="Wavelength"
                value={wavelength != null ? formatNumber(wavelength, 5) : '—'}
                unit="Å"
              />
              <StatTile
                label="Resolution"
                value={resolution != null ? formatNumber(resolution, 3) : '—'}
                unit="Å"
                sub="lowest-resolution d-spacing"
              />
              <StatTile
                label="Reflections"
                value={`${formatCompact(reflectionsSelected)} / ${formatCompact(reflectionsAvailable)}`}
                sub="selected / available"
              />
              {pawleyChiSq != null && (
                <StatTile label="Pawley χ²" value={formatNumber(pawleyChiSq, 2)} />
              )}
            </div>
            {hasProfileData ? (
              <PatternPreviewChart
                x={previewX}
                observed={previewObserved}
                xLabel={dataPreview.x_label || '2θ (°)'}
              />
            ) : (
              <EmptyState icon="chart" compact title="Profile data unavailable for this program">
                {draft.program === 'DASH'
                  ? 'The primary data file did not expose an observed profile. Check the .sdi and its companion files above.'
                  : `Observed profile plotting is available for DASH data and GSAS-II projects; this run uses ${draft.program}.`}
              </EmptyState>
            )}
          </>
        )}
      </Card>

      <div className="step-footer-nav">
        <span />
        <Button variant="primary" iconAfter="arrow-right" onClick={onNext}>
          Continue to Structure
        </Button>
      </div>
    </div>
  );
}
