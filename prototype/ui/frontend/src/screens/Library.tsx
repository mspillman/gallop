import { useCallback, useEffect, useState } from 'react';
import { api, ApiError, triggerDownload } from '../api';
import { useApp } from '../state';
import { useRoute } from '../router';
import {
  Badge,
  Banner,
  Button,
  Card,
  EmptyState,
  Field,
  IconButton,
  IssueList,
  Modal,
  Skeleton,
  Tabs,
  TextInput,
  Toggle,
} from '../components/ui';
import { Icon } from '../components/Icon';
import type { ExampleSummary, Issue, Preset, RunSnapshot, SettingsDocument } from '../types';
import {
  deepClone,
  formatBytes,
  formatChi,
  formatCompact,
  formatDateTime,
  formatDuration,
  getPath,
  roleLabel,
} from '../utils';

type LibrarySection = 'presets' | 'settings' | 'examples' | 'archives';

const SECTIONS: { id: LibrarySection; label: string; icon: any }[] = [
  { id: 'presets', label: 'Presets', icon: 'sparkle' },
  { id: 'settings', label: 'Settings documents', icon: 'sliders' },
  { id: 'examples', label: 'Examples', icon: 'database' },
  { id: 'archives', label: 'Archives', icon: 'library' },
];

export function LibraryScreen() {
  const { segments, navigate } = useRoute();
  const sectionSegment = segments[1] as LibrarySection | undefined;
  const section: LibrarySection = SECTIONS.some((item) => item.id === sectionSegment)
    ? (sectionSegment as LibrarySection)
    : 'presets';

  return (
    <div className="screen library-screen">
      <header className="screen-head">
        <div>
          <h1>Library</h1>
          <p className="screen-sub">
            Presets, saved settings documents, packaged examples and run archives — stored server-side in the workspace
            and library root.
          </p>
        </div>
      </header>
      <Tabs
        ariaLabel="Library sections"
        value={section}
        onChange={(id) => navigate(`/library/${id}`)}
        tabs={SECTIONS}
      />
      <div role="tabpanel" id={`panel-${section}`}>
        {section === 'presets' && <PresetsSection />}
        {section === 'settings' && <SettingsSection />}
        {section === 'examples' && <ExamplesSection />}
        {section === 'archives' && <ArchivesSection />}
      </div>
    </div>
  );
}

function PresetsSection() {
  const { presets, reloadPresets, draft, updateDraft, pushToast, schema } = useApp();
  const { navigate } = useRoute();
  const [deleting, setDeleting] = useState<Preset | null>(null);
  const [busy, setBusy] = useState(false);

  const applyPreset = (preset: Preset) => {
    if (!draft) return;
    const previousSettings = deepClone(draft.settings);
    const previousLaunch = deepClone(draft.launch);
    const previousPreset = draft.preset_id ?? null;
    updateDraft((next) => {
      next.settings = deepClone(preset.settings);
      next.launch = { ...next.launch, ...deepClone(preset.launch) };
      next.preset_id = preset.id;
    });
    pushToast(`Applied preset “${preset.name}” to the draft.`, 'success', {
      action: {
        label: 'Undo',
        onClick: () =>
          updateDraft((next) => {
            next.settings = previousSettings;
            next.launch = previousLaunch;
            next.preset_id = previousPreset;
          }),
      },
    });
    navigate('/setup/settings');
  };

  const deletePreset = async () => {
    if (!deleting) return;
    setBusy(true);
    try {
      await api.deletePreset(deleting.id);
      await reloadPresets();
      pushToast(`Deleted preset “${deleting.name}”.`, 'info');
      setDeleting(null);
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not delete preset.', 'error');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack-md">
      <Card
        title="Presets"
        subtitle="Built-in presets are read-only and always show their changes from Default.json. User presets are saved in the library root."
        actions={
          <Button variant="secondary" icon="sliders" onClick={() => navigate('/setup/settings')}>
            Edit & save preset in Setup
          </Button>
        }
      >
        <div className="library-grid">
          {presets.map((preset) => (
            <article key={preset.id} className="library-card">
              <div className="library-card-head">
                <h3>{preset.name}</h3>
                <div className="row-gap-sm">
                  <Badge tone={preset.source === 'builtin' ? 'neutral' : 'teal'}>
                    {preset.source === 'builtin' ? 'Built-in' : 'User'}
                  </Badge>
                  {preset.illustrative && <Badge tone="warning">Illustrative</Badge>}
                </div>
              </div>
              <p className="library-desc">{preset.description}</p>
              {preset.illustrative && (
                <p className="field-hint">
                  Short demonstration values for prototype flows; not domain-approved scientific presets.
                </p>
              )}
              <dl className="preset-spec">
                <div>
                  <dt>Plan</dt>
                  <dd>
                    {preset.settings.run?.n_GALLOP_runs} × {preset.settings.run?.n_GALLOP_iters} iterations ·{' '}
                    {preset.settings.optimiser?.optim}
                  </dd>
                </div>
                <div>
                  <dt>Particles</dt>
                  <dd>
                    {preset.settings.pso?.n_swarms} × {preset.settings.pso?.swarm_size} ={' '}
                    {formatCompact((preset.settings.pso?.n_swarms ?? 0) * (preset.settings.pso?.swarm_size ?? 0))}
                  </dd>
                </div>
                <div>
                  <dt>Learning rate</dt>
                  <dd>
                    {preset.settings.optimiser?.find_lr ? 'search' : `manual ${preset.settings.optimiser?.lr}`} ·{' '}
                    {preset.settings.optimiser?.learning_rate_schedule}
                  </dd>
                </div>
                <div>
                  <dt>Changed from default</dt>
                  <dd>{preset.changed_count} field{preset.changed_count === 1 ? '' : 's'}</dd>
                </div>
                {preset.changed_count > 0 && (
                  <div>
                    <dt>Fields</dt>
                    <dd className="mono changed-list">
                      {preset.changed_fields.map((path) => {
                        const label =
                          schema?.sections
                            .flatMap((item) => item.fields)
                            .find((field) => field.path === path)?.label ?? path;
                        return <span key={path}>{label}</span>;
                      })}
                    </dd>
                  </div>
                )}
              </dl>
              <div className="library-card-actions">
                <Button variant="primary" icon="check" onClick={() => applyPreset(preset)}>
                  Apply to draft
                </Button>
                <Button
                  variant="secondary"
                  icon="download"
                  onClick={() => triggerDownload(`/api/v1/presets/${encodeURIComponent(preset.id)}/export`, `${preset.id}.json`)}
                >
                  Export
                </Button>
                {preset.source === 'user' && (
                  <IconButton
                    icon="trash"
                    label={`Delete preset ${preset.name}`}
                    onClick={() => setDeleting(preset)}
                  />
                )}
              </div>
            </article>
          ))}
        </div>
      </Card>

      <Modal
        open={Boolean(deleting)}
        onClose={() => setDeleting(null)}
        title="Delete preset?"
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setDeleting(null)}>
              Cancel
            </Button>
            <Button variant="danger" icon="trash" loading={busy} onClick={() => void deletePreset()}>
              Delete preset
            </Button>
          </>
        }
      >
        <p>
          Permanently deletes the user preset “{deleting?.name}”. Runs that used it keep their own settings snapshot.
        </p>
      </Modal>
    </div>
  );
}

function SettingsSection() {
  const { draft, updateDraft, pushToast, schema } = useApp();
  const { navigate } = useRoute();
  const [documents, setDocuments] = useState<SettingsDocument[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saveOpen, setSaveOpen] = useState(false);
  const [docName, setDocName] = useState('');
  const [overwrite, setOverwrite] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [saveIssues, setSaveIssues] = useState<Issue[]>([]);
  const [deleting, setDeleting] = useState<SettingsDocument | null>(null);
  const [busy, setBusy] = useState(false);

  const loadDocuments = useCallback(async () => {
    try {
      const docs = await api.listSettingsDocuments();
      setDocuments(docs);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load settings documents.');
    }
  }, []);

  useEffect(() => {
    void loadDocuments();
  }, [loadDocuments]);

  const loadIntoDraft = (doc: SettingsDocument) => {
    updateDraft((next) => {
      next.settings = deepClone(doc.settings);
      next.launch = { ...next.launch, ...deepClone(doc.launch) };
      next.preset_id = null;
    });
    pushToast(`Loaded ${doc.name} into the current draft.`, 'success', {
      action: { label: 'Open Setup', onClick: () => navigate('/setup/settings') },
    });
    navigate('/setup/settings');
  };

  const saveDocument = async () => {
    if (!draft) return;
    if (!docName.trim()) {
      setSaveError('Enter a name for the settings document.');
      return;
    }
    setSaving(true);
    setSaveError(null);
    setSaveIssues([]);
    try {
      const saved = await api.createSettingsDocument({
        name: docName.trim(),
        settings: draft.settings,
        launch: draft.launch,
        overwrite,
      });
      pushToast(`Saved settings document ${saved.name}.`, 'success');
      setSaveOpen(false);
      await loadDocuments();
    } catch (err) {
      if (err instanceof ApiError) {
        setSaveError(err.message);
        setSaveIssues(err.issues);
        if (err.extra?.code === 'overwrite_required') setOverwrite(true);
      } else {
        setSaveError(err instanceof Error ? err.message : 'Could not save settings document.');
      }
    } finally {
      setSaving(false);
    }
  };

  const deleteDocument = async () => {
    if (!deleting) return;
    setBusy(true);
    try {
      await api.deleteSettingsDocument(deleting.id);
      pushToast(`Deleted settings document ${deleting.name}.`, 'info');
      setDeleting(null);
      await loadDocuments();
    } catch (err) {
      pushToast(err instanceof Error ? err.message : 'Could not delete settings document.', 'error');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack-md">
      <Card
        title="Settings documents"
        subtitle="Versioned JSON documents (schema_version 2) combining run settings and launch options. Legacy run_settings + ui_state files can be imported through Setup › Import settings with a preview."
        actions={
          <Button
            variant="primary"
            icon="plus"
            onClick={() => {
              setDocName('');
              setOverwrite(false);
              setSaveError(null);
              setSaveIssues([]);
              setSaveOpen(true);
            }}
          >
            Save current draft as document
          </Button>
        }
      >
        {error && <Banner severity="danger" title="Could not load settings documents">{error}</Banner>}
        {documents === null ? (
          <div className="stack-sm">
            <Skeleton height={58} />
            <Skeleton height={58} />
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Document</th>
                  <th>Source</th>
                  <th>Summary</th>
                  <th>Saved</th>
                  <th className="actions-col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((doc) => (
                  <tr key={doc.id}>
                    <td>
                      <div className="cell-title mono">{doc.name}</div>
                      <div className="cell-sub mono">{doc.id}</div>
                    </td>
                    <td>
                      <Badge tone={doc.source === 'builtin' ? 'neutral' : 'teal'}>{doc.source}</Badge>
                    </td>
                    <td>
                      {doc.settings.run?.n_GALLOP_runs} × {doc.settings.run?.n_GALLOP_iters} iterations ·{' '}
                      {formatCompact((doc.settings.pso?.n_swarms ?? 0) * (doc.settings.pso?.swarm_size ?? 0))} particles ·{' '}
                      {doc.settings.optimiser?.optim} · {doc.settings.optimiser?.find_lr ? 'LR search' : `lr ${doc.settings.optimiser?.lr}`}
                    </td>
                    <td>{formatDateTime(doc.saved_at)}</td>
                    <td className="actions-col">
                      <div className="row-actions">
                        <Button size="sm" variant="secondary" icon="check" onClick={() => loadIntoDraft(doc)}>
                          Load
                        </Button>
                        <IconButton
                          icon="download"
                          label={`Export ${doc.name}`}
                          size="sm"
                          onClick={() =>
                            triggerDownload(
                              `/api/v1/settings/documents/${encodeURIComponent(doc.id)}/export`,
                              doc.name.endsWith('.json') ? doc.name : `${doc.name}.json`,
                            )
                          }
                        />
                        {doc.source === 'user' && (
                          <IconButton
                            icon="trash"
                            label={`Delete ${doc.name}`}
                            size="sm"
                            onClick={() => setDeleting(doc)}
                          />
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Modal
        open={saveOpen}
        onClose={() => setSaveOpen(false)}
        title="Save settings document"
        size="md"
        footer={
          <>
            <Button variant="secondary" onClick={() => setSaveOpen(false)}>
              Cancel
            </Button>
            <Button variant="primary" icon="check" loading={saving} onClick={() => void saveDocument()}>
              Save document
            </Button>
          </>
        }
      >
        <div className="stack-md">
          <p className="muted">
            Saves the current draft's effective settings and launch options under the library root. Files are stored
            as <code>{'{schema_version: 2, run_settings, launch_options}'}</code>.
          </p>
          <Field label="Document name" htmlFor="doc-name">
            <TextInput
              id="doc-name"
              value={docName}
              onChange={setDocName}
              placeholder="e.g. famotidine-quick.json"
              maxLength={80}
            />
          </Field>
          {saveError && (
            <Banner severity="danger" title="Could not save settings document">
              <div className="stack-xs">
                <span>{saveError}</span>
                {saveIssues.length > 0 && <IssueList issues={saveIssues} compact />}
              </div>
            </Banner>
          )}
          {(saveError || overwrite) && (
            <Toggle
              checked={overwrite}
              onChange={setOverwrite}
              label="Overwrite an existing document with this name"
              description="Built-in Default.json is read-only."
            />
          )}
        </div>
      </Modal>

      <Modal
        open={Boolean(deleting)}
        onClose={() => setDeleting(null)}
        title="Delete settings document?"
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setDeleting(null)}>
              Cancel
            </Button>
            <Button variant="danger" icon="trash" loading={busy} onClick={() => void deleteDocument()}>
              Delete document
            </Button>
          </>
        }
      >
        <p>Permanently deletes “{deleting?.name}” from the library. Runs and drafts are unaffected.</p>
      </Modal>
    </div>
  );
}

function ExamplesSection() {
  const { examples, loadExample, pushToast } = useApp();
  const { navigate } = useRoute();
  const [loadingId, setLoadingId] = useState<string | null>(null);

  const useExample = async (example: ExampleSummary) => {
    setLoadingId(example.id);
    try {
      await loadExample(example.id);
      navigate('/setup/data');
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not load example.', 'error');
    } finally {
      setLoadingId(null);
    }
  };

  return (
    <Card
      title="Packaged examples"
      subtitle="Repo-owned DASH datasets shipped with GALLOP. No external datasets are used."
    >
      <div className="library-grid">
        {examples.map((example) => (
          <article key={example.id} className="library-card">
            <div className="library-card-head">
              <h3>{example.name}</h3>
              <Badge tone="primary">{example.programme}</Badge>
            </div>
            <p className="library-desc">{example.description}</p>
            <div className="example-meta">
              <Badge>{example.files.length} files</Badge>
              <Badge>{example.zmatrices.length} Z-matrix{example.zmatrices.length === 1 ? '' : 'es'}</Badge>
              <Badge>{example.total_dof ?? '—'} DoF</Badge>
              <Badge>{example.total_atoms ?? '—'} atoms</Badge>
            </div>
            <div className="table-scroll">
              <table className="data-table compact-table">
                <thead>
                  <tr>
                    <th>File</th>
                    <th>Role</th>
                    <th className="numeric">Size</th>
                  </tr>
                </thead>
                <tbody>
                  {example.files.map((file) => (
                    <tr key={file.filename}>
                      <td className="mono">{file.filename}</td>
                      <td>
                        <Badge tone="neutral">{roleLabel(file.role)}</Badge>
                      </td>
                      <td className="numeric mono">{formatBytes(file.size)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="library-card-actions">
              <Button
                variant="primary"
                icon="arrow-right"
                loading={loadingId === example.id}
                onClick={() => void useExample(example)}
              >
                Use example
              </Button>
            </div>
          </article>
        ))}
      </div>
    </Card>
  );
}

function ArchivesSection() {
  const { workspaceId, workspace, pushToast } = useApp();
  const { navigate } = useRoute();
  const [runs, setRuns] = useState<RunSnapshot[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!workspaceId) return;
    api
      .listRuns({ workspace: workspaceId })
      .then(setRuns)
      .catch((err) => setError(err instanceof Error ? err.message : 'Could not load run archives.'));
  }, [workspaceId]);

  return (
    <div className="stack-md">
      <Banner severity="info" title="Archives are run-scoped">
        Every completed, cancelled or failed run keeps its artifact folder and downloadable ZIP. Legacy{' '}
        <code>GALLOP_results/&lt;date&gt;/*.zip</code> folder browsing is deferred in this prototype; run archives are
        listed below for <strong>{workspace?.name ?? 'this workspace'}</strong>.
      </Banner>
      <Card
        title="Run archives"
        subtitle="Download the self-describing ZIP (CIFs, best CIF, settings/request snapshots, manifest, log, series)."
      >
        {error && <Banner severity="danger">{error}</Banner>}
        {runs === null ? (
          <div className="stack-sm">
            <Skeleton height={48} />
            <Skeleton height={48} />
          </div>
        ) : runs.length === 0 ? (
          <EmptyState icon="library" title="No archived runs yet">
            Completed runs and their artifacts will appear here.
          </EmptyState>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Status</th>
                  <th className="numeric">Best χ²</th>
                  <th className="numeric">Elapsed</th>
                  <th>Created</th>
                  <th className="actions-col">Archive</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => {
                  const archive = run.artifacts.find((item) => item.key === 'archive');
                  return (
                    <tr key={run.id}>
                      <td>
                        <div className="cell-title">{run.name}</div>
                        <div className="cell-sub mono">{run.id}</div>
                      </td>
                      <td>
                        <Badge
                          tone={
                            run.status === 'completed'
                              ? 'success'
                              : run.status === 'failed'
                                ? 'danger'
                                : 'neutral'
                          }
                        >
                          {run.status}
                        </Badge>
                      </td>
                      <td className="numeric mono">{formatChi(run.best_chisqd)}</td>
                      <td className="numeric mono">{formatDuration(run.elapsed_seconds)}</td>
                      <td>{formatDateTime(run.created_at)}</td>
                      <td className="actions-col">
                        <div className="row-actions">
                          <Button size="sm" variant="secondary" icon="chart" onClick={() => navigate(`/results/${run.id}`)}>
                            Results
                          </Button>
                          {archive ? (
                            <Button
                              size="sm"
                              variant="ghost"
                              icon="download"
                              onClick={() => triggerDownload(api.artifactUrl(run.id, archive.key), archive.filename)}
                            >
                              ZIP
                            </Button>
                          ) : (
                            <span className="muted">—</span>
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
    </div>
  );
}
