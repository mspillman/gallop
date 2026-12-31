import { useEffect, useMemo, useState } from 'react';
import { api } from '../../api';
import { useApp } from '../../state';
import { Banner, Button, Drawer, Field, SelectInput, Spinner, Toggle } from '../../components/ui';
import { Icon } from '../../components/Icon';
import type { Issue, SettingsDocument, SettingsImportResult } from '../../types';
import { formatValue, mergeLaunchOptions, mergeSelectedPaths } from '../../utils';

export function ImportDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { draft, updateDraft, pushToast, schema } = useApp();
  const [documents, setDocuments] = useState<SettingsDocument[]>([]);
  const [selectedId, setSelectedId] = useState('default');
  const [result, setResult] = useState<SettingsImportResult | null>(null);
  const [selectedPaths, setSelectedPaths] = useState<Set<string>>(new Set());
  const [applyLaunch, setApplyLaunch] = useState(true);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [importing, setImporting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [errorIssues, setErrorIssues] = useState<Issue[]>([]);

  useEffect(() => {
    if (!open) return;
    setLoadingDocs(true);
    setError(null);
    setErrorIssues([]);
    api
      .listSettingsDocuments()
      .then((docs) => {
        setDocuments(docs);
        if (docs.length && !docs.find((doc) => doc.id === selectedId)) {
          setSelectedId(docs[0].id);
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : 'Could not load settings documents.'))
      .finally(() => setLoadingDocs(false));
  }, [open]);

  useEffect(() => {
    if (!open) {
      setResult(null);
      setError(null);
      setErrorIssues([]);
    }
  }, [open]);

  const runImport = async (document: Record<string, any>) => {
    setImporting(true);
    setError(null);
    setErrorIssues([]);
    try {
      const imported = await api.importSettings(document, draft ?? undefined);
      setResult(imported);
      setSelectedPaths(new Set(imported.changed_fields.map((field) => field.path)));
      setApplyLaunch(true);
    } catch (err: any) {
      setResult(null);
      setError(err?.message ?? 'Could not import the settings document.');
      setErrorIssues(Array.isArray(err?.issues) ? err.issues : []);
    } finally {
      setImporting(false);
    }
  };

  const handleSelectDocument = (id: string) => {
    setSelectedId(id);
    const doc = documents.find((item) => item.id === id);
    if (!doc) return;
    void runImport({
      schema_version: doc.schema_version,
      name: doc.name,
      run_settings: doc.settings,
      launch_options: doc.launch,
    });
  };

  const handleFile = async (file: File | null) => {
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      await runImport(parsed);
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? `Could not read JSON: ${err.message}` : 'Could not read JSON file.');
      setErrorIssues([]);
    }
  };

  const sections = useMemo(() => {
    if (!result) return [];
    const grouped = new Map<string, { title: string; fields: SettingsImportResult['changed_fields'] }>();
    for (const field of result.changed_fields) {
      const section = field.path.split('.')[0];
      const title = schema?.sections.find((item) => item.id === section)?.title ?? section;
      if (!grouped.has(section)) grouped.set(section, { title, fields: [] });
      grouped.get(section)!.fields.push(field);
    }
    return Array.from(grouped.entries());
  }, [result, schema]);

  const togglePath = (path: string) => {
    setSelectedPaths((current) => {
      const next = new Set(current);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });
  };

  const apply = () => {
    if (!draft || !result) return;
    const merged = mergeSelectedPaths(draft.settings, result.settings, Array.from(selectedPaths));
    updateDraft((next) => {
      next.settings = merged;
      if (applyLaunch) {
        next.launch = mergeLaunchOptions(next.launch, result.launch, schema?.launch_defaults);
      }
      next.preset_id = null;
    });
    pushToast(
      `Applied ${selectedPaths.size} setting${selectedPaths.size === 1 ? '' : 's'}${applyLaunch ? ' and launch options' : ''}.`,
      'success',
    );
    onClose();
  };

  return (
    <Drawer
      open={open}
      onClose={onClose}
      title="Import settings"
      subtitle="Choose a saved settings document or upload a JSON settings file. A grouped diff preview is shown before anything is applied."
      width={540}
      footer={
        <>
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            icon="check"
            disabled={!result || (selectedPaths.size === 0 && !applyLaunch)}
            onClick={apply}
          >
            Apply selected {selectedPaths.size > 0 ? `(${selectedPaths.size})` : ''}
          </Button>
        </>
      }
    >
      <div className="stack-md">
        <div className="import-source-grid">
          <Field label="Saved settings document" htmlFor="import-doc">
            <div className="row-gap-sm">
              <SelectInput
                id="import-doc"
                value={selectedId}
                onChange={handleSelectDocument}
                disabled={loadingDocs || importing}
                options={documents.map((doc) => ({
                  value: doc.id,
                  label: `${doc.name}${doc.source === 'builtin' ? ' (built-in)' : ''}`,
                }))}
              />
              {loadingDocs && <Spinner label="Loading settings documents" />}
            </div>
          </Field>
          <Field label="Or upload settings JSON" htmlFor="import-file">
            <input
              id="import-file"
              type="file"
              accept=".json,application/json"
              className="input file-input"
              onChange={(event) => void handleFile(event.target.files?.[0] ?? null)}
            />
          </Field>
        </div>
        <p className="field-hint">
          New documents contain <code>run_settings</code> and <code>launch_options</code>. Legacy{' '}
          <code>run_settings</code> + <code>ui_state</code> documents are migrated with a preview; restraint strings
          convert to typed restraints.
        </p>

        {importing && (
          <div className="inline-loading">
            <Spinner size={18} /> Parsing settings document…
          </div>
        )}
        {error && (
          <Banner severity="danger" title="Import failed">
            <div className="stack-xs">
              <span>{error}</span>
              {errorIssues.length > 0 && (
                <ul className="plain-list">
                  {errorIssues.map((issue, index) => (
                    <li key={index}>{issue.message}</li>
                  ))}
                </ul>
              )}
            </div>
          </Banner>
        )}
        {result && (
          <>
            {result.migrated_legacy && (
              <Banner severity="warning" title="Legacy document migrated">
                Launch options and restraint rows were converted from the old <code>ui_state</code> format.
              </Banner>
            )}
            {result.issues
              .filter((issue) => issue.code !== 'legacy_settings_migrated')
              .map((issue, index) => (
                <Banner key={index} severity={issue.severity === 'error' ? 'danger' : 'info'}>
                  {issue.message}
                </Banner>
              ))}
            {result.changed_fields.length === 0 ? (
              <Banner severity="info" title="No setting differences">
                The imported settings match the current draft run. Launch options can still be applied below.
              </Banner>
            ) : (
              <div className="import-diff">
                <div className="import-diff-head">
                  <strong>
                    {result.changed_fields.length} changed field{result.changed_fields.length === 1 ? '' : 's'}
                  </strong>
                  <div className="row-gap-sm">
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => setSelectedPaths(new Set(result.changed_fields.map((f) => f.path)))}
                    >
                      Select all
                    </Button>
                    <Button size="sm" variant="ghost" onClick={() => setSelectedPaths(new Set())}>
                      Select none
                    </Button>
                  </div>
                </div>
                {sections.map(([sectionId, group]) => (
                  <div key={sectionId} className="import-section">
                    <div className="import-section-title">{group.title}</div>
                    {group.fields.map((field) => (
                      <label key={field.path} className="import-row">
                        <input
                          type="checkbox"
                          checked={selectedPaths.has(field.path)}
                          onChange={() => togglePath(field.path)}
                        />
                        <span className="import-row-label">
                          <strong>{field.label}</strong>
                          <span className="mono import-path">{field.path}</span>
                        </span>
                        <span className="import-values mono">
                          <span className="import-current">{formatValue(field.current)}</span>
                          <Icon name="arrow-right" size={13} />
                          <span className="import-new">{formatValue(field.imported)}</span>
                        </span>
                      </label>
                    ))}
                  </div>
                ))}
              </div>
            )}
            <Toggle
              checked={applyLaunch}
              onChange={setApplyLaunch}
              label="Apply imported launch options"
              description="Structure name, profile χ², step size, trajectory saving and memory warm-up."
            />
          </>
        )}
      </div>
    </Drawer>
  );
}
