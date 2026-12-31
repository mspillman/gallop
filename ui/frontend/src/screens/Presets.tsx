import { useState } from 'react';
import { api, triggerDownload } from '../api';
import { useApp } from '../state';
import { useRoute } from '../router';
import { Badge, Button, Card, IconButton, Modal } from '../components/ui';
import { SavePresetModal } from '../components/SavePresetModal';
import type { Preset } from '../types';
import { deepClone, formatCompact, mergeLaunchOptions } from '../utils';

export function PresetsScreen() {
  const { draft } = useApp();
  const [saveOpen, setSaveOpen] = useState(false);

  return (
    <div className="screen presets-screen">
      <header className="screen-head">
        <div>
          <h1>Presets</h1>
          <p className="screen-sub">
            Reusable bundles of run settings and launch options. Apply a preset to the current draft run, or save the
            current draft run as a new preset.
          </p>
        </div>
        <div className="head-actions">
          <Button variant="primary" icon="plus" disabled={!draft} onClick={() => setSaveOpen(true)}>
            Save current draft run as preset
          </Button>
        </div>
      </header>
      <PresetsSection />
      <SavePresetModal open={saveOpen} onClose={() => setSaveOpen(false)} />
    </div>
  );
}

export function PresetsSection() {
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
      next.launch = mergeLaunchOptions(next.launch, preset.launch, schema?.launch_defaults);
      next.preset_id = preset.id;
    });
    pushToast(`Applied preset “${preset.name}” to the draft run.`, 'success', {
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
                  Short demonstration values for illustrative flows; not domain-approved scientific presets.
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
                  <dd>
                    {preset.changed_count} field{preset.changed_count === 1 ? '' : 's'}
                  </dd>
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
                  Apply to draft run
                </Button>
                <Button
                  variant="secondary"
                  icon="download"
                  onClick={() =>
                    triggerDownload(`/api/v1/presets/${encodeURIComponent(preset.id)}/export`, `${preset.id}.json`)
                  }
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
