import { useEffect, useState } from 'react';
import { api, ApiError } from '../api';
import { useApp } from '../state';
import { Banner, Button, Field, IssueList, Modal, TextInput, Toggle } from './ui';
import type { Issue } from '../types';
import { deepClone } from '../utils';

export function SavePresetModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { draft, schema, reloadPresets, updateDraft, pushToast } = useApp();
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [overwrite, setOverwrite] = useState(false);
  const [includeRestraints, setIncludeRestraints] = useState(true);
  const [includeTemperature, setIncludeTemperature] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [issues, setIssues] = useState<Issue[]>([]);

  useEffect(() => {
    if (!open) return;
    setError(null);
    setIssues([]);
    setOverwrite(false);
    setIncludeRestraints(true);
    setIncludeTemperature(true);
    setName('');
    setDescription('');
  }, [open]);

  const restraintsCount = Array.isArray(draft?.settings.optimiser?.restraints)
    ? draft.settings.optimiser.restraints.length
    : 0;
  const hasRestraints = restraintsCount > 0;
  const temperature = Number(draft?.settings.structure?.temperature ?? 0);
  const hasTemperature = Number.isFinite(temperature) && temperature !== 0;

  const savePreset = async () => {
    if (!draft) return;
    if (!name.trim()) {
      setError('Enter a preset name.');
      return;
    }
    setSaving(true);
    setError(null);
    setIssues([]);
    try {
      const submittedSettings = deepClone(draft.settings);
      if (hasRestraints && !includeRestraints) {
        submittedSettings.optimiser = submittedSettings.optimiser ?? {};
        submittedSettings.optimiser.restraints = deepClone(
          schema?.defaults?.optimiser?.restraints ?? [],
        );
      }
      if (hasTemperature && !includeTemperature) {
        submittedSettings.structure = submittedSettings.structure ?? {};
        submittedSettings.structure.temperature = schema?.defaults?.structure?.temperature ?? 0;
      }
      const preset = await api.createPreset({
        name: name.trim(),
        description: description.trim(),
        settings: submittedSettings,
        launch: draft.launch,
        overwrite,
      });
      await reloadPresets();
      updateDraft((next) => {
        next.preset_id = preset.id;
      });
      onClose();
      pushToast(`Preset “${preset.name}” saved (${preset.changed_count} changed from default).`, 'success');
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
        setIssues(err.issues);
        if (err.extra?.code === 'overwrite_required') setOverwrite(true);
      } else {
        setError(err instanceof Error ? err.message : 'Could not save preset.');
      }
    } finally {
      setSaving(false);
    }
  };

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="Save as preset"
      size="md"
      footer={
        <>
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="primary" icon="check" loading={saving} onClick={() => void savePreset()}>
            Save preset
          </Button>
        </>
      }
    >
      <div className="stack-md">
        <p className="muted">
          Saves the current draft run's effective settings and launch options as a reusable preset in the library.
        </p>
        <Field label="Preset name" htmlFor="preset-name">
          <TextInput
            id="preset-name"
            value={name}
            onChange={setName}
            placeholder="e.g. Famotidine quick check"
            maxLength={80}
            autoFocus
          />
        </Field>
        <Field label="Description (optional)" htmlFor="preset-description">
          <TextInput
            id="preset-description"
            value={description}
            onChange={setDescription}
            placeholder="What is this preset for?"
          />
        </Field>
        {(hasRestraints || hasTemperature) && (
          <Banner
            severity="warning"
            title="This draft contains draft-specific structure data"
          >
            <p>
              Presets store full run settings. Applying this preset to another structure later can overwrite or
              remove restraints and collection temperature. Choose what to include in the saved preset below; the
              current draft is not changed.
            </p>
            <div className="stack-xs">
              {hasRestraints && (
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={includeRestraints}
                    onChange={(event) => setIncludeRestraints(event.target.checked)}
                  />
                  <span>
                    Include {restraintsCount} restraint{restraintsCount === 1 ? '' : 's'} in the saved preset
                    {includeRestraints ? '' : ' (saved with an empty restraint list)'}
                  </span>
                </label>
              )}
              {hasTemperature && (
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={includeTemperature}
                    onChange={(event) => setIncludeTemperature(event.target.checked)}
                  />
                  <span>
                    Include collection temperature ({temperature} K) in the saved preset
                    {includeTemperature ? '' : ' (saved as 0 K)'}
                  </span>
                </label>
              )}
            </div>
          </Banner>
        )}
        {error && (
          <Banner severity="danger" title="Could not save preset">
            <div className="stack-xs">
              <span>{error}</span>
              {issues.length > 0 && <IssueList issues={issues} compact />}
            </div>
          </Banner>
        )}
        {(error || overwrite) && (
          <Toggle
            checked={overwrite}
            onChange={setOverwrite}
            label="Overwrite an existing user preset with this name"
            description="Built-in presets are read-only and cannot be overwritten."
          />
        )}
      </div>
    </Modal>
  );
}
