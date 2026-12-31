import { useEffect, useState } from 'react';
import { api, ApiError } from '../api';
import { useApp } from '../state';
import { Banner, Button, Field, IssueList, Modal, TextInput, Toggle } from './ui';
import type { Issue, LaunchOptions } from '../types';
import {
  LAUNCH_OPTION_KEYS,
  LAUNCH_OPTION_LABELS,
  deepClone,
  formatValue,
  valuesEqual,
} from '../utils';

export function SavePresetModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { draft, schema, reloadPresets, updateDraft, pushToast } = useApp();
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [overwrite, setOverwrite] = useState(false);
  const [overwriteRequired, setOverwriteRequired] = useState(false);
  const [includeRestraints, setIncludeRestraints] = useState(true);
  const [includeTemperature, setIncludeTemperature] = useState(true);
  const [includeStructureName, setIncludeStructureName] = useState(false);
  const [excludedLaunchKeys, setExcludedLaunchKeys] = useState<string[]>([]);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [issues, setIssues] = useState<Issue[]>([]);

  useEffect(() => {
    if (!open) return;
    setError(null);
    setIssues([]);
    setOverwrite(false);
    setOverwriteRequired(false);
    setIncludeRestraints(true);
    setIncludeTemperature(true);
    setIncludeStructureName(false);
    setExcludedLaunchKeys([]);
    setName('');
    setDescription('');
  }, [open]);

  const restraintsCount = Array.isArray(draft?.settings.optimiser?.restraints)
    ? draft.settings.optimiser.restraints.length
    : 0;
  const hasRestraints = restraintsCount > 0;
  const temperature = Number(draft?.settings.structure?.temperature ?? 0);
  const hasTemperature = Number.isFinite(temperature) && temperature !== 0;
  const launchDefaults: LaunchOptions = (schema?.launch_defaults ?? {
    structure_name: '',
    profile: false,
    step: 1,
    save_trajectories: false,
    memory_opt: false,
  }) as LaunchOptions;
  const structureName = draft?.launch.structure_name ?? '';
  const hasStructureName = Boolean(structureName.trim());
  const changedLaunchKeys = draft
    ? LAUNCH_OPTION_KEYS.filter(
        (key) => key !== 'structure_name' && !valuesEqual(draft.launch[key], launchDefaults[key]),
      )
    : [];
  const toggleLaunchKey = (key: string, included: boolean) => {
    setExcludedLaunchKeys((current) =>
      included ? current.filter((item) => item !== key) : Array.from(new Set([...current, key])),
    );
  };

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
      const submittedLaunch = deepClone(draft.launch);
      const launchRecord = submittedLaunch as unknown as Record<string, unknown>;
      if (!hasStructureName || !includeStructureName) {
        launchRecord.structure_name = launchDefaults.structure_name ?? '';
      }
      for (const key of excludedLaunchKeys) {
        launchRecord[key] = deepClone((launchDefaults as unknown as Record<string, unknown>)[key] ?? null);
      }
      const preset = await api.createPreset({
        name: name.trim(),
        description: description.trim(),
        settings: submittedSettings,
        launch: submittedLaunch,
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
        if (err.extra?.code === 'overwrite_required') setOverwriteRequired(true);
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
        {(hasStructureName || changedLaunchKeys.length > 0) && (
          <Banner severity="warning" title="Launch identity and launch options in this draft">
            <p>
              Presets also copy launch options. Applying this preset to another draft can change its structure name or
              launch behaviour. Choose what to include; the current draft is never changed by this choice.
            </p>
            <div className="stack-xs">
              {hasStructureName && (
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={includeStructureName}
                    onChange={(event) => setIncludeStructureName(event.target.checked)}
                  />
                  <span>
                    Include structure name “{structureName}” in the saved preset
                    {includeStructureName ? '' : ' (keeps each draft’s own name when applied)'}
                  </span>
                </label>
              )}
              {changedLaunchKeys.map((key) => {
                const included = !excludedLaunchKeys.includes(key);
                return (
                  <label key={key} className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={included}
                      onChange={(event) => toggleLaunchKey(key, event.target.checked)}
                    />
                    <span>
                      Include {LAUNCH_OPTION_LABELS[key] ?? key} ({formatValue(draft?.launch[key])}) in the saved
                      preset{included ? '' : ' (saved with the library default)'}
                    </span>
                  </label>
                );
              })}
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
        {(overwriteRequired || overwrite) && (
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
