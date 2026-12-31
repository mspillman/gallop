import { useEffect, useState } from 'react';
import { api, ApiError } from '../api';
import { useApp } from '../state';
import { Banner, Button, Field, IssueList, Modal, TextInput, Toggle } from './ui';
import type { Issue } from '../types';

export function SavePresetModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { draft, reloadPresets, updateDraft, pushToast } = useApp();
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [overwrite, setOverwrite] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [issues, setIssues] = useState<Issue[]>([]);

  useEffect(() => {
    if (!open) return;
    setError(null);
    setIssues([]);
    setOverwrite(false);
    setName('');
    setDescription('');
  }, [open]);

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
      const preset = await api.createPreset({
        name: name.trim(),
        description: description.trim(),
        settings: draft.settings,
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
