import { useMemo } from 'react';
import { useApp } from '../state';
import { Badge, Banner, Button, Modal } from './ui';
import type { Preset, SettingsFieldMeta } from '../types';
import { presetDiffRows, presetRemovalWarnings } from '../presetDiff';
import {
  LAUNCH_OPTION_LABELS,
  deepClone,
  formatValue,
  launchOptionChanges,
  mergeLaunchOptions,
} from '../utils';

/**
 * Shared preset preview/confirmation dialog used by both Setup and the Presets screen.
 * Shows preset changes, will-reset rows, launch-option diffs and destructive warnings
 * before applying; applying is undoable from the toast.
 */
export function PresetApplyModal({
  preset,
  onClose,
  onApplied,
}: {
  preset: Preset | null;
  onClose: () => void;
  onApplied?: () => void;
}) {
  const { draft, schema, updateDraft, pushToast } = useApp();
  const fieldMap = useMemo(() => {
    const map = new Map<string, SettingsFieldMeta>();
    for (const section of schema?.sections ?? []) {
      for (const field of section.fields) map.set(field.path, field);
    }
    return map;
  }, [schema]);
  if (!preset || !draft) return null;
  const settings = draft.settings;
  const defaults = schema?.defaults ?? {};
  const previewLaunchKeys = launchOptionChanges(preset.launch, schema?.launch_defaults);
  const presetRows = presetDiffRows(preset, settings, defaults, fieldMap);
  const presetWarnings = presetRemovalWarnings(preset, settings, draft.launch.structure_name);

  const applyPreset = () => {
    const previousSettings = deepClone(draft.settings);
    const previousLaunch = deepClone(draft.launch);
    const previousPreset = draft.preset_id ?? null;
    updateDraft((next) => {
      next.settings = deepClone(preset.settings);
      next.launch = mergeLaunchOptions(next.launch, preset.launch, schema?.launch_defaults);
      next.preset_id = preset.id;
    });
    onClose();
    pushToast(`Applied preset “${preset.name}”.`, 'success', {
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
    onApplied?.();
  };

  return (
    <Modal
      open
      onClose={onClose}
      title={`Apply preset · ${preset.name}`}
      size="lg"
      footer={
        <>
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="primary" icon="check" onClick={applyPreset}>
            Apply preset
          </Button>
        </>
      }
    >
      <div className="stack-md">
        <p className="muted">{preset.description}</p>
        {preset.illustrative && (
          <Banner severity="warning" title="Illustrative preset">
            These values are short, non-production demonstration values and have not been approved as scientific
            presets.
          </Banner>
        )}
        {presetWarnings.length > 0 && (
          <Banner severity="warning" title="Applying this preset will reset current work">
            <ul className="plain-list">
              {presetWarnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          </Banner>
        )}
        {previewLaunchKeys.length > 0 && (
          <Banner severity="info" title="Launch options included">
            <ul className="plain-list">
              {previewLaunchKeys.map((key) => (
                <li key={key}>
                  <strong>{LAUNCH_OPTION_LABELS[key] ?? key}</strong>:{' '}
                  {formatValue((draft.launch as Record<string, any>)[key])} →{' '}
                  {formatValue((preset.launch as Record<string, any>)[key])}
                </li>
              ))}
            </ul>
          </Banner>
        )}
        {presetRows.length === 0 ? (
          <Banner severity="info" title="Matches library defaults">
            This preset does not change any settings from Default.json and matches the current draft.
          </Banner>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Field</th>
                  <th>Current</th>
                  <th>Preset</th>
                  <th>Default</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {presetRows.map((row) => (
                  <tr key={row.path} className={row.action === 'reset' ? 'preset-will-reset' : undefined}>
                    <td>
                      <strong>{row.label}</strong>
                      <div className="cell-sub mono">{row.path}</div>
                    </td>
                    <td className="mono">{formatValue(row.current)}</td>
                    <td className="mono">
                      <strong>{formatValue(row.value)}</strong>
                    </td>
                    <td className="mono muted">{formatValue(row.default)}</td>
                    <td>
                      {row.action === 'reset' ? (
                        <Badge tone="warning">Will reset</Badge>
                      ) : (
                        <Badge tone="primary">Preset value</Badge>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="field-hint">
          Applying replaces the draft run settings and applies only launch options that differ from library defaults.
          Presets saved with the structure name opted in (or older presets carrying one) replace the draft name after
          the warning above; otherwise your structure name is kept. Rows marked “Will reset” differ from the preset but
          match Default.json, so applying the preset restores their default values. Use Undo in the toast to revert
          immediately.
        </p>
      </div>
    </Modal>
  );
}
