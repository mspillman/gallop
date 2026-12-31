import type { Preset, SettingsFieldMeta } from './types';
import { getPath, valuesEqual } from './utils';

export interface PresetDiffRow {
  path: string;
  label: string;
  section: string;
  value: any;
  current: any;
  default: any;
  action: 'preset' | 'reset';
}

/** Build the settings diff rows shown before applying a preset. */
export function presetDiffRows(
  preset: Preset,
  currentSettings: Record<string, any>,
  defaults: Record<string, any>,
  fieldMap: Map<string, SettingsFieldMeta>,
): PresetDiffRow[] {
  const rows: PresetDiffRow[] = [];
  for (const [path, field] of fieldMap.entries()) {
    const presetValue = getPath(preset.settings, path);
    const currentValue = getPath(currentSettings, path);
    const defaultValue = getPath(defaults, path);
    const presetDiffers = !valuesEqual(presetValue, defaultValue);
    const currentDiffers = !valuesEqual(currentValue, presetValue);
    if (!presetDiffers && !currentDiffers) continue;
    rows.push({
      path,
      label: field.label,
      section: field.section,
      value: presetValue,
      current: currentValue,
      default: defaultValue,
      action: presetDiffers ? 'preset' : 'reset',
    });
  }
  return rows;
}

/** Return destructive warnings for draft-specific data a preset would overwrite. */
export function presetRemovalWarnings(
  preset: Preset,
  currentSettings: Record<string, any>,
  currentStructureName: string | null | undefined = '',
): string[] {
  const warnings: string[] = [];
  const currentRestraints = Array.isArray(currentSettings.optimiser?.restraints)
    ? currentSettings.optimiser.restraints
    : [];
  const presetRestraints = Array.isArray(preset.settings.optimiser?.restraints)
    ? preset.settings.optimiser.restraints
    : [];
  if (currentRestraints.length > 0 && !valuesEqual(currentRestraints, presetRestraints)) {
    if (presetRestraints.length === 0) {
      warnings.push(
        `${currentRestraints.length} restraint${currentRestraints.length === 1 ? '' : 's'} in the current draft will be removed by this preset.`,
      );
    } else if (presetRestraints.length < currentRestraints.length) {
      const removed = currentRestraints.length - presetRestraints.length;
      warnings.push(
        `${removed} restraint${removed === 1 ? '' : 's'} in the current draft will be removed and the remaining restraint definitions will be replaced by this preset.`,
      );
    } else {
      warnings.push(
        `The current draft's ${currentRestraints.length} restraint${currentRestraints.length === 1 ? '' : 's'} will be replaced by ${presetRestraints.length} restraint${presetRestraints.length === 1 ? '' : 's'} from this preset because the definitions differ.`,
      );
    }
  }
  const currentTemperature = Number(currentSettings.structure?.temperature ?? 0);
  const presetTemperature = Number(preset.settings.structure?.temperature ?? 0);
  if (currentTemperature !== 0 && presetTemperature === 0) {
    warnings.push(`Collection temperature (${currentTemperature} K) will be reset to 0 K.`);
  } else if (currentTemperature !== presetTemperature) {
    warnings.push(
      `Collection temperature will change from ${currentTemperature} K to ${presetTemperature} K.`,
    );
  }
  const currentModes = requestedTuningModes(currentSettings);
  const presetModes = requestedTuningModes(preset.settings);
  const tuningChanges: string[] = [];
  if (currentModes.particle === 'auto_throughput' && presetModes.particle !== 'auto_throughput') {
    tuningChanges.push('automatic particle count');
  }
  if (currentModes.tritonBlock === 'auto' && presetModes.tritonBlock !== 'auto') {
    tuningChanges.push('automatic CUDA kernel sample blocks');
  }
  if (currentModes.intensityBlocks === 'auto' && presetModes.intensityBlocks !== 'auto') {
    tuningChanges.push('automatic intensity CUDA kernel blocks');
  }
  if (tuningChanges.length > 0) {
    warnings.push(
      `Performance tuning will stop using: ${tuningChanges.join(', ')} (the preset switches to manual/tested defaults).`,
    );
  }
  const presetName = preset.launch?.structure_name ?? '';
  const currentName = currentStructureName ?? '';
  if (presetName && presetName !== currentName) {
    warnings.push(
      currentName
        ? `The preset will replace the current structure name “${currentName}” with “${presetName}”.`
        : `The preset will set the structure name to “${presetName}”.`,
    );
  }
  return warnings;
}

function requestedTuningModes(settings: Record<string, any> | null | undefined): {
  particle: string;
  tritonBlock: string;
  intensityBlocks: string;
} {
  const pso = settings?.pso ?? {};
  const backend = settings?.backend ?? {};
  return {
    particle: String(pso.particle_count_mode ?? 'manual'),
    tritonBlock: String(backend.triton_block_mode ?? 'auto'),
    intensityBlocks: String(backend.intensity_triton_blocks ?? 'auto'),
  };
}
