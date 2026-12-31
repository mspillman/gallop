import { useMemo, useState } from 'react';
import { useApp } from '../../state';
import {
  Badge,
  Banner,
  Button,
  Card,
  Field,
  Modal,
  NumberInput,
  Segmented,
  SelectInput,
  Toggle,
} from '../../components/ui';
import { Icon } from '../../components/Icon';
import type { Issue, Preset, SettingsFieldMeta } from '../../types';
import {
  TUNING_LABELS,
  effectiveKernelSummary,
  effectiveParticleSummary,
  estimatedLocalOptimisationTotalSeconds,
  intensityBlocksModeLabel,
  isAutoParticleMode,
  particleModeLabel,
  requestedTuningModes,
  selectTuningEstimate,
  tritonBlockModeLabel,
  tuningMasterState,
  tuningMasterUpdates,
} from '../../tuning';
import { TuningEstimatePanel } from './TuningEstimatePanel';
import {
  LAUNCH_OPTION_LABELS,
  LAUNCH_OPTION_LEVELS,
  allChangedPaths,
  changedLaunchPaths,
  changedSettingsPaths,
  deepClone,
  detailLevelRank,
  enumOptionLabel,
  formatBytes,
  formatCompact,
  formatDuration,
  formatValue,
  getPath,
  launchOptionChanges,
  mergeLaunchOptions,
  readStoredDetailLevel,
  setPath,
  valuesEqual,
  type DetailLevel,
} from '../../utils';

const LEVEL_ORDER: Record<DetailLevel, number> = { standard: 0, advanced: 1, expert: 2 };

function fieldError(issues: Issue[], path: string): { error?: string; warning?: string } {
  const matches = issues.filter(
    (issue) =>
      issue.path === path ||
      (issue.path ?? '').startsWith(`${path}.`) ||
      issue.path === `settings.${path}`,
  );
  const errors = matches.filter((issue) => issue.severity === 'error').map((issue) => issue.message);
  const warnings = matches.filter((issue) => issue.severity === 'warning').map((issue) => issue.message);
  return {
    error: errors.length ? errors.join(' ') : undefined,
    warning: warnings.length ? warnings.join(' ') : undefined,
  };
}

function equalSplit(indices: number[]): [number, number][] {
  if (!indices.length) return [];
  const base = Math.floor((100 / indices.length) * 100) / 100;
  return indices.map((index, position) => {
    if (position === indices.length - 1) {
      const used = base * (indices.length - 1);
      return [index, Number((100 - used).toFixed(2))];
    }
    return [index, base];
  });
}

function presetDiffRows(
  preset: Preset,
  currentSettings: Record<string, any>,
  defaults: Record<string, any>,
  fieldMap: Map<string, SettingsFieldMeta>,
): {
  path: string;
  label: string;
  section: string;
  value: any;
  current: any;
  default: any;
  action: 'preset' | 'reset';
}[] {
  const rows: {
    path: string;
    label: string;
    section: string;
    value: any;
    current: any;
    default: any;
    action: 'preset' | 'reset';
  }[] = [];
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

function presetRemovalWarnings(
  preset: Preset,
  currentSettings: Record<string, any>,
): string[] {
  const warnings: string[] = [];
  const currentRestraints = Array.isArray(currentSettings.optimiser?.restraints)
    ? currentSettings.optimiser.restraints.length
    : 0;
  const presetRestraints = Array.isArray(preset.settings.optimiser?.restraints)
    ? preset.settings.optimiser.restraints.length
    : 0;
  if (currentRestraints > 0 && presetRestraints < currentRestraints) {
    const removed = currentRestraints - presetRestraints;
    warnings.push(
      `${removed} restraint${removed === 1 ? '' : 's'} in the current draft will be removed by this preset.`,
    );
  }
  const currentTemperature = Number(currentSettings.structure?.temperature ?? 0);
  const presetTemperature = Number(preset.settings.structure?.temperature ?? 0);
  if (currentTemperature !== 0 && presetTemperature === 0) {
    warnings.push(`Collection temperature (${currentTemperature} K) will be reset to 0 K.`);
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
  return warnings;
}

export function SettingsStep({
  onNext,
  onBack,
  onSavePreset,
}: {
  onNext: () => void;
  onBack?: () => void;
  onSavePreset: () => void;
}) {
  const { draft, updateDraft, validation, schema, system, presets, pushToast, workspaceId, tuningEstimate } = useApp();
  const [level, setLevelState] = useState<DetailLevel>(readStoredDetailLevel);
  const [previewPreset, setPreviewPreset] = useState<Preset | null>(null);
  const fieldMap = useMemo(() => {
    const map = new Map<string, SettingsFieldMeta>();
    for (const section of schema?.sections ?? []) {
      for (const field of section.fields) map.set(field.path, field);
    }
    return map;
  }, [schema]);
  if (!draft) return null;
  const settings = draft.settings;
  const defaults = schema?.defaults ?? {};
  const issues = validation?.issues ?? [];
  const changedSettings = schema ? changedSettingsPaths(schema, settings, defaults) : [];
  const changedLaunch = changedLaunchPaths(draft.launch, schema?.launch_defaults);
  const allChanged = allChangedPaths(schema, settings, draft.launch, defaults, schema?.launch_defaults);
  const changedSet = new Set(changedSettings);
  const planned = validation?.planned ?? {};
  const preview = validation?.backend_preview ?? null;
  const estimate = selectTuningEstimate(tuningEstimate, workspaceId, draft);
  const estimateResolution = estimate.response?.resolution ?? null;
  const particleMode = settings.pso?.particle_count_mode ?? 'manual';
  const tritonBlockMode = settings.backend?.triton_block_mode ?? 'auto';
  const intensityBlocksMode = settings.backend?.intensity_triton_blocks ?? 'auto';
  const autoParticle = isAutoParticleMode(particleMode);
  const masterState = tuningMasterState(settings);
  const particleSummary = effectiveParticleSummary(settings, estimateResolution, { stale: estimate.stale });
  const kernelSummary = effectiveKernelSummary(settings, estimateResolution);
  const totalIterations = Number(settings.run?.n_GALLOP_runs ?? 0) * Number(settings.run?.n_GALLOP_iters ?? 0);
  const totalLoSeconds = estimateResolution
    ? estimatedLocalOptimisationTotalSeconds(
        estimateResolution.particle.predicted_iteration_seconds,
        totalIterations || null,
      )
    : null;

  const setLevel = (next: DetailLevel) => {
    setLevelState(next);
    try {
      localStorage.setItem('gallop-detail-level', next);
    } catch {
      /* ignore */
    }
  };

  const focusField = (path: string) => {
    window.setTimeout(() => {
      const element = document.getElementById(`field-${path.replace(/\./g, '-')}`);
      if (element && typeof (element as HTMLElement).focus === 'function') {
        (element as HTMLElement).focus();
      }
      element?.scrollIntoView?.({ block: 'center' });
    }, 0);
  };

  const revealField = (path: string, requiredLevel: DetailLevel) => {
    if (LEVEL_ORDER[requiredLevel] > LEVEL_ORDER[level]) setLevel(requiredLevel);
    focusField(path);
  };

  const updateSetting = (path: string, value: any) => {
    updateDraft((next) => {
      next.settings = setPath(next.settings, path, value);
      next.preset_id = next.preset_id ?? null;
    });
  };

  const updateMasterSwitch = (enabled: boolean) => {
    updateDraft((next) => {
      let updated = next.settings;
      for (const change of tuningMasterUpdates(enabled)) {
        updated = setPath(updated, change.path, change.value);
      }
      next.settings = updated;
      next.preset_id = next.preset_id ?? null;
    });
  };

  const resetPaths = (paths: string[], launchKeys: string[] = []) => {
    updateDraft((next) => {
      let updated = next.settings;
      for (const path of paths) {
        updated = setPath(updated, path, getPath(defaults, path));
      }
      next.settings = updated;
      if (launchKeys.length) {
        const launchDefaults = schema?.launch_defaults;
        const nextLaunch: Record<string, any> = { ...next.launch };
        for (const key of launchKeys) {
          if (launchDefaults && key in launchDefaults) nextLaunch[key] = (launchDefaults as any)[key];
        }
        next.launch = nextLaunch as typeof next.launch;
      }
    });
    pushToast('Section reset to library defaults.', 'info');
  };

  const sectionChanged = (sectionId: string, extraLaunch?: string[]): string[] => {
    const paths = (schema?.sections.find((section) => section.id === sectionId)?.fields ?? [])
      .map((field) => field.path)
      .filter((path) => changedSet.has(path));
    for (const key of extraLaunch ?? []) {
      const def = schema?.launch_defaults?.[key as keyof typeof schema.launch_defaults];
      if (!valuesEqual((draft.launch as any)[key], def)) paths.push(`launch.${key}`);
    }
    return paths;
  };

  const visible = (path: string, meta?: SettingsFieldMeta): boolean => {
    return !meta || LEVEL_ORDER[meta.level] <= LEVEL_ORDER[level];
  };

  const hiddenChanges = (() => {
    const hidden: { path: string; level: DetailLevel }[] = [];
    for (const path of changedSettings) {
      const meta = fieldMap.get(path);
      if (!meta) continue;
      if (LEVEL_ORDER[meta.level] > LEVEL_ORDER[level]) hidden.push({ path, level: meta.level });
    }
    for (const key of Object.keys(LAUNCH_OPTION_LEVELS)) {
      const path = `launch.${key}`;
      if (!changedLaunch.includes(path)) continue;
      const required = LAUNCH_OPTION_LEVELS[key];
      if (LEVEL_ORDER[required] > LEVEL_ORDER[level]) hidden.push({ path, level: required });
    }
    return hidden;
  })();

  const revealHiddenChanges = () => {
    if (hiddenChanges.length === 0) return;
    const highest = hiddenChanges.reduce<DetailLevel>(
      (current, item) => (LEVEL_ORDER[item.level] > LEVEL_ORDER[current] ? item.level : current),
      'standard',
    );
    setLevel(highest);
    const first = hiddenChanges[0];
    if (first.path.startsWith('launch.')) {
      focusField(first.path.replace('launch.', 'launch-'));
    } else {
      focusField(first.path);
    }
  };

  const renderField = (path: string, options?: { label?: string; hint?: string }) => {
    const meta = fieldMap.get(path);
    if (!meta) return null;
    if (!visible(path, meta)) return null;
    if (path === 'pso.n_swarms' && autoParticle) return null;
    const value = getPath(settings, path);
    const { error, warning } = fieldError(issues, path);
    const changed = changedSet.has(path);
    const id = `field-${path.replace(/\./g, '-')}`;
    const label = options?.label ?? meta.label;
    const hintText = options?.hint ?? meta.description;
    const fullHint = warning ? `${hintText} ${warning}` : hintText;

    if (meta.kind === 'bool') {
      return (
        <div key={path} style={{ display: 'contents' }}>
          <Toggle
            id={id}
            checked={Boolean(value)}
            onChange={(checked) => updateSetting(path, checked)}
            label={label}
            description={fullHint}
            changed={changed}
            help={meta.description}
            error={error}
          />
        </div>
      );
    }
    if (meta.kind === 'enum' || meta.kind === 'nullable_enum') {
      const rawOptions = (meta.options ?? []).filter(
        (option) => !(path === 'optimiser.learning_rate_schedule' && option === 'array'),
      );
      const selectValue = value == null ? '' : String(value);
      const optionLabel = (option: string | null) => {
        if (path === 'optimiser.learning_rate_schedule' && option === 'array') {
          return 'array (internal only)';
        }
        if (meta.option_labels && option != null && Object.prototype.hasOwnProperty.call(meta.option_labels, option)) {
          return meta.option_labels[option];
        }
        if (meta.option_labels && option == null && Object.prototype.hasOwnProperty.call(meta.option_labels, 'null')) {
          return meta.option_labels.null;
        }
        if (path === 'optimiser.loss') {
          const labels: Record<string, string> = {
            sum: 'Sum',
            sse: 'Sum of squared errors',
            xlogx: 'x log x',
            log_sum: 'Log sum χ²',
            log_mean: 'Log mean χ²',
          };
          return labels[option ?? ''] ?? String(option);
        }
        if (path === 'optimiser.learning_rate_schedule') {
          const labels: Record<string, string> = {
            '1cycle': '1-cycle',
            sqrt: 'Square root',
            constant: 'Constant',
          };
          return labels[option ?? ''] ?? String(option);
        }
        return enumOptionLabel(meta, option);
      };
      const selectOptions =
        meta.kind === 'nullable_enum'
          ? rawOptions.map((option) => ({
              value: option == null ? '' : String(option),
              label: optionLabel(option),
            }))
          : rawOptions.map((option) => ({ value: String(option), label: optionLabel(option) }));
      if (path === 'optimiser.learning_rate_schedule' && selectValue === 'array') {
        selectOptions.push({ value: 'array', label: optionLabel('array') });
      }
      return (
        <Field key={path} label={label} htmlFor={id} hint={fullHint} error={error} changed={changed} unit={meta.unit} expert={meta.level === 'expert'}>
          <SelectInput
            id={id}
            value={selectValue}
            onChange={(next) => updateSetting(path, next === '' ? null : next)}
            options={selectOptions}
          />
        </Field>
      );
    }
    if (meta.kind === 'int' || meta.kind === 'float') {
      return (
        <Field
          key={path}
          label={label}
          htmlFor={id}
          hint={fullHint}
          error={error}
          changed={changed}
          unit={meta.unit}
          expert={meta.level === 'expert'}
        >
          <NumberInput
            id={id}
            value={typeof value === 'number' ? value : 0}
            min={meta.min ?? undefined}
            max={meta.max ?? undefined}
            step={meta.step ?? (meta.kind === 'int' ? 1 : 0.01)}
            meta={{ min: meta.min ?? null, max: meta.max ?? null }}
            onChange={(next) => updateSetting(path, meta.kind === 'int' ? Math.round(next) : next)}
            aria-describedby={error ? `${id}-error` : undefined}
          />
        </Field>
      );
    }
    if (meta.kind === 'int_tuple') {
      const tuple = Array.isArray(value) ? value : [0, 0, 1];
      const axisLabels = ['h', 'k', 'l'];
      return (
        <Field
          key={path}
          label={label}
          htmlFor={id}
          hint={fullHint}
          error={error}
          changed={changed}
          expert={meta.level === 'expert'}
        >
          <div className="inline-tuple">
            {axisLabels.map((axis, index) => (
              <label key={axis} className="tuple-cell">
                <span>{axis}</span>
                <NumberInput
                  id={index === 0 ? id : undefined}
                  value={Number(tuple[index] ?? 0)}
                  step={1}
                  onChange={(next) => {
                    const copy = [Number(tuple[0] ?? 0), Number(tuple[1] ?? 0), Number(tuple[2] ?? 1)];
                    copy[index] = Math.round(next);
                    updateSetting(path, copy);
                  }}
                  aria-label={`Miller index ${axis}`}
                />
              </label>
            ))}
          </div>
        </Field>
      );
    }
    if (meta.kind === 'float_tuple') {
      const tuple = Array.isArray(value) ? value : [0.4, 0.9];
      return (
        <Field
          key={path}
          label={label}
          htmlFor={id}
          hint={fullHint}
          error={error}
          changed={changed}
          expert={meta.level === 'expert'}
        >
          <div className="inline-tuple">
            <label className="tuple-cell">
              <span>lower</span>
              <NumberInput
                id={id}
                value={Number(tuple[0] ?? 0)}
                step={0.05}
                min={0}
                onChange={(next) => updateSetting(path, [next, Number(tuple[1] ?? 0.9)])}
              />
            </label>
            <label className="tuple-cell">
              <span>upper</span>
              <NumberInput
                value={Number(tuple[1] ?? 0.9)}
                step={0.05}
                min={0}
                onChange={(next) => updateSetting(path, [Number(tuple[0] ?? 0.4), next])}
              />
            </label>
          </div>
        </Field>
      );
    }
    return null;
  };

  const findLr = Boolean(settings.optimiser?.find_lr);
  const schedule = settings.optimiser?.learning_rate_schedule ?? '1cycle';
  const inertiaType = settings.pso?.inertia_type ?? 'ranked';
  const includePo = Boolean(settings.calculation?.include_PO);
  const device = settings.run?.device ?? 'auto';
  const availableDevices = (system?.devices ?? []).filter((deviceInfo) => deviceInfo.available);
  const multiDivision: [number, number][] = Array.isArray(settings.run?.particle_division)
    ? settings.run.particle_division
    : [];
  const multiSum = multiDivision.reduce((sum, item) => sum + Number(item[1] ?? 0), 0);
  const deviceIssues = issues.filter(
    (issue) => issue.path === 'run.device' || issue.path === 'run.particle_division' || issue.code === 'backend_unavailable',
  );
  const backendPreview = preview;
  const memoryOptChanged = !valuesEqual(
    Boolean(draft.launch.memory_opt),
    Boolean(schema?.launch_defaults?.memory_opt),
  );
  const trajectoryChanged = !valuesEqual(
    Boolean(draft.launch.save_trajectories),
    Boolean(schema?.launch_defaults?.save_trajectories),
  );
  const previewLaunchKeys = previewPreset
    ? launchOptionChanges(previewPreset.launch, schema?.launch_defaults)
    : [];

  const setDevice = (nextDevice: string) => {
    updateDraft((next) => {
      next.settings = setPath(next.settings, 'run.device', nextDevice);
      if (nextDevice === 'multi') {
        const existing = next.settings.run.particle_division;
        if (!Array.isArray(existing) || existing.length === 0) {
          const indices = availableDevices.map((item) => item.index).filter((idx): idx is number => idx != null);
          const chosen = indices.length >= 2 ? indices.slice(0, 2) : indices.length === 1 ? [indices[0], 1] : [0, 1];
          next.settings = setPath(next.settings, 'run.particle_division', equalSplit(chosen));
        }
      }
    });
  };

  const updateDivision = (division: [number, number][]) => {
    updateSetting('run.particle_division', division);
  };

  const toggleGpu = (index: number, include: boolean) => {
    if (include) {
      updateDivision(equalSplit([...multiDivision.map(([gpu]) => gpu), index]));
    } else {
      updateDivision(equalSplit(multiDivision.filter(([gpu]) => gpu !== index).map(([gpu]) => gpu)));
    }
  };

  const applyPreset = (preset: Preset) => {
    const previousSettings = deepClone(draft.settings);
    const previousLaunch = deepClone(draft.launch);
    const previousPreset = draft.preset_id ?? null;
    updateDraft((next) => {
      next.settings = deepClone(preset.settings);
      next.launch = mergeLaunchOptions(next.launch, preset.launch, schema?.launch_defaults);
      next.preset_id = preset.id;
    });
    setPreviewPreset(null);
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
  };

  const runPaths = sectionChanged('run').filter(
    (path) => path !== 'run.device' && path !== 'run.particle_division',
  );
  const optimiserPaths = sectionChanged('optimiser');
  const psoPaths = sectionChanged('pso');
  const calculationPaths = sectionChanged('calculation');
  const hardwarePaths = sectionChanged('run').filter(
    (path) => path === 'run.device' || path === 'run.particle_division',
  );
  const backendPaths = sectionChanged('backend');
  const presetRows = previewPreset ? presetDiffRows(previewPreset, settings, defaults, fieldMap) : [];
  const presetWarnings = previewPreset ? presetRemovalWarnings(previewPreset, settings) : [];

  return (
    <div className="step-content">
      <div className="settings-top-toolbar" role="region" aria-label="Settings view and presets">
        <div className="level-control">
          <span className="field-label">Setting detail</span>
          <Segmented
            ariaLabel="Settings detail level"
            size="sm"
            value={level}
            onChange={setLevel}
            options={[
              { value: 'standard', label: 'Standard' },
              { value: 'advanced', label: 'Advanced' },
              { value: 'expert', label: 'Expert' },
            ]}
          />
        </div>
        <div className="preset-control">
          <label className="field-label" htmlFor="preset-select">
            Preset
          </label>
          <SelectInput
            id="preset-select"
            aria-label="Preset"
            value=""
            onChange={(value) => {
              const preset = presets.find((item) => item.id === value);
              if (preset) setPreviewPreset(preset);
            }}
            options={[
              {
                value: '',
                label: draft.preset_id
                  ? `Applied: ${presets.find((item) => item.id === draft.preset_id)?.name ?? draft.preset_id}`
                  : 'Choose a preset…',
              },
              ...presets.map((preset) => ({
                value: preset.id,
                label: `${preset.name} — ${preset.changed_count} changed${preset.illustrative ? ' · illustrative' : ''}`,
              })),
            ]}
          />
        </div>
        <div className="changed-summary">
          <Badge tone={allChanged.length ? 'primary' : 'neutral'}>
            {allChanged.length} changed from default
          </Badge>
          {hiddenChanges.length > 0 && (
            <Button
              size="sm"
              variant="ghost"
              icon="eye"
              onClick={revealHiddenChanges}
              title="Show settings hidden by the current detail level and focus the first one"
            >
              {hiddenChanges.length} hidden by detail level
            </Button>
          )}
          {level === 'expert' && <Badge tone="violet">Expert settings visible</Badge>}
          <Button variant="secondary" size="sm" icon="plus" onClick={onSavePreset}>
            Save as preset
          </Button>
        </div>
      </div>

      <div className="settings-cards">
        <Card
          title="Plan"
          subtitle="How many independent runs and iterations to execute for this structure."
          actions={
            (runPaths.length > 0 || trajectoryChanged) && (
              <>
                <Badge tone="primary">{runPaths.length + (trajectoryChanged ? 1 : 0)} changed</Badge>
                <Button
                  size="sm"
                  variant="ghost"
                  icon="refresh"
                  onClick={() => resetPaths(runPaths, ['save_trajectories'])}
                >
                  Reset section
                </Button>
              </>
            )
          }
        >
          <div className="form-grid two-col">
            {renderField('run.n_GALLOP_runs', {
              label: 'Independent runs',
              hint: 'How many independent GALLOP optimisation runs to execute for this structure.',
            })}
            {renderField('run.n_GALLOP_iters')}
          </div>
          {renderField('run.seed', {
            hint: 'Use -1 to randomise, or a non-negative integer to seed. Seeded CUDA runs may still be non-deterministic.',
          })}
          {settings.run?.seed != null && settings.run.seed >= 0 && (
            <Banner severity="info" title="Seeded run">
              Seed {settings.run.seed} is stored in run provenance. Some CUDA algorithms remain non-deterministic; compare
              structures within numerical tolerances rather than expecting byte-identical CIFs.
            </Banner>
          )}
          {level !== 'standard' && (
            <Toggle
              checked={Boolean(draft.launch.save_trajectories)}
              onChange={(checked) =>
                updateDraft((next) => {
                  next.launch.save_trajectories = checked;
                })
              }
              label="Save trajectory animation"
              description="Passed to Runner to record best-particle trajectory data. Animation playback and HTML artifacts are not yet available and may slow the local optimisation."
            />
          )}
          <div className="plan-summary-chips" aria-label="Plan summary">
            <Badge tone="neutral">
              {settings.run?.n_GALLOP_runs ?? '—'} run{(settings.run?.n_GALLOP_runs ?? 1) === 1 ? '' : 's'} ×{' '}
              {settings.run?.n_GALLOP_iters ?? '—'} iterations = {formatCompact(totalIterations)} iterations
            </Badge>
            <Badge tone="neutral">Particles: {particleSummary.text}</Badge>
            {particleSummary.sourceLabel && (
              <Badge tone={particleSummary.stale ? 'warning' : 'primary'}>
                {particleSummary.sourceLabel}
                {particleSummary.stale ? ' · stale' : ''}
              </Badge>
            )}
            <Badge tone="neutral">
              Device: {planned.device ?? device}
              {backendPreview?.resolved ? ` · ${backendPreview.resolved}` : ''}
            </Badge>
            {totalLoSeconds != null && (
              <Badge tone="neutral">Est. local-optimisation time ≈ {formatDuration(totalLoSeconds)}</Badge>
            )}
          </div>
        </Card>

        <Card
          title="Search population"
          subtitle="Particles are trial structures grouped into swarms that share best-so-far information."
          actions={
            psoPaths.length > 0 && (
              <>
                <Badge tone="primary">{psoPaths.length} changed</Badge>
                <Button size="sm" variant="ghost" icon="refresh" onClick={() => resetPaths(psoPaths)}>
                  Reset section
                </Button>
              </>
            )
          }
        >
          <div className="tuning-master-box">
            <Toggle
              checked={masterState === 'auto'}
              onChange={updateMasterSwitch}
              label={TUNING_LABELS.masterSwitch}
              changed={masterState !== 'auto'}
              description={
                masterState === 'auto'
                  ? 'On: particle count and CUDA kernel block sizes auto-tune for this structure and device. Individual overrides live in Advanced/Expert.'
                  : masterState === 'manual'
                    ? 'Off: manual particle counts and manual/tested CUDA kernel block sizes are used without probing.'
                    : `Custom: individual modes differ from the recommended Auto setting (${particleModeLabel(particleMode)} particles · CUDA kernel blocks ${tritonBlockModeLabel(tritonBlockMode)} · intensity ${intensityBlocksModeLabel(intensityBlocksMode)}).`
              }
            />
            {masterState === 'custom' && (
              <div className="tuning-master-custom">
                <Badge tone="warning">Custom</Badge>
                <span>
                  Particles: <strong>{particleModeLabel(particleMode)}</strong> · CUDA kernel block sizes:{' '}
                  <strong>{tritonBlockModeLabel(tritonBlockMode)}</strong> · Intensity CUDA kernel blocks:{' '}
                  <strong>{intensityBlocksModeLabel(intensityBlocksMode)}</strong>
                </span>
                <Button size="sm" variant="ghost" onClick={() => updateMasterSwitch(false)}>
                  Turn all off
                </Button>
              </div>
            )}
          </div>
          <div className="form-grid two-col">
            {renderField('pso.swarm_size')}
            {!autoParticle && renderField('pso.n_swarms')}
          </div>
          {autoParticle && (
            <p className="field-hint">
              Auto resolves the number of swarms automatically while keeping particles per swarm fixed. The manual
              Swarms value is hidden and ignored while Auto is on; switch Performance tuning off (or use Advanced) to
              choose swarms manually.
            </p>
          )}
          <div className="particle-summary">
            <span>
              Effective population: <strong className="tabular">{particleSummary.text}</strong>
            </span>
            {particleSummary.sourceLabel && (
              <Badge tone={particleSummary.stale ? 'warning' : 'primary'}>
                {particleSummary.sourceLabel}
                {particleSummary.stale ? ' · stale' : ''}
              </Badge>
            )}
            {!autoParticle && <Badge tone="neutral">Manual</Badge>}
          </div>
          {level !== 'standard' && (
            <div className="advanced-group">
              <div className="advanced-group-title">Population sizing (overrides)</div>
              <div className="form-grid two-col">{renderField('pso.particle_count_mode')}</div>
              {autoParticle && (
                <div className="form-grid two-col">
                  {renderField('pso.auto_max_particles')}
                  {renderField('pso.auto_memory_fraction')}
                  {renderField('pso.auto_probe_seconds')}
                </div>
              )}
            </div>
          )}
          {level !== 'standard' && (
            <div className="advanced-group">
              <div className="advanced-group-title">Communication & restarts</div>
              <Toggle
                checked={Boolean(settings.pso?.global_update)}
                onChange={(checked) => updateSetting('pso.global_update', checked)}
                label="Periodic all-swarm global update"
                description="Periodically allow information exchange across all sub-swarms."
                changed={changedSet.has('pso.global_update')}
              />
              {settings.pso?.global_update && (
                <div className="form-grid two-col">{renderField('pso.global_update_freq')}</div>
              )}
              <Toggle
                checked={Boolean(settings.pso?.randomise_worst)}
                onChange={(checked) => updateSetting('pso.randomise_worst', checked)}
                label="Randomise worst particles"
                description="Periodically re-randomise the worst-performing particles."
                changed={changedSet.has('pso.randomise_worst')}
              />
              {settings.pso?.randomise_worst && (
                <div className="form-grid two-col">
                  {renderField('pso.randomise_percentage')}
                  {renderField('pso.randomise_freq')}
                </div>
              )}
              <div className="advanced-group-title">Inertia & velocity</div>
              <div className="form-grid two-col">
                {renderField('pso.c1')}
                {renderField('pso.c2')}
                {renderField('pso.inertia_type')}
                {inertiaType === 'constant' ? renderField('pso.inertia') : renderField('pso.inertia_bounds')}
                {renderField('pso.vmax')}
              </div>
              {renderField('pso.limit_velocity')}
            </div>
          )}
          {level === 'expert' && (
            <div className="advanced-group expert-group">
              <div className="advanced-group-title">
                <Icon name="sparkle" size={14} /> Expert PSO representation & symmetry
                <Badge tone="violet">Expert</Badge>
              </div>
              <p className="field-hint">
                These representation and symmetry flags were previously reachable only through settings JSON or
                environment variables. Defaults are safe; change them only when diagnosing placement or
                representation behaviour.
              </p>
              <div className="form-grid two-col">
                {renderField('pso.pso_representation')}
                {renderField('pso.pso_clamp_frac')}
              </div>
              {renderField('pso.pso_quat_correct')}
              {renderField('pso.pso_haar_init')}
              {renderField('pso.pso_asu')}
              {renderField('pso.pso_perm')}
            </div>
          )}
        </Card>

        <Card
          title="Local optimisation"
          subtitle="Algorithm, local-optimisation steps, learning-rate mode and loss."
          actions={
            optimiserPaths.length > 0 && (
              <>
                <Badge tone="primary">{optimiserPaths.length} changed</Badge>
                <Button size="sm" variant="ghost" icon="refresh" onClick={() => resetPaths(optimiserPaths)}>
                  Reset section
                </Button>
              </>
            )
          }
        >
          <div className="form-grid two-col">
            {renderField('optimiser.optim')}
            {renderField('optimiser.n_LO_iters', { label: 'Local-optimisation steps per iteration' })}
          </div>
          <div className="lr-mode-box">
            <Toggle
              checked={findLr}
              onChange={(checked) => updateSetting('optimiser.find_lr', checked)}
              label="Find learning rate automatically"
              description={
                findLr
                  ? 'A learning-rate search runs as a separate pre-run phase; the selected rate is recorded in provenance.'
                  : 'Use the manual learning rate below for every local-optimisation step.'
              }
              changed={changedSet.has('optimiser.find_lr')}
            />
            {findLr ? (
              <>
                {level !== 'standard' && renderField('optimiser.find_lr_auto_mult')}
                {level !== 'standard' && !settings.optimiser?.find_lr_auto_mult && renderField('optimiser.mult')}
                <p className="field-hint">
                  Learning-rate search uses the first device split in multi-GPU mode and the same request semantics as
                  the optimisation run.
                </p>
              </>
            ) : (
              <div className="form-grid two-col">{renderField('optimiser.lr')}</div>
            )}
          </div>
          {level !== 'standard' && (
            <div className="form-grid two-col">
              {renderField('optimiser.learning_rate_schedule')}
              {schedule === '1cycle' && renderField('optimiser.n_cooldown')}
              {renderField('optimiser.loss')}
            </div>
          )}
          {schedule === 'array' && (
            <Banner severity="warning" title="Internal learning-rate schedule in use">
              <code>array</code> is used internally by the learning-rate finder and is not intended for persisted run
              settings. Choose <code>1cycle</code>, <code>sqrt</code> or <code>constant</code> before launching.
            </Banner>
          )}
          {['optimiser.torsion_shadowing', 'optimiser.shadow_iters', 'optimiser.Z_prime'].some((path) => {
            const meta = fieldMap.get(path);
            return Boolean(meta && visible(path, meta));
          }) && (
            <div className="advanced-group expert-group">
              <div className="advanced-group-title">
                Optimiser torsion shadowing &amp; legacy parameters <Badge tone="violet">Expert</Badge>
              </div>
              <p className="field-hint">
                Torsion shadowing clones torsion copies during early iterations for multi-formula-unit structures.
                Defaults are safe; adjust only when diagnosing optimisation behaviour.
              </p>
              <div className="form-grid two-col">
                {renderField('optimiser.torsion_shadowing')}
                {renderField('optimiser.shadow_iters')}
                {renderField('optimiser.Z_prime')}
              </div>
            </div>
          )}
          <div className="profile-options">
            <Toggle
              checked={draft.launch.profile && draft.program === 'DASH'}
              onChange={(checked) => {
                if (draft.program !== 'DASH') return;
                updateDraft((next) => {
                  next.launch.profile = checked;
                });
              }}
              disabled={draft.program !== 'DASH'}
              label="Optimise using profile χ²"
              description={
                draft.program === 'DASH'
                  ? 'Adds profile χ² (observed vs calculated profile and ΔI/σ residual) to the run and Results.'
                  : `Profile χ² optimisation is available for DASH data only. This run uses ${draft.program}.`
              }
            />
            {draft.program === 'DASH' && draft.launch.profile && (
              <Field
                label="Profile step size"
                htmlFor="profile-step"
                hint="Stride applied to profile points (≥ 1). Higher values use fewer points and run faster."
              >
                <NumberInput
                  id="profile-step"
                  value={draft.launch.step}
                  min={1}
                  max={20}
                  step={1}
                  onChange={(value) =>
                    updateDraft((next) => {
                      next.launch.step = Math.max(1, Math.round(value));
                    })
                  }
                  style={{ maxWidth: 140 }}
                />
              </Field>
            )}
          </div>
        </Card>

        <Card
          title="Reflections & corrections"
          subtitle="Reflection selection, preferred orientation and Debye-Waller options."
          actions={
            calculationPaths.length > 0 && (
              <>
                <Badge tone="primary">{calculationPaths.length} changed</Badge>
                <Button size="sm" variant="ghost" icon="refresh" onClick={() => resetPaths(calculationPaths)}>
                  Reset section
                </Button>
              </>
            )
          }
        >
          <div className="form-grid two-col">
            {renderField('calculation.reflection_percentage', {
              hint: `${planned.reflections_selected ?? '—'} of ${planned.reflections_available ?? '—'} reflections selected with the current dataset.`,
            })}
            {renderField('calculation.percentage_cutoff')}
            {renderField('calculation.include_dw_factors')}
          </div>
          <div className="advanced-group">
            <Toggle
              checked={includePo}
              onChange={(checked) => updateSetting('calculation.include_PO', checked)}
              label="Include preferred orientation correction"
              description="Refine a preferred-orientation correction along a Miller axis."
              changed={changedSet.has('calculation.include_PO')}
            />
            {includePo && <div className="form-grid two-col">{renderField('calculation.PO_axis')}</div>}
          </div>
        </Card>

        <Card
          title="Hardware"
          subtitle="Device selection is validated against this host before launch; the resolved preview uses the same capability predicates as Runner."
          actions={
            <>
              {memoryOptChanged && <Badge tone="primary">Memory warm-up on</Badge>}
              {(hardwarePaths.length > 0 || memoryOptChanged) && (
                <Button
                  size="sm"
                  variant="ghost"
                  icon="refresh"
                  onClick={() => resetPaths(['run.device', 'run.particle_division'], ['memory_opt'])}
                >
                  Reset hardware
                </Button>
              )}
            </>
          }
        >
          <div className="device-grid" role="radiogroup" aria-label="Device">
            {[
              { value: 'auto', label: 'Auto', sub: 'CUDA when available, else CPU' },
              { value: 'cpu', label: 'CPU', sub: 'Reference backends on CPU' },
              ...(system?.devices ?? [])
                .filter((item) => item.available && item.index != null)
                .map((item) => ({
                  value: `cuda:${item.index}`,
                  label: `GPU ${item.index}`,
                  sub: `${item.name}${item.total_memory_bytes ? ` · ${formatBytes(item.total_memory_bytes)}` : ''}${item.capability ? ` · ${item.capability}` : ''}`,
                })),
              {
                value: 'multi',
                label: 'Multiple GPUs',
                sub: 'Split particles across selected CUDA GPUs',
              },
            ].map((option) => {
              const active = device === option.value;
              return (
                <button
                  key={option.value}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  className={`device-card ${active ? 'is-active' : ''}`}
                  onClick={() => setDevice(option.value)}
                >
                  <span className="program-radio" aria-hidden="true" />
                  <span className="device-card-text">
                    <strong>{option.label}</strong>
                    <span>{option.sub}</span>
                  </span>
                </button>
              );
            })}
            {device.startsWith('cuda:') &&
              !(system?.devices ?? []).some((item) => `cuda:${item.index}` === device && item.available) && (
                <div className="device-card is-active is-warning" role="radio" aria-checked="true">
                  <Icon name="alert" size={16} />
                  <span className="device-card-text">
                    <strong>{device} (unavailable)</strong>
                    <span>This saved device is not present on this host. Choose Auto, CPU or an available GPU.</span>
                  </span>
                </div>
              )}
          </div>

          {device === 'multi' && (
            <div className="multi-gpu-panel">
              <div className="multi-gpu-head">
                <div>
                  <strong>Multi-GPU particle split</strong>
                  <p>Choose at least two available CUDA GPUs; percentages must total 100%.</p>
                </div>
                <Badge tone={Math.abs(multiSum - 100) < 1e-6 ? 'success' : 'danger'}>
                  Total {Number(multiSum.toFixed(2))}%
                </Badge>
              </div>
              <div className="multi-gpu-rows">
                {multiDivision.map(([gpu, weight], rowIndex) => {
                  const deviceInfo = system?.devices.find((item) => item.index === gpu);
                  const available = Boolean(deviceInfo?.available);
                  return (
                    <div key={`${gpu}-${rowIndex}`} className="multi-gpu-row">
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked
                          onChange={(event) => !event.target.checked && toggleGpu(gpu, false)}
                        />
                        <span>
                          <strong>GPU {gpu}</strong>{' '}
                          <span className="muted">
                            {deviceInfo ? deviceInfo.name : 'Not available on this host'}
                            {deviceInfo?.total_memory_bytes ? ` · ${formatBytes(deviceInfo.total_memory_bytes)}` : ''}
                          </span>
                          {!available && <Badge tone="danger">Unavailable</Badge>}
                        </span>
                      </label>
                      <div className="multi-gpu-weight">
                        <NumberInput
                          value={Number(weight)}
                          min={0}
                          max={100}
                          step={1}
                          meta={{ min: 0, max: 100 }}
                          onChange={(next) => {
                            const updated = multiDivision.map((item, index) =>
                              index === rowIndex ? ([gpu, next] as [number, number]) : item,
                            );
                            updateDivision(updated);
                          }}
                          aria-label={`GPU ${gpu} particle percentage`}
                        />
                        <span>%</span>
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="multi-gpu-actions">
                {availableDevices
                  .filter((item) => item.index != null && !multiDivision.some(([gpu]) => gpu === item.index))
                  .map((item) => (
                    <Button
                      key={item.index}
                      size="sm"
                      variant="secondary"
                      icon="plus"
                      onClick={() => toggleGpu(item.index as number, true)}
                    >
                      Add GPU {item.index}
                    </Button>
                  ))}
                <Button
                  size="sm"
                  variant="ghost"
                  icon="refresh"
                  disabled={multiDivision.length === 0}
                  onClick={() => updateDivision(equalSplit(multiDivision.map(([gpu]) => gpu)))}
                >
                  Equal split
                </Button>
              </div>
              <p className="field-hint">
                Multi-GPU mode streams aggregate iteration progress only; per-device local progress is not available.
              </p>
            </div>
          )}

          {deviceIssues.length > 0 && (
            <Banner severity="danger" title="Device / backend issue">
              <ul className="plain-list">
                {deviceIssues.map((issue, index) => (
                  <li key={index}>{issue.message}</li>
                ))}
              </ul>
              {deviceIssues.some((issue) => issue.code === 'backend_unavailable') && (
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => {
                    updateSetting('backend.backend', 'auto');
                    updateSetting('backend.geometry_backend', null);
                    updateSetting('backend.intensities_backend', null);
                  }}
                >
                  Use Auto backends
                </Button>
              )}
            </Banner>
          )}

          <div className="backend-preview">
            <div className="backend-preview-head">
              <Icon name="sparkle" size={15} />
              <strong>Resolved backend preview</strong>
              {backendPreview?.error ? <Badge tone="danger">unavailable</Badge> : <Badge tone="success">resolved</Badge>}
            </div>
            {backendPreview ? (
              <>
                <div className="backend-flow mono">
                  <span>requested {backendPreview.requested}</span>
                  <Icon name="arrow-right" size={14} />
                  <span className="backend-resolved">{backendPreview.resolved ?? '—'}</span>
                  <span className="muted">· device {backendPreview.device ?? '—'}</span>
                </div>
                <div className="backend-domains">
                  <span>geometry: {backendPreview.geometry_backend ?? '—'}</span>
                  <span>intensities: {backendPreview.intensities_backend ?? '—'}</span>
                  <span>fused: {backendPreview.fused_available ? 'available' : 'unavailable'}</span>
                  <span>compile: {backendPreview.compile_available ? 'available' : 'unavailable'}</span>
                </div>
                {backendPreview.notes.length > 0 && (
                  <ul className="backend-notes">
                    {backendPreview.notes.map((note) => (
                      <li key={note}>{note}</li>
                    ))}
                  </ul>
                )}
              </>
            ) : (
              <p className="field-hint">Fix blocking inputs/settings to preview the resolved backend.</p>
            )}
          </div>

          <div className="plan-callout tuning-card-note">
            <Icon name="sparkle" size={15} />
            <span>
              CUDA kernel block sizes: <strong>{kernelSummary.text}</strong>
              {kernelSummary.resolved && (
                <>
                  {' '}
                  <Badge tone="primary">Resolved</Badge>
                </>
              )}
              {level !== 'expert' && (
                <>
                  {' '}
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => revealField('backend.triton_block_mode', 'expert')}
                  >
                    Change
                  </Button>
                </>
              )}
            </span>
          </div>
          {level === 'expert' && (
            <Toggle
              checked={Boolean(draft.launch.memory_opt)}
              onChange={(checked) =>
                updateDraft((next) => {
                  next.launch.memory_opt = checked;
                })
              }
              label="Memory-friendly warm-up (expert)"
              changed={memoryOptChanged}
              description="Best-effort pre-run warm-up: runs one gradient-free particle evaluation before optimisation to reduce start-up memory pressure. Has no effect on backend or compile selection."
            />
          )}
        </Card>

        {level === 'expert' && (
          <Card
            title={
              <span className="rail-title">
                Expert backend & compilation <Badge tone="violet">Expert</Badge>
              </span>
            }
            subtitle="Explicit backend requests are validated against this host before launch; Auto is recommended."
            actions={
              backendPaths.length > 0 && (
                <>
                  <Badge tone="primary">{backendPaths.length} changed</Badge>
                  <Button size="sm" variant="ghost" icon="refresh" onClick={() => resetPaths(backendPaths)}>
                    Reset section
                  </Button>
                </>
              )
            }
          >
            <div className="form-grid two-col">
              {renderField('backend.backend')}
              {renderField('backend.geometry_backend')}
              {renderField('backend.intensities_backend')}
              {renderField('backend.triton_block_s')}
              {renderField('backend.triton_block_mode')}
              {renderField('backend.intensity_triton_blocks')}
              {renderField('backend.allow_compile')}
              {renderField('backend.compile_mode')}
            </div>
            <p className="field-hint">
              Fused backends need CUDA and Triton. Explicit compile on CUDA requires the Inductor/C++ toolchain and has
              a start-up cost; Auto falls back to reference rather than failing silently.
            </p>
          </Card>
        )}

        <TuningEstimatePanel />
      </div>

      <div className="step-footer-nav">
        {onBack ? (
          <Button variant="secondary" icon="arrow-left" onClick={onBack}>
            Back to Structure
          </Button>
        ) : (
          <span />
        )}
        <Button variant="primary" iconAfter="arrow-right" onClick={onNext}>
          Continue to Review & launch
        </Button>
      </div>

      <Modal
        open={Boolean(previewPreset)}
        onClose={() => setPreviewPreset(null)}
        title={`Apply preset · ${previewPreset?.name ?? ''}`}
        size="lg"
        footer={
          <>
            <Button variant="secondary" onClick={() => setPreviewPreset(null)}>
              Cancel
            </Button>
            <Button variant="primary" icon="check" onClick={() => previewPreset && applyPreset(previewPreset)}>
              Apply preset
            </Button>
          </>
        }
      >
        {previewPreset && (
          <div className="stack-md">
            <p className="muted">{previewPreset.description}</p>
            {previewPreset.illustrative && (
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
                      {formatValue((previewPreset.launch as Record<string, any>)[key])}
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
              Applying replaces the draft run settings and applies only launch options that differ from library
              defaults; your structure name is kept unless the preset sets one. Rows marked “Will reset” differ from
              the preset but match Default.json, so applying the preset restores their default values. Use Undo in the
              toast to revert immediately.
            </p>
          </div>
        )}
      </Modal>
    </div>
  );
}
