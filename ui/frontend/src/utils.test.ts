import { describe, expect, it } from 'vitest';
import type { Draft, FileRef } from './types';
import {
  applyOutOfMemoryReductions,
  changedSettingsPaths,
  formatBytes,
  formatDuration,
  formatSpaceGroupSetting,
  getPath,
  gsasPickleAckToken,
  gsasPickleAckTokens,
  isEditableTarget,
  isGsasPickleAcknowledged,
  issueStepForField,
  launchOptionChanges,
  mergeLaunchOptions,
  mergeSelectedPaths,
  pruneGsasPickleAcknowledgements,
  setGsasPickleAcknowledgement,
  setPath,
  valuesEqual,
} from './utils';

describe('settings path utilities', () => {
  it('reads and immutably writes nested dotted paths', () => {
    const base = { run: { n_GALLOP_iters: 100 }, pso: { n_swarms: 10 } };
    expect(getPath(base, 'run.n_GALLOP_iters')).toBe(100);
    const next = setPath(base, 'pso.swarm_size', 500);
    expect(getPath(next, 'pso.swarm_size')).toBe(500);
    expect(base).toEqual({ run: { n_GALLOP_iters: 100 }, pso: { n_swarms: 10 } });
    expect(setPath(base, 'new.field', 'x')).toEqual({
      run: { n_GALLOP_iters: 100 },
      pso: { n_swarms: 10 },
      new: { field: 'x' },
    });
  });

  it('compares nested values with float tolerance', () => {
    expect(valuesEqual(1, 1.0000000001)).toBe(true);
    expect(valuesEqual(true, 1)).toBe(false);
    expect(valuesEqual([0.4, 0.9], [0.4, 0.9])).toBe(true);
    expect(valuesEqual({ a: 1 }, { a: 1 })).toBe(true);
    expect(valuesEqual({ a: 1 }, { a: 2 })).toBe(false);
  });

  it('lists changed paths in schema order and merges selected imports', () => {
    const schema = { field_order: ['run.n_GALLOP_iters', 'pso.n_swarms', 'optimiser.lr'] };
    const defaults = { run: { n_GALLOP_iters: 100 }, pso: { n_swarms: 10 }, optimiser: { lr: 0.05 } };
    const current = { run: { n_GALLOP_iters: 5 }, pso: { n_swarms: 10 }, optimiser: { lr: 0.05 } };
    const changed = changedSettingsPaths(schema, current, defaults);
    expect(changed).toEqual(['run.n_GALLOP_iters']);
    const imported = { run: { n_GALLOP_iters: 20 }, pso: { n_swarms: 2 }, optimiser: { lr: 0.1 } };
    const merged = mergeSelectedPaths(current, imported, ['run.n_GALLOP_iters', 'optimiser.lr']);
    expect(getPath(merged, 'run.n_GALLOP_iters')).toBe(20);
    expect(getPath(merged, 'pso.n_swarms')).toBe(10);
    expect(getPath(merged, 'optimiser.lr')).toBe(0.1);
    expect(getPath(current, 'run.n_GALLOP_iters')).toBe(5);
  });
});

describe('formatting and issue routing', () => {
  it('formats non-standard space-group settings with raw symbols', () => {
    expect(
      formatSpaceGroupSetting({
        space_group_symbol: 'P 1 21/n 1',
        space_group_number: 14,
        space_group_setting: 'b2',
        space_group_hermann_mauguin: 'P 21/n',
      }),
    ).toEqual({ symbol: 'P 21/n', detail: 'No. 14 · setting b2' });
  });

  it('formats durations and sizes for scientific summaries', () => {
    expect(formatDuration(0.4)).toBe('0.4s');
    expect(formatDuration(65)).toBe('1m 05s');
    expect(formatDuration(3725)).toBe('1h 02m');
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(2048)).toBe('2.0 KB');
  });

  it('routes issues to the owning Setup step', () => {
    expect(issueStepForField({ severity: 'error', code: 'x', message: '', path: 'files' })).toBe('data');
    expect(issueStepForField({ severity: 'error', code: 'x', message: '', path: 'ack.gsas_pickle' })).toBe('data');
    expect(
      issueStepForField({ severity: 'error', code: 'x', message: '', path: 'optimiser.restraints.0.weight' }),
    ).toBe('structure');
    expect(issueStepForField({ severity: 'error', code: 'x', message: '', path: 'optimiser.n_cooldown' })).toBe(
      'settings',
    );
    expect(issueStepForField({ severity: 'warning', code: 'x', message: '', path: 'backend.backend' })).toBe(
      'settings',
    );
    expect(
      issueStepForField({ severity: 'error', code: 'x', message: '', path: 'optimiser.restraint_weight_type' }),
    ).toBe('structure');
    expect(issueStepForField({ severity: 'warning', code: 'x', message: '', path: 'launch.profile' })).toBe(
      'settings',
    );
    expect(issueStepForField({ severity: 'warning', code: 'x', message: '', path: 'launch.save_trajectories' })).toBe(
      'settings',
    );
    expect(issueStepForField({ severity: 'info', code: 'x', message: '', path: 'launch.memory_opt' })).toBe(
      'settings',
    );
    expect(issueStepForField({ severity: 'warning', code: 'x', message: '', path: 'launch.structure_name' })).toBe(
      'structure',
    );
  });
});

function file(overrides: Partial<FileRef>): FileRef {
  return {
    file_id: 'f1',
    original_name: 'data.gpx',
    role: 'primary',
    size: 10,
    sha256: 'abc123',
    kind: 'gsas_gpx_pickle',
    source: 'upload',
    ...overrides,
  };
}

describe('GSAS-II pickle acknowledgements', () => {
  it('binds acknowledgements to each gpx file hash', () => {
    const files = [file({ file_id: 'f1', sha256: 'hash-one' })];
    expect(gsasPickleAckTokens(files)).toEqual(['gsas_pickle:hash-one']);
    expect(isGsasPickleAcknowledged([], files)).toBe(false);
    expect(isGsasPickleAcknowledged(['gsas_pickle'], files)).toBe(false);
    const acknowledged = setGsasPickleAcknowledgement([], files, true);
    expect(acknowledged).toEqual(['gsas_pickle:hash-one']);
    expect(isGsasPickleAcknowledged(acknowledged, files)).toBe(true);
    expect(setGsasPickleAcknowledgement(acknowledged, files, false)).toEqual([]);
  });

  it('handles multiple gpx files and replacement/pruning', () => {
    const files = [
      file({ file_id: 'f1', sha256: 'hash-one' }),
      file({ file_id: 'f2', original_name: 'second.gpx', sha256: 'hash-two' }),
    ];
    expect(gsasPickleAckTokens(files)).toEqual(['gsas_pickle:hash-one', 'gsas_pickle:hash-two']);
    expect(isGsasPickleAcknowledged([gsasPickleAckToken('hash-one')], files)).toBe(false);
    const acknowledged = setGsasPickleAcknowledgement(['gsas_pickle'], files, true);
    expect(acknowledged).toEqual(['gsas_pickle:hash-one', 'gsas_pickle:hash-two']);
    expect(isGsasPickleAcknowledged(acknowledged, files)).toBe(true);

    const replaced = [file({ file_id: 'f1', sha256: 'hash-new' })];
    const pruned = pruneGsasPickleAcknowledgements(acknowledged, replaced);
    expect(pruned).toEqual([]);
    expect(isGsasPickleAcknowledged(pruned, replaced)).toBe(false);
  });
});

describe('preset and launch option merging', () => {
  const defaults = {
    structure_name: '',
    profile: false,
    step: 1,
    save_trajectories: false,
    memory_opt: false,
  };
  const current = {
    ...defaults,
    structure_name: 'Typed structure name',
  };

  it('preserves the structure name when a preset leaves it at the default', () => {
    const presetLaunch = { ...defaults, profile: true, step: 2, memory_opt: true };
    expect(launchOptionChanges(presetLaunch, defaults)).toEqual(['profile', 'step', 'memory_opt']);
    const merged = mergeLaunchOptions(current, presetLaunch, defaults);
    expect(merged.structure_name).toBe('Typed structure name');
    expect(merged.profile).toBe(true);
    expect(merged.step).toBe(2);
    expect(merged.memory_opt).toBe(true);
  });

  it('applies an explicit non-empty preset structure name', () => {
    const merged = mergeLaunchOptions(current, { ...defaults, structure_name: 'Preset name' }, defaults);
    expect(merged.structure_name).toBe('Preset name');
  });
});

function makeOomDraft(settings: Record<string, any>): Draft {
  return {
    source: 'upload',
    example_id: null,
    program: 'DASH',
    files: [],
    settings,
    launch: {
      structure_name: '',
      profile: false,
      step: 1,
      save_trajectories: false,
      memory_opt: false,
    },
    h_torsion_choice: null,
    acknowledgements: [],
    preset_id: null,
  } as unknown as Draft;
}

describe('out-of-memory reduced load', () => {
  it('halves particles and reflections, caps reflections at 50% and enables warm-up', () => {
    const draft = {
      source: 'upload',
      example_id: null,
      program: 'DASH',
      files: [],
      settings: {
        pso: { swarm_size: 1000 },
        calculation: { reflection_percentage: 25 },
      },
      launch: {
        structure_name: '',
        profile: false,
        step: 1,
        save_trajectories: false,
        memory_opt: false,
      },
      h_torsion_choice: null,
      acknowledgements: [],
      preset_id: null,
    } as unknown as Draft;
    applyOutOfMemoryReductions(draft);
    expect(draft.settings.pso.swarm_size).toBe(500);
    expect(draft.settings.pso.particle_count_mode).toBe('manual');
    expect(draft.settings.calculation.reflection_percentage).toBe(12.5);
    expect(draft.launch.memory_opt).toBe(true);

    const high = {
      ...draft,
      settings: { pso: { swarm_size: 1 }, calculation: { reflection_percentage: 100 } },
      launch: { ...draft.launch, memory_opt: false },
    } as unknown as Draft;
    applyOutOfMemoryReductions(high);
    expect(high.settings.pso.swarm_size).toBe(1);
    expect(high.settings.calculation.reflection_percentage).toBe(50);
    expect(high.launch.memory_opt).toBe(true);
  });

  it('guarantees a reduced effective population in default Auto mode and uses resolved counts', () => {
    const autoDraft = {
      source: 'upload',
      example_id: null,
      program: 'DASH',
      files: [],
      settings: {
        pso: {
          particle_count_mode: 'auto_throughput',
          n_swarms: 10,
          swarm_size: 1000,
          auto_max_particles: 0,
          auto_memory_fraction: 0.8,
        },
        calculation: { reflection_percentage: 80 },
      },
      launch: {
        structure_name: '',
        profile: false,
        step: 1,
        save_trajectories: false,
        memory_opt: false,
      },
      h_torsion_choice: null,
      acknowledgements: [],
      preset_id: null,
    } as unknown as Draft;
    applyOutOfMemoryReductions(autoDraft);
    expect(autoDraft.settings.pso.particle_count_mode).toBe('manual');
    expect(autoDraft.settings.pso.n_swarms).toBe(5);
    expect(autoDraft.settings.pso.swarm_size).toBe(1000);
    expect(autoDraft.settings.pso.n_swarms * autoDraft.settings.pso.swarm_size).toBeLessThanOrEqual(5000);
    expect(autoDraft.settings.pso.auto_max_particles).toBe(5000);
    expect(autoDraft.settings.pso.auto_memory_fraction).toBeLessThan(0.8);
    expect(autoDraft.settings.calculation.reflection_percentage).toBe(40);

    const resolvedAuto = structuredClone(autoDraft);
    resolvedAuto.settings.pso.particle_count_mode = 'auto_throughput';
    resolvedAuto.settings.pso.n_swarms = 10;
    resolvedAuto.settings.pso.swarm_size = 1000;
    applyOutOfMemoryReductions(resolvedAuto, { nSwarms: 20, swarmSize: 1000 });
    expect(resolvedAuto.settings.pso.particle_count_mode).toBe('manual');
    expect(resolvedAuto.settings.pso.n_swarms * resolvedAuto.settings.pso.swarm_size).toBeLessThanOrEqual(
      10000,
    );
  });

  it('never raises low valid reflections or memory fraction', () => {
    for (const [current, expected] of [
      [0.1, 0.1],
      [0.5, 0.25],
      [1, 0.5],
    ] as const) {
      const draft = makeOomDraft({
        pso: { swarm_size: 100, auto_memory_fraction: 0.8 },
        calculation: { reflection_percentage: current },
      });
      applyOutOfMemoryReductions(draft);
      expect(draft.settings.calculation.reflection_percentage).toBe(expected);
    }

    const lowFraction = makeOomDraft({
      pso: { swarm_size: 100, auto_memory_fraction: 0.05 },
      calculation: { reflection_percentage: 100 },
    });
    applyOutOfMemoryReductions(lowFraction);
    expect(lowFraction.settings.pso.auto_memory_fraction).toBe(0.04);
    expect(lowFraction.settings.pso.auto_memory_fraction).toBeLessThanOrEqual(0.05);
    expect(lowFraction.settings.pso.auto_memory_fraction).toBeGreaterThanOrEqual(0.01);
  });

  it('keeps a 1 x 1 population at one particle while enabling warm-up', () => {
    const draft = makeOomDraft({
      pso: {
        particle_count_mode: 'auto_throughput',
        n_swarms: 1,
        swarm_size: 1,
        auto_max_particles: 0,
        auto_memory_fraction: 0.8,
      },
      calculation: { reflection_percentage: 100 },
    });
    applyOutOfMemoryReductions(draft);
    expect(draft.settings.pso.particle_count_mode).toBe('manual');
    expect(draft.settings.pso.n_swarms).toBe(1);
    expect(draft.settings.pso.swarm_size).toBe(1);
    expect(draft.settings.pso.auto_max_particles).toBe(1);
    expect(draft.launch.memory_opt).toBe(true);
  });

  it('detects editable keyboard targets', () => {
    expect(isEditableTarget({ tagName: 'INPUT' } as unknown as EventTarget)).toBe(true);
    expect(isEditableTarget({ tagName: 'TEXTAREA' } as unknown as EventTarget)).toBe(true);
    expect(isEditableTarget({ tagName: 'BUTTON' } as unknown as EventTarget)).toBe(false);
    expect(isEditableTarget(null)).toBe(false);
  });
});
