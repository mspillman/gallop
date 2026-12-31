import { describe, expect, it } from 'vitest';
import {
  changedSettingsPaths,
  formatBytes,
  formatDuration,
  formatSpaceGroupSetting,
  getPath,
  issueStepForField,
  mergeSelectedPaths,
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
    expect(issueStepForField({ severity: 'warning', code: 'x', message: '', path: 'launch.save_trajectories' })).toBe(
      'review',
    );
  });
});
