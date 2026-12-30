// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { IterationsTable } from './IterationsTable';
import type { RunSnapshot } from '../types';

const run = {
  id: 'run-1',
  best_iteration_index: 0,
  artifacts: [],
  series: [
    {
      index: 0,
      run_index: 1,
      iteration: 1,
      best_chisqd: 12.3,
      mean_chisqd: 20,
      elapsed_seconds: 10.5,
      iteration_seconds: 2.25,
      markers: [],
      marker_labels: [],
    },
    {
      index: 1,
      run_index: 1,
      iteration: 2,
      best_chisqd: 10.1,
      mean_chisqd: 18,
      elapsed_seconds: 13,
      iteration_seconds: null,
      markers: [],
      marker_labels: [],
    },
  ],
} as unknown as RunSnapshot;

afterEach(() => cleanup());

describe('IterationsTable', () => {
  it('shows cumulative elapsed and per-iteration duration columns', () => {
    render(<IterationsTable run={run} />);
    expect(screen.getByRole('columnheader', { name: 'Elapsed' })).toBeTruthy();
    expect(screen.getByRole('columnheader', { name: 'Iteration time' })).toBeTruthy();
    expect(screen.getByText('10.50s')).toBeTruthy();
    expect(screen.getByText('2.25s')).toBeTruthy();
    expect(screen.getByText('13.00s')).toBeTruthy();
    expect(screen.getAllByText('—').length).toBeGreaterThanOrEqual(1);
  });
});
