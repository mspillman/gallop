// @vitest-environment jsdom
import { useEffect, useState } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { StructurePreview } from '../types';

const listeners = new Set<() => void>();

let storeDraft: any;

const mockState: any = {
  get draft() {
    return storeDraft;
  },
  get validation() {
    return {
      ready: true,
      issues: [],
      structure: {
        atom_labels: ['C1', 'C2', 'C3', 'C4', 'H1'],
        effective_ignore_h_atoms: true,
        preview: PREVIEW,
      },
    };
  },
  get schema() {
    return { defaults: {} };
  },
  get theme() {
    return 'light';
  },
  updateDraft(mutator: (draft: any) => void) {
    const next = JSON.parse(JSON.stringify(storeDraft));
    mutator(next);
    storeDraft = next;
    for (const listener of listeners) listener();
  },
};

vi.mock('../state', () => ({
  useApp: () => mockState,
}));

import { RestraintEditor } from '../screens/setup/RestraintEditor';
import { StructureViewer } from './StructureViewer';

const PREVIEW: StructurePreview = {
  ignore_h: true,
  labels_unique: true,
  fragments: [
    {
      fragment_index: 0,
      filename: 'frag.zmatrix',
      atoms: [
        { serial: 1, local_index: 0, label: 'C1', element: 'C', is_hydrogen: false, x: 0, y: 0, z: 0, in_no_h_model: true },
        { serial: 2, local_index: 1, label: 'C2', element: 'C', is_hydrogen: false, x: 1.75, y: 0, z: 0, in_no_h_model: true },
        { serial: 3, local_index: 2, label: 'C3', element: 'C', is_hydrogen: false, x: 1.75, y: 1, z: 0, in_no_h_model: true },
        { serial: 4, local_index: 3, label: 'C4', element: 'C', is_hydrogen: false, x: 1.75, y: 1, z: 1, in_no_h_model: true },
        { serial: 5, local_index: 4, label: 'H1', element: 'H', is_hydrogen: true, x: 0, y: 0, z: 1, in_no_h_model: false },
      ],
      bonds: [
        [1, 2],
        [2, 3],
        [3, 4],
      ],
    },
  ],
};

const DUPLICATE_PREVIEW: StructurePreview = {
  ignore_h: true,
  labels_unique: false,
  fragments: [
    {
      fragment_index: 0,
      filename: 'frag_a.zmatrix',
      atoms: [
        { serial: 1, local_index: 0, label: 'C1', element: 'C', is_hydrogen: false, x: 0, y: 0, z: 0, in_no_h_model: true },
        { serial: 2, local_index: 1, label: 'C2', element: 'C', is_hydrogen: false, x: 1.25, y: 0, z: 0, in_no_h_model: true },
      ],
      bonds: [[1, 2]],
    },
    {
      fragment_index: 1,
      filename: 'frag_b.zmatrix',
      atoms: [
        { serial: 3, local_index: 0, label: 'C1', element: 'C', is_hydrogen: false, x: 5, y: 0, z: 0, in_no_h_model: true },
        { serial: 4, local_index: 1, label: 'C2', element: 'C', is_hydrogen: false, x: 6.4, y: 0, z: 0, in_no_h_model: true },
      ],
      bonds: [[3, 4]],
    },
  ],
};

function makeMockViewer() {
  const atomsByModel: any[][] = [];
  const viewer: any = {
    setBackgroundColor: vi.fn(),
    addModel: vi.fn((data: string) => {
      const lines = data.split('\n');
      const countsLine = lines.find((line) => line.includes('V2000'));
      const atomCount = countsLine
        ? Number(countsLine.trim().split(/\s+/)[0])
        : lines.filter((line) => line.startsWith('ATOM ')).length;
      // Real CIF/SDF parsing leaves atom.index unset when assignBonds is false.
      const atoms = Array.from({ length: atomCount }, (_, index) => ({
        serial: index,
        atom: '',
        elem: '',
        properties: {} as Record<string, unknown>,
        bonds: [] as number[],
        bondOrder: [] as number[],
      })) as any[];
      atomsByModel.push(atoms);
      viewer.lastAtoms = atoms;
      return {
        atoms,
        selectedAtoms: vi.fn(() => atoms),
        getAtoms: vi.fn(() => atoms),
      };
    }),
    removeAllModels: vi.fn(),
    removeModel: vi.fn(),
    setStyle: vi.fn(),
    addLabel: vi.fn(() => ({ id: Math.random() })),
    removeLabel: vi.fn(),
    removeAllLabels: vi.fn(),
    addUnitCell: vi.fn(),
    removeUnitCell: vi.fn(),
    setClickable: vi.fn(),
    setHoverable: vi.fn(),
    getView: vi.fn(() => [1, 2, 3, 0.8, 0.2, 0.3, 0.4, 0.5, 0.6, 7, 8, 9]),
    setView: vi.fn(),
    zoomTo: vi.fn(),
    render: vi.fn(),
    clear: vi.fn(),
  };
  return viewer;
}

let mockViewer: any;

beforeEach(() => {
  mockViewer = makeMockViewer();
  window.$3Dmol = { createViewer: vi.fn(() => mockViewer) };
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({} as any);
  storeDraft = {
    settings: {
      structure: { ignore_H_atoms: true, temperature: 0 },
      optimiser: {
        restraint_weight_type: 'chisqd',
        restraints: [{ type: 'distance', atom1: '', atom2: '', value: 1.5, weight: 0.5 }],
      },
    },
  };
});

afterEach(() => {
  cleanup();
  listeners.clear();
  vi.restoreAllMocks();
  delete window.$3Dmol;
});

function EditorHarness({ preview = PREVIEW, ignoreH = true }: { preview?: StructurePreview | null; ignoreH?: boolean }) {
  const [, setVersion] = useState(0);
  useEffect(() => {
    const listener = () => setVersion((value) => value + 1);
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  }, []);
  return <RestraintEditor preview={preview} ignoreH={ignoreH} />;
}

async function waitForViewer() {
  await waitFor(() => expect(window.$3Dmol!.createViewer).toHaveBeenCalled());
}

describe('RestraintPicker in restraint editor', () => {
  it('picks atoms in order, disables hydrogens, and auto-fills the target distance', async () => {
    render(<EditorHarness />);
    await waitForViewer();

    // Hydrogens removed for the run are hidden from the viewer/atom list.
    expect(screen.queryByRole('button', { name: /H1/ })).toBeNull();

    await waitFor(() =>
      expect(
        [...mockViewer.setClickable.mock.calls].some((call: any[]) => call[1] === true),
      ).toBe(true),
    );
    const activeClickable = [...mockViewer.setClickable.mock.calls]
      .reverse()
      .find((call: any[]) => call[1] === true);
    expect(activeClickable).toBeTruthy();
    // Clicking a disabled hydrogen serial through the 3Dmol callback is ignored.
    act(() => activeClickable![2]({ serial: 5, properties: { previewSerial: 5 } }));
    expect((screen.getByLabelText('Atom 1') as HTMLInputElement).value).toBe('');
    // Clicking an allowed atom in 3Dmol fills the next ordered slot.
    act(() => activeClickable![2]({ serial: 1, properties: { previewSerial: 1 } }));
    fireEvent.click(screen.getByRole('button', { name: /^C2\b/ }));

    expect((screen.getByLabelText('Atom 1') as HTMLInputElement).value).toBe('C1');
    expect((screen.getByLabelText('Atom 2') as HTMLInputElement).value).toBe('C2');
    expect((screen.getByLabelText(/Target/) as HTMLInputElement).value).toBe('1.75');
    expect(screen.getByLabelText('Picked atom slots').textContent).toContain('C1');
    expect(screen.getByLabelText('Picked atom slots').textContent).toContain('C2');
    expect(storeDraft.settings.optimiser.restraints[0]).toEqual({
      type: 'distance',
      atom1: 'C1',
      atom2: 'C2',
      value: 1.75,
      weight: 0.5,
    });

    // The 3Dmol picking selection excludes hydrogens when ignore_h is effective.
    const clickableCalls = mockViewer.setClickable.mock.calls;
    expect(
      clickableCalls.some(
        (call: any[]) =>
          call[1] === true &&
          call[0] &&
          Array.isArray(call[0].serial) &&
          call[0].serial.includes(1) &&
          !call[0].serial.includes(5),
      ),
    ).toBe(true);
    // Preview atoms get flat indices and explicit Z-matrix bonds assigned.
    expect(mockViewer.lastAtoms[0].index).toBe(0);
    expect(mockViewer.lastAtoms[0].serial).toBe(1);
    expect(mockViewer.lastAtoms[0].bonds).toContain(1);
    expect(mockViewer.lastAtoms[1].bonds).toContain(0);
  });

  it('switches rows without losing picks and auto-fills torsion targets', async () => {
    storeDraft.settings.optimiser.restraints = [
      { type: 'distance', atom1: '', atom2: '', value: 1.5, weight: 0.5 },
      { type: 'torsion', atom1: '', atom2: '', atom3: '', atom4: '', value: 180, weight: 0.5 },
    ];
    render(<EditorHarness />);
    await waitForViewer();

    fireEvent.click(screen.getByRole('button', { name: /^C1\b/ }));
    fireEvent.click(screen.getByRole('button', { name: /^C2\b/ }));
    for (const label of ['C1', 'C2', 'C3', 'C4']) {
      fireEvent.click(screen.getAllByRole('button', { name: new RegExp(`^${label}\\b`) })[0]);
    }

    const restraints = storeDraft.settings.optimiser.restraints;
    expect(restraints[0]).toMatchObject({ type: 'distance', atom1: 'C1', atom2: 'C2', value: 1.75 });
    expect(restraints[1]).toMatchObject({
      type: 'torsion',
      atom1: 'C1',
      atom2: 'C2',
      atom3: 'C3',
      atom4: 'C4',
      value: 90,
    });
    expect((document.getElementById('restraint-0-atom1') as HTMLInputElement).value).toBe('C1');
    expect((document.getElementById('restraint-1-atom4') as HTMLInputElement).value).toBe('C4');
  });

  it('auto-fills angle targets from the two picked bond vectors', async () => {
    storeDraft.settings.optimiser.restraints = [
      { type: 'angle', atom1: '', atom2: '', atom3: '', atom4: '', value: 120, weight: 0.5 },
    ];
    render(<EditorHarness />);
    await waitForViewer();

    for (const label of ['C1', 'C2', 'C3', 'C4']) {
      fireEvent.click(screen.getByRole('button', { name: new RegExp(`^${label}\\b`) }));
    }
    expect(storeDraft.settings.optimiser.restraints[0]).toMatchObject({
      type: 'angle',
      atom1: 'C1',
      atom2: 'C2',
      atom3: 'C3',
      atom4: 'C4',
      value: 90,
    });
  });

  it('emits Z-matrix selectors and preserves them when values change when labels are not unique', async () => {
    storeDraft.settings.optimiser.restraints = [
      { type: 'distance', atom1: '', atom2: '', value: 1.5, weight: 0.5 },
    ];
    render(<EditorHarness preview={DUPLICATE_PREVIEW} />);
    await waitForViewer();

    // Pick C1/C2 from the second fragment to disambiguate duplicate labels.
    const secondFragment = screen.getByText('frag_b.zmatrix').parentElement!;
    const buttons = secondFragment.querySelectorAll('button');
    fireEvent.click(buttons[0]);
    fireEvent.click(buttons[1]);

    expect(storeDraft.settings.optimiser.restraints[0]).toMatchObject({
      type: 'distance',
      atom1: 'C1',
      atom2: 'C2',
      zm1: 'frag_b.zmatrix',
      zm2: 'frag_b.zmatrix',
      value: 1.4,
    });

    // Editing the weight must round-trip the zm selectors without dropping them.
    const weightInput = document.getElementById('restraint-0-weight') as HTMLInputElement;
    fireEvent.change(weightInput, { target: { value: '0.8' } });
    expect(storeDraft.settings.optimiser.restraints[0]).toMatchObject({
      zm1: 'frag_b.zmatrix',
      zm2: 'frag_b.zmatrix',
      weight: 0.8,
    });
  });

  it('handles a missing preview gracefully and keeps manual label entry', () => {
    render(<EditorHarness preview={null} />);
    expect(screen.getByText('Structure preview unavailable')).toBeTruthy();
    expect(screen.queryByRole('button', { name: /Pick from viewer/i })).toBeNull();
    expect((screen.getByLabelText('Atom 1') as HTMLInputElement).disabled).toBe(false);
  });

  it('creates a distance restraint on the first viewer click when no rows exist', async () => {
    storeDraft.settings.optimiser.restraints = [];
    render(<EditorHarness />);
    await waitForViewer();

    fireEvent.click(screen.getByRole('button', { name: /^C1\b/ }));
    expect(storeDraft.settings.optimiser.restraints).toHaveLength(1);
    expect(storeDraft.settings.optimiser.restraints[0]).toMatchObject({
      type: 'distance',
      atom1: 'C1',
    });
    fireEvent.click(screen.getByRole('button', { name: /^C2\b/ }));
    expect(storeDraft.settings.optimiser.restraints[0]).toMatchObject({
      type: 'distance',
      atom1: 'C1',
      atom2: 'C2',
      value: 1.75,
    });
  });
});

describe('StructureViewer lifecycle', () => {
  it('reuses the viewer and camera across CIF/style/cell/theme updates and zooms only on reset', async () => {
    const { rerender } = render(
      <StructureViewer cif="data_one" showCell styleMode="sphere-stick" theme="light" />,
    );
    await waitFor(() => expect(mockViewer.addModel).toHaveBeenCalledTimes(1));
    expect(window.$3Dmol!.createViewer).toHaveBeenCalledTimes(1);
    expect(mockViewer.zoomTo).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(mockViewer.addUnitCell).toHaveBeenCalled());
    mockViewer.addUnitCell.mockClear();

    rerender(<StructureViewer cif="data_two" showCell={false} styleMode="stick" theme="dark" />);
    await waitFor(() => expect(mockViewer.addModel).toHaveBeenCalledTimes(2));
    expect(window.$3Dmol!.createViewer).toHaveBeenCalledTimes(1);
    expect(mockViewer.zoomTo).toHaveBeenCalledTimes(1);
    expect(mockViewer.setView).toHaveBeenCalled();
    expect(mockViewer.setBackgroundColor).toHaveBeenCalledWith('#0B1120');
    await waitFor(() => expect(mockViewer.removeUnitCell).toHaveBeenCalled());
    expect(mockViewer.addUnitCell).not.toHaveBeenCalled();

    rerender(
      <StructureViewer
        cif="data_two"
        showCell={false}
        styleMode="line"
        theme="dark"
        resetSignal={1}
      />,
    );
    await waitFor(() => expect(mockViewer.zoomTo).toHaveBeenCalledTimes(2));
    expect(window.$3Dmol!.createViewer).toHaveBeenCalledTimes(1);
  });
});
