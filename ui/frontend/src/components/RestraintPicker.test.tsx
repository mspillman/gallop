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

const PREVIEW_WITH_H: StructurePreview = {
  ...PREVIEW,
  ignore_h: false,
};

const CIF_WITH_H = `data_test
loop_
_atom_site_type_symbol
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C C1 0.0 0.0 0.0
H H1 0.1 0.1 0.1
`;

const CIF_WITHOUT_H = `data_test
loop_
_atom_site_type_symbol
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C C1 0.0 0.0 0.0
`;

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
    addLine: vi.fn(),
    addCylinder: vi.fn(),
    removeAllShapes: vi.fn(),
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

function EditorHarness({
  preview = PREVIEW,
  ignoreH = true,
  onBreakRing,
  breakingRing = false,
}: {
  preview?: StructurePreview | null;
  ignoreH?: boolean;
  onBreakRing?: (
    fileId: string,
    atom1: number,
    atom2: number,
    addRestraint: boolean,
  ) => Promise<void> | void;
  breakingRing?: boolean;
}) {
  const [, setVersion] = useState(0);
  useEffect(() => {
    const listener = () => setVersion((value) => value + 1);
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  }, []);
  return (
    <RestraintEditor
      preview={preview}
      ignoreH={ignoreH}
      onBreakRing={onBreakRing}
      breakingRing={breakingRing}
    />
  );
}

async function waitForViewer() {
  await waitFor(() => expect(window.$3Dmol!.createViewer).toHaveBeenCalled());
}

describe('RestraintPicker in restraint editor', () => {
  it('picks atoms in order, disables hydrogens, and auto-fills the target distance', async () => {
    render(<EditorHarness />);
    await waitForViewer();

    // Hydrogens removed for the run are hidden from the viewer/atom list, with no H toggle.
    expect(screen.queryByRole('button', { name: /H1/ })).toBeNull();
    expect(screen.queryByRole('button', { name: /hydrogens/i })).toBeNull();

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
    fireEvent.click(screen.getByRole('button', { name: /^Pick C2\b/ }));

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

    fireEvent.click(screen.getByRole('button', { name: /^Pick C1\b/ }));
    fireEvent.click(screen.getByRole('button', { name: /^Pick C2\b/ }));
    for (const label of ['C1', 'C2', 'C3', 'C4']) {
      fireEvent.click(screen.getAllByRole('button', { name: new RegExp(`^Pick ${label}\\b`) })[0]);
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
      fireEvent.click(screen.getByRole('button', { name: new RegExp(`^Pick ${label}\\b`) }));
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

    fireEvent.click(screen.getByRole('button', { name: /^Pick C1\b/ }));
    expect(storeDraft.settings.optimiser.restraints).toHaveLength(1);
    expect(storeDraft.settings.optimiser.restraints[0]).toMatchObject({
      type: 'distance',
      atom1: 'C1',
    });
    fireEvent.click(screen.getByRole('button', { name: /^Pick C2\b/ }));
    expect(storeDraft.settings.optimiser.restraints[0]).toMatchObject({
      type: 'distance',
      atom1: 'C1',
      atom2: 'C2',
      value: 1.75,
    });
  });

  it('prepends a new restraint at the top when Add restraint is clicked', async () => {
    storeDraft.settings.optimiser.restraints = [
      { type: 'distance', atom1: 'C1', atom2: 'C2', value: 1.75, weight: 0.5 },
    ];
    render(<EditorHarness />);
    await waitForViewer();

    fireEvent.click(screen.getByRole('button', { name: /Add restraint/i }));
    const restraints = storeDraft.settings.optimiser.restraints;
    expect(restraints).toHaveLength(2);
    expect(restraints[0]).toMatchObject({ type: 'distance', atom1: '', atom2: '', value: 1.5 });
    expect(restraints[1]).toMatchObject({ type: 'distance', atom1: 'C1', atom2: 'C2', value: 1.75 });
    expect((document.getElementById('restraint-0-atom1') as HTMLInputElement).value).toBe('');
    expect((document.getElementById('restraint-1-atom1') as HTMLInputElement).value).toBe('C1');
  });

  it('draws persistent restraint lines in the preview viewer and clears them when removed', async () => {
    storeDraft.settings.optimiser.restraints = [
      { type: 'distance', atom1: 'C1', atom2: 'C2', value: 1.75, weight: 0.5 },
    ];
    render(<EditorHarness />);
    await waitForViewer();

    await waitFor(() => expect(mockViewer.addLine).toHaveBeenCalled());
    expect(mockViewer.addLine).toHaveBeenCalledWith(
      expect.objectContaining({
        start: { x: 0, y: 0, z: 0 },
        end: { x: 1.75, y: 0, z: 0 },
        color: '#f97316',
        dashed: true,
      }),
    );

    mockViewer.addLine.mockClear();
    mockViewer.removeAllShapes.mockClear();
    fireEvent.click(screen.getByRole('button', { name: /Delete restraint 1/i }));
    await waitFor(() => expect(mockViewer.removeAllShapes).toHaveBeenCalled());
    expect(mockViewer.addLine).not.toHaveBeenCalled();
  });

  it('draws angle and torsion restraint segment guides persistently', async () => {
    storeDraft.settings.optimiser.restraints = [
      { type: 'angle', atom1: 'C1', atom2: 'C2', atom3: 'C3', atom4: 'C4', value: 90, weight: 0.5 },
      { type: 'torsion', atom1: 'C1', atom2: 'C2', atom3: 'C3', atom4: 'C4', value: 180, weight: 0.5 },
    ];
    render(<EditorHarness />);
    await waitForViewer();

    await waitFor(() =>
      expect(
        mockViewer.addLine.mock.calls.some((call: any[]) => call[0].color === '#8b5cf6'),
      ).toBe(true),
    );
    const lastBatch = mockViewer.addLine.mock.calls.slice(-5);
    expect(lastBatch.filter((call: any[]) => call[0].color === '#0f9f6e')).toHaveLength(2);
    expect(lastBatch.filter((call: any[]) => call[0].color === '#8b5cf6')).toHaveLength(3);
  });
  it('highlights ring-closing bonds, selects them from the viewer or list, and breaks them with optional restraint', async () => {
    const ringPreview: StructurePreview = {
      ...PREVIEW,
      fragments: [
        {
          ...PREVIEW.fragments[0],
          file_id: 'zm-file-1',
          ring_bonds: [[1, 2]],
        },
      ],
    };
    storeDraft.settings.optimiser.restraints = [];
    const onBreakRing = vi.fn();
    render(<EditorHarness preview={ringPreview} onBreakRing={onBreakRing} />);
    await waitForViewer();

    const ringToggle = screen.getByRole('switch', { name: /Highlight ring bonds/i });
    fireEvent.click(ringToggle);
    await waitFor(() =>
      expect(mockViewer.addCylinder).toHaveBeenCalledWith(
        expect.objectContaining({ color: '#f59e0b', radius: 0.36, opacity: 0.95 }),
      ),
    );
    expect(
      mockViewer.addLabel.mock.calls.some((call: any[]) => call[0] === 'C1–C2'),
    ).toBe(true);

    expect(screen.getByRole('group', { name: /Ring-closing bonds/i })).toBeTruthy();
    const bondButton = screen.getByRole('button', { name: 'C1–C2' });
    expect(bondButton.getAttribute('aria-pressed')).toBe('false');

    // Ring highlight mode never hijacks atom picking: clicking an endpoint
    // atom still fills the active restraint slot.
    const activeClickable = [...mockViewer.setClickable.mock.calls]
      .reverse()
      .find((call: any[]) => call[1] === true);
    act(() => activeClickable![2]({ serial: 1, properties: { previewSerial: 1 } }));
    await waitFor(() =>
      expect(storeDraft.settings.optimiser.restraints[0]).toMatchObject({ atom1: 'C1' }),
    );
    expect(bondButton.getAttribute('aria-pressed')).toBe('false');

    fireEvent.click(bondButton);
    await waitFor(() => expect(bondButton.getAttribute('aria-pressed')).toBe('true'));
    await waitFor(() =>
      expect(mockViewer.addCylinder).toHaveBeenCalledWith(
        expect.objectContaining({ color: '#dc2626', radius: 0.46, opacity: 0.95 }),
      ),
    );

    fireEvent.click(screen.getByLabelText(/Add a distance restraint across the opened ring/i));
    fireEvent.click(screen.getByRole('button', { name: /Break ring bond/i }));
    await waitFor(() =>
      expect(onBreakRing).toHaveBeenCalledWith('zm-file-1', 0, 1, true),
    );
  });
});

describe('StructureViewer hydrogen visibility', () => {
  it('toggles hydrogens in preview viewers when hydrogens are included for the run', async () => {
    render(<StructureViewer cif={null} preview={PREVIEW_WITH_H} showCell={false} />);
    await waitForViewer();

    expect(screen.getByRole('button', { name: /Hide hydrogens/i })).toBeTruthy();
    expect(mockViewer.lastAtoms).toHaveLength(5);
    mockViewer.setStyle.mockClear();
    fireEvent.click(screen.getByRole('button', { name: /Hide hydrogens/i }));
    expect(screen.getByRole('button', { name: /Show hydrogens/i })).toBeTruthy();
    await waitFor(() => expect(mockViewer.lastAtoms).toHaveLength(4));
    await waitFor(() =>
      expect(mockViewer.setStyle).toHaveBeenCalledWith(
        { properties: { hydrogen: true } },
        { sphere: { hidden: true }, stick: { hidden: true } },
      ),
    );

    mockViewer.setStyle.mockClear();
    fireEvent.click(screen.getByRole('button', { name: /Show hydrogens/i }));
    expect(screen.getByRole('button', { name: /Hide hydrogens/i })).toBeTruthy();
    await waitFor(() => expect(mockViewer.lastAtoms).toHaveLength(5));
    await waitFor(() =>
      expect(mockViewer.setStyle).toHaveBeenCalledWith(
        {},
        { sphere: { scale: 0.15 }, stick: { radius: 0.25 } },
      ),
    );
    expect(mockViewer.setStyle).not.toHaveBeenCalledWith(
      { properties: { hydrogen: true } },
      { sphere: { hidden: true }, stick: { hidden: true } },
    );
  });

  it('toggles hydrogens for a result CIF viewer that includes H atoms', async () => {
    render(<StructureViewer cif={CIF_WITH_H} showCell={false} />);
    await waitForViewer();

    expect(screen.getByRole('button', { name: /Hide hydrogens/i })).toBeTruthy();
    expect(mockViewer.addModel.mock.calls[0][0]).toContain('H H1');
    mockViewer.setStyle.mockClear();
    fireEvent.click(screen.getByRole('button', { name: /Hide hydrogens/i }));
    expect(screen.getByRole('button', { name: /Show hydrogens/i })).toBeTruthy();
    await waitFor(() => expect(mockViewer.addModel).toHaveBeenCalledTimes(2));
    expect(mockViewer.addModel.mock.calls[1][0]).not.toContain('H H1');
    await waitFor(() =>
      expect(mockViewer.setStyle).toHaveBeenCalledWith(
        { elem: 'H' },
        { sphere: { hidden: true }, stick: { hidden: true } },
      ),
    );

    fireEvent.click(screen.getByRole('button', { name: /Show hydrogens/i }));
    expect(screen.getByRole('button', { name: /Hide hydrogens/i })).toBeTruthy();
    await waitFor(() => expect(mockViewer.addModel).toHaveBeenCalledTimes(3));
    expect(mockViewer.addModel.mock.calls[2][0]).toContain('H H1');
  });

  it('keeps hydrogens hidden without a toggle when H removal is active', async () => {
    render(<StructureViewer cif={CIF_WITH_H} showCell={false} ignoreHydrogens />);
    await waitForViewer();

    expect(screen.queryByRole('button', { name: /hydrogens/i })).toBeNull();
    await waitFor(() =>
      expect(mockViewer.setStyle).toHaveBeenCalledWith(
        { elem: 'H' },
        { sphere: { hidden: true }, stick: { hidden: true } },
      ),
    );
    // H removal hides hydrogens rather than rendering greyed-out atoms.
    expect(
      mockViewer.setStyle.mock.calls.some((call: any[]) => call[1]?.sphere?.opacity != null),
    ).toBe(false);
  });

  it('omits the H toggle when a CIF contains no hydrogen atoms', async () => {
    render(<StructureViewer cif={CIF_WITHOUT_H} showCell={false} />);
    await waitForViewer();

    expect(screen.queryByRole('button', { name: /hydrogens/i })).toBeNull();
  });

  it('keeps included hydrogens in the restraint picker atom list after hiding them in the viewer', async () => {
    render(<EditorHarness preview={PREVIEW_WITH_H} ignoreH={false} />);
    await waitForViewer();

    expect(screen.getByRole('button', { name: /^Pick H1\b/ })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: /Hide hydrogens/i }));
    expect(screen.getByRole('button', { name: /Show hydrogens/i })).toBeTruthy();
    expect(screen.getByRole('button', { name: /^Pick H1\b/ })).toBeTruthy();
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

  it('resets the camera and clears the persisted pose on double-click', async () => {
    const { unmount } = render(
      <StructureViewer cif="data_one" showCell={false} viewKey="run:dblclick:structure" />,
    );
    await waitFor(() => expect(mockViewer.addModel).toHaveBeenCalledTimes(1));
    mockViewer.zoomTo.mockClear();
    const resetPose = [0, 0, 0, 0.9, 0.1, 0.2, 0.3, 0.4];
    mockViewer.getView.mockImplementation(() => resetPose);

    fireEvent.doubleClick(screen.getByRole('img', { name: /Interactive 3D structure viewer/i }));
    await waitFor(() => expect(mockViewer.zoomTo).toHaveBeenCalledTimes(1));

    mockViewer.setView.mockClear();
    unmount();
    render(<StructureViewer cif="data_one" showCell={false} viewKey="run:dblclick:structure" />);
    await waitFor(() => expect(mockViewer.setView).toHaveBeenCalledWith(resetPose));
  });

  it('preserves the user camera pose across CIF updates and viewer remounts with viewKey', async () => {
    const { rerender, unmount } = render(
      <StructureViewer cif="data_one" showCell={false} viewKey="run:1:structure" />,
    );
    await waitFor(() => expect(mockViewer.addModel).toHaveBeenCalledTimes(1));
    mockViewer.zoomTo.mockClear();
    mockViewer.setView.mockClear();
    const userPose = [7, 8, 9, 0.5, 0.1, 0.2, 0.3, 0.9];
    mockViewer.getView.mockImplementation(() => userPose);

    rerender(<StructureViewer cif="data_two" showCell={false} viewKey="run:1:structure" />);
    await waitFor(() => expect(mockViewer.setView).toHaveBeenCalledWith(userPose));
    expect(mockViewer.zoomTo).not.toHaveBeenCalled();

    const remountPose = [1, 2, 3, 0.9, 0.4, 0.5, 0.6, 0.7];
    mockViewer.getView.mockImplementation(() => remountPose);
    unmount();
    mockViewer.addModel.mockClear();
    mockViewer.setView.mockClear();
    mockViewer.zoomTo.mockClear();

    render(<StructureViewer cif="data_three" showCell={false} viewKey="run:1:structure" />);
    await waitFor(() => expect(mockViewer.setView).toHaveBeenCalledWith(remountPose));
    expect(mockViewer.zoomTo).not.toHaveBeenCalled();
  });
});
