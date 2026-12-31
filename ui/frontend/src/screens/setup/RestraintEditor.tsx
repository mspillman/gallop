import { useRef, useState } from 'react';
import { useApp } from '../../state';
import { Badge, Button, EmptyState, Field, IconButton, NumberInput, SelectInput } from '../../components/ui';
import { Icon } from '../../components/Icon';
import {
  RestraintPicker,
  atomSelectorForPick,
  isBlankSelector,
  needsZmSelectors,
  resolvePreviewAtom,
  type SelectorValue,
} from '../../components/RestraintPicker';
import type { Issue, PreviewAtom, PreviewFragment, StructurePreview } from '../../types';
import type { RestraintVisual } from '../../components/StructureViewer';

type RestraintType = 'distance' | 'angle' | 'torsion';

interface RestraintRow {
  type: RestraintType;
  atom1?: SelectorValue;
  atom2?: SelectorValue;
  atom3?: SelectorValue;
  atom4?: SelectorValue;
  zm1?: SelectorValue;
  zm2?: SelectorValue;
  zm3?: SelectorValue;
  zm4?: SelectorValue;
  value?: number;
  weight?: number;
  [key: string]: any;
}

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

const ATOM_COUNTS: Record<RestraintType, number> = { distance: 2, angle: 4, torsion: 4 };
const ATOM_KEYS = ['atom1', 'atom2', 'atom3', 'atom4'] as const;
const ZM_KEYS = ['zm1', 'zm2', 'zm3', 'zm4'] as const;
const UNITS: Record<RestraintType, string> = { distance: 'Å', angle: '°', torsion: '°' };
const DEFAULT_VALUES: Record<RestraintType, number> = { distance: 1.5, angle: 120, torsion: 180 };

function copySelector(value: unknown): SelectorValue | undefined {
  if (typeof value === 'string') return value;
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  return undefined;
}

function cleanupRows(rows: any[]): RestraintRow[] {
  return rows.map((raw) => {
    const type: RestraintType = ['distance', 'angle', 'torsion'].includes(raw?.type)
      ? raw.type
      : 'distance';
    const count = ATOM_COUNTS[type];
    const next: RestraintRow = {
      type,
      value: typeof raw?.value === 'number' && Number.isFinite(raw.value) ? raw.value : DEFAULT_VALUES[type],
      weight: typeof raw?.weight === 'number' && Number.isFinite(raw.weight) ? raw.weight : 0.5,
    };
    for (let index = 0; index < count; index += 1) {
      const atom = copySelector(raw?.[ATOM_KEYS[index]]);
      if (atom !== undefined) next[ATOM_KEYS[index]] = atom;
      const zm = copySelector(raw?.[ZM_KEYS[index]]);
      if (zm !== undefined && !isBlankSelector(zm)) next[ZM_KEYS[index]] = zm;
    }
    return next;
  });
}

function newDistanceRow(): RestraintRow {
  return {
    type: 'distance',
    atom1: '',
    atom2: '',
    value: DEFAULT_VALUES.distance,
    weight: 0.5,
  };
}

function rowHasBlankAtom(row: RestraintRow): boolean {
  const count = ATOM_COUNTS[row.type];
  for (let index = 0; index < count; index += 1) {
    if (isBlankSelector(row[ATOM_KEYS[index]])) return true;
  }
  return false;
}

function subtract(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function norm(a: Vec3): number {
  return Math.sqrt(dot(a, a));
}

/** Compute the target from picked geometry using GALLOP's restraint definitions. */
function computeRestraintValue(type: RestraintType, coords: Vec3[]): number | null {
  if (type === 'distance') {
    if (coords.length < 2) return null;
    const distance = norm(subtract(coords[1], coords[0]));
    return Number.isFinite(distance) ? Number(distance.toFixed(3)) : null;
  }
  if (coords.length < 4) return null;
  if (type === 'angle') {
    // Angle between the two bond vectors atom1->atom2 and atom3->atom4.
    const u = subtract(coords[1], coords[0]);
    const v = subtract(coords[3], coords[2]);
    const denominator = norm(u) * norm(v);
    if (denominator < 1e-9) return null;
    const cosine = Math.min(1, Math.max(-1, dot(u, v) / denominator));
    return Number(((Math.acos(cosine) * 180) / Math.PI).toFixed(2));
  }
  const u1 = subtract(coords[1], coords[0]);
  const u2 = subtract(coords[2], coords[1]);
  const u3 = subtract(coords[3], coords[2]);
  const n1 = cross(u1, u2);
  const n2 = cross(u2, u3);
  const n1n2 = norm(n1) * norm(n2);
  if (n1n2 < 1e-9) return null;
  const sinphi = (norm(u2) * dot(u1, n2)) / n1n2;
  const cosphi = dot(n1, n2) / n1n2;
  if (!Number.isFinite(sinphi) || !Number.isFinite(cosphi)) return null;
  return Number(((Math.atan2(sinphi, cosphi) * 180) / Math.PI).toFixed(2));
}

export function RestraintEditor({
  preview: previewProp,
  ignoreH: ignoreHProp,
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
} = {}) {
  const { draft, updateDraft, validation, theme } = useApp();
  const [activeRowIndex, setActiveRowIndex] = useState<number | null>(null);
  const pickFragmentsRef = useRef<Record<number, Array<string | undefined>>>({});
  if (!draft) return null;

  const optimiser = draft.settings.optimiser ?? {};
  const rawRows: any[] = Array.isArray(optimiser.restraints) ? optimiser.restraints : [];
  const rows: RestraintRow[] = cleanupRows(rawRows);
  const issues: Issue[] = validation?.issues ?? [];
  const structure = validation?.structure ?? null;
  const preview = previewProp !== undefined ? previewProp : structure?.preview ?? null;
  const ignoreHydrogens =
    ignoreHProp ?? structure?.effective_ignore_h_atoms ?? draft.settings.structure?.ignore_H_atoms ?? true;
  const labels = structure?.atom_labels ?? [];
  const weightType = optimiser.restraint_weight_type ?? 'chisqd';
  const firstIncompleteIndex = rows.findIndex((row) => rowHasBlankAtom(row));
  const currentActive =
    activeRowIndex != null && activeRowIndex >= 0 && activeRowIndex < rows.length
      ? activeRowIndex
      : firstIncompleteIndex >= 0
        ? firstIncompleteIndex
        : rows.length > 0
          ? rows.length - 1
          : null;

  const errorForRow = (index: number): Issue[] =>
    issues.filter((issue) => {
      if (issue.restraint_index === index) return true;
      const path = issue.path ?? '';
      return (
        path === `optimiser.restraints.${index}` || path.startsWith(`optimiser.restraints.${index}.`)
      );
    });

  const buildCommittedRow = (row: RestraintRow, rowIndex: number): Record<string, any> => {
    const count = ATOM_COUNTS[row.type];
    const clean: Record<string, any> = {
      type: row.type,
      value: typeof row.value === 'number' && Number.isFinite(row.value) ? row.value : DEFAULT_VALUES[row.type],
      weight: typeof row.weight === 'number' && Number.isFinite(row.weight) ? row.weight : 0.5,
    };
    const atomValues: SelectorValue[] = [];
    const existingZm: SelectorValue[] = [];
    for (let index = 0; index < count; index += 1) {
      const atom = copySelector(row[ATOM_KEYS[index]]);
      atomValues.push(atom);
      clean[ATOM_KEYS[index]] = atom === undefined ? '' : atom;
      existingZm.push(copySelector(row[ZM_KEYS[index]]));
    }
    const atomsComplete = atomValues.every((value) => !isBlankSelector(value));
    const pickedMeta = pickFragmentsRef.current[rowIndex] ?? [];
    const hasExistingZm = existingZm.some((value) => !isBlankSelector(value));
    const useZm = needsZmSelectors(preview) || hasExistingZm;
    const zmValues: SelectorValue[] = existingZm.map((existing, index) =>
      useZm && !isBlankSelector(pickedMeta[index]) ? pickedMeta[index] : existing,
    );
    if (atomsComplete && useZm && preview) {
      for (let index = 0; index < count; index += 1) {
        if (!isBlankSelector(zmValues[index])) continue;
        const resolved = resolvePreviewAtom(preview, atomValues[index]);
        if (resolved) zmValues[index] = resolved.fragment.filename;
      }
    }
    if (zmValues.every((value) => !isBlankSelector(value))) {
      for (let index = 0; index < count; index += 1) clean[ZM_KEYS[index]] = zmValues[index];
    }
    return clean;
  };

  const commit = (nextRows: RestraintRow[]) => {
    updateDraft((next) => {
      if (!next.settings.optimiser) next.settings.optimiser = {};
      next.settings.optimiser.restraints = nextRows.map((row, index) => buildCommittedRow(row, index));
    });
  };

  const updateRow = (index: number, patch: Partial<RestraintRow>) => {
    const next = rows.map((row, rowIndex) => (rowIndex === index ? { ...row, ...patch } : row));
    commit(next);
  };

  const updateAtomInput = (index: number, slot: number, value: string) => {
    const meta = pickFragmentsRef.current[index];
    if (meta) meta[slot] = undefined;
    const next = rows.map((row, rowIndex) => {
      if (rowIndex !== index) return row;
      const updated: RestraintRow = { ...row, [ATOM_KEYS[slot]]: value };
      delete updated[ZM_KEYS[slot]];
      return updated;
    });
    commit(next);
  };

  const changeType = (index: number, type: RestraintType) => {
    const current = rows[index];
    const next = rows.map((row, rowIndex) => {
      if (rowIndex !== index) return row;
      const updated: RestraintRow = { ...row, type };
      if (current.value === DEFAULT_VALUES[current.type]) updated.value = DEFAULT_VALUES[type];
      return updated;
    });
    commit(next);
  };

  const shiftMetaOnPrepend = () => {
    const next: Record<number, Array<string | undefined>> = {};
    for (const [key, value] of Object.entries(pickFragmentsRef.current)) {
      next[Number(key) + 1] = value;
    }
    pickFragmentsRef.current = next;
  };

  const addRow = () => {
    shiftMetaOnPrepend();
    commit([newDistanceRow(), ...rows]);
    setActiveRowIndex(0);
  };

  const shiftMetaOnRemove = (index: number) => {
    const next: Record<number, Array<string | undefined>> = {};
    for (const [key, value] of Object.entries(pickFragmentsRef.current)) {
      const rowIndex = Number(key);
      if (rowIndex === index) continue;
      next[rowIndex > index ? rowIndex - 1 : rowIndex] = value;
    }
    pickFragmentsRef.current = next;
  };

  const shiftMetaOnDuplicate = (index: number) => {
    const next: Record<number, Array<string | undefined>> = {};
    for (const [key, value] of Object.entries(pickFragmentsRef.current)) {
      const rowIndex = Number(key);
      next[rowIndex > index ? rowIndex + 1 : rowIndex] = value;
    }
    const source = pickFragmentsRef.current[index];
    if (source) next[index + 1] = [...source];
    pickFragmentsRef.current = next;
  };

  const removeRow = (index: number) => {
    shiftMetaOnRemove(index);
    setActiveRowIndex((current) => {
      if (current == null) return current;
      if (current === index) return null;
      return current > index ? current - 1 : current;
    });
    commit(rows.filter((_row, rowIndex) => rowIndex !== index));
  };

  const duplicateRow = (index: number) => {
    shiftMetaOnDuplicate(index);
    setActiveRowIndex(index + 1);
    const copy = { ...rows[index] };
    const next = [...rows.slice(0, index + 1), copy, ...rows.slice(index + 1)];
    commit(next);
  };

  const clearPicks = (index: number) => {
    delete pickFragmentsRef.current[index];
    const next = rows.map((row, rowIndex) => {
      if (rowIndex !== index) return row;
      const updated: RestraintRow = { ...row };
      for (const key of ATOM_KEYS) updated[key] = '';
      for (const key of ZM_KEYS) delete updated[key];
      return updated;
    });
    commit(next);
  };

  const handlePick = (atom: PreviewAtom, fragment: PreviewFragment) => {
    if (ignoreHydrogens && atom.is_hydrogen) return;
    let workingRows = rows;
    let targetIndex = currentActive;
    if (
      targetIndex == null ||
      !workingRows[targetIndex] ||
      !rowHasBlankAtom(workingRows[targetIndex])
    ) {
      const incomplete = workingRows.findIndex((row) => rowHasBlankAtom(row));
      if (incomplete >= 0) {
        targetIndex = incomplete;
      } else {
        shiftMetaOnPrepend();
        workingRows = [newDistanceRow(), ...workingRows];
        targetIndex = 0;
      }
    }
    if (targetIndex == null) return;
    setActiveRowIndex(targetIndex);

    const row = workingRows[targetIndex];
    const count = ATOM_COUNTS[row.type];
    const values = Array.from({ length: count }, (_, index) => row[ATOM_KEYS[index]]);
    const slot = values.findIndex((value) => isBlankSelector(value));
    if (slot < 0) return;
    const meta = [...(pickFragmentsRef.current[targetIndex] ?? [])];
    meta[slot] = fragment.filename;
    pickFragmentsRef.current[targetIndex] = meta;

    const updated: RestraintRow = {
      ...row,
      [ATOM_KEYS[slot]]: atomSelectorForPick(fragment, atom),
    };
    delete updated[ZM_KEYS[slot]];

    const pickValues = Array.from({ length: count }, (_, index) => updated[ATOM_KEYS[index]]);
    if (preview && pickValues.every((value) => !isBlankSelector(value))) {
      const coords: Vec3[] = [];
      const fragmentIndices = new Set<number>();
      let complete = true;
      for (let index = 0; index < count; index += 1) {
        const resolved = resolvePreviewAtom(
          preview,
          pickValues[index],
          meta[index] ?? updated[ZM_KEYS[index]],
        );
        if (!resolved) {
          complete = false;
          break;
        }
        fragmentIndices.add(resolved.fragment.fragment_index);
        coords.push({ x: resolved.atom.x, y: resolved.atom.y, z: resolved.atom.z });
      }
      // Fragment previews use independent local coordinate frames (and a display
      // offset), so cross-fragment geometry is not a valid restraint target.
      if (complete && fragmentIndices.size === 1) {
        const target = computeRestraintValue(updated.type, coords);
        if (target !== null) updated.value = target;
      }
    }

    const next = workingRows.map((item, index) => (index === targetIndex ? updated : item));
    commit(next);
  };

  const activeRow = currentActive != null ? rows[currentActive] : null;
  const activeAtomCount = activeRow ? ATOM_COUNTS[activeRow.type] : 2;
  const activeAtoms: SelectorValue[] = activeRow
    ? Array.from({ length: activeAtomCount }, (_, index) => activeRow[ATOM_KEYS[index]])
    : [];
  const activePickMeta = currentActive != null ? pickFragmentsRef.current[currentActive] : undefined;
  const activeZm: SelectorValue[] = activeRow
    ? Array.from({ length: activeAtomCount }, (_, index) => {
        const picked = activePickMeta?.[index];
        return !isBlankSelector(picked) ? picked : activeRow[ZM_KEYS[index]];
      })
    : [];

  const restraintVisuals: RestraintVisual[] = [];
  if (preview) {
    rows.forEach((row, index) => {
      const count = ATOM_COUNTS[row.type];
      const serials: number[] = [];
      for (let slot = 0; slot < count; slot += 1) {
        const atomValue = row[ATOM_KEYS[slot]];
        if (isBlankSelector(atomValue)) return;
        const pickedFragment = pickFragmentsRef.current[index]?.[slot];
        const zmValue = !isBlankSelector(pickedFragment) ? pickedFragment : row[ZM_KEYS[slot]];
        const resolved = resolvePreviewAtom(preview, atomValue, zmValue);
        if (!resolved) return;
        serials.push(resolved.atom.serial);
      }
      restraintVisuals.push({
        id: `restraint-${index}`,
        type: row.type,
        serials,
        value: typeof row.value === 'number' ? row.value : null,
      });
    });
  }

  return (
    <div className="restraint-editor">
      <datalist id="restraint-atom-labels">
        {labels.map((label) => (
          <option key={label} value={label} />
        ))}
      </datalist>

      <RestraintPicker
        preview={preview}
        theme={theme}
        rowNumber={currentActive != null ? currentActive + 1 : null}
        rowType={activeRow?.type ?? 'distance'}
        atomCount={activeAtomCount}
        atoms={activeAtoms}
        zmValues={activeZm}
        ignoreH={ignoreHydrogens}
        onPick={handlePick}
        onClear={() => {
          if (currentActive != null) clearPicks(currentActive);
        }}
        restraintVisuals={restraintVisuals}
        onBreakRing={onBreakRing}
        breakingRing={breakingRing}
      />


      <div className="restraint-toolbar">
        <div className="row-gap-md">
          <Field
            label="Restraint weight type"
            htmlFor="restraint-weight-type"
            help="How restraint penalties are weighted relative to χ²: min_chisqd scales against the best particle χ², chisqd against current χ², constant applies a fixed penalty."
            className="inline-field"
          >
            <SelectInput
              id="restraint-weight-type"
              value={weightType}
              onChange={(value) =>
                updateDraft((next) => {
                  next.settings.optimiser.restraint_weight_type = value;
                })
              }
              options={[
                { value: 'chisqd', label: 'chisqd — scale to χ²' },
                { value: 'min_chisqd', label: 'min_chisqd — scale to best χ²' },
                { value: 'constant', label: 'constant — fixed penalty' },
              ]}
            />
          </Field>
          <Button variant="secondary" icon="plus" onClick={addRow}>
            Add restraint
          </Button>
        </div>
      </div>

      {rows.length === 0 ? (
        <EmptyState icon="sliders" compact title="No restraints">
          Click atoms in the viewer in order to start a distance restraint, or use the <strong>Add restraint</strong>
          button above to configure bond lengths, angles or torsions. Atom labels autocomplete from loaded fragments,
          and manual label entry remains available when no preview is shown.
        </EmptyState>
      ) : (
        <div className="restraint-list">
          {rows.map((row, index) => {
            const rowIssues = errorForRow(index);
            const atomCount = ATOM_COUNTS[row.type];
            const unit = UNITS[row.type];
            const firstAtomId = `restraint-${index}-atom1`;
            const isActive = currentActive === index;
            return (
              <fieldset
                key={index}
                className={`restraint-row ${isActive ? 'is-active' : ''} ${rowIssues.length ? 'has-error' : ''}`}
                onFocusCapture={() => setActiveRowIndex(index)}
              >
                <legend className="sr-only">Restraint {index + 1}</legend>
                <div className="restraint-head">
                  <button
                    type="button"
                    className={`restraint-index restraint-index-button ${isActive ? 'is-active' : ''}`}
                    aria-label={`Use restraint ${index + 1} for picking`}
                    aria-pressed={isActive}
                    title="Make this row the active pick target"
                    onClick={() => setActiveRowIndex(index)}
                  >
                    #{index + 1}
                  </button>
                  <Badge tone={row.type === 'distance' ? 'primary' : row.type === 'angle' ? 'teal' : 'violet'}>
                    {row.type}
                  </Badge>
                  {isActive && <Badge tone="teal">active</Badge>}
                  <div className="restraint-head-actions">
                    <IconButton
                      icon="copy"
                      label={`Duplicate restraint ${index + 1}`}
                      size="sm"
                      onClick={() => duplicateRow(index)}
                    />
                    <IconButton
                      icon="trash"
                      label={`Delete restraint ${index + 1}`}
                      size="sm"
                      onClick={() => removeRow(index)}
                    />
                  </div>
                </div>
                <div className="restraint-grid">
                  <Field label="Type" htmlFor={`restraint-${index}-type`} className="restraint-type-field">
                    <SelectInput
                      id={`restraint-${index}-type`}
                      value={row.type}
                      onChange={(value) => changeType(index, value as RestraintType)}
                      options={[
                        { value: 'distance', label: 'Distance (2 atoms)' },
                        { value: 'angle', label: 'Angle (4 atoms)' },
                        { value: 'torsion', label: 'Torsion (4 atoms)' },
                      ]}
                    />
                  </Field>
                  {Array.from({ length: atomCount }, (_, atomIndex) => {
                    const key = ATOM_KEYS[atomIndex];
                    const inputId = `restraint-${index}-${key}`;
                    const value = row[key];
                    return (
                      <Field
                        key={key}
                        label={`Atom ${atomIndex + 1}`}
                        htmlFor={inputId}
                        className="restraint-atom-field"
                      >
                        <input
                          id={inputId}
                          className="input mono"
                          list="restraint-atom-labels"
                          value={value === null || value === undefined ? '' : String(value)}
                          placeholder={labels[atomIndex] ?? 'C1'}
                          aria-describedby={rowIssues.length ? `${firstAtomId}-row-error` : undefined}
                          onChange={(event) => updateAtomInput(index, atomIndex, event.target.value)}
                        />
                      </Field>
                    );
                  })}
                  <Field
                    label="Target"
                    htmlFor={`restraint-${index}-value`}
                    unit={unit}
                    className="restraint-num-field"
                  >
                    <NumberInput
                      id={`restraint-${index}-value`}
                      value={row.value ?? 0}
                      step={row.type === 'distance' ? 0.01 : 0.5}
                      onChange={(value) => updateRow(index, { value })}
                    />
                  </Field>
                  <Field
                    label="Weight"
                    htmlFor={`restraint-${index}-weight`}
                    className="restraint-num-field"
                  >
                    <NumberInput
                      id={`restraint-${index}-weight`}
                      value={row.weight ?? 0.5}
                      min={0.001}
                      step={0.05}
                      onChange={(value) => updateRow(index, { weight: value })}
                    />
                  </Field>
                </div>
                {rowIssues.length > 0 && (
                  <div className="restraint-error" id={`${firstAtomId}-row-error`} role="alert">
                    <Icon name="alert" size={14} />
                    <div>
                      {rowIssues.map((issue, issueIndex) => (
                        <div key={issueIndex}>{issue.message}</div>
                      ))}
                    </div>
                  </div>
                )}
                <p className="restraint-hint">
                  {row.type === 'distance'
                    ? 'Distance restraint between two atoms, target in Å.'
                    : row.type === 'angle'
                      ? 'Angle restraint using four atoms (two bond vectors atom 1→2 and atom 3→4), target in degrees.'
                      : 'Torsion restraint using four ordered atoms, target in degrees.'}{' '}
                  Weight must be greater than 0.
                </p>
              </fieldset>
            );
          })}
        </div>
      )}
    </div>
  );
}
