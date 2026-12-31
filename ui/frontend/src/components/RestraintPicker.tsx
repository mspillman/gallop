import { useMemo, useState } from 'react';
import type { PreviewAtom, PreviewFragment, StructurePreview } from '../types';
import { StructureViewer, type RestraintVisual } from './StructureViewer';
import { Button, Toggle } from './ui';
import './restraint-picker.css';

export type SelectorValue = string | number | null | undefined;

export interface ResolvedPreviewAtom {
  atom: PreviewAtom;
  fragment: PreviewFragment;
}

interface RingBondOption {
  key: string;
  fileId: string;
  atom1: number;
  atom2: number;
  serial1: number;
  serial2: number;
  label1: string;
  label2: string;
  filename: string;
}

export function isBlankSelector(value: SelectorValue): boolean {
  return value === null || value === undefined || (typeof value === 'string' && value.trim() === '');
}

function basename(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

function normalizeSelectorText(value: SelectorValue): string {
  if (value === null || value === undefined) return '';
  return String(value).trim();
}

function matchFragment(preview: StructurePreview, zmValue: SelectorValue): PreviewFragment | null {
  if (isBlankSelector(zmValue)) return null;
  if (typeof zmValue === 'number' && Number.isInteger(zmValue)) {
    return preview.fragments[zmValue - 1] ?? null;
  }
  const selector = normalizeSelectorText(zmValue);
  if (!selector) return null;
  const exactPath = preview.fragments.filter((fragment) => fragment.filename === selector);
  if (exactPath.length === 1) return exactPath[0];
  const exactBase = preview.fragments.filter(
    (fragment) => basename(fragment.filename) === selector,
  );
  if (exactBase.length === 1) return exactBase[0];
  const substringMatches = preview.fragments.filter((fragment) =>
    fragment.filename.includes(selector),
  );
  if (substringMatches.length === 1) return substringMatches[0];
  if (/^\d+$/.test(selector)) {
    const index = Number(selector) - 1;
    if (index >= 0 && index < preview.fragments.length) return preview.fragments[index];
  }
  return null;
}

/** Resolve a stored atom label/index plus optional Z-matrix selector to preview geometry. */
export function resolvePreviewAtom(
  preview: StructurePreview,
  atomValue: SelectorValue,
  zmValue?: SelectorValue,
): ResolvedPreviewAtom | null {
  if (isBlankSelector(atomValue)) return null;
  const fragment = matchFragment(preview, zmValue);
  if (fragment) {
    const text = normalizeSelectorText(atomValue);
    const labelMatches = fragment.atoms.filter((atom) => atom.label === text);
    if (labelMatches.length === 1) return { atom: labelMatches[0], fragment };
    if (typeof atomValue !== 'number' && labelMatches.length > 1) {
      return { atom: labelMatches[0], fragment };
    }
    if (typeof atomValue === 'number' || /^\d+$/.test(text)) {
      const localIndex = Number(atomValue) - 1;
      const byIndex = fragment.atoms.find((atom) => atom.local_index === localIndex);
      if (byIndex) return { atom: byIndex, fragment };
    }
    return null;
  }
  const text = normalizeSelectorText(atomValue);
  const matches: ResolvedPreviewAtom[] = [];
  for (const candidate of preview.fragments) {
    for (const atom of candidate.atoms) {
      if (atom.label === text) matches.push({ atom, fragment: candidate });
    }
  }
  return matches.length === 1 ? matches[0] : null;
}

/** Whether picked rows should carry Z-matrix selectors as well as labels. */
export function needsZmSelectors(preview: StructurePreview | null | undefined): boolean {
  if (!preview) return false;
  return !preview.labels_unique || preview.fragments.length > 1;
}

/** Use the label unless it repeats inside one fragment, where an indexed selector is unambiguous. */
export function atomSelectorForPick(fragment: PreviewFragment, atom: PreviewAtom): string | number {
  const duplicates = fragment.atoms.filter((candidate) => candidate.label === atom.label).length;
  return duplicates > 1 ? atom.local_index + 1 : atom.label;
}

export function RestraintPicker({
  preview,
  theme = 'light',
  rowNumber = null,
  rowType,
  atomCount,
  atoms,
  zmValues,
  ignoreH = true,
  onPick,
  onClear,
  restraintVisuals,
  onBreakRing,
  breakingRing = false,
}: {
  preview?: StructurePreview | null;
  theme?: 'light' | 'dark';
  rowNumber?: number | null;
  rowType?: 'distance' | 'angle' | 'torsion';
  atomCount: number;
  atoms: SelectorValue[];
  zmValues?: SelectorValue[];
  ignoreH?: boolean;
  onPick: (atom: PreviewAtom, fragment: PreviewFragment) => void;
  onClear: () => void;
  restraintVisuals?: RestraintVisual[];
  onBreakRing?: (
    fileId: string,
    atom1: number,
    atom2: number,
    addRestraint: boolean,
  ) => Promise<void> | void;
  breakingRing?: boolean;
}) {
  const [showLabels, setShowLabels] = useState(false);
  const [highlightRingBonds, setHighlightRingBonds] = useState(false);
  const [selectedRingBondKey, setSelectedRingBondKey] = useState<string | null>(null);
  const [addRingRestraint, setAddRingRestraint] = useState(false);
  const hasPreview = Boolean(preview && preview.fragments.some((fragment) => fragment.atoms.length > 0));
  const totalAtoms = preview ? preview.fragments.reduce((sum, fragment) => sum + fragment.atoms.length, 0) : 0;

  const resolved = useMemo(
    () =>
      (atoms ?? []).map((value, index) =>
        preview ? resolvePreviewAtom(preview, value, zmValues?.[index]) : null,
      ),
    [atoms, preview, zmValues],
  );
  const pickedSerials = useMemo(
    () =>
      resolved
        .map((entry) => (entry ? entry.atom.serial : null))
        .filter((serial): serial is number => serial !== null),
    [resolved],
  );
  const ringBonds = useMemo<RingBondOption[]>(() => {
    if (!preview) return [];
    const atomBySerial = new Map<number, { atom: PreviewAtom; fragment: PreviewFragment }>();
    for (const fragment of preview.fragments) {
      for (const atom of fragment.atoms) atomBySerial.set(atom.serial, { atom, fragment });
    }
    const options: RingBondOption[] = [];
    for (const fragment of preview.fragments) {
      const fileId = fragment.file_id;
      if (!fileId) continue;
      for (const pair of fragment.ring_bonds ?? []) {
        if (!Array.isArray(pair) || pair.length !== 2) continue;
        const first = atomBySerial.get(Number(pair[0]));
        const second = atomBySerial.get(Number(pair[1]));
        if (!first || !second) continue;
        options.push({
          key: `${fileId}:${first.atom.serial}:${second.atom.serial}`,
          fileId,
          atom1: first.atom.local_index,
          atom2: second.atom.local_index,
          serial1: first.atom.serial,
          serial2: second.atom.serial,
          label1: first.atom.label,
          label2: second.atom.label,
          filename: fragment.filename,
        });
      }
    }
    return options;
  }, [preview]);
  const selectedRingBond =
    ringBonds.find((bond) => bond.key === selectedRingBondKey) ?? null;
  const highlightRingBondOptions = useMemo(
    () =>
      highlightRingBonds
        ? ringBonds.map((bond) => ({
            key: bond.key,
            serials: [bond.serial1, bond.serial2] as [number, number],
          }))
        : [],
    [highlightRingBonds, ringBonds],
  );
  const breakSelectedRing = async () => {
    if (!selectedRingBond || !onBreakRing || breakingRing) return;
    await onBreakRing(
      selectedRingBond.fileId,
      selectedRingBond.atom1,
      selectedRingBond.atom2,
      addRingRestraint,
    );
    setSelectedRingBondKey(null);
    setAddRingRestraint(false);
  };
  const ignoreHydrogens = ignoreH;
  const covered = Math.min(atomCount, atoms.length);
  const filledCount = Array.from({ length: covered }, (_, index) => atoms[index]).filter(
    (value) => !isBlankSelector(value),
  ).length;
  const complete = covered >= atomCount && filledCount >= atomCount;
  const anyPicked = atoms.some((value) => !isBlankSelector(value));

  if (!hasPreview) {
    return (
      <div className="restraint-picker restraint-picker-empty" role="status">
        <div className="restraint-picker-empty-title">Structure preview unavailable</div>
        <p>
          The structure preview appears once the primary data file and Z-matrix fragments parse without errors.
          You can still type atom labels manually; they autocomplete from loaded fragments.
        </p>
      </div>
    );
  }

  const rowName = rowType ?? 'distance';
  const hint = rowNumber != null
    ? `Click atoms in the viewer in order to fill restraint #${rowNumber}, or use the atom list below. ` +
      (complete
        ? 'All atoms picked; clear picks to choose again. '
        : `${filledCount} of ${atomCount} picked. `) +
      'The target value is filled from the picked geometry and remains editable.'
    : `Click atoms in the viewer in order to start a new distance restraint, or use the atom list below. ${filledCount} of ${atomCount} picked.`;
  const labelsLimited = totalAtoms > 60;

  return (
    <div className="restraint-picker">
      <div className="restraint-picker-head">
        <div className="restraint-picker-title">
          <strong>
            {rowNumber != null ? `Picking restraint #${rowNumber}` : 'Start a new restraint'}
          </strong>
          <span className="muted">
            {rowNumber != null
              ? `${rowName} · ${filledCount}/${atomCount} atoms picked`
              : 'Click atoms in the viewer to begin a distance restraint'}
          </span>
        </div>
        <div className="restraint-picker-tools">
          {ringBonds.length > 0 && (
            <Toggle
              checked={highlightRingBonds}
              onChange={(checked) => {
                setHighlightRingBonds(checked);
                if (!checked) {
                  setSelectedRingBondKey(null);
                  setAddRingRestraint(false);
                }
              }}
              label="Highlight ring bonds"
              description="Highlight detected ring-closing bonds and allow selecting one to open the ring."
            />
          )}
          <Toggle
            checked={showLabels}
            onChange={setShowLabels}
            label="All atom labels"
            description={
              labelsLimited
                ? 'Hidden for large structures; hover or picked atoms still show labels.'
                : 'Show a label on every atom. Labels also appear on hover and on picked atoms.'
            }
          />
        </div>
      </div>

      {atomCount > 0 && (
        <div className="picker-slots">
          <ol className="picker-slot-list" aria-label="Picked atom slots">
            {Array.from({ length: atomCount }, (_, index) => {
              const value = atoms[index];
              const filled = !isBlankSelector(value);
              const entry = resolved[index];
              const zm = zmValues?.[index];
              return (
                <li key={index} className={`picker-slot ${filled ? 'is-filled' : ''}`}>
                  <span className="picker-slot-index" aria-hidden="true">
                    {index + 1}
                  </span>
                  <span className="picker-slot-value mono">
                    {filled ? entry?.atom.label ?? String(value) : '—'}
                  </span>
                  {filled && !isBlankSelector(zm) && (
                    <span className="picker-slot-zm mono" title="Z-matrix selector">
                      {basename(String(zm))}
                    </span>
                  )}
                </li>
              );
            })}
          </ol>
          <Button
            size="sm"
            variant="secondary"
            icon="x"
            onClick={onClear}
            disabled={!anyPicked}
          >
            Clear picks
          </Button>
        </div>
      )}

      <p className="picker-hint">
        {hint}
        {ignoreHydrogens && (
          <>
            {' '}
            Hydrogen atoms are disabled because hydrogens are removed for this run.
          </>
        )}
        {preview && !preview.labels_unique && (
          <>
            {' '}
            Atom labels are not unique; picks also record Z-matrix selectors.
          </>
        )}
        {' '}
        Bonds show explicit Z-matrix bond connections plus inferred ring-closing bonds for rigid (uncut) rings;
        rings with refinable torsion angles stay open at the cut.
      </p>

      <StructureViewer
        cif={null}
        preview={preview}
        pickMode
        ignoreHydrogens={ignoreH}
        pickedSerials={pickedSerials}
        restraintVisuals={restraintVisuals}
        ringBondHighlights={highlightRingBondOptions}
        selectedRingBondKey={selectedRingBondKey}
        onAtomPick={onPick}
        showLabels={showLabels && !labelsLimited}
        theme={theme}
        height={320}
        ariaLabel="Structure preview for picking restraint atoms"
        emptyMessage="Structure preview is not available yet."
      />
      {ringBonds.length > 0 && highlightRingBonds && (
        <div className="ring-bond-panel" role="group" aria-label="Ring-closing bonds">
          <div className="ring-bond-panel-head">
            <strong>Ring-closing bonds</strong>
            <span className="muted">
              Select a bond from the list, then break it to allow the ring to flex. Atom picking remains
              available in the viewer.
            </span>
          </div>
          <div className="ring-bond-list">
            {ringBonds.map((bond) => {
              const selected = bond.key === selectedRingBondKey;
              return (
                <button
                  key={bond.key}
                  type="button"
                  className={`ring-bond-button${selected ? ' is-selected' : ''}`}
                  aria-pressed={selected}
                  title={`${bond.filename}: ${bond.label1}–${bond.label2}`}
                  onClick={() => setSelectedRingBondKey(bond.key)}
                >
                  {bond.label1}–{bond.label2}
                </button>
              );
            })}
          </div>
          {selectedRingBond && (
            <div className="ring-bond-action">
              <p className="field-hint">
                Breaking marks a ring torsion as refinable and removes the inferred ring-closing bond from
                the preview; internal degrees of freedom increase by one.
              </p>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={addRingRestraint}
                  onChange={(event) => setAddRingRestraint(event.target.checked)}
                />
                <span>Add a distance restraint across the opened ring using the current atom separation</span>
              </label>
              <Button
                variant="primary"
                size="sm"
                onClick={() => void breakSelectedRing()}
                disabled={!onBreakRing || breakingRing}
                loading={breakingRing}
              >
                Break ring bond
              </Button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
