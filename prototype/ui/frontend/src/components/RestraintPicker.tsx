import { useMemo, useState } from 'react';
import type { PreviewAtom, PreviewFragment, StructurePreview } from '../types';
import { StructureViewer } from './StructureViewer';
import { Button, Toggle } from './ui';
import './restraint-picker.css';

export type SelectorValue = string | number | null | undefined;

export interface ResolvedPreviewAtom {
  atom: PreviewAtom;
  fragment: PreviewFragment;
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
  active = false,
  rowNumber = null,
  rowType,
  atomCount,
  atoms,
  zmValues,
  ignoreH = true,
  onPick,
  onClear,
  onClose,
}: {
  preview?: StructurePreview | null;
  theme?: 'light' | 'dark';
  active?: boolean;
  rowNumber?: number | null;
  rowType?: 'distance' | 'angle' | 'torsion';
  atomCount: number;
  atoms: SelectorValue[];
  zmValues?: SelectorValue[];
  ignoreH?: boolean;
  onPick: (atom: PreviewAtom, fragment: PreviewFragment) => void;
  onClear: () => void;
  onClose?: () => void;
}) {
  const [showLabels, setShowLabels] = useState(false);
  const hasPreview = Boolean(preview && preview.fragments.some((fragment) => fragment.atoms.length > 0));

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

  const requiredText = rowType === 'distance' ? 'two atoms' : 'four atoms';
  const hint = rowType
    ? `Click ${requiredText} in order, or pick from the atom list. ` +
      (complete
        ? 'All atoms picked; clear picks to choose again. '
        : `${filledCount} of ${atomCount} picked. `) +
      'The target value is filled from the picked geometry and remains editable.'
    : 'Select Pick from viewer on a restraint row to start picking atoms in order.';

  return (
    <div className="restraint-picker">
      <div className="restraint-picker-head">
        <div className="restraint-picker-title">
          <strong>
            {active && rowNumber != null ? `Picking restraint #${rowNumber}` : 'Structure preview'}
          </strong>
          <span className="muted">
            {active && rowType ? `${rowType} · ${filledCount}/${atomCount} atoms picked` : 'Rotate to inspect the parsed fragments'}
          </span>
        </div>
        <div className="restraint-picker-tools">
          <Toggle checked={showLabels} onChange={setShowLabels} label="Atom labels" />
          {active && onClose && (
            <Button size="sm" variant="secondary" onClick={onClose}>
              Stop picking
            </Button>
          )}
        </div>
      </div>

      {active && atomCount > 0 && (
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

      {active && (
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
        </p>
      )}

      <StructureViewer
        cif={null}
        preview={preview}
        pickMode={active}
        pickedSerials={pickedSerials}
        onAtomPick={onPick}
        showLabels={showLabels}
        theme={theme}
        height={320}
        ariaLabel="Structure preview for picking restraint atoms"
        emptyMessage="Structure preview is not available yet."
      />
    </div>
  );
}
