import { useApp } from '../../state';
import { Badge, Button, EmptyState, Field, IconButton, NumberInput, SelectInput } from '../../components/ui';
import { Icon } from '../../components/Icon';
import type { Issue } from '../../types';

type RestraintType = 'distance' | 'angle' | 'torsion';

interface RestraintRow {
  type: RestraintType;
  atom1?: string;
  atom2?: string;
  atom3?: string;
  atom4?: string;
  value?: number;
  weight?: number;
  [key: string]: any;
}

const ATOM_COUNTS: Record<RestraintType, number> = { distance: 2, angle: 4, torsion: 4 };
const UNITS: Record<RestraintType, string> = { distance: 'Å', angle: '°', torsion: '°' };
const DEFAULT_VALUES: Record<RestraintType, number> = { distance: 1.5, angle: 120, torsion: 180 };

function cleanupRows(rows: any[]): RestraintRow[] {
  return rows.map((raw) => {
    const type: RestraintType = ['distance', 'angle', 'torsion'].includes(raw?.type) ? raw.type : 'distance';
    const count = ATOM_COUNTS[type];
    const next: RestraintRow = {
      type,
      value: typeof raw?.value === 'number' ? raw.value : DEFAULT_VALUES[type],
      weight: typeof raw?.weight === 'number' ? raw.weight : 0.5,
    };
    for (let index = 1; index <= count; index += 1) {
      const key = `atom${index}`;
      next[key] = typeof raw?.[key] === 'string' ? raw[key] : raw?.[key] != null ? String(raw[key]) : '';
    }
    return next;
  });
}

export function RestraintEditor() {
  const { draft, updateDraft, validation, schema } = useApp();
  if (!draft) return null;
  const optimiser = draft.settings.optimiser ?? {};
  const rawRows: any[] = Array.isArray(optimiser.restraints) ? optimiser.restraints : [];
  const rows: RestraintRow[] = cleanupRows(rawRows);
  const issues: Issue[] = validation?.issues ?? [];
  const labels = validation?.structure?.atom_labels ?? [];
  const weightType = optimiser.restraint_weight_type ?? 'chisqd';

  const errorForRow = (index: number): Issue[] =>
    issues.filter((issue) => {
      if (issue.restraint_index === index) return true;
      const path = issue.path ?? '';
      return path === `optimiser.restraints.${index}` || path.startsWith(`optimiser.restraints.${index}.`);
    });

  const commit = (nextRows: RestraintRow[]) => {
    updateDraft((next) => {
      if (!next.settings.optimiser) next.settings.optimiser = {};
      next.settings.optimiser.restraints = cleanupRows(nextRows).map((row) => {
        const clean: Record<string, any> = {
          type: row.type,
          value: row.value,
          weight: row.weight,
        };
        for (let i = 1; i <= ATOM_COUNTS[row.type]; i += 1) {
          clean[`atom${i}`] = (row[`atom${i}`] as string) ?? '';
        }
        return clean;
      });
    });
  };

  const updateRow = (index: number, patch: Partial<RestraintRow>) => {
    const next = rows.map((row, rowIndex) => (rowIndex === index ? { ...row, ...patch } : row));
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

  const addRow = () => {
    const next: RestraintRow = {
      type: 'distance',
      atom1: '',
      atom2: '',
      value: DEFAULT_VALUES.distance,
      weight: 0.5,
    };
    commit([...rows, next]);
  };

  const removeRow = (index: number) => {
    commit(rows.filter((_row, rowIndex) => rowIndex !== index));
  };

  const duplicateRow = (index: number) => {
    const copy = { ...rows[index] };
    const next = [...rows.slice(0, index + 1), copy, ...rows.slice(index + 1)];
    commit(next);
  };

  return (
    <div className="restraint-editor">
      <datalist id="restraint-atom-labels">
        {labels.map((label) => (
          <option key={label} value={label} />
        ))}
      </datalist>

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
        {labels.length > 0 && (
          <details className="atom-labels-details">
            <summary>
              Atom labels from loaded fragments ({labels.length})
            </summary>
            <div className="label-chips">
              {labels.map((label) => (
                <span key={label} className="label-chip mono">
                  {label}
                </span>
              ))}
            </div>
          </details>
        )}
      </div>

      {rows.length === 0 ? (
        <EmptyState
          icon="sliders"
          compact
          title="No restraints"
          action={
            <Button variant="secondary" icon="plus" onClick={addRow}>
              Add restraint
            </Button>
          }
        >
          Click <strong>Add restraint</strong> to constrain bond lengths, angles or torsions. Empty means no restraints;
          atom labels autocomplete from loaded fragments.
        </EmptyState>
      ) : (
        <div className="restraint-list">
          {rows.map((row, index) => {
            const rowIssues = errorForRow(index);
            const atomCount = ATOM_COUNTS[row.type];
            const unit = UNITS[row.type];
            const firstAtomId = `restraint-${index}-atom1`;
            return (
              <fieldset key={index} className={`restraint-row ${rowIssues.length ? 'has-error' : ''}`}>
                <legend className="sr-only">Restraint {index + 1}</legend>
                <div className="restraint-head">
                  <span className="restraint-index">#{index + 1}</span>
                  <Badge tone={row.type === 'distance' ? 'primary' : row.type === 'angle' ? 'teal' : 'violet'}>
                    {row.type}
                  </Badge>
                  <div className="restraint-head-actions">
                    <IconButton icon="copy" label={`Duplicate restraint ${index + 1}`} size="sm" onClick={() => duplicateRow(index)} />
                    <IconButton icon="trash" label={`Delete restraint ${index + 1}`} size="sm" onClick={() => removeRow(index)} />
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
                    const key = `atom${atomIndex + 1}` as 'atom1' | 'atom2' | 'atom3' | 'atom4';
                    const inputId = `restraint-${index}-${key}`;
                    return (
                      <Field key={key} label={`Atom ${atomIndex + 1}`} htmlFor={inputId} className="restraint-atom-field">
                        <input
                          id={inputId}
                          className="input mono"
                          list="restraint-atom-labels"
                          value={(row[key] as string) ?? ''}
                          placeholder={labels[atomIndex] ?? 'C1'}
                          aria-describedby={rowIssues.length ? `${firstAtomId}-row-error` : undefined}
                          onChange={(event) => updateRow(index, { [key]: event.target.value })}
                        />
                      </Field>
                    );
                  })}
                  <Field label="Target" htmlFor={`restraint-${index}-value`} unit={unit} className="restraint-num-field">
                    <NumberInput
                      id={`restraint-${index}-value`}
                      value={row.value ?? 0}
                      step={row.type === 'distance' ? 0.01 : 0.5}
                      onChange={(value) => updateRow(index, { value })}
                    />
                  </Field>
                  <Field label="Weight" htmlFor={`restraint-${index}-weight`} className="restraint-num-field">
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
                      ? 'Angle restraint using four atoms (two bond vectors), target in degrees.'
                      : 'Torsion restraint using four atoms, target in degrees.'}{' '}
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
