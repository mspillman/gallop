import { useApp } from '../../state';
import { Badge, Banner, Button, Card, EmptyState, Field, NumberInput, Skeleton, StatTile, TextInput, Toggle } from '../../components/ui';
import { Icon } from '../../components/Icon';
import { RestraintEditor } from './RestraintEditor';
import { formatCompact, formatNumber, getPath, valuesEqual } from '../../utils';

export function StructureStep({ onNext }: { onNext: () => void }) {
  const { draft, updateDraft, validation, schema, validating } = useApp();
  if (!draft) return null;
  const structure = validation?.structure ?? null;
  const issues = validation?.issues ?? [];
  const defaults = schema?.defaults ?? {};
  const planned = validation?.planned ?? {};
  const rawName = draft.launch.structure_name ?? '';
  const primary = draft.files.find((file) => file.role === 'primary' || (draft.programme === 'SHELX' && file.role === 'cell'));
  const fallbackName = primary ? primary.original_name.replace(/\.[^.]+$/, '').replace(/_/g, ' ') : 'Untitled structure';
  const derivedName = validation?.derived_name || rawName || fallbackName;
  const slug = validation?.slug || derivedName.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'structure';
  const temperature = draft.settings.structure?.temperature ?? 0;
  const ignoreH = draft.settings.structure?.ignore_H_atoms ?? true;
  const tempChanged = !valuesEqual(temperature, getPath(defaults, 'structure.temperature'));
  const ignoreHChanged = !valuesEqual(ignoreH, getPath(defaults, 'structure.ignore_H_atoms'));

  const hConflict = structure?.h_torsion_conflict || issues.some((issue) => issue.code.startsWith('h_torsion'));
  const choice = draft.h_torsion_choice ?? null;
  const conflictIssues = issues.filter((issue) => issue.code.startsWith('h_torsion'));
  const effectiveIgnoreH = structure?.effective_ignore_h_atoms ?? ignoreH;

  return (
    <div className="step-content">
      <Card
        title="Structure identity"
        subtitle="The display name keeps spaces; a safe slug is used for run folders, CIF filenames and archives."
      >
        <div className="form-grid two-col">
          <Field
            label="Structure name"
            htmlFor="structure-name"
            hint={`Leave blank to derive from the primary file (${fallbackName}).`}
          >
            <TextInput
              id="structure-name"
              value={rawName}
              placeholder={fallbackName}
              onChange={(value) =>
                updateDraft((next) => {
                  next.launch.structure_name = value;
                })
              }
            />
          </Field>
          <Field label="Filesystem slug" htmlFor="structure-slug" hint="Preview of the safe name used in output files.">
            <div className="slug-preview">
              <input id="structure-slug" className="input mono" value={slug} readOnly tabIndex={-1} />
              <Badge tone="neutral">derived</Badge>
            </div>
          </Field>
          <Field
            label="Temperature"
            htmlFor="structure-temperature"
            unit="K"
            changed={tempChanged}
            help="Data-collection temperature written to the output CIF when greater than 0. Use 0 when unknown."
          >
            <NumberInput
              id="structure-temperature"
              value={temperature}
              min={0}
              step={0.1}
              meta={{ min: 0 }}
              onChange={(value) =>
                updateDraft((next) => {
                  next.settings.structure.temperature = Math.max(0, value);
                })
              }
              style={{ maxWidth: 180 }}
            />
          </Field>
        </div>
        <div className="identity-toggle">
          <Toggle
            checked={ignoreH}
            changed={ignoreHChanged}
            onChange={(checked) =>
              updateDraft((next) => {
                next.settings.structure.ignore_H_atoms = checked;
                if (!checked) next.h_torsion_choice = null;
              })
            }
            label="Remove H atoms for speed"
            description="Exclude hydrogens from refinement where Z-matrix torsions allow. Torsions defined through H require an explicit choice below."
            help="Hydrogen removal reduces degrees of freedom. If a Z-matrix defines refinable torsions via H atoms, GALLOP will ask before overriding your choice."
          />
        </div>
        <div className="identity-summary">
          <span>
            <Icon name="file" size={14} /> Display name <strong>{derivedName}</strong>
          </span>
          <span>
            <Icon name="cube" size={14} /> Effective H handling:{' '}
            <strong>{effectiveIgnoreH ? 'hydrogens removed' : 'hydrogens included'}</strong>
          </span>
        </div>
      </Card>

      {hConflict && ignoreH && (
        <Card title="Hydrogen / torsion conflict" className="conflict-card">
          <Banner
            severity="warning"
            title={
              choice === 'include_h'
                ? 'Hydrogens will be included for this run'
                : 'This Z-matrix defines refinable torsions through hydrogen atoms'
            }
          >
            {choice === 'include_h'
              ? conflictIssues.find((issue) => issue.code === 'h_torsion_override')?.message ??
                'Remove H atoms is overridden to false for this run because a Z-matrix defines torsions through hydrogen atoms. The override is recorded in provenance.'
              : 'Hydrogens cannot be removed without changing the torsion definitions. Choose explicitly how this run should proceed; the choice is recorded in provenance.'}
          </Banner>
          <div className="choice-grid" role="radiogroup" aria-label="H-torsion conflict resolution">
            <button
              type="button"
              role="radio"
              aria-checked={choice === 'include_h'}
              className={`choice-card ${choice === 'include_h' ? 'is-selected' : ''}`}
              onClick={() =>
                updateDraft((next) => {
                  next.h_torsion_choice = 'include_h';
                })
              }
            >
              <span className="choice-radio" aria-hidden="true" />
              <div>
                <strong>Include hydrogens for this run</strong>
                <p>
                  Overrides Remove H atoms for this run only (recorded as an explicit override) and keeps the existing
                  Z-matrix unchanged.
                </p>
              </div>
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={choice === 'cancel'}
              className={`choice-card ${choice === 'cancel' ? 'is-selected' : ''}`}
              onClick={() =>
                updateDraft((next) => {
                  next.h_torsion_choice = 'cancel';
                })
              }
            >
              <span className="choice-radio" aria-hidden="true" />
              <div>
                <strong>Cancel and regenerate the Z-matrix</strong>
                <p>
                  Keep Remove H atoms on and regenerate the fragment with non-hydrogen atoms first (see the Z-matrix
                  guide in Help). Launch stays blocked until the conflict is resolved.
                </p>
              </div>
            </button>
          </div>
          {choice === 'cancel' && (
            <Banner severity="danger" title="Regenerate the Z-matrix to continue">
              Remove the conflicting Z-matrix, regenerate it with heavy atoms first, and re-add it in Data. Or switch
              the choice above to include hydrogens for this run.
            </Banner>
          )}
        </Card>
      )}
      <div className="structure-grid">
        <Card
          title="Unit cell & symmetry"
          subtitle="Resolved from the primary data file or SHELX CIF/INS."
          actions={validating && !structure ? <Skeleton width={70} height={20} /> : null}
        >
          {!structure ? (
            <EmptyState icon="cube" compact title="Structure summary pending">
              {validating
                ? 'Parsing inputs…'
                : 'Add the required files in Data (and resolve any file errors) to see cell, space group, reflections and degrees of freedom.'}
            </EmptyState>
          ) : (
            <>
              <div className="cell-hero">
                <div>
                  <span className="cell-label">Space group</span>
                  <strong className="cell-sg">{structure.space_group_symbol ?? '—'}</strong>
                  <span className="cell-sub">
                    {structure.space_group_number ? `No. ${structure.space_group_number}` : '—'}
                    {structure.space_group_setting ? ` · setting ${structure.space_group_setting}` : ''}
                  </span>
                </div>
                <Badge tone="primary">{structure.programme}</Badge>
              </div>
              {structure.cell && (
                <div className="cell-grid">
                  {(['a', 'b', 'c'] as const).map((key) => (
                    <div key={key}>
                      <span>{key} (Å)</span>
                      <strong className="mono">{formatNumber(structure.cell![key], 3)}</strong>
                    </div>
                  ))}
                  {(['alpha', 'beta', 'gamma'] as const).map((key) => (
                    <div key={key}>
                      <span>{key === 'alpha' ? 'α' : key === 'beta' ? 'β' : 'γ'} (°)</span>
                      <strong className="mono">{formatNumber(structure.cell![key], 3)}</strong>
                    </div>
                  ))}
                  <div>
                    <span>Volume (Å³)</span>
                    <strong className="mono">{formatNumber(structure.cell.volume, 1)}</strong>
                  </div>
                </div>
              )}
            </>
          )}
        </Card>

        <Card title="Data & reflections" subtitle="Selection reflects the current reflection percentage and cutoff.">
          {!structure ? (
            <div className="stack-sm">
              <Skeleton height={34} />
              <Skeleton height={34} width="75%" />
            </div>
          ) : (
            <>
              <div className="mini-stats">
                <StatTile
                  label="Reflections"
                  value={`${formatCompact(structure.reflections_selected)} / ${formatCompact(structure.reflections_available)}`}
                  sub={`${planned.reflection_percentage ?? 100}% included`}
                />
                <StatTile
                  label="Resolution"
                  value={structure.resolution != null ? formatNumber(structure.resolution, 3) : '—'}
                  unit="Å"
                  sub="lowest-resolution d-spacing"
                />
                <StatTile
                  label="Wavelength"
                  value={structure.wavelength != null ? formatNumber(structure.wavelength, 5) : '—'}
                  unit="Å"
                />
                <StatTile
                  label="Pawley χ²"
                  value={structure.pawley_chi_sq != null ? formatNumber(structure.pawley_chi_sq, 2) : '—'}
                  sub={structure.profile_available ? 'profile plots available' : 'profile unavailable'}
                />
              </div>
              <div className="data-chip-row">
                <Badge tone={structure.profile_available ? 'teal' : 'neutral'} icon={structure.profile_available ? 'check' : 'info'}>
                  DASH profile data {structure.profile_available ? 'available' : 'unavailable'}
                </Badge>
                <Badge tone="neutral">Source {structure.source}</Badge>
                <Badge tone="neutral">{structure.atom_labels.length} atom labels</Badge>
              </div>
            </>
          )}
        </Card>
      </div>

      <Card
        title="Fragments & degrees of freedom"
        subtitle="Displayed DoF follows the existing app convention (one redundant rotation removed when four rotation DoF apply)."
      >
        {!structure || structure.fragments.length === 0 ? (
          <EmptyState icon="sliders" compact title="No parsed fragments yet">
            Add at least one <code>.zmatrix</code> file in Data.
          </EmptyState>
        ) : (
          <>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Z-matrix file</th>
                    <th className="numeric">Atoms</th>
                    <th className="numeric">Displayed DoF</th>
                    <th className="numeric">Internal DoF</th>
                    <th>H-torsion definitions</th>
                  </tr>
                </thead>
                <tbody>
                  {structure.fragments.map((fragment) => (
                    <tr key={fragment.filename}>
                      <td className="mono">{fragment.filename}</td>
                      <td className="numeric mono">{fragment.atoms}</td>
                      <td className="numeric mono">{fragment.dof}</td>
                      <td className="numeric mono">{fragment.internal_dof ?? fragment.dof}</td>
                      <td>
                        {fragment.h_atom_torsion_defs ? (
                          <Badge tone="warning" icon="alert">
                            H-defined torsions
                          </Badge>
                        ) : (
                          <Badge tone="success" icon="check">
                            None
                          </Badge>
                        )}
                      </td>
                    </tr>
                  ))}
                  <tr className="total-row">
                    <td>
                      <strong>Total</strong>
                    </td>
                    <td className="numeric mono">
                      {structure.fragments.reduce((sum, item) => sum + item.atoms, 0)}
                    </td>
                    <td className="numeric mono">
                      <strong>{structure.total_dof ?? '—'}</strong>
                    </td>
                    <td className="numeric mono">{structure.total_internal_dof ?? '—'}</td>
                    <td className="muted">external {structure.total_external_dof ?? '—'}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p className="field-hint">
              Refinable torsions drive internal DoF; each fragment also contributes position/rotation degrees of freedom.
              These counts feed the total particle dimension.
            </p>
          </>
        )}
      </Card>

      <Card
        title="Restraints"
        subtitle="Structured distance, angle and torsion restraints stored as typed Restraint entries in the run settings."
        actions={<Badge tone={(validation?.planned?.restraints?.total ?? 0) > 0 ? 'primary' : 'neutral'}>{(validation?.planned?.restraints?.total ?? 0)} active</Badge>}
      >
        <RestraintEditor preview={structure?.preview ?? null} ignoreH={effectiveIgnoreH} />
      </Card>

      <div className="step-footer-nav">
        <span />
        <Button variant="primary" iconAfter="arrow-right" onClick={onNext}>
          Continue to Run settings
        </Button>
      </div>
    </div>
  );
}
