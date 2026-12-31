import { useState } from 'react';
import { api } from '../../api';
import { useApp } from '../../state';
import { formatSpaceGroupSetting } from '../../utils';
import { Badge, Banner, Button, Card, EmptyState, Field, NumberInput, Skeleton, TextInput, Toggle } from '../../components/ui';
import { Icon } from '../../components/Icon';
import { RestraintEditor } from './RestraintEditor';
import { formatNumber, getPath, valuesEqual } from '../../utils';
import './structure-step.css';

export function StructureStep({ onNext }: { onNext: () => void }) {
  const { draft, updateDraft, validation, schema, validating, workspaceId, applyDraft, pushToast, flushSave } = useApp();
  const [duplicatingFileId, setDuplicatingFileId] = useState<string | null>(null);
  const [breakingRing, setBreakingRing] = useState(false);
  const [restoringFileId, setRestoringFileId] = useState<string | null>(null);
  if (!draft) return null;
  const structure = validation?.structure ?? null;
  const issues = validation?.issues ?? [];
  const defaults = schema?.defaults ?? {};
  const rawName = draft.launch.structure_name ?? '';
  const primary = draft.files.find((file) => file.role === 'primary' || (draft.program === 'SHELX' && file.role === 'cell'));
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

  const duplicateFragment = async (fileId: string | undefined, filename: string) => {
    if (!fileId || !workspaceId) return;
    setDuplicatingFileId(fileId);
    try {
      await flushSave();
      const envelope = await api.duplicateZmatrix(workspaceId, fileId);
      await applyDraft(envelope);
      pushToast(
        `Duplicated ${filename}; atom labels in the original and copy now use _1 and _2 suffixes.`,
        'success',
      );
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not duplicate the Z-matrix.', 'error');
    } finally {
      setDuplicatingFileId(null);
    }
  };

  const restoreZmatrix = async (fileId: string | undefined) => {
    if (!fileId || !workspaceId) return;
    setRestoringFileId(fileId);
    try {
      await flushSave();
      const envelope = await api.restoreZmatrix(workspaceId, fileId);
      await applyDraft(envelope);
      pushToast('Restored the original Z-matrix for this fragment.', 'success');
    } catch (error) {
      pushToast(
        error instanceof Error ? error.message : 'Could not restore the original Z-matrix.',
        'error',
      );
    } finally {
      setRestoringFileId(null);
    }
  };

  const breakRing = async (
    fileId: string,
    atom1: number,
    atom2: number,
    addRestraint: boolean,
  ) => {
    if (!workspaceId || breakingRing) return;
    setBreakingRing(true);
    try {
      await flushSave();
      const envelope = await api.breakRing(workspaceId, fileId, {
        atom1,
        atom2,
        add_restraint: addRestraint,
      });
      await applyDraft(envelope);
      pushToast(
        addRestraint
          ? 'Ring bond opened and distance restraint added; the original Z-matrix is preserved.'
          : 'Ring bond opened; the original Z-matrix is preserved and can be restored from the fragments table.',
        'success',
      );
    } catch (error) {
      pushToast(error instanceof Error ? error.message : 'Could not break the ring bond.', 'error');
    } finally {
      setBreakingRing(false);
    }
  };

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
        <details className="advanced-details">
          <summary>Advanced</summary>
          <div className="form-grid two-col advanced-details-body">
            <Field
              label="Data collection temperature"
              htmlFor="structure-temperature"
              unit="K"
              changed={tempChanged}
              help="Optional. Written to the output CIF metadata only; use 0 when unknown."
              hint="Optional. Used only as CIF metadata in output files; use 0 when unknown."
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
        </details>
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
                  <strong className="cell-sg">{formatSpaceGroupSetting(structure).symbol}</strong>
                  <span className="cell-sub">
                    {formatSpaceGroupSetting(structure).detail || '—'}
                  </span>
                </div>
                <Badge tone="primary">{structure.program}</Badge>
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

      <Card
        title="Fragments & degrees of freedom"
        subtitle="Displayed DoF removes one redundant rotational DoF when four rotation DoF apply."
      >
        <div className="identity-toggle fragment-hydrogen-toggle">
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
                    <th className="actions-col">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {structure.fragments.map((fragment) => (
                    <tr key={fragment.filename}>
                      <td className="mono">
                        {fragment.filename}
                        {fragment.derived_from && (
                          <>
                            {' '}
                            <Badge tone="warning">Ring opened</Badge>
                          </>
                        )}
                      </td>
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
                      <td className="actions-col">
                        <div className="row-gap-sm wrap">
                          {fragment.derived_from && (
                            <Button
                              size="sm"
                              variant="secondary"
                              icon="refresh"
                              loading={restoringFileId === fragment.file_id}
                              disabled={!fragment.file_id || Boolean(restoringFileId)}
                              onClick={() => void restoreZmatrix(fragment.file_id)}
                            >
                              Restore original
                            </Button>
                          )}
                          <Button
                            size="sm"
                            variant="secondary"
                            icon="copy"
                            loading={duplicatingFileId === fragment.file_id}
                            disabled={!fragment.file_id || Boolean(duplicatingFileId)}
                            onClick={() => void duplicateFragment(fragment.file_id, fragment.filename)}
                          >
                            Duplicate
                          </Button>
                        </div>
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
                    <td />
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
        <RestraintEditor
          preview={structure?.preview ?? null}
          ignoreH={effectiveIgnoreH}
          onBreakRing={breakRing}
          breakingRing={breakingRing}
        />
      </Card>

      <div className="step-footer-nav">
        <span />
        <Button variant="primary" iconAfter="arrow-right" onClick={onNext}>
          Continue to Search & hardware
        </Button>
      </div>
    </div>
  );
}
