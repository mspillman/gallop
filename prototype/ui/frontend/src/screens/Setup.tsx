import { useEffect, useState } from 'react';
import { api, ApiError } from '../api';
import { useApp } from '../state';
import { useRoute } from '../router';
import { Banner, Button, Field, IssueList, Modal, Skeleton, TextInput, Toggle } from '../components/ui';
import { Icon, type IconName } from '../components/Icon';
import { DataStep } from './setup/DataStep';
import { StructureStep } from './setup/StructureStep';
import { SettingsStep } from './setup/SettingsStep';
import { ReviewStep } from './setup/ReviewStep';
import { ReadinessRail } from './setup/ReadinessRail';
import { ImportDrawer } from './setup/ImportDrawer';
import type { Issue } from '../types';
import { draftSummary, issueStepForField, pluralize } from '../utils';

type StepId = 'data' | 'structure' | 'settings' | 'review';

const STEPS: { id: StepId; label: string; icon: IconName }[] = [
  { id: 'data', label: 'Data', icon: 'database' },
  { id: 'structure', label: 'Structure', icon: 'cube' },
  { id: 'settings', label: 'Run settings', icon: 'sliders' },
  { id: 'review', label: 'Review & launch', icon: 'play' },
];

export function SetupScreen() {
  const {
    draft,
    validation,
    validating,
    workspace,
    workspaceId,
    updateDraft,
    savingState,
    saveError,
    saveIssues,
    conflict,
    resolveConflictReload,
    resolveConflictKeepLocal,
    pushToast,
    reloadPresets,
    refreshActiveRun,
    quickSolve,
  } = useApp();
  const { segments, navigate } = useRoute();
  const stepSegment = segments[1] as StepId | undefined;
  const step: StepId = STEPS.some((item) => item.id === stepSegment) ? (stepSegment as StepId) : 'data';
  const [launching, setLaunching] = useState<'run' | 'queue' | null>(null);
  const [quickSolving, setQuickSolving] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);
  const [launchIssues, setLaunchIssues] = useState<Issue[]>([]);
  const [importOpen, setImportOpen] = useState(false);
  const [presetModalOpen, setPresetModalOpen] = useState(false);
  const [presetName, setPresetName] = useState('');
  const [presetDescription, setPresetDescription] = useState('');
  const [presetOverwrite, setPresetOverwrite] = useState(false);
  const [presetSaving, setPresetSaving] = useState(false);
  const [presetError, setPresetError] = useState<string | null>(null);
  const [presetIssues, setPresetIssues] = useState<Issue[]>([]);

  const go = (next: StepId) => {
    if (next !== step) navigate(`/setup/${next}`);
  };

  const nextStep = (): StepId => STEPS[Math.min(STEPS.length - 1, STEPS.findIndex((item) => item.id === step) + 1)].id;
  const prevStep = (): StepId => STEPS[Math.max(0, STEPS.findIndex((item) => item.id === step) - 1)].id;

  const handleLaunch = async (queue: boolean) => {
    if (!draft || !workspaceId || !validation?.ready) return;
    setLaunching(queue ? 'queue' : 'run');
    setLaunchError(null);
    setLaunchIssues([]);
    try {
      const response = await api.launchRun(workspaceId, queue, draft);
      pushToast(
        response.queued
          ? 'Run added to the queue with a snapshot of this draft.'
          : 'Run launched with an immutable snapshot.',
        'success',
        {
        action: { label: 'Open monitor', onClick: () => navigate(`/runs/${response.run_id}`) },
      });
      await refreshActiveRun();
      navigate(`/runs/${response.run_id}`);
    } catch (error) {
      if (error instanceof ApiError) {
        setLaunchError(error.message);
        setLaunchIssues(error.issues);
        pushToast(error.message, 'error');
      } else {
        const message = error instanceof Error ? error.message : 'Could not launch the run.';
        setLaunchError(message);
        pushToast(message, 'error');
      }
    } finally {
      setLaunching(null);
    }
  };

  const handleQuickSolve = async () => {
    if (quickSolving || launching !== null) return;
    setQuickSolving(true);
    setLaunchError(null);
    setLaunchIssues([]);
    try {
      const runId = await quickSolve();
      navigate(`/runs/${runId}`);
    } catch (error) {
      if (error instanceof ApiError) {
        setLaunchError(error.message);
        setLaunchIssues(error.issues);
        pushToast(error.message, 'error');
      } else {
        const message = error instanceof Error ? error.message : 'Could not launch the run.';
        setLaunchError(message);
        pushToast(message, 'error');
      }
    } finally {
      setQuickSolving(false);
    }
  };

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.altKey && (event.key === 'ArrowRight' || event.key === 'ArrowLeft')) {
        event.preventDefault();
        if (event.key === 'ArrowRight') go(nextStep());
        else go(prevStep());
        return;
      }
      // Ctrl/Cmd+Enter launches the ready draft from any setup step, not just Review.
      if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        if (validation?.ready && launching === null && !quickSolving) {
          event.preventDefault();
          void handleLaunch(false);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  const openSavePreset = () => {
    setPresetError(null);
    setPresetIssues([]);
    setPresetOverwrite(false);
    setPresetName('');
    setPresetDescription('');
    setPresetModalOpen(true);
  };

  const savePreset = async () => {
    if (!draft) return;
    if (!presetName.trim()) {
      setPresetError('Enter a preset name.');
      return;
    }
    setPresetSaving(true);
    setPresetError(null);
    setPresetIssues([]);
    try {
      const preset = await api.createPreset({
        name: presetName.trim(),
        description: presetDescription.trim(),
        settings: draft.settings,
        launch: draft.launch,
        overwrite: presetOverwrite,
      });
      await reloadPresets();
      updateDraft((next) => {
        next.preset_id = preset.id;
      });
      setPresetModalOpen(false);
      pushToast(`Preset “${preset.name}” saved (${preset.changed_count} changed from default).`, 'success');
    } catch (error) {
      if (error instanceof ApiError) {
        setPresetError(error.message);
        setPresetIssues(error.issues);
        if (error.extra?.code === 'overwrite_required') setPresetOverwrite(true);
      } else {
        setPresetError(error instanceof Error ? error.message : 'Could not save preset.');
      }
    } finally {
      setPresetSaving(false);
    }
  };

  if (!draft) {
    return (
      <div className="screen setup-screen">
        <div className="stack-md">
          <Skeleton height={30} width="40%" />
          <Skeleton height={64} />
          <div className="setup-layout">
            <div className="stack-md">
              <Skeleton height={220} />
              <Skeleton height={260} />
            </div>
            <Skeleton height={360} />
          </div>
        </div>
      </div>
    );
  }

  const issues = validation?.issues ?? [];
  const stepStatus = (id: StepId) => {
    const relevant = issues.filter((issue) => issueStepForField(issue) === id);
    const blocked = relevant.some((issue) => issue.severity === 'error' || issue.requires_ack);
    const warns = relevant.some((issue) => issue.severity === 'warning' && !issue.requires_ack);
    return { blocked, warns, count: relevant.length };
  };

  return (
    <div className="screen setup-screen">
      <header className="screen-head">
        <div>
          <h1>Setup · {draftSummary(draft)}</h1>
          <p className="screen-sub">
            Workspace <strong>{workspace?.name ?? workspaceId}</strong> · {draft.programme} ·{' '}
            {pluralize(draft.files.length, 'file')} ·{' '}
            <span className={`save-state save-${savingState}`}>
              {savingState === 'saving'
                ? 'Saving draft…'
                : savingState === 'saved'
                  ? 'Draft saved'
                  : savingState === 'error'
                    ? 'Draft not saved'
                    : 'Draft ready'}
            </span>
          </p>
        </div>
        <div className="head-actions">
          <Button variant="secondary" icon="upload" onClick={() => setImportOpen(true)}>
            Import settings
          </Button>
          <Button variant="secondary" icon="plus" onClick={openSavePreset}>
            Save preset
          </Button>
        </div>
      </header>

      <nav className="stepper" aria-label="Setup steps">
        {STEPS.map((item, index) => {
          const status = stepStatus(item.id);
          const active = item.id === step;
          return (
            <button
              key={item.id}
              type="button"
              className={`step-btn ${active ? 'is-active' : ''} ${status.blocked ? 'is-blocked' : ''}`}
              aria-current={active ? 'step' : undefined}
              onClick={() => go(item.id)}
            >
              <span className="step-num">
                {status.blocked ? <Icon name="alert" size={14} /> : <span>{index + 1}</span>}
              </span>
              <span className="step-text">
                <span className="step-label">{item.label}</span>
                {status.blocked ? (
                  <span className="step-meta">needs attention</span>
                ) : status.warns ? (
                  <span className="step-meta">{pluralize(status.count, 'note')}</span>
                ) : (
                  <span className="step-meta">ready</span>
                )}
              </span>
              {index < STEPS.length - 1 && <span className="step-connector" aria-hidden="true" />}
            </button>
          );
        })}
      </nav>

      {conflict && (
        <Banner
          severity="warning"
          title="This draft changed in another tab or request"
          action={
            <div className="row-gap-sm">
              <Button size="sm" variant="secondary" onClick={resolveConflictReload}>
                Reload remote draft
              </Button>
              <Button size="sm" variant="primary" onClick={() => void resolveConflictKeepLocal()}>
                Keep local copy
              </Button>
            </div>
          }
        >
          Your local edits are kept visible. Reload to take the newer saved draft, or keep this local copy and overwrite
          the remote version.
        </Banner>
      )}
      {saveError && (
        <Banner severity="danger" title="Could not save the draft">
          <div className="stack-sm">
            <span>{saveError}</span>
            {saveIssues.length > 0 && <IssueList issues={saveIssues} compact />}
          </div>
        </Banner>
      )}

      <div className="setup-layout">
        <div className="setup-main">
          {step === 'data' && <DataStep onNext={() => go('structure')} />}
          {step === 'structure' && <StructureStep onNext={() => go('settings')} />}
          {step === 'settings' && (
            <SettingsStep onNext={() => go('review')} onSavePreset={openSavePreset} />
          )}
          {step === 'review' && (
            <ReviewStep
              onEdit={go}
              onBack={() => go('settings')}
              onLaunch={handleLaunch}
              onSavePreset={openSavePreset}
              launching={launching}
              launchError={launchError}
              launchIssues={launchIssues}
            />
          )}
        </div>
        <ReadinessRail
          step={step}
          validation={validation}
          validating={validating}
          onNavigate={go}
          onQuickSolve={() => void handleQuickSolve()}
          quickSolving={quickSolving}
        />
      </div>

      <ImportDrawer open={importOpen} onClose={() => setImportOpen(false)} />

      <Modal
        open={presetModalOpen}
        onClose={() => setPresetModalOpen(false)}
        title="Save as preset"
        size="md"
        footer={
          <>
            <Button variant="secondary" onClick={() => setPresetModalOpen(false)}>
              Cancel
            </Button>
            <Button variant="primary" icon="check" loading={presetSaving} onClick={() => void savePreset()}>
              Save preset
            </Button>
          </>
        }
      >
        <div className="stack-md">
          <p className="muted">
            Saves the current effective settings and launch options as a reusable preset in the library.
          </p>
          <Field label="Preset name" htmlFor="preset-name">
            <TextInput
              id="preset-name"
              value={presetName}
              onChange={setPresetName}
              placeholder="e.g. Famotidine quick check"
              maxLength={80}
              autoFocus
            />
          </Field>
          <Field label="Description (optional)" htmlFor="preset-description">
            <TextInput
              id="preset-description"
              value={presetDescription}
              onChange={setPresetDescription}
              placeholder="What is this preset for?"
            />
          </Field>
          {presetError && (
            <Banner severity="danger" title="Could not save preset">
              <div className="stack-xs">
                <span>{presetError}</span>
                {presetIssues.length > 0 && <IssueList issues={presetIssues} compact />}
              </div>
            </Banner>
          )}
          {(presetError || presetOverwrite) && (
            <Toggle
              checked={presetOverwrite}
              onChange={setPresetOverwrite}
              label="Overwrite an existing user preset with this name"
              description="Built-in presets are read-only and cannot be overwritten."
            />
          )}
        </div>
      </Modal>
    </div>
  );
}
