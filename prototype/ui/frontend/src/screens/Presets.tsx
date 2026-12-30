import { useState } from 'react';
import { useApp } from '../state';
import { Button } from '../components/ui';
import { SavePresetModal } from '../components/SavePresetModal';
import { PresetsSection } from './Library';

export function PresetsScreen() {
  const { draft } = useApp();
  const [saveOpen, setSaveOpen] = useState(false);

  return (
    <div className="screen presets-screen">
      <header className="screen-head">
        <div>
          <h1>Setting presets</h1>
          <p className="screen-sub">
            Reusable bundles of run settings and launch options. Apply a preset to the current run draft, or save the
            current run draft as a new preset.
          </p>
        </div>
        <div className="head-actions">
          <Button variant="primary" icon="plus" disabled={!draft} onClick={() => setSaveOpen(true)}>
            Save current run draft as preset
          </Button>
        </div>
      </header>
      <PresetsSection />
      <SavePresetModal open={saveOpen} onClose={() => setSaveOpen(false)} />
    </div>
  );
}
