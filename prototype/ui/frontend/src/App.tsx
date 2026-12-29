import { useEffect, useState } from 'react';
import { useApp } from './state';
import { Link, useRoute, useRouter } from './router';
import { Badge, Button, Field, Modal, Spinner, TextInput, Toasts } from './components/ui';
import { Icon, type IconName } from './components/Icon';
import { StartScreen } from './screens/Start';
import { SetupScreen } from './screens/Setup';
import { RunsScreen } from './screens/Runs';
import { ResultsScreen } from './screens/Results';
import { CompareScreen } from './screens/Compare';
import { LibraryScreen } from './screens/Library';
import { HelpScreen } from './screens/Help';

interface NavItem {
  id: string;
  label: string;
  icon: IconName;
  to: string;
  isActive: (path: string) => boolean;
}

const SHORTCUTS = [
  { keys: ['?'], description: 'Open keyboard shortcuts' },
  { keys: ['Esc'], description: 'Close dialogs, drawers and overlays' },
  { keys: ['Alt', '←'], description: 'Previous Setup step' },
  { keys: ['Alt', '→'], description: 'Next Setup step' },
  { keys: ['Ctrl', 'Enter'], description: 'Launch the current draft from any Setup step when it is ready' },
];

export function App() {
  const {
    bootstrapping,
    bootstrapError,
    retryBootstrap,
    toasts,
    dismissToast,
    theme,
    toggleTheme,
    workspaces,
    workspaceId,
    setWorkspaceId,
    createWorkspace,
    system,
    workspace,
    activeRun,
    pushToast,
  } = useApp();
  const { location, navigate } = useRoute();
  const { navigate: _navigate } = useRouter();
  const [railCollapsed, setRailCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem('gallop-rail-collapsed') === '1';
    } catch {
      return false;
    }
  });
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [workspaceModalOpen, setWorkspaceModalOpen] = useState(false);
  const [newWorkspaceName, setNewWorkspaceName] = useState('');
  const [creatingWorkspace, setCreatingWorkspace] = useState(false);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && shortcutsOpen) {
        setShortcutsOpen(false);
        return;
      }
      if (event.key !== '?') return;
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      event.preventDefault();
      setShortcutsOpen((open) => !open);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [shortcutsOpen]);

  const toggleRail = () => {
    setRailCollapsed((current) => {
      const next = !current;
      try {
        localStorage.setItem('gallop-rail-collapsed', next ? '1' : '0');
      } catch {
        /* ignore */
      }
      return next;
    });
  };

  const openWorkspaceModal = () => {
    setNewWorkspaceName('');
    setWorkspaceError(null);
    setWorkspaceModalOpen(true);
  };

  const submitWorkspace = async () => {
    if (!newWorkspaceName.trim()) {
      setWorkspaceError('Enter a workspace name.');
      return;
    }
    setCreatingWorkspace(true);
    setWorkspaceError(null);
    try {
      await createWorkspace(newWorkspaceName.trim());
      setWorkspaceModalOpen(false);
    } catch (error) {
      setWorkspaceError(error instanceof Error ? error.message : 'Could not create workspace.');
    } finally {
      setCreatingWorkspace(false);
    }
  };

  if (bootstrapping) {
    return (
      <div className="boot-screen" role="status" aria-live="polite">
        <div className="boot-card">
          <div className="boot-logo">
            <Icon name="logo" size={30} />
          </div>
          <h1>GALLOP</h1>
          <p>Starting the local workbench…</p>
          <Spinner size={20} label="Loading application" />
        </div>
      </div>
    );
  }

  if (bootstrapError) {
    return (
      <div className="boot-screen">
        <div className="boot-card boot-error">
          <div className="boot-logo">
            <Icon name="error" size={28} />
          </div>
          <h1>Could not reach the GALLOP server</h1>
          <p>{bootstrapError}</p>
          <p className="field-hint">
            Check that the local backend is running (default <code>http://127.0.0.1:8765</code>) and retry.
          </p>
          <Button variant="primary" icon="refresh" onClick={retryBootstrap}>
            Retry
          </Button>
        </div>
      </div>
    );
  }

  let lastRunId: string | null = null;
  try {
    lastRunId = localStorage.getItem('gallop-last-run');
  } catch {
    lastRunId = null;
  }

  const resultsTarget = lastRunId ? `/results/${lastRunId}` : activeRun ? `/results/${activeRun.id}` : '/runs?tab=history';
  const navItems: NavItem[] = [
    { id: 'start', label: 'Start', icon: 'home', to: '/', isActive: (path) => path === '/' },
    { id: 'setup', label: 'Setup', icon: 'sliders', to: '/setup/data', isActive: (path) => path.startsWith('/setup') },
    { id: 'runs', label: 'Runs', icon: 'play', to: '/runs', isActive: (path) => path.startsWith('/runs') },
    {
      id: 'results',
      label: 'Results',
      icon: 'chart',
      to: resultsTarget,
      isActive: (path) => path.startsWith('/results') || path.startsWith('/compare'),
    },
    { id: 'library', label: 'Library', icon: 'library', to: '/library/presets', isActive: (path) => path.startsWith('/library') },
    { id: 'help', label: 'Help', icon: 'help', to: '/help/quickstart', isActive: (path) => path.startsWith('/help') },
  ];

  const segments = location.pathname.split('/').filter(Boolean).map(decodeURIComponent);
  let screen: React.ReactNode;
  if (segments.length === 0) {
    screen = <StartScreen />;
  } else if (segments[0] === 'setup') {
    screen = <SetupScreen />;
  } else if (segments[0] === 'runs') {
    screen = <RunsScreen />;
  } else if (segments[0] === 'results' && segments[1]) {
    screen = <ResultsScreen key={segments[1]} runId={segments[1]} />;
  } else if (segments[0] === 'compare') {
    screen = <CompareScreen />;
  } else if (segments[0] === 'library') {
    screen = <LibraryScreen />;
  } else if (segments[0] === 'help') {
    screen = <HelpScreen />;
  } else {
    screen = (
      <div className="screen">
        <div className="card">
          <div className="card-body stack-md">
            <h1>Page not found</h1>
            <p className="muted">No screen matches {location.pathname}.</p>
            <div>
              <Button variant="primary" icon="home" onClick={() => navigate('/')}>
                Go to Start
              </Button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  const deviceChip = system
    ? system.cuda_available
      ? `${system.device_count}× ${system.devices.find((device) => device.available)?.name ?? 'CUDA'}`
      : 'CPU mode'
    : '—';
  const activePercent = activeRun ? Math.round((activeRun.progress_fraction ?? 0) * 100) : 0;

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>
      <aside className={`rail ${railCollapsed ? 'is-collapsed' : ''}`} aria-label="Primary navigation">
        <div className="rail-brand">
          <Link to="/" className="brand-link" aria-label="GALLOP Start">
            <span className="brand-mark">
              <Icon name="logo" size={22} />
            </span>
            {!railCollapsed && (
              <span className="brand-text">
                <strong>GALLOP</strong>
                <span>structure workbench</span>
              </span>
            )}
          </Link>
        </div>
        <nav className="rail-nav">
          {navItems.map((item) => {
            const active = item.isActive(location.pathname);
            return (
              <Link
                key={item.id}
                to={item.to}
                className={`rail-item ${active ? 'is-active' : ''}`}
                aria-current={active ? 'page' : undefined}
                title={railCollapsed ? item.label : undefined}
              >
                <Icon name={item.icon} size={18} />
                {!railCollapsed && <span>{item.label}</span>}
              </Link>
            );
          })}
        </nav>
        <div className="rail-foot">
          {!railCollapsed && system && (
            <div className="rail-system">
              <div className="rail-system-row">
                <Icon name={system.cuda_available ? 'gpu' : 'cpu'} size={15} />
                <span>{deviceChip}</span>
              </div>
              <div className="rail-system-sub">backend auto → {system.default_backend.resolved ?? '—'}</div>
              <div className="rail-system-sub mono">v{system.runtime.gallop} · prototype</div>
            </div>
          )}
          <button
            type="button"
            className="rail-collapse"
            onClick={toggleRail}
            aria-label={railCollapsed ? 'Expand navigation rail' : 'Collapse navigation rail'}
            title={railCollapsed ? 'Expand navigation' : 'Collapse navigation'}
          >
            <Icon name={railCollapsed ? 'chevron-right' : 'chevron-left'} size={16} />
            {!railCollapsed && <span>Collapse</span>}
          </button>
        </div>
      </aside>

      <div className="app-main">
        <header className="topbar">
          <div className="topbar-left">
            <div className="workspace-switcher">
              <Icon name="database" size={15} />
              <label htmlFor="workspace-select" className="sr-only">
                Workspace
              </label>
              <select
                id="workspace-select"
                className="workspace-select"
                value={workspaceId ?? ''}
                onChange={(event) => setWorkspaceId(event.target.value)}
              >
                {workspaces.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                    {item.is_default ? ' (default)' : ''}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="topbar-icon-btn"
                onClick={openWorkspaceModal}
                aria-label="Create a new workspace"
                title="New workspace"
              >
                <Icon name="plus" size={15} />
              </button>
            </div>
            {workspace && (
              <span className="topbar-path mono" title={workspace.path}>
                {workspace.path}
              </span>
            )}
          </div>
          <div className="topbar-right">
            {activeRun && (
              <Link to={`/runs/${activeRun.id}`} className="active-pill" aria-label={`Active run ${activeRun.name}`}>
                <span className="active-dot" />
                <span className="active-pill-text">
                  {activeRun.status.replace(/_/g, ' ')} · {activePercent}%
                </span>
              </Link>
            )}
            <button
              type="button"
              className="topbar-icon-btn"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            >
              <Icon name={theme === 'dark' ? 'sun' : 'moon'} size={17} />
            </button>
            <button
              type="button"
              className="topbar-icon-btn"
              onClick={() => setShortcutsOpen(true)}
              aria-label="Keyboard shortcuts"
              title="Keyboard shortcuts (?)"
            >
              <Icon name="help" size={17} />
            </button>
          </div>
        </header>
        <main id="main-content" className="main-content" tabIndex={-1}>
          {screen}
        </main>
      </div>

      <Toasts toasts={toasts} onDismiss={dismissToast} />

      <Modal
        open={shortcutsOpen}
        onClose={() => setShortcutsOpen(false)}
        title="Keyboard shortcuts"
        size="sm"
      >
        <div className="stack-md">
          <table className="data-table shortcuts-table">
            <tbody>
              {SHORTCUTS.map((shortcut) => (
                <tr key={shortcut.description}>
                  <th>
                    {shortcut.keys.map((key) => (
                      <kbd key={key}>{key}</kbd>
                    ))}
                  </th>
                  <td>{shortcut.description}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="field-hint">
            Shortcuts are non-destructive and never fire while typing in text fields. Arrow-key navigation uses{' '}
            <kbd>Alt</kbd> so forms keep normal editing behaviour.
          </p>
          <div>
            <Button
              variant="secondary"
              icon="book"
              onClick={() => {
                setShortcutsOpen(false);
                navigate('/help/quickstart');
              }}
            >
              Open Help & docs
            </Button>
          </div>
        </div>
      </Modal>

      <Modal
        open={workspaceModalOpen}
        onClose={() => setWorkspaceModalOpen(false)}
        title="New workspace"
        size="sm"
        footer={
          <>
            <Button variant="secondary" onClick={() => setWorkspaceModalOpen(false)}>
              Cancel
            </Button>
            <Button variant="primary" icon="plus" loading={creatingWorkspace} onClick={() => void submitWorkspace()}>
              Create workspace
            </Button>
          </>
        }
      >
        <div className="stack-md">
          <p className="muted">
            A workspace holds its own uploads, draft, runs and artifacts under{' '}
            <code className="mono">{system?.workspace_root}/workspaces</code>. Presets and settings documents are shared
            in the library root.
          </p>
          <Field label="Workspace name" htmlFor="workspace-name">
            <TextInput
              id="workspace-name"
              value={newWorkspaceName}
              onChange={setNewWorkspaceName}
              placeholder="e.g. Famotidine series"
              maxLength={64}
              autoFocus
            />
          </Field>
          {workspaceError && (
            <div className="field-error" role="alert">
              {workspaceError}
            </div>
          )}
          {system && (
            <p className="field-hint">
              Host: {deviceChip} · workspace root <span className="mono">{system.workspace_root}</span>
            </p>
          )}
        </div>
      </Modal>
    </div>
  );
}
