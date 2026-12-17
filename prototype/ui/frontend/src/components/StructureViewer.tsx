import { useEffect, useRef, useState } from 'react';
import { Spinner } from './ui';

declare global {
  interface Window {
    $3Dmol?: any;
  }
}

let scriptPromise: Promise<boolean> | null = null;

function load3Dmol(): Promise<boolean> {
  if (typeof window === 'undefined') return Promise.resolve(false);
  if (window.$3Dmol) return Promise.resolve(true);
  if (scriptPromise) return scriptPromise;
  scriptPromise = new Promise<boolean>((resolve) => {
    const script = document.createElement('script');
    script.src = '/vendor/3Dmol-min.js';
    script.async = true;
    script.onload = () => resolve(Boolean(window.$3Dmol));
    script.onerror = () => resolve(false);
    document.head.appendChild(script);
  });
  return scriptPromise;
}

export type ViewerStyle = 'sphere-stick' | 'stick' | 'line';

export function StructureViewer({
  cif,
  loading = false,
  error,
  showCell = true,
  styleMode = 'sphere-stick',
  height = 420,
  theme = 'light',
  resetSignal = 0,
  ariaLabel = 'Interactive 3D structure viewer',
  emptyMessage = 'Select a completed iteration to view its structure.',
}: {
  cif: string | null;
  loading?: boolean;
  error?: string | null;
  showCell?: boolean;
  styleMode?: ViewerStyle;
  height?: number;
  theme?: 'light' | 'dark';
  resetSignal?: number;
  ariaLabel?: string;
  emptyMessage?: string;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<any>(null);
  const [engineReady, setEngineReady] = useState<'loading' | 'ready' | 'unavailable'>('loading');
  const [renderError, setRenderError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    load3Dmol().then((ok) => {
      if (!cancelled) setEngineReady(ok ? 'ready' : 'unavailable');
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (engineReady !== 'ready' || !cif || !containerRef.current) return;
    let disposed = false;
    setRenderError(null);
    try {
      const probe = document.createElement('canvas');
      const webgl =
        probe.getContext('webgl2') ||
        probe.getContext('webgl') ||
        probe.getContext('experimental-webgl');
      if (!webgl) {
        setRenderError(
          'WebGL is unavailable in this browser session, so the 3D canvas cannot be drawn. The structure summary beside the viewer and the CIF download remain fully available.',
        );
        return;
      }
      if (viewerRef.current) {
        try {
          viewerRef.current.clear();
        } catch {
          /* ignore teardown errors */
        }
        viewerRef.current = null;
      }
      containerRef.current.innerHTML = '';
      const backgroundColor = theme === 'dark' ? '#0B1120' : '#FFFFFF';
      const viewer = window.$3Dmol.createViewer(containerRef.current, {
        backgroundColor,
        antialias: true,
      });
      viewer.addModel(cif, 'cif', {
        doAssembly: true,
        normalizeAssembly: true,
        duplicateAssemblyAtoms: true,
      });
      if (styleMode === 'sphere-stick') {
        viewer.setStyle({}, { sphere: { scale: 0.15 }, stick: { radius: 0.25 } });
      } else if (styleMode === 'stick') {
        viewer.setStyle({}, { stick: { radius: 0.18 } });
      } else {
        viewer.setStyle({}, { line: { linewidth: 2 } });
      }
      if (showCell) viewer.addUnitCell();
      viewer.zoomTo();
      viewer.render();
      viewerRef.current = viewer;
    } catch {
      setRenderError(
        'The 3D structure could not be rendered in this browser. Use the structure summary and CIF download instead.',
      );
    }
    return () => {
      disposed = true;
      if (disposed && viewerRef.current) {
        try {
          viewerRef.current.clear();
        } catch {
          /* ignore */
        }
      }
    };
  }, [cif, showCell, styleMode, theme, engineReady]);

  useEffect(() => {
    if (resetSignal > 0 && viewerRef.current) {
      try {
        viewerRef.current.zoomTo();
        viewerRef.current.render();
      } catch {
        /* ignore */
      }
    }
  }, [resetSignal]);

  useEffect(
    () => () => {
      if (viewerRef.current) {
        try {
          viewerRef.current.clear();
        } catch {
          /* ignore */
        }
        viewerRef.current = null;
      }
    },
    [],
  );

  return (
    <div className="viewer-shell" style={{ minHeight: height }}>
      {loading && (
        <div className="viewer-overlay">
          <Spinner size={22} label="Loading structure" />
          <span>Loading structure…</span>
        </div>
      )}
      {error && !loading && (
        <div className="viewer-overlay viewer-error" role="alert">
          <strong>Structure unavailable</strong>
          <span>{error}</span>
        </div>
      )}
      {!loading && !error && renderError && (
        <div className="viewer-overlay viewer-error" role="alert">
          <strong>3D viewer unavailable</strong>
          <span>{renderError}</span>
        </div>
      )}
      {!loading && !error && !renderError && !cif && engineReady !== 'unavailable' && (
        <div className="viewer-overlay viewer-empty">{emptyMessage}</div>
      )}
      {engineReady === 'unavailable' && (
        <div className="viewer-overlay viewer-error">
          <strong>3D viewer unavailable offline</strong>
          <span>
            The vendored 3Dmol.js asset could not be loaded. The CIF download remains available in the
            Files tab, and the structure summary above describes the model.
          </span>
        </div>
      )}
      <div
        ref={containerRef}
        className="viewer-canvas"
        style={{ height, display: engineReady === 'unavailable' || !cif || Boolean(renderError) ? 'none' : 'block' }}
        role="img"
        aria-label={ariaLabel}
      />
    </div>
  );
}
