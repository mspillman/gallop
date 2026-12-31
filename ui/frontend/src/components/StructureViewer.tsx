import { useEffect, useMemo, useRef, useState } from 'react';
import type { PreviewAtom, PreviewFragment, StructurePreview } from '../types';
import { Button, Spinner } from './ui';
import './restraint-picker.css';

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

/** One persistent restraint guide drawn in the preview viewer. */
export interface RestraintVisual {
  id: string;
  type: 'distance' | 'angle' | 'torsion';
  serials: number[];
  value?: number | null;
}

interface PreviewModelAtom {
  atom: PreviewAtom;
  fragment: PreviewFragment;
  offsetX: number;
}

function previewAtomPosition(entry: PreviewModelAtom) {
  return { x: entry.atom.x + entry.offsetX, y: entry.atom.y, z: entry.atom.z };
}

// All-atom labels are expensive for large structures; fall back to hover/selection labels.
const MAX_ALL_ATOM_LABELS = 60;
const FRAGMENT_GAP = 6;

interface PreviewModel {
  data: string;
  atoms: PreviewModelAtom[];
  bonds: Array<[number, number]>;
}

const LIGHT_BACKGROUND = '#FFFFFF';
const DARK_BACKGROUND = '#0B1120';
const PICK_COLORS = ['#f97316', '#0ea5e9', '#22c55e', '#a855f7'];
const savedCameraViews = new Map<string, number[]>();

function sanitizeCifToken(value: string): string {
  const trimmed = value.trim();
  if (!trimmed) return 'X';
  return trimmed.replace(/\s+/g, '_').replace(/['"]/g, '');
}

function tokenizeCifLine(line: string): string[] {
  const tokens: string[] = [];
  const pattern = /'[^']*'|"[^"]*"|[^\s]+/g;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(line)) !== null) {
    const raw = match[0];
    const quoted =
      raw.length >= 2 &&
      ((raw.startsWith("'") && raw.endsWith("'")) ||
        (raw.startsWith('"') && raw.endsWith('"')));
    tokens.push(quoted ? raw.slice(1, -1) : raw);
  }
  return tokens;
}

/** Whether a CIF atom-site loop contains any hydrogen rows. */
function cifContainsHydrogens(cif: string | null): boolean {
  if (!cif) return false;
  let collectingLoopHeaders = false;
  let inAtomLoop = false;
  let atomLoopHeaders: string[] = [];
  let symbolColumn = -1;
  for (const rawLine of cif.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    if (line === 'loop_') {
      collectingLoopHeaders = true;
      inAtomLoop = false;
      atomLoopHeaders = [];
      symbolColumn = -1;
      continue;
    }
    if (line.startsWith('_')) {
      if (collectingLoopHeaders) {
        const tag = line.split(/\s+/)[0].toLowerCase();
        atomLoopHeaders.push(tag);
        if (tag === '_atom_site_type_symbol') symbolColumn = atomLoopHeaders.length - 1;
        continue;
      }
      inAtomLoop = false;
      collectingLoopHeaders = false;
      atomLoopHeaders = [];
      symbolColumn = -1;
      continue;
    }
    if (line.startsWith('data_') || line.startsWith('save_') || line.startsWith('global_')) {
      inAtomLoop = false;
      collectingLoopHeaders = false;
      atomLoopHeaders = [];
      symbolColumn = -1;
      continue;
    }
    if (collectingLoopHeaders && atomLoopHeaders.length > 0) {
      inAtomLoop = true;
      collectingLoopHeaders = false;
    }
    if (!inAtomLoop || symbolColumn < 0) continue;
    const tokens = tokenizeCifLine(line);
    if (tokens[symbolColumn]?.trim().toUpperCase() === 'H') return true;
    if (tokens.length < atomLoopHeaders.length) {
      inAtomLoop = false;
      atomLoopHeaders = [];
      symbolColumn = -1;
    }
  }
  return false;
}

/** Remove hydrogen atom-site rows from a CIF atom-site loop for rendering. */
function filterCifHydrogens(cif: string | null): string | null {
  if (!cif || !cifContainsHydrogens(cif)) return cif;
  const output: string[] = [];
  let collectingLoopHeaders = false;
  let inAtomLoop = false;
  let atomLoopHeaders: string[] = [];
  let symbolColumn = -1;
  for (const rawLine of cif.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) {
      output.push(rawLine);
      continue;
    }
    if (line === 'loop_') {
      collectingLoopHeaders = true;
      inAtomLoop = false;
      atomLoopHeaders = [];
      symbolColumn = -1;
      output.push(rawLine);
      continue;
    }
    if (line.startsWith('_')) {
      if (collectingLoopHeaders) {
        const tag = line.split(/\s+/)[0].toLowerCase();
        atomLoopHeaders.push(tag);
        if (tag === '_atom_site_type_symbol') symbolColumn = atomLoopHeaders.length - 1;
        output.push(rawLine);
        continue;
      }
      inAtomLoop = false;
      collectingLoopHeaders = false;
      atomLoopHeaders = [];
      symbolColumn = -1;
      output.push(rawLine);
      continue;
    }
    if (line.startsWith('data_') || line.startsWith('save_') || line.startsWith('global_')) {
      inAtomLoop = false;
      collectingLoopHeaders = false;
      atomLoopHeaders = [];
      symbolColumn = -1;
      output.push(rawLine);
      continue;
    }
    if (collectingLoopHeaders && atomLoopHeaders.length > 0) {
      inAtomLoop = true;
      collectingLoopHeaders = false;
    }
    if (!inAtomLoop || symbolColumn < 0) {
      output.push(rawLine);
      continue;
    }
    const tokens = tokenizeCifLine(line);
    if (tokens.length < atomLoopHeaders.length) {
      inAtomLoop = false;
      atomLoopHeaders = [];
      symbolColumn = -1;
      output.push(rawLine);
      continue;
    }
    if (tokens[symbolColumn]?.trim().toUpperCase() !== 'H') output.push(rawLine);
  }
  return output.join('\n');
}

function buildPreviewModel(preview: StructurePreview, hideHydrogens = false): PreviewModel | null {
  const atoms: PreviewModelAtom[] = [];
  const bonds: Array<[number, number]> = [];
  let cursorX: number | null = null;
  for (const fragment of preview.fragments) {
    const visibleAtoms = hideHydrogens
      ? fragment.atoms.filter((atom) => !atom.is_hydrogen)
      : fragment.atoms;
    let offsetX = 0;
    if (visibleAtoms.length > 0) {
      let minX = Infinity;
      let maxX = -Infinity;
      for (const atom of visibleAtoms) {
        if (atom.x < minX) minX = atom.x;
        if (atom.x > maxX) maxX = atom.x;
      }
      if (cursorX != null) offsetX = cursorX + FRAGMENT_GAP - minX;
      const shiftedMax = maxX + offsetX;
      cursorX = cursorX == null ? shiftedMax : Math.max(cursorX, shiftedMax);
    }
    const visibleSerials = new Set(visibleAtoms.map((atom) => atom.serial));
    for (const atom of visibleAtoms) atoms.push({ atom, fragment, offsetX });
    for (const pair of fragment.bonds) {
      if (
        Array.isArray(pair) &&
        pair.length === 2 &&
        Number.isFinite(pair[0]) &&
        Number.isFinite(pair[1]) &&
        visibleSerials.has(pair[0]) &&
        visibleSerials.has(pair[1])
      ) {
        bonds.push([pair[0], pair[1]]);
      }
    }
  }
  if (!atoms.length) return null;
  // Emit an SDF/MOL block with an explicit bond table so 3Dmol renders all bonds
  // (including ring closures) instead of requiring bond inference from a CIF.
  const serialToIndex = new Map<number, number>();
  atoms.forEach(({ atom }, index) => serialToIndex.set(atom.serial, index + 1));
  const molBonds: Array<[number, number]> = [];
  for (const [serialA, serialB] of bonds) {
    const a = serialToIndex.get(serialA);
    const b = serialToIndex.get(serialB);
    if (a == null || b == null || a === b) continue;
    molBonds.push(a < b ? [a, b] : [b, a]);
  }
  const counts = `${String(atoms.length).padStart(3)}${String(molBonds.length).padStart(3)}  0  0  0  0  0  0  0  0999 V2000`;
  const lines = ['GALLOP preview', '  GALLOP', '', counts];
  for (const { atom, offsetX } of atoms) {
    const element = sanitizeCifToken(atom.element || 'X').slice(0, 2);
    const x = (atom.x + offsetX).toFixed(4).padStart(10);
    const y = atom.y.toFixed(4).padStart(10);
    const z = atom.z.toFixed(4).padStart(10);
    lines.push(`${x}${y}${z} ${element.padEnd(3)} 0  0  0  0  0  0  0  0  0  0  0  0`);
  }
  for (const [a, b] of molBonds) {
    lines.push(`${String(a).padStart(3)}${String(b).padStart(3)}  1  0  0  0  0`);
  }
  lines.push('M  END');
  return { data: lines.join('\n'), atoms, bonds: molBonds.map(([a, b]) => {
    const entryA = atoms[a - 1]?.atom;
    const entryB = atoms[b - 1]?.atom;
    return [entryA?.serial ?? a, entryB?.serial ?? b] as [number, number];
  }) };
}

function baseStyleSpec(styleMode: ViewerStyle) {
  if (styleMode === 'sphere-stick') {
    return { sphere: { scale: 0.15 }, stick: { radius: 0.25 } };
  }
  if (styleMode === 'stick') return { stick: { radius: 0.18 } };
  return { line: { linewidth: 2 } };
}

function hiddenStyleSpec(styleMode: ViewerStyle) {
  if (styleMode === 'sphere-stick') return { sphere: { hidden: true }, stick: { hidden: true } };
  if (styleMode === 'stick') return { stick: { hidden: true } };
  return { line: { hidden: true } };
}

function highlightStyleSpec(styleMode: ViewerStyle, color: string, scale = 0.27) {
  if (styleMode === 'sphere-stick') {
    return {
      sphere: { scale, color },
      stick: { radius: Math.max(0.25, scale * 0.85), color },
    };
  }
  if (styleMode === 'stick') return { stick: { radius: Math.max(0.2, scale * 0.85), color } };
  return { line: { linewidth: 4, color } };
}

function clearManagedLabels(viewer: any, labelsRef: { current: any[] }) {
  for (const label of labelsRef.current) {
    try {
      viewer.removeLabel?.(label);
    } catch {
      /* ignore stale label handles */
    }
  }
  labelsRef.current = [];
}

function previewAtomProperties(fragment: PreviewFragment, atom: PreviewAtom) {
  return {
    previewSerial: atom.serial,
    label: atom.label,
    hydrogen: atom.is_hydrogen,
    fragmentIndex: fragment.fragment_index,
  };
}

export function StructureViewer({
  cif,
  loading = false,
  error,
  showCell = true,
  styleMode = 'sphere-stick',
  height = 420,
  theme = 'light',
  resetSignal = 0,
  viewKey,
  restraintVisuals,
  ringBondHighlights,
  selectedRingBondKey,
  onRingBondSelect,
  ariaLabel = 'Interactive 3D structure viewer',
  emptyMessage = 'Select a completed iteration to view its structure.',
  preview = null,
  pickMode = false,
  pickedSerials,
  onAtomPick,
  showLabels = false,
  hoveredSerial,
  ignoreHydrogens,
  hideHydrogens,
  onHideHydrogensChange,
}: {
  cif: string | null;
  loading?: boolean;
  error?: string | null;
  showCell?: boolean;
  styleMode?: ViewerStyle;
  height?: number;
  theme?: 'light' | 'dark';
  resetSignal?: number;
  viewKey?: string;
  restraintVisuals?: RestraintVisual[];
  ringBondHighlights?: Array<{ key: string; serials: [number, number] }>;
  selectedRingBondKey?: string | null;
  onRingBondSelect?: (key: string) => void;
  ariaLabel?: string;
  emptyMessage?: string;
  preview?: StructurePreview | null;
  pickMode?: boolean;
  pickedSerials?: number[];
  onAtomPick?: (atom: PreviewAtom, fragment: PreviewFragment) => void;
  showLabels?: boolean;
  hoveredSerial?: number | null;
  /** True when H removal is active for the run; hydrogens are always hidden. */
  ignoreHydrogens?: boolean;
  /** Optional controlled display state for H when hydrogens are included. */
  hideHydrogens?: boolean;
  onHideHydrogensChange?: (hidden: boolean) => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<any>(null);
  const modelRef = useRef<any>(null);
  const managedLabelsRef = useRef<any[]>([]);
  const savedViewRef = useRef<any>(viewKey ? savedCameraViews.get(viewKey) ?? null : null);
  const hasLoadedRef = useRef(false);
  const resetRequestedRef = useRef(false);
  const lastModelSignatureRef = useRef('');
  const themeRef = useRef(theme);
  const onAtomPickRef = useRef(onAtomPick);
  const onRingBondSelectRef = useRef(onRingBondSelect);
  themeRef.current = theme;
  onAtomPickRef.current = onAtomPick;
  onRingBondSelectRef.current = onRingBondSelect;

  const storeCameraView = () => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    try {
      const view = viewer.getView?.();
      if (Array.isArray(view) && view.length) {
        const copy = [...view];
        savedViewRef.current = copy;
        if (viewKey) savedCameraViews.set(viewKey, copy);
      }
    } catch {
      /* ignore camera capture failures */
    }
  };

  const clearStoredCameraView = () => {
    savedViewRef.current = null;
    if (viewKey) savedCameraViews.delete(viewKey);
  };

  const resetCameraView = () => {
    const viewer = viewerRef.current;
    if (!viewer || !modelRef.current) return;
    try {
      clearStoredCameraView();
      viewer.zoomTo?.();
      storeCameraView();
      viewer.render?.();
    } catch {
      /* ignore camera reset failures */
    }
  };

  const [engineReady, setEngineReady] = useState<'loading' | 'ready' | 'unavailable'>('loading');
  const [viewerReady, setViewerReady] = useState(false);
  const [modelVersion, setModelVersion] = useState(0);
  const [renderError, setRenderError] = useState<string | null>(null);
  const [internalHovered, setInternalHovered] = useState<number | null>(null);
  const [internalHideHydrogens, setInternalHideHydrogens] = useState(false);

  // Key preview model construction off content so validation responses that only
  // change draft settings do not rebuild models or reset labels unnecessarily.
  const hydrogensRemoved =
    ignoreHydrogens !== undefined ? ignoreHydrogens : Boolean(preview?.ignore_h);
  const hydrogensHidden =
    hydrogensRemoved || (hideHydrogens !== undefined ? hideHydrogens : internalHideHydrogens);
  const previewSignature = useMemo(() => (preview ? JSON.stringify(preview) : ''), [preview]);
  const previewHasHydrogens = useMemo(
    () =>
      Boolean(
        preview?.fragments.some((fragment) =>
          fragment.atoms.some((atom) => atom.is_hydrogen),
        ),
      ),
    [previewSignature],
  );
  const cifHasHydrogens = useMemo(() => cifContainsHydrogens(cif), [cif]);
  const visibleCif = useMemo(
    () => (hydrogensHidden ? filterCifHydrogens(cif) : cif),
    [cif, hydrogensHidden],
  );
  const previewModel = useMemo(
    () => (preview ? buildPreviewModel(preview, hydrogensHidden) : null),
    [previewSignature, hydrogensHidden],
  );
  const modelSignature = previewModel
    ? `preview:${previewSignature}:${hydrogensHidden ? 'noh' : 'all'}`
    : visibleCif
      ? `cif:${pickMode ? 'pick' : 'assembly'}:${visibleCif}`
      : '';
  const hasContent = modelSignature.length > 0;
  const hasHydrogens = preview ? previewHasHydrogens : cifHasHydrogens;
  const showHydrogenToggle = hasContent && hasHydrogens && !hydrogensRemoved;
  const toggleHydrogens = () => {
    const nextHidden = !hydrogensHidden;
    setInternalHideHydrogens(nextHidden);
    onHideHydrogensChange?.(nextHidden);
  };

  useEffect(() => {
    let cancelled = false;
    load3Dmol().then((ok) => {
      if (!cancelled) setEngineReady(ok ? 'ready' : 'unavailable');
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Create WebGL viewer once; all later updates mutate this instance in place.
  useEffect(() => {
    if (engineReady !== 'ready' || !containerRef.current || viewerRef.current) return;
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
      const viewer = window.$3Dmol!.createViewer(containerRef.current, {
        backgroundColor: themeRef.current === 'dark' ? DARK_BACKGROUND : LIGHT_BACKGROUND,
        antialias: true,
      });
      viewerRef.current = viewer;
      setViewerReady(true);
    } catch {
      setRenderError(
        'The 3D structure could not be rendered in this browser. Use the structure summary and CIF download instead.',
      );
    }
  }, [engineReady]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewerReady || !viewer) return;
    if (!modelSignature) {
      if (!modelRef.current && lastModelSignatureRef.current === '') return;
      if (modelRef.current) storeCameraView();
      clearManagedLabels(viewer, managedLabelsRef);
      const previousModel = modelRef.current;
      if (previousModel && typeof viewer.removeUnitCell === 'function') {
        try {
          viewer.removeUnitCell(previousModel);
        } catch {
          /* ignore */
        }
      }
      try {
        viewer.removeAllModels?.();
      } catch {
        /* ignore */
      }
      modelRef.current = null;
      lastModelSignatureRef.current = '';
      setModelVersion((version) => version + 1);
      try {
        viewer.render?.();
      } catch {
        /* ignore */
      }
      return;
    }
    if (lastModelSignatureRef.current === modelSignature && modelRef.current) return;

    if (modelRef.current) storeCameraView();
    clearManagedLabels(viewer, managedLabelsRef);
    const previousModel = modelRef.current;
    if (previousModel && typeof viewer.removeUnitCell === 'function') {
      try {
        viewer.removeUnitCell(previousModel);
      } catch {
        /* ignore */
      }
    }
    try {
      viewer.removeAllModels?.();
    } catch {
      /* ignore */
    }
    modelRef.current = null;
    setRenderError(null);

    const usePreview = Boolean(previewModel);
    const modelData = usePreview ? previewModel!.data : visibleCif;
    try {
      if (!modelData) return;
      const options = usePreview
        ? { assignBonds: false }
        : pickMode
          ? { doAssembly: false, duplicateAssemblyAtoms: false, normalizeAssembly: false }
          : { doAssembly: true, normalizeAssembly: true, duplicateAssemblyAtoms: true };
      const model = viewer.addModel(modelData, usePreview ? 'sdf' : 'cif', options);
      if (usePreview && previewModel) {
        const modelAtoms: any[] =
          typeof model.selectedAtoms === 'function' ? model.selectedAtoms({}) : [];
        const bySerial = new Map<number, any>();
        previewModel.atoms.forEach((entry, index) => {
          const target = modelAtoms[index];
          if (!target) return;
          target.index = index;
          target.serial = entry.atom.serial;
          target.atom = entry.atom.label;
          target.elem = entry.atom.element;
          target.properties = {
            ...(target.properties ?? {}),
            ...previewAtomProperties(entry.fragment, entry.atom),
          };
          target.bonds = [];
          target.bondOrder = [];
          bySerial.set(entry.atom.serial, target);
        });
        for (const [serialA, serialB] of previewModel.bonds) {
          const atomA = bySerial.get(serialA);
          const atomB = bySerial.get(serialB);
          if (!atomA || !atomB) continue;
          if (typeof atomA.index !== 'number' || typeof atomB.index !== 'number') continue;
          if (!atomA.bonds.includes(atomB.index)) {
            atomA.bonds.push(atomB.index);
            atomA.bondOrder.push(1);
          }
          if (!atomB.bonds.includes(atomA.index)) {
            atomB.bonds.push(atomA.index);
            atomB.bondOrder.push(1);
          }
        }
      }
      modelRef.current = model;
      const shouldZoom =
        resetRequestedRef.current || (!hasLoadedRef.current && !savedViewRef.current);
      resetRequestedRef.current = false;
      if (shouldZoom) {
        viewer.zoomTo?.();
      } else if (savedViewRef.current && typeof viewer.setView === 'function') {
        viewer.setView(savedViewRef.current);
      }
      hasLoadedRef.current = true;
      storeCameraView();
      lastModelSignatureRef.current = modelSignature;
      try {
        viewer.render?.();
      } catch {
        /* ignore */
      }
    } catch {
      modelRef.current = null;
      lastModelSignatureRef.current = '';
      setRenderError(
        'The 3D structure could not be rendered in this browser. Use the structure summary and CIF download instead.',
      );
    }
    setModelVersion((version) => version + 1);
  }, [viewerReady, modelSignature, previewModel, visibleCif, pickMode]);

  // Explicit double-click reset keeps the viewer camera-reset gesture reliable
  // even when 3Dmol's own canvas handlers consume the event.
  useEffect(() => {
    if (engineReady !== 'ready' || !containerRef.current) return;
    const container = containerRef.current;
    const handleDoubleClick = (event: MouseEvent) => {
      event.preventDefault();
      resetCameraView();
    };
    container.addEventListener('dblclick', handleDoubleClick, true);
    return () => container.removeEventListener('dblclick', handleDoubleClick, true);
  }, [engineReady, viewKey]);

  // Apply style, highlight, labels and pick callbacks without touching the camera.
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewerReady || !viewer || !modelRef.current) return;
    try {
      viewer.setStyle({}, baseStyleSpec(styleMode));
      if (hydrogensHidden) {
        viewer.setStyle(
          previewModel ? { properties: { hydrogen: true } } : { elem: 'H' },
          hiddenStyleSpec(styleMode),
        );
      }
      const entryBySerial = new Map<number, PreviewModelAtom>();
      if (previewModel) {
        for (const entry of previewModel.atoms) entryBySerial.set(entry.atom.serial, entry);
      }
      const pickedList = pickedSerials ?? [];
      pickedList.forEach((serial, index) => {
        const entry = entryBySerial.get(serial);
        if (!entry || (hydrogensHidden && entry.atom.is_hydrogen)) return;
        viewer.setStyle(
          { serial },
          highlightStyleSpec(styleMode, PICK_COLORS[index % PICK_COLORS.length]),
        );
      });
      const effectiveHover = hoveredSerial !== undefined ? hoveredSerial : internalHovered;
      if (effectiveHover != null) {
        const entry = entryBySerial.get(effectiveHover);
        if (entry && !(hydrogensHidden && entry.atom.is_hydrogen)) {
          viewer.setStyle({ serial: effectiveHover }, highlightStyleSpec(styleMode, '#facc15', 0.24));
        }
      }

      clearManagedLabels(viewer, managedLabelsRef);
      const dark = theme === 'dark';
      const showAllAtomLabels =
        Boolean(previewModel) &&
        showLabels &&
        previewModel!.atoms.length <= MAX_ALL_ATOM_LABELS;
      if (previewModel && showAllAtomLabels) {
        for (const entry of previewModel.atoms) {
          if (hydrogensHidden && entry.atom.is_hydrogen) continue;
          if (pickedList.includes(entry.atom.serial)) continue;
          const label = viewer.addLabel?.(entry.atom.label, {
            position: previewAtomPosition(entry),
            fontSize: 11,
            fontColor: dark ? '#f8fafc' : '#0f172a',
            backgroundOpacity: 0,
            borderThickness: 0,
            inFront: true,
          });
          if (label) managedLabelsRef.current.push(label);
        }
      }
      if (previewModel && pickedList.length) {
        pickedList.forEach((serial, index) => {
          const entry = entryBySerial.get(serial);
          if (!entry || (hydrogensHidden && entry.atom.is_hydrogen)) return;
          const label = viewer.addLabel?.(`${index + 1} · ${entry.atom.label}`, {
            position: previewAtomPosition(entry),
            fontSize: 12,
            fontColor: '#ffffff',
            backgroundColor: PICK_COLORS[index % PICK_COLORS.length],
            backgroundOpacity: 0.95,
            borderThickness: 0,
            inFront: true,
          });
          if (label) managedLabelsRef.current.push(label);
        });
      }
      if (previewModel && effectiveHover != null) {
        const entry = entryBySerial.get(effectiveHover);
        if (
          entry &&
          !(hydrogensHidden && entry.atom.is_hydrogen) &&
          !showAllAtomLabels &&
          !pickedList.includes(effectiveHover)
        ) {
          const label = viewer.addLabel?.(`${entry.atom.label} (${entry.atom.element})`, {
            position: previewAtomPosition(entry),
            fontSize: 11,
            fontColor: dark ? '#f8fafc' : '#0f172a',
            backgroundOpacity: 0,
            borderThickness: 0,
            inFront: true,
          });
          if (label) managedLabelsRef.current.push(label);
        }
      }

      try {
        viewer.removeAllShapes?.();
      } catch {
        /* ignore stale shape cleanup failures */
      }
      if (previewModel && ringBondHighlights?.length) {
        for (const ringBond of ringBondHighlights) {
          const startEntry = entryBySerial.get(ringBond.serials[0]);
          const endEntry = entryBySerial.get(ringBond.serials[1]);
          if (!startEntry || !endEntry) continue;
          const selected = ringBond.key === selectedRingBondKey;
          const color = selected ? '#dc2626' : '#f59e0b';
          const start = previewAtomPosition(startEntry);
          const end = previewAtomPosition(endEntry);
          const radius = selected ? 0.46 : 0.36;
          if (typeof viewer.addCylinder === 'function') {
            viewer.addCylinder({
              start,
              end,
              radius,
              color,
              opacity: 0.95,
              dashed: false,
            });
          } else {
            viewer.addLine?.({
              start,
              end,
              color,
              dashed: false,
              linewidth: selected ? 6 : 4,
              opacity: 0.95,
            });
          }
          const label = viewer.addLabel?.(
            `${startEntry.atom.label}–${endEntry.atom.label}`,
            {
              position: {
                x: (start.x + end.x) / 2,
                y: (start.y + end.y) / 2,
                z: (start.z + end.z) / 2,
              },
              fontSize: 13,
              fontColor: '#ffffff',
              backgroundColor: color,
              backgroundOpacity: 0.96,
              borderThickness: 0,
              inFront: true,
            },
          );
          if (label) managedLabelsRef.current.push(label);
        }
      }
      if (previewModel && restraintVisuals?.length) {
        const colors: Record<RestraintVisual['type'], string> = {
          distance: '#f97316',
          angle: '#0f9f6e',
          torsion: '#8b5cf6',
        };
        for (const visual of restraintVisuals) {
          const entries = visual.serials.map((serial) => entryBySerial.get(serial));
          if (entries.some((entry) => !entry)) continue;
          const points = entries.map((entry) => previewAtomPosition(entry!));
          const segments: Array<[number, number]> =
            visual.type === 'distance'
              ? [[0, 1]]
              : visual.type === 'angle'
                ? [[0, 1], [2, 3]]
                : [[0, 1], [1, 2], [2, 3]];
          for (const [fromIndex, toIndex] of segments) {
            const start = points[fromIndex];
            const end = points[toIndex];
            if (!start || !end) continue;
            viewer.addLine?.({
              start,
              end,
              color: colors[visual.type],
              dashed: true,
              dashLength: 0.25,
              gapLength: 0.15,
              linewidth: 2,
              opacity: 0.9,
            });
          }
        }
      }
      viewer.render?.();
    } catch {
      setRenderError(
        'The 3D structure could not be rendered in this browser. Use the structure summary and CIF download instead.',
      );
    }
  }, [
    viewerReady,
    modelVersion,
    styleMode,
    hydrogensHidden,
    previewModel,
    pickedSerials,
    hoveredSerial,
    showLabels,
    theme,
    internalHovered,
    restraintVisuals,
    ringBondHighlights,
    selectedRingBondKey,
  ]);

  // Register clickable/hoverable atoms for picking without re-running style updates on hover.
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewerReady || !viewer || !modelRef.current) return;
    try {
      viewer.setClickable?.({}, false, () => {});
      viewer.setHoverable?.(
        {},
        false,
        () => {},
        () => {},
      );
      if (pickMode && previewModel) {
        const pickable = previewModel.atoms.filter(
          (entry) => !(hydrogensRemoved && entry.atom.is_hydrogen),
        );
        const serials = pickable.map((entry) => entry.atom.serial);
        const lookup = new Map(pickable.map((entry) => [entry.atom.serial, entry]));
        if (serials.length > 0) {
          viewer.setClickable?.({ serial: serials }, true, (atomObj: any) => {
            const serial = Number(
              atomObj?.properties?.previewSerial ?? atomObj?.serial,
            );
            if (ringBondHighlights?.length && onRingBondSelectRef.current) {
              const ringBond = ringBondHighlights.find((candidate) =>
                candidate.serials.includes(serial),
              );
              if (ringBond) {
                onRingBondSelectRef.current(ringBond.key);
                return;
              }
            }
            const entry = lookup.get(serial);
            if (entry) onAtomPickRef.current?.(entry.atom, entry.fragment);
          });
          viewer.setHoverable?.(
            { serial: serials },
            true,
            (atomObj: any) => {
              const serial = Number(
                atomObj?.properties?.previewSerial ?? atomObj?.serial,
              );
              setInternalHovered(Number.isFinite(serial) ? serial : null);
            },
            () => setInternalHovered(null),
          );
        }
      }
    } catch {
      /* ignore interaction setup failures */
    }
  }, [
    viewerReady,
    modelVersion,
    pickMode,
    hydrogensRemoved,
    previewModel,
    ringBondHighlights,
  ]);

  // Unit cell display toggles independently of the camera.
  useEffect(() => {
    const viewer = viewerRef.current;
    const model = modelRef.current;
    if (!viewerReady || !viewer || !model) return;
    try {
      if (typeof viewer.removeUnitCell === 'function') viewer.removeUnitCell(model);
      if (showCell && !previewModel && typeof viewer.addUnitCell === 'function') {
        viewer.addUnitCell(model);
      }
      viewer.render?.();
    } catch {
      /* ignore */
    }
  }, [viewerReady, modelVersion, showCell, previewModel]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewerReady || !viewer) return;
    try {
      viewer.setBackgroundColor?.(theme === 'dark' ? DARK_BACKGROUND : LIGHT_BACKGROUND);
      viewer.render?.();
    } catch {
      /* ignore */
    }
  }, [theme, viewerReady]);

  useEffect(() => {
    if (resetSignal <= 0) return;
    const viewer = viewerRef.current;
    if (!viewerReady || !viewer || !modelRef.current) {
      resetRequestedRef.current = true;
      return;
    }
    resetCameraView();
  }, [resetSignal, viewerReady, viewKey]);

  useEffect(
    () => () => {
      const viewer = viewerRef.current;
      if (viewer) {
        storeCameraView();
        try {
          viewer.clear();
        } catch {
          /* ignore */
        }
      }
      viewerRef.current = null;
      modelRef.current = null;
      managedLabelsRef.current = [];
    },
    [viewKey],
  );

  return (
    <div className="viewer-with-fallback">
      {showHydrogenToggle && (
        <div className="viewer-toolbar" style={{ justifyContent: 'flex-end' }}>
          <Button
            size="sm"
            variant="secondary"
            aria-pressed={hydrogensHidden}
            onClick={toggleHydrogens}
          >
            {hydrogensHidden ? 'Show hydrogens' : 'Hide hydrogens'}
          </Button>
        </div>
      )}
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
        {!loading && !error && !renderError && !hasContent && engineReady !== 'unavailable' && (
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
          style={{
            height,
            display: engineReady === 'unavailable' || Boolean(renderError) ? 'none' : 'block',
          }}
          role="img"
          aria-label={ariaLabel}
        />
      </div>
      {pickMode && preview && previewModel && (
        <details className="viewer-pick-details">
          <summary>
            Atom list (
            {preview.fragments.reduce(
              (sum, fragment) =>
                sum +
                fragment.atoms.filter((atom) => !(hydrogensRemoved && atom.is_hydrogen)).length,
              0,
            )}{' '}
            atoms)
          </summary>
          <div className="viewer-pick-fallback" role="group" aria-label="Accessible atom list for picking">
            <div className="viewer-pick-fallback-head">
              <strong>Atom list</strong>
              <span>Use Tab and Enter or Space to pick atoms without the 3D canvas.</span>
            </div>
            {preview.fragments.map((fragment) => (
            <div
              key={`${fragment.fragment_index}-${fragment.filename}`}
              className="viewer-pick-group"
            >
              <div className="viewer-pick-group-name mono">{fragment.filename}</div>
              <div className="viewer-pick-atoms">
                {fragment.atoms
                  .filter((atom) => !(hydrogensRemoved && atom.is_hydrogen))
                  .map((atom) => {
                  const disabled = Boolean(hydrogensRemoved && atom.is_hydrogen);
                  const picked = Boolean(pickedSerials?.includes(atom.serial));
                  return (
                    <button
                      key={atom.serial}
                      type="button"
                      className={`viewer-pick-atom ${picked ? 'is-picked' : ''} ${disabled ? 'is-disabled' : ''}`}
                      disabled={disabled}
                      aria-pressed={picked}
                      aria-label={
                        disabled
                          ? 'Hydrogens are removed for this run'
                          : `Pick ${atom.label} (${atom.element})`
                      }
                      title={
                        disabled
                          ? 'Hydrogens are removed for this run'
                          : `Pick ${atom.label} (${atom.element})`
                      }
                      onClick={() => onAtomPick?.(atom, fragment)}
                      onMouseEnter={() => setInternalHovered(atom.serial)}
                      onMouseLeave={() =>
                        setInternalHovered((current) => (current === atom.serial ? null : current))
                      }
                      onFocus={() => setInternalHovered(atom.serial)}
                      onBlur={() =>
                        setInternalHovered((current) => (current === atom.serial ? null : current))
                      }
                    >
                      <span className="mono">{atom.label}</span>
                      <span className="viewer-pick-atom-el">{atom.element}</span>
                    </button>
                  );
                })}
                </div>
              </div>
            ))}
          </div>
        </details>
      )}
    </div>
  );
}
