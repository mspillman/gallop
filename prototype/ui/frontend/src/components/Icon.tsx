import type { CSSProperties } from 'react';

export type IconName =
  | 'logo'
  | 'home'
  | 'sliders'
  | 'play'
  | 'chart'
  | 'library'
  | 'help'
  | 'sun'
  | 'moon'
  | 'cpu'
  | 'gpu'
  | 'check'
  | 'check-circle'
  | 'alert'
  | 'error'
  | 'info'
  | 'x'
  | 'chevron-down'
  | 'chevron-right'
  | 'chevron-left'
  | 'download'
  | 'trash'
  | 'copy'
  | 'refresh'
  | 'upload'
  | 'file'
  | 'cube'
  | 'arrow-right'
  | 'arrow-left'
  | 'search'
  | 'plus'
  | 'minus'
  | 'clock'
  | 'shield'
  | 'list'
  | 'terminal'
  | 'settings'
  | 'panel'
  | 'external'
  | 'stop'
  | 'queue'
  | 'compare'
  | 'sparkle'
  | 'database'
  | 'eye'
  | 'eye-off'
  | 'maximize'
  | 'book'
  | 'flask';

const PATHS: Record<IconName, string[]> = {
  logo: ['M12 2.5 4 6.8v10.4l8 4.3 8-4.3V6.8L12 2.5Z', 'M12 7.2 8 9.4v5.2l4 2.2 4-2.2V9.4l-4-2.2Z'],
  home: ['M3 10.5 12 3l9 7.5', 'M5.5 9.5V21h13V9.5', 'M9.5 21v-6h5v6'],
  sliders: ['M4 6h10', 'M18 6h2', 'M4 12h2', 'M10 12h10', 'M4 18h7', 'M15 18h5', 'M14 4v4', 'M8 10v4', 'M13 16v4'],
  play: ['M7 4.5v15l12-7.5-12-7.5Z'],
  chart: ['M4 20V4', 'M4 20h16', 'M7 15l4-5 3 3 5-7'],
  library: ['M4 5h6v14H4Z', 'M10 5h5v14h-5Z', 'M15 6l4-1 2 13-3.5 1'],
  help: ['M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Z', 'M9.5 9.2a2.6 2.6 0 1 1 4.1 2.1c-.9.7-1.6 1.2-1.6 2.4', 'M12 17.2h.01'],
  sun: ['M12 17a5 5 0 1 0 0-10 5 5 0 0 0 0 10Z', 'M12 2v2', 'M12 20v2', 'M4.9 4.9l1.4 1.4', 'M17.7 17.7l1.4 1.4', 'M2 12h2', 'M20 12h2', 'M4.9 19.1l1.4-1.4', 'M17.7 6.3l1.4-1.4'],
  moon: ['M20.5 14.2A8.6 8.6 0 0 1 9.8 3.5a8.6 8.6 0 1 0 10.7 10.7Z'],
  cpu: ['M6 6h12v12H6Z', 'M9.5 9.5h5v5h-5Z', 'M9 2v3', 'M15 2v3', 'M9 19v3', 'M15 19v3', 'M2 9h3', 'M2 15h3', 'M19 9h3', 'M19 15h3'],
  gpu: ['M3 7h18v10H3Z', 'M7 10h5v4H7Z', 'M15 10h2', 'M15 14h2', 'M6 17v2', 'M18 17v2', 'M7 4v3', 'M17 4v3'],
  check: ['M4.5 12.5 9.5 17.5 19.5 6.5'],
  'check-circle': ['M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Z', 'M8 12.2l2.7 2.8 5.3-5.8'],
  alert: ['M12 3.5 2.8 20h18.4L12 3.5Z', 'M12 9.5v5', 'M12 17.2h.01'],
  error: ['M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Z', 'M8.5 8.5l7 7', 'M15.5 8.5l-7 7'],
  info: ['M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Z', 'M12 11v6', 'M12 7.5h.01'],
  x: ['M5.5 5.5l13 13', 'M18.5 5.5l-13 13'],
  'chevron-down': ['M6 9.5l6 6 6-6'],
  'chevron-right': ['M9.5 6l6 6-6 6'],
  'chevron-left': ['M14.5 6l-6 6 6 6'],
  download: ['M12 3v12', 'M7.5 10.5 12 15l4.5-4.5', 'M4 20h16'],
  trash: ['M4 7h16', 'M9 7V4.5h6V7', 'M6.5 7l1 13h9l1-13', 'M10 10.5v6', 'M14 10.5v6'],
  copy: ['M8 8h11v12H8Z', 'M5 16H3.5V4H15v1.5'],
  refresh: ['M20 11a8 8 0 0 0-14.5-4.5L4 8', 'M4 4v4h4', 'M4 13a8 8 0 0 0 14.5 4.5L20 16', 'M20 20v-4h-4'],
  upload: ['M12 16V4', 'M7.5 8.5 12 4l4.5 4.5', 'M4 20h16'],
  file: ['M6 3h8l4 4v14H6Z', 'M14 3v4h4', 'M9 12h6', 'M9 16h6'],
  cube: ['M12 2.8 4 7.2v9.6l8 4.4 8-4.4V7.2L12 2.8Z', 'M4 7.2l8 4.4 8-4.4', 'M12 11.6v9.6'],
  'arrow-right': ['M4 12h15', 'M13 6l6 6-6 6'],
  'arrow-left': ['M20 12H5', 'M11 6l-6 6 6 6'],
  search: ['M10.5 17a6.5 6.5 0 1 0 0-13 6.5 6.5 0 0 0 0 13Z', 'M15.5 15.5 20 20'],
  plus: ['M12 5v14', 'M5 12h14'],
  minus: ['M5 12h14'],
  clock: ['M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Z', 'M12 7v5l3.5 2'],
  shield: ['M12 3 4.5 6v6c0 4.4 3.1 7.6 7.5 9 4.4-1.4 7.5-4.6 7.5-9V6L12 3Z', 'M8.8 12l2.2 2.2 4.2-4.5'],
  list: ['M8 6h12', 'M8 12h12', 'M8 18h12', 'M4 6h.01', 'M4 12h.01', 'M4 18h.01'],
  terminal: ['M4 5h16v14H4Z', 'M7.5 9.5l2.5 2.5-2.5 2.5', 'M12.5 15h4'],
  settings: ['M12 15.5a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7Z', 'M19.4 15a1.7 1.7 0 0 0 .3 1.9l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.9-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.9.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.9 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.9l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.9.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.9-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.9V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1Z'],
  panel: ['M4 4h16v16H4Z', 'M9 4v16'],
  external: ['M14 4h6v6', 'M20 4 11 13', 'M9 5H5v14h14v-4'],
  stop: ['M6 6h12v12H6Z'],
  queue: ['M4 6h12', 'M4 12h12', 'M4 18h8', 'M18 15v6', 'M15 18h6'],
  compare: ['M4 6h7v12H4Z', 'M13 6h7v12h-7Z', 'M8 3v18', 'M16 3v18'],
  sparkle: ['M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z', 'M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z'],
  database: ['M12 8c4.4 0 8-1.1 8-2.5S16.4 3 12 3 4 4.1 4 5.5 7.6 8 12 8Z', 'M4 5.5v6c0 1.4 3.6 2.5 8 2.5s8-1.1 8-2.5v-6', 'M4 11.5v6c0 1.4 3.6 2.5 8 2.5s8-1.1 8-2.5v-6'],
  eye: ['M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12Z', 'M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z'],
  'eye-off': ['M4 4l16 16', 'M9.9 5.9A9.8 9.8 0 0 1 12 5.5c6 0 9.5 6.5 9.5 6.5a17 17 0 0 1-2.2 3', 'M6.1 7.8A16 16 0 0 0 2.5 12S6 18.5 12 18.5a9.7 9.7 0 0 0 3.3-.6', 'M9.9 9.9a3 3 0 0 0 4.2 4.2'],
  maximize: ['M9 4H4v5', 'M15 4h5v5', 'M9 20H4v-5', 'M15 20h5v-5'],
  book: ['M4 5c2.5-1 5.5-1 8 0 2.5-1 5.5-1 8 0v14c-2.5-1-5.5-1-8 0-2.5-1-5.5-1-8 0V5Z', 'M12 5v14'],
  flask: ['M9 3h6', 'M10 3v6l-5.2 9a2 2 0 0 0 1.7 3h11a2 2 0 0 0 1.7-3L14 9V3', 'M7.5 15h9'],
};

export function Icon({
  name,
  size = 18,
  className,
  style,
  strokeWidth = 1.8,
  filled = false,
}: {
  name: IconName;
  size?: number;
  className?: string;
  style?: CSSProperties;
  strokeWidth?: number;
  filled?: boolean;
}) {
  return (
    <svg
      className={className}
      style={style}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill={filled ? 'currentColor' : 'none'}
      stroke="currentColor"
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {PATHS[name].map((d, index) => (
        <path key={index} d={d} />
      ))}
    </svg>
  );
}
