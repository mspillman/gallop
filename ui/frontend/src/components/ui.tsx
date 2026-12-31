import {
  useEffect,
  useId,
  useRef,
  useState,
  type ButtonHTMLAttributes,
  type InputHTMLAttributes,
  type ReactNode,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from 'react';
import { createPortal } from 'react-dom';
import { Icon, type IconName } from './Icon';
import { STATUS_META, clamp, classNames } from '../utils';
import type { IssueSeverity, RunStatus } from '../types';

export function Spinner({ size = 16, label }: { size?: number; label?: string }) {
  return (
    <span className="spinner-wrap" role={label ? 'status' : undefined} aria-label={label}>
      <span className="spinner" style={{ width: size, height: size }} aria-hidden="true" />
      {label && <span className="sr-only">{label}</span>}
    </span>
  );
}

type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'danger-ghost';

export function Button({
  variant = 'secondary',
  size = 'md',
  icon,
  iconAfter,
  loading = false,
  full = false,
  children,
  className,
  disabled,
  type = 'button',
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant;
  size?: 'sm' | 'md' | 'lg';
  icon?: IconName;
  iconAfter?: IconName;
  loading?: boolean;
  full?: boolean;
}) {
  return (
    <button
      type={type}
      className={classNames('btn', `btn-${variant}`, `btn-${size}`, full && 'btn-full', className)}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      {...rest}
    >
      {loading ? <Spinner size={14} /> : icon ? <Icon name={icon} size={16} /> : null}
      {children != null && <span>{children}</span>}
      {iconAfter && !loading && <Icon name={iconAfter} size={16} />}
    </button>
  );
}

export function IconButton({
  icon,
  label,
  variant = 'ghost',
  size = 'md',
  className,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  icon: IconName;
  label: string;
  variant?: ButtonVariant;
  size?: 'sm' | 'md';
}) {
  return (
    <button
      type="button"
      className={classNames('icon-btn', `icon-btn-${variant}`, `icon-btn-${size}`, className)}
      aria-label={label}
      title={label}
      {...rest}
    >
      <Icon name={icon} size={size === 'sm' ? 15 : 17} />
    </button>
  );
}

export function Card({
  title,
  subtitle,
  actions,
  children,
  className,
  id,
  as: Tag = 'section',
  ariaLabel,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  id?: string;
  as?: 'section' | 'div' | 'article';
  ariaLabel?: string;
}) {
  return (
    <Tag className={classNames('card', className)} id={id} aria-label={ariaLabel}>
      {(title || actions || subtitle) && (
        <header className="card-head">
          <div className="card-head-text">
            {title && <h2 className="card-title">{title}</h2>}
            {subtitle && <p className="card-subtitle">{subtitle}</p>}
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      <div className="card-body">{children}</div>
    </Tag>
  );
}

export function Badge({
  children,
  tone = 'neutral',
  icon,
  className,
  title,
}: {
  children: ReactNode;
  tone?: 'neutral' | 'primary' | 'success' | 'warning' | 'danger' | 'teal' | 'violet';
  icon?: IconName;
  className?: string;
  title?: string;
}) {
  return (
    <span className={classNames('badge', `badge-${tone}`, className)} title={title}>
      {icon && <Icon name={icon} size={12} strokeWidth={2} />}
      {children}
    </span>
  );
}

const STATUS_ICON: Record<RunStatus, IconName> = {
  queued: 'queue',
  preparing: 'settings',
  learning_rate: 'sparkle',
  running: 'play',
  finalising: 'settings',
  completed: 'check-circle',
  failed: 'error',
  cancelled: 'stop',
  interrupted: 'alert',
};

export function StatusPill({ status, label }: { status: RunStatus; label?: string }) {
  const meta = STATUS_META[status] ?? { label: status, tone: 'neutral' };
  return (
    <span className={classNames('status-pill', `tone-${meta.tone}`)}>
      <Icon name={STATUS_ICON[status] ?? 'info'} size={13} strokeWidth={2} />
      <span>{label ?? meta.label}</span>
    </span>
  );
}

export function Banner({
  severity = 'info',
  title,
  children,
  action,
  onDismiss,
  className,
}: {
  severity?: 'info' | 'warning' | 'danger' | 'success';
  title?: ReactNode;
  children?: ReactNode;
  action?: ReactNode;
  onDismiss?: () => void;
  className?: string;
}) {
  const icon: IconName =
    severity === 'danger' ? 'error' : severity === 'warning' ? 'alert' : severity === 'success' ? 'check-circle' : 'info';
  return (
    <div className={classNames('banner', `banner-${severity}`, className)} role={severity === 'danger' ? 'alert' : 'status'}>
      <Icon name={icon} size={18} className="banner-icon" />
      <div className="banner-body">
        {title && <div className="banner-title">{title}</div>}
        {children && <div className="banner-text">{children}</div>}
      </div>
      {action && <div className="banner-action">{action}</div>}
      {onDismiss && <IconButton icon="x" label="Dismiss notice" size="sm" onClick={onDismiss} />}
    </div>
  );
}

export function InfoTip({ text, label }: { text: string; label?: string }) {
  return (
    <span className="infotip" title={text} aria-label={label ?? text} tabIndex={0} role="note">
      <Icon name="info" size={13} />
    </span>
  );
}

export function Field({
  label,
  htmlFor,
  hint,
  error,
  changed,
  expert,
  unit,
  help,
  children,
  className,
}: {
  label: ReactNode;
  htmlFor?: string;
  hint?: ReactNode;
  error?: ReactNode;
  changed?: boolean;
  expert?: boolean;
  unit?: string | null;
  help?: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={classNames('field', error ? 'field-invalid' : null, className)}>
      <div className="field-label-row">
        <label className="field-label" htmlFor={htmlFor}>
          {label}
          {unit && <span className="field-unit"> ({unit})</span>}
        </label>
        {expert && <Badge tone="violet">Expert</Badge>}
        {changed && <span className="changed-dot" title="Changed from library default" aria-label="Changed from default" />}
        {help && <InfoTip text={help} />}
      </div>
      {children}
      {error ? (
        <div className="field-error" id={htmlFor ? `${htmlFor}-error` : undefined} role="alert">
          <Icon name="alert" size={12} />
          <span>{error}</span>
        </div>
      ) : (
        hint && <div className="field-hint">{hint}</div>
      )}
    </div>
  );
}

export function TextInput({
  value,
  onChange,
  className,
  ...rest
}: Omit<InputHTMLAttributes<HTMLInputElement>, 'value' | 'onChange'> & {
  value: string;
  onChange: (value: string) => void;
}) {
  return (
    <input
      className={classNames('input', className)}
      value={value}
      onChange={(event) => onChange(event.target.value)}
      {...rest}
    />
  );
}

function numberToText(value: number): string {
  if (!Number.isFinite(value)) return '';
  return String(Number(value.toPrecision(12)));
}

export function NumberInput({
  value,
  onChange,
  min,
  max,
  step,
  meta,
  className,
  id,
  ...rest
}: Omit<InputHTMLAttributes<HTMLInputElement>, 'value' | 'onChange' | 'min' | 'max' | 'step'> & {
  value: number;
  onChange: (value: number) => void;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  meta?: { min?: number | null; max?: number | null } | null;
}) {
  const [text, setText] = useState(numberToText(value));
  const [focused, setFocused] = useState(false);
  useEffect(() => {
    if (!focused) setText(numberToText(value));
  }, [value, focused]);
  const low = min ?? meta?.min ?? undefined;
  const high = max ?? meta?.max ?? undefined;
  return (
    <input
      type="number"
      className={classNames('input', 'num-input', className)}
      id={id}
      value={text}
      inputMode="decimal"
      min={low ?? undefined}
      max={high ?? undefined}
      step={step ?? 'any'}
      onFocus={() => setFocused(true)}
      onChange={(event) => {
        const raw = event.target.value;
        setText(raw);
        if (raw.trim() === '') return;
        const parsed = Number(raw);
        if (Number.isFinite(parsed)) {
          onChange(clamp(parsed, { min: low ?? null, max: high ?? null }));
        }
      }}
      onBlur={() => {
        setFocused(false);
        if (text.trim() === '' || !Number.isFinite(Number(text))) {
          setText(numberToText(value));
          return;
        }
        const next = clamp(Number(text), { min: low ?? null, max: high ?? null });
        setText(numberToText(next));
        if (next !== value) onChange(next);
      }}
      {...rest}
    />
  );
}

export function SelectInput({
  value,
  onChange,
  options,
  className,
  ...rest
}: Omit<SelectHTMLAttributes<HTMLSelectElement>, 'value' | 'onChange'> & {
  value: string;
  onChange: (value: string) => void;
  options: { value: string; label: string }[];
}) {
  return (
    <select
      className={classNames('input', 'select', className)}
      value={value}
      onChange={(event) => onChange(event.target.value)}
      {...rest}
    >
      {options.map((option) => (
        <option key={option.value} value={option.value}>
          {option.label}
        </option>
      ))}
    </select>
  );
}

export function Textarea({
  value,
  onChange,
  className,
  ...rest
}: Omit<TextareaHTMLAttributes<HTMLTextAreaElement>, 'value' | 'onChange'> & {
  value: string;
  onChange: (value: string) => void;
}) {
  return (
    <textarea
      className={classNames('input', 'textarea', className)}
      value={value}
      onChange={(event) => onChange(event.target.value)}
      {...rest}
    />
  );
}

export function Toggle({
  checked,
  onChange,
  label,
  description,
  id,
  disabled,
  help,
  changed,
  error,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: ReactNode;
  description?: ReactNode;
  id?: string;
  disabled?: boolean;
  help?: string;
  changed?: boolean;
  error?: ReactNode;
}) {
  const autoId = useId();
  const fieldId = id ?? autoId;
  return (
    <div className={classNames('toggle-row', disabled && 'is-disabled')}>
      <button
        type="button"
        role="switch"
        id={fieldId}
        aria-checked={checked}
        aria-describedby={description || error ? `${fieldId}-desc` : undefined}
        className={classNames('switch', checked && 'is-on')}
        onClick={() => !disabled && onChange(!checked)}
        disabled={disabled}
      >
        <span className="switch-thumb" />
      </button>
      <div className="toggle-text">
        <label htmlFor={fieldId} className="toggle-label">
          {label}
          {changed && <span className="changed-dot" title="Changed from library default" />}
          {help && <InfoTip text={help} />}
        </label>
        {error ? (
          <div className="field-error" id={`${fieldId}-desc`} role="alert">
            <Icon name="alert" size={12} /> <span>{error}</span>
          </div>
        ) : (
          description && (
            <div className="toggle-desc" id={`${fieldId}-desc`}>
              {description}
            </div>
          )
        )}
      </div>
    </div>
  );
}

export function Segmented<T extends string>({
  value,
  onChange,
  options,
  ariaLabel,
  size = 'md',
}: {
  value: T;
  onChange: (value: T) => void;
  options: { value: T; label: string; icon?: IconName }[];
  ariaLabel: string;
  size?: 'sm' | 'md';
}) {
  return (
    <div className={classNames('segmented', `segmented-${size}`)} role="radiogroup" aria-label={ariaLabel}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          role="radio"
          aria-checked={value === option.value}
          className={classNames('segment', value === option.value && 'is-active')}
          onClick={() => onChange(option.value)}
        >
          {option.icon && <Icon name={option.icon} size={14} />}
          {option.label}
        </button>
      ))}
    </div>
  );
}

export function Tabs({
  tabs,
  value,
  onChange,
  ariaLabel,
  className,
}: {
  tabs: { id: string; label: string; icon?: IconName; count?: number; disabled?: boolean; title?: string }[];
  value: string;
  onChange: (id: string) => void;
  ariaLabel: string;
  className?: string;
}) {
  const listRef = useRef<HTMLDivElement | null>(null);
  const selectTabAt = (index: number) => {
    const enabled = tabs.filter((tab) => !tab.disabled);
    if (enabled.length === 0) return;
    const wrapped = ((index % enabled.length) + enabled.length) % enabled.length;
    const next = enabled[wrapped];
    onChange(next.id);
    window.setTimeout(() => {
      const button = Array.from(listRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]') ?? []).find(
        (item) => item.id === `tab-${next.id}`,
      );
      button?.focus();
    }, 0);
  };
  const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const enabled = tabs.filter((tab) => !tab.disabled);
    const currentIndex = enabled.findIndex((tab) => tab.id === value);
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
      event.preventDefault();
      selectTabAt(currentIndex < 0 ? 0 : currentIndex + 1);
    } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
      event.preventDefault();
      selectTabAt(currentIndex < 0 ? enabled.length - 1 : currentIndex - 1);
    } else if (event.key === 'Home') {
      event.preventDefault();
      selectTabAt(0);
    } else if (event.key === 'End') {
      event.preventDefault();
      selectTabAt(enabled.length - 1);
    }
  };
  return (
    <div
      ref={listRef}
      className={classNames('tabs', className)}
      role="tablist"
      aria-label={ariaLabel}
      onKeyDown={onKeyDown}
    >
      {tabs.map((tab) => {
        const active = value === tab.id;
        return (
          <button
            key={tab.id}
            type="button"
            role="tab"
            id={`tab-${tab.id}`}
            aria-selected={active}
            aria-controls={`panel-${tab.id}`}
            tabIndex={active ? 0 : -1}
            disabled={tab.disabled}
            title={tab.title}
            className={classNames('tab', active && 'is-active')}
            onClick={() => onChange(tab.id)}
          >
            {tab.icon && <Icon name={tab.icon} size={15} />}
            <span>{tab.label}</span>
            {tab.count != null && <span className="tab-count">{tab.count}</span>}
          </button>
        );
      })}
    </div>
  );
}

export function StatTile({
  label,
  value,
  unit,
  sub,
  tone,
  icon,
  help,
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  sub?: ReactNode;
  tone?: 'default' | 'success' | 'warning' | 'danger' | 'primary';
  icon?: IconName;
  help?: string;
}) {
  return (
    <div className={classNames('stat-tile', tone && `stat-${tone}`)}>
      <div className="stat-label">
        {icon && <Icon name={icon} size={14} />}
        <span>{label}</span>
        {help && <InfoTip text={help} />}
      </div>
      <div className="stat-value">
        <span className="tabular">{value}</span>
        {unit && <span className="stat-unit">{unit}</span>}
      </div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

export function ProgressBar({
  value,
  tone = 'primary',
  label,
  indeterminate = false,
  height = 8,
}: {
  value?: number | null;
  tone?: 'primary' | 'success' | 'danger' | 'warning';
  label?: string;
  indeterminate?: boolean;
  height?: number;
}) {
  const pct = value == null ? null : Math.max(0, Math.min(1, value)) * 100;
  return (
    <div
      className={classNames('progress', `progress-${tone}`, indeterminate && 'is-indeterminate')}
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct == null ? undefined : Math.round(pct)}
      style={{ height }}
    >
      <div
        className="progress-fill"
        style={{ width: indeterminate ? '35%' : `${pct ?? 0}%` }}
      />
    </div>
  );
}

export function Skeleton({ width, height = 16, radius = 6, className }: { width?: number | string; height?: number | string; radius?: number; className?: string }) {
  return (
    <span
      className={classNames('skeleton', className)}
      style={{ width: width ?? '100%', height, borderRadius: radius }}
      aria-hidden="true"
    />
  );
}

export function EmptyState({
  icon = 'sparkle',
  title,
  children,
  action,
  compact,
}: {
  icon?: IconName;
  title: string;
  children?: ReactNode;
  action?: ReactNode;
  compact?: boolean;
}) {
  return (
    <div className={classNames('empty-state', compact && 'empty-compact')}>
      <div className="empty-icon">
        <Icon name={icon} size={compact ? 20 : 26} />
      </div>
      <h3 className="empty-title">{title}</h3>
      {children && <div className="empty-text">{children}</div>}
      {action && <div className="empty-action">{action}</div>}
    </div>
  );
}

export function IssueList({
  issues,
  onIssueClick,
  compact,
}: {
  issues: { severity: IssueSeverity; code: string; message: string; path?: string | null; action?: string | null }[];
  onIssueClick?: (issue: any) => void;
  compact?: boolean;
}) {
  if (!issues.length) return null;
  return (
    <ul className={classNames('issue-list', compact && 'issue-list-compact')}>
      {issues.map((issue, index) => (
        <li key={`${issue.code}-${index}`}>
          <button
            type="button"
            className={classNames('issue', `issue-${issue.severity}`, !onIssueClick && 'is-static')}
            onClick={onIssueClick ? () => onIssueClick(issue) : undefined}
            disabled={!onIssueClick}
          >
            <Icon
              name={issue.severity === 'error' ? 'error' : issue.severity === 'warning' ? 'alert' : 'info'}
              size={15}
            />
            <span className="issue-text">
              <span>{issue.message}</span>
              {issue.action && <span className="issue-action">{issue.action}</span>}
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}

function useFocusTrap(
  open: boolean,
  onClose: () => void,
  containerRef: React.RefObject<HTMLDivElement | null>,
) {
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const wasOpenRef = useRef(false);
  if (open && !wasOpenRef.current && typeof document !== 'undefined') {
    previousFocusRef.current = document.activeElement as HTMLElement | null;
  }
  wasOpenRef.current = open;
  useEffect(() => {
    if (!open) return;
    const previouslyFocused = previousFocusRef.current;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const node = containerRef.current;
    const active = document.activeElement as HTMLElement | null;
    if (!node || !active || !node.contains(active) || active === node) {
      const explicit = node?.querySelector<HTMLElement>('[autofocus]');
      const firstField = node?.querySelector<HTMLElement>(
        'input:not([disabled]):not([type="hidden"]), select:not([disabled]), textarea:not([disabled])',
      );
      (explicit ?? firstField ?? node)?.focus();
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.key !== 'Tab') return;
      const container = containerRef.current;
      if (!container) return;
      const focusable = Array.from(
        container.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      ).filter((item) => item.offsetParent !== null);
      if (focusable.length === 0) {
        event.preventDefault();
        container.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      document.body.style.overflow = previousOverflow;
      previouslyFocused?.focus?.();
    };
  }, [open, containerRef]);
}

export function Modal({
  open,
  onClose,
  title,
  children,
  footer,
  size = 'md',
}: {
  open: boolean;
  onClose: () => void;
  title: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
  size?: 'sm' | 'md' | 'lg';
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const titleId = useId();
  useFocusTrap(open, onClose, ref);
  if (!open) return null;
  return createPortal(
    <div className="overlay" role="presentation" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <div
        className={classNames('modal', `modal-${size}`)}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        ref={ref}
        tabIndex={-1}
      >
        <header className="overlay-head">
          <h2 id={titleId}>{title}</h2>
          <IconButton icon="x" label="Close dialog" onClick={onClose} />
        </header>
        <div className="modal-body">{children}</div>
        {footer && <footer className="overlay-foot">{footer}</footer>}
      </div>
    </div>,
    document.body,
  );
}

export function Drawer({
  open,
  onClose,
  title,
  subtitle,
  children,
  footer,
  width = 480,
}: {
  open: boolean;
  onClose: () => void;
  title: ReactNode;
  subtitle?: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
  width?: number;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const titleId = useId();
  useFocusTrap(open, onClose, ref);
  if (!open) return null;
  return createPortal(
    <div className="overlay overlay-drawer" role="presentation" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <aside
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        ref={ref}
        tabIndex={-1}
        style={{ maxWidth: width }}
      >
        <header className="overlay-head">
          <div>
            <h2 id={titleId}>{title}</h2>
            {subtitle && <p className="overlay-subtitle">{subtitle}</p>}
          </div>
          <IconButton icon="x" label="Close panel" onClick={onClose} />
        </header>
        <div className="drawer-body">{children}</div>
        {footer && <footer className="overlay-foot">{footer}</footer>}
      </aside>
    </div>,
    document.body,
  );
}

export function Toasts({
  toasts,
  onDismiss,
}: {
  toasts: { id: number; message: string; tone: string; action?: { label: string; onClick: () => void } }[];
  onDismiss: (id: number) => void;
}) {
  return (
    <div className="toast-stack" aria-live="polite" aria-atomic="false">
      {toasts.map((toast) => (
        <div key={toast.id} className={classNames('toast', `toast-${toast.tone}`)}>
          <Icon
            name={toast.tone === 'success' ? 'check-circle' : toast.tone === 'error' ? 'error' : toast.tone === 'warning' ? 'alert' : 'info'}
            size={17}
          />
          <span className="toast-message">{toast.message}</span>
          {toast.action && (
            <button type="button" className="toast-action" onClick={toast.action.onClick}>
              {toast.action.label}
            </button>
          )}
          <IconButton icon="x" label="Dismiss" size="sm" onClick={() => onDismiss(toast.id)} />
        </div>
      ))}
    </div>
  );
}

export function CopyButton({ text, label = 'Copy', size = 'sm' }: { text: string; label?: string; size?: 'sm' | 'md' }) {
  const [copied, setCopied] = useState(false);
  return (
    <Button
      size={size}
      variant="ghost"
      icon={copied ? 'check' : 'copy'}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
        } catch {
          /* clipboard may be unavailable */
        }
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1600);
      }}
      aria-label={label}
    >
      {copied ? 'Copied' : label}
    </Button>
  );
}
