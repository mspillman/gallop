// @vitest-environment jsdom
import { useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { Button, Modal, ProgressBar, StatusPill, Tabs, Toggle } from './ui';

afterEach(() => cleanup());

describe('design-system components', () => {
  it('renders status pills with text, not colour alone', () => {
    render(<StatusPill status="completed" />);
    expect(screen.getByText('Completed')).toBeTruthy();
  });

  it('renders a button with accessible loading state and click handler', () => {
    const onClick = vi.fn();
    render(
      <Button variant="primary" onClick={onClick} loading={false}>
        Launch run
      </Button>,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Launch run' }));
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it('toggles a switch and exposes aria-checked', () => {
    const onChange = vi.fn();
    render(<Toggle checked={false} onChange={onChange} label="Hide hydrogens" />);
    const control = screen.getByRole('switch', { name: /Hide hydrogens/ });
    expect(control.getAttribute('aria-checked')).toBe('false');
    fireEvent.click(control);
    expect(onChange).toHaveBeenCalledWith(true);
  });

  it('exposes progress values to assistive technology', () => {
    render(<ProgressBar value={0.47} label="Overall run progress" />);
    const bar = screen.getByRole('progressbar', { name: 'Overall run progress' });
    expect(bar.getAttribute('aria-valuenow')).toBe('47');
  });
});

function ModalHarness() {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState('');
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>
        Open dialog
      </button>
      <Modal open={open} onClose={() => setOpen(false)} title="New workspace">
        <input
          aria-label="Workspace name"
          autoFocus
          value={name}
          onChange={(event) => setName(event.target.value)}
        />
      </Modal>
    </>
  );
}

function TabsHarness() {
  const [value, setValue] = useState('a');
  return (
    <Tabs
      ariaLabel="Sections"
      value={value}
      onChange={setValue}
      tabs={[
        { id: 'a', label: 'Alpha' },
        { id: 'b', label: 'Beta' },
        { id: 'c', label: 'Gamma' },
      ]}
    />
  );
}

describe('modal focus trap and tabs keyboard navigation', () => {
  it('keeps focus in an autofocused field across parent re-renders and restores focus on close', async () => {
    render(<ModalHarness />);
    const opener = screen.getByRole('button', { name: 'Open dialog' });
    opener.focus();
    fireEvent.click(opener);

    const input = screen.getByLabelText('Workspace name');
    expect(document.activeElement).toBe(input);
    fireEvent.change(input, { target: { value: 'Test' } });
    expect((input as HTMLInputElement).value).toBe('Test');
    expect(document.activeElement).toBe(input);

    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(opener));
  });

  it('uses roving tabindex and arrow keys for tabs', async () => {
    render(<TabsHarness />);
    const alpha = screen.getByRole('tab', { name: 'Alpha' });
    const beta = screen.getByRole('tab', { name: 'Beta' });
    expect(alpha.tabIndex).toBe(0);
    expect(beta.tabIndex).toBe(-1);

    alpha.focus();
    fireEvent.keyDown(alpha, { key: 'ArrowRight' });
    await waitFor(() => expect(beta.getAttribute('aria-selected')).toBe('true'));
    await waitFor(() => expect(document.activeElement).toBe(beta));
    expect(beta.tabIndex).toBe(0);
    expect(alpha.tabIndex).toBe(-1);

    fireEvent.keyDown(beta, { key: 'End' });
    await waitFor(() => expect(screen.getByRole('tab', { name: 'Gamma' }).getAttribute('aria-selected')).toBe('true'));
    fireEvent.keyDown(document.activeElement as Element, { key: 'Home' });
    await waitFor(() => expect(alpha.getAttribute('aria-selected')).toBe('true'));
  });
});
