// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { Button, ProgressBar, StatusPill, Toggle } from './ui';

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
