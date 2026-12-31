// @vitest-environment node
// @ts-expect-error node builtin types are not part of the browser tsconfig
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const styles = readFileSync(new URL('./styles.css', import.meta.url), 'utf8');

describe('responsive layout invariants', () => {
  it('keeps the readiness rail below the form on narrow screens and scrolls when sticky', () => {
    expect(styles).not.toMatch(/\.readiness-rail\s*\{[^}]*order:\s*-1/);
    const mediaStart = styles.indexOf('@media (max-width: 1220px)');
    expect(mediaStart).toBeGreaterThanOrEqual(0);
    const narrowBlock = styles.slice(mediaStart, styles.indexOf('@media (max-width: 1024px)', mediaStart));
    const narrowRule = narrowBlock.match(/\.readiness-rail\s*\{([^}]*)\}/);
    expect(narrowRule?.[1]).toContain('order: 0');
    const railRule = styles.match(/\.readiness-rail\s*\{([^}]*)\}/);
    expect(railRule?.[1]).toContain('max-height');
    expect(railRule?.[1]).toContain('overflow-y: auto');
  });
});
