/**
 * GALLOP horse-head brand mark. Renders the light or dark SVG according to
 * the active document theme (`data-theme` on <html>).
 */
export function BrandHorse({
  height = 36,
  className = '',
}: {
  height?: number;
  className?: string;
}) {
  return (
    <span className={`brand-horse ${className}`.trim()} style={{ height }} aria-hidden="true">
      <img className="brand-horse-img brand-horse-light" src="/brand/gallop-horse-light.svg" alt="" />
      <img className="brand-horse-img brand-horse-dark" src="/brand/gallop-horse-dark.svg" alt="" />
    </span>
  );
}
