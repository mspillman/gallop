/**
 * GALLOP horse-head brand mark (bitmap placeholder until theme-specific assets
 * are prepared).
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
      <img className="brand-horse-img" src="/brand/gallop-horse.png" alt="" />
    </span>
  );
}
