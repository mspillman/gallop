import { createContext, useContext, useEffect, useMemo, useState, type AnchorHTMLAttributes, type ReactNode } from 'react';

export interface LocationState {
  pathname: string;
  search: string;
}

interface RouterValue {
  location: LocationState;
  navigate: (to: string, options?: { replace?: boolean }) => void;
}

const RouterContext = createContext<RouterValue | null>(null);

function readLocation(): LocationState {
  return { pathname: window.location.pathname || '/', search: window.location.search || '' };
}

export function RouterProvider({ children }: { children: ReactNode }) {
  const [location, setLocation] = useState<LocationState>(readLocation);

  useEffect(() => {
    const onPop = () => setLocation(readLocation());
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const value = useMemo<RouterValue>(
    () => ({
      location,
      navigate: (to: string, options?: { replace?: boolean }) => {
        if (to === `${location.pathname}${location.search}`) return;
        if (options?.replace) {
          window.history.replaceState(null, '', to);
        } else {
          window.history.pushState(null, '', to);
        }
        setLocation(readLocation());
        window.scrollTo({ top: 0, behavior: 'auto' });
      },
    }),
    [location],
  );

  return <RouterContext.Provider value={value}>{children}</RouterContext.Provider>;
}

export function useRouter(): RouterValue {
  const value = useContext(RouterContext);
  if (!value) throw new Error('useRouter must be used inside RouterProvider');
  return value;
}

export function useRoute() {
  const { location, navigate } = useRouter();
  const params = new URLSearchParams(location.search);
  const segments = location.pathname.split('/').filter(Boolean).map(decodeURIComponent);
  return { location, navigate, segments, params };
}

type LinkProps = AnchorHTMLAttributes<HTMLAnchorElement> & { to: string };

export function Link({ to, children, onClick, ...rest }: LinkProps) {
  const { navigate } = useRouter();
  return (
    <a
      href={to}
      {...rest}
      onClick={(event) => {
        onClick?.(event);
        if (
          event.defaultPrevented ||
          event.button !== 0 ||
          event.metaKey ||
          event.ctrlKey ||
          event.shiftKey ||
          event.altKey ||
          rest.target === '_blank'
        ) {
          return;
        }
        event.preventDefault();
        navigate(to);
      }}
    >
      {children}
    </a>
  );
}
