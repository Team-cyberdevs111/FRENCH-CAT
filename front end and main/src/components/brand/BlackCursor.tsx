import React, { useEffect, useRef, useState } from 'react';

/**
 * Small crisp solid-black desktop pointer cursor (`10px x 10px` dot with delicate
 * high-contrast halo so it stays razor-sharp over both dark and light surfaces).
 * Purely visual (`pointer-events: none`) and automatically suppressed on touch devices.
 */
export const BlackCursor: React.FC = () => {
  const dotRef = useRef<HTMLDivElement>(null);
  const [enabled, setEnabled] = useState(false);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(pointer: fine)');
    if (!mq.matches) return;

    setEnabled(true);
    document.documentElement.classList.add('fc-cursor-active');

    let hoverInteractive = false;
    let pressing = false;

    const updateTransform = (x: number, y: number) => {
      const el = dotRef.current;
      if (!el) return;
      const scale = pressing ? 0.78 : hoverInteractive ? 1.35 : 1;
      el.style.transform = `translate3d(${x}px, ${y}px, 0) translate(-50%, -50%) scale(${scale})`;
    };

    const onMove = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null;
      hoverInteractive = Boolean(
        target?.closest('a, button, input, textarea, select, [role="button"], [role="slider"], [role="radio"], label')
      );
      setVisible(true);
      updateTransform(e.clientX, e.clientY);
    };

    const onDown = (e: MouseEvent) => {
      pressing = true;
      updateTransform(e.clientX, e.clientY);
    };

    const onUp = (e: MouseEvent) => {
      pressing = false;
      updateTransform(e.clientX, e.clientY);
    };

    const onLeave = () => setVisible(false);

    window.addEventListener('mousemove', onMove, { passive: true });
    window.addEventListener('mousedown', onDown, { passive: true });
    window.addEventListener('mouseup', onUp, { passive: true });
    document.addEventListener('mouseleave', onLeave);

    return () => {
      document.documentElement.classList.remove('fc-cursor-active');
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('mouseup', onUp);
      document.removeEventListener('mouseleave', onLeave);
    };
  }, []);

  if (!enabled) return null;

  return (
    <div
      ref={dotRef}
      aria-hidden="true"
      className="fc-cursor-dot pointer-events-none fixed top-0 left-0 z-[9999] h-2.5 w-2.5 rounded-full bg-black transition-[opacity,transform] duration-75 ease-out"
      style={{
        opacity: visible ? 1 : 0,
        boxShadow: '0 0 0 1.5px rgba(255, 255, 255, 0.78), 0 2px 6px rgba(0, 0, 0, 0.45)',
      }}
    />
  );
};
