// Subtle motion helpers built on framer-motion's small "m" + domAnimation bundle.
// MotionConfig reducedMotion="user" (set in App) turns these off for people who prefer reduced motion.
import { m } from "framer-motion";
import type { ReactNode } from "react";

/** Fades and lifts its content in once, the first time it scrolls into view. */
export function Reveal({ children, delay = 0, className }: { children: ReactNode; delay?: number; className?: string }) {
  return (
    <m.div
      className={className}
      initial={{ opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.15 }}
      transition={{ duration: 0.5, delay, ease: "easeOut" }}
    >
      {children}
    </m.div>
  );
}

/** A glass card that lifts slightly on hover. */
export function HoverCard({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <m.div className={`card card-hover h-full ${className}`} whileHover={{ y: -4 }} transition={{ duration: 0.2 }}>
      {children}
    </m.div>
  );
}
