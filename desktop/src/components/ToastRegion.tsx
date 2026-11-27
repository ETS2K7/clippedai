import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import type { ToastMessage } from "../types";

interface ToastRegionProps {
  toasts: ToastMessage[];
  onDismiss: (id: string) => void;
  suppress?: boolean;
}

export function ToastRegion({ toasts, onDismiss, suppress = false }: ToastRegionProps) {
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const liveRef = useRef<HTMLDivElement | null>(null);
  const announcedIds = useRef<Set<string>>(new Set());

  // Conditionally load popover polyfill only if native Popover API is unavailable
  useEffect(() => {
    if (typeof HTMLElement !== "undefined" && !Object.hasOwn(HTMLElement.prototype, "popover")) {
      void import("@oddbird/popover-polyfill");
    }
  }, []);

  // Announce newly added toasts via ariaNotify() with live-region fallback
  useEffect(() => {
    if (suppress) return;
    for (const toast of toasts) {
      if (announcedIds.current.has(toast.id)) continue;
      announcedIds.current.add(toast.id);

      const docWithNotify = document as Document & {
        ariaNotify?: (text: string, opts?: { priority?: string }) => void;
      };
      if (typeof docWithNotify.ariaNotify === "function") {
        docWithNotify.ariaNotify(toast.text, { priority: "normal" });
      } else if (liveRef.current) {
        liveRef.current.textContent = "";
        requestAnimationFrame(() => {
          if (liveRef.current) liveRef.current.textContent = toast.text;
        });
      }
    }
  }, [toasts, suppress]);

  // Show/hide top-layer manual popover based on active toast count (and suppress while modal is open)
  useEffect(() => {
    const el = popoverRef.current;
    if (!el) return;
    const shouldShow = toasts.length > 0 && !suppress;
    try {
      const isOpen =
        el.matches(":popover-open") || el.classList.contains(":popover-open");
      if (shouldShow && !isOpen && typeof el.showPopover === "function") {
        el.showPopover();
      } else if (!shouldShow && isOpen && typeof el.hidePopover === "function") {
        el.hidePopover();
      }
    } catch {
      // Ignore if polyfill is still initializing
    }
  }, [toasts.length, suppress]);

  return (
    <>
      <p className="sr-only">Notifications status</p>
      <div ref={liveRef} className="sr-only" aria-live="assertive" />

      <div role="region" aria-label="Notifications" className="toast-region">
        <div
          id="clippedai-toast-stack"
          ref={popoverRef}
          {...({ popover: "manual" } as Record<string, string>)}
          className="toast-popover"
        >
          {toasts.map((toast) => (
            <div
              key={toast.id}
              className={`toast-card${toast.tone === "error" ? " error" : ""}`}
            >
              <span>{toast.text}</span>
              <button
                type="button"
                className="toast-close"
                aria-label="Close notification"
                onClick={() => onDismiss(toast.id)}
              >
                <X size={14} />
              </button>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}
