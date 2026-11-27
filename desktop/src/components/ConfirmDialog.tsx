import { useEffect, useId, useRef } from "react";
import { X } from "lucide-react";
import { attachClosedByFallback } from "../lib/dialog";

interface ConfirmDialogProps {
  open: boolean;
  title: string;
  description: string;
  confirmLabel: string;
  destructive?: boolean;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

export function ConfirmDialog({
  open,
  title,
  description,
  confirmLabel,
  destructive = false,
  busy = false,
  onConfirm,
  onCancel,
}: ConfirmDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const detachFallback = attachClosedByFallback(dialog);
    const onClose = () => {
      const value = dialog.returnValue;
      dialog.returnValue = "";
      if (value === "confirm") {
        onConfirm();
      } else {
        onCancel();
      }
    };

    dialog.addEventListener("close", onClose);
    return () => {
      detachFallback();
      dialog.removeEventListener("close", onClose);
    };
  }, [onConfirm, onCancel]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close("");
    }
  }, [open]);

  return (
    <dialog
      ref={dialogRef}
      className="native-modal compact"
      aria-labelledby={titleId}
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="modal-header">
        <h2 id={titleId} className="modal-title">
          {title}
        </h2>
        <button
          type="button"
          className="btn btn-ghost btn-icon"
          aria-label="Close dialog"
          onClick={() => dialogRef.current?.close("")}
        >
          <X size={16} />
        </button>
      </div>

      <div className="modal-body">
        <p className="rationale-text">{description}</p>
      </div>

      <form method="dialog" className="modal-footer">
        <button
          type="submit"
          value="cancel"
          autoFocus
          className="btn btn-secondary"
          disabled={busy}
        >
          Cancel
        </button>
        <button
          type="submit"
          value="confirm"
          className={destructive ? "btn btn-danger" : "btn btn-primary"}
          disabled={busy}
        >
          {busy ? "Working..." : confirmLabel}
        </button>
      </form>
    </dialog>
  );
}
