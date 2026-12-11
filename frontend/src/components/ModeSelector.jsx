import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { ChevronDown, Check } from "lucide-react";

const MODE_DETAILS = {
  adaptive: { short: "CASCADe", label: "CASCADe (Confidence-Adaptive)", hint: "Adapts to AI confidence" },
  strict: { short: "Strict", label: "Strict Guardrails", hint: "Never bends rules" },
  fixed_soft: { short: "Fixed Soft", label: "Fixed Soft Guardrails", hint: "Same penalty always" },
  scheduled: { short: "Scheduled", label: "Scheduled Guardrails", hint: "Fixed beat timer" },
  always_relaxed: { short: "Always-Relaxed", label: "Always-Relaxed", hint: "No style rules" },
};

function getLabel(option) {
  return MODE_DETAILS[option.id]?.label || option.label || option.id;
}

export default function ModeSelector({
  modes = [],
  mode,
  onChange,
  compact = false,
  placement = "down",
  contextLabel = "",
}) {
  const [open, setOpen] = useState(false);
  const [menuMaxHeight, setMenuMaxHeight] = useState(360);
  const switcherRef = useRef(null);
  const triggerRef = useRef(null);
  const options = Object.keys(MODE_DETAILS).map((id) => {
    const apiMode = modes.find((item) => item.id === id);
    return { id, label: apiMode?.label || MODE_DETAILS[id].label };
  });
  const active = MODE_DETAILS[mode] || { short: mode || "CASCADe", label: mode || "CASCADe" };

  useLayoutEffect(() => {
    if (!open || !triggerRef.current) return undefined;
    const updateMenuHeight = () => {
      const bounds = triggerRef.current.getBoundingClientRect();
      const availableSpace = placement === "up"
        ? bounds.top - 12
        : window.innerHeight - bounds.bottom - 12;
      setMenuMaxHeight(Math.max(80, Math.min(360, availableSpace)));
    };
    updateMenuHeight();
    window.addEventListener("resize", updateMenuHeight);
    return () => window.removeEventListener("resize", updateMenuHeight);
  }, [open, placement]);

  useEffect(() => {
    if (!open) return undefined;
    const closeOnOutsideClick = (event) => {
      const prompt = document.getElementById("cascade-prompt");
      const promptBounds = prompt?.getBoundingClientRect();
      const clickedPrompt = promptBounds
        && event.clientX >= promptBounds.left
        && event.clientX <= promptBounds.right
        && event.clientY >= promptBounds.top
        && event.clientY <= promptBounds.bottom;
      if (clickedPrompt) {
        setOpen(false);
        if (event.target !== prompt) {
          event.preventDefault();
          window.setTimeout(() => prompt.focus(), 0);
        }
        return;
      }
      if (!switcherRef.current?.contains(event.target)) setOpen(false);
    };
    const closeOnEscape = (event) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", closeOnOutsideClick);
    document.addEventListener("focusin", closeOnOutsideClick);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOnOutsideClick);
      document.removeEventListener("focusin", closeOnOutsideClick);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [open]);

  return (
    <div className={`mode-switcher ${compact ? "mode-switcher-compact" : ""}`} ref={switcherRef}>
      <button
        aria-expanded={open}
        aria-haspopup="listbox"
        title={contextLabel
          ? `Use ${active.label} for the next generated passage only. The selector resets to CASCADe after generation.`
          : `Current guardrail mode: ${active.label}`}
        className={`mode-trigger ${compact ? "compact" : ""}`}
        onClick={() => setOpen((value) => !value)}
        ref={triggerRef}
        type="button"
      >
        <span>{compact ? `${contextLabel ? `${contextLabel}: ` : ""}${active.short}` : active.label}</span>
        <ChevronDown aria-hidden="true" className="mode-caret" size={15} />
      </button>
      {open && (
        <div
          aria-label="Guardrail mode"
          className={`mode-menu ${placement === "up" ? "up" : ""}`}
          role="listbox"
          style={{ maxHeight: `${menuMaxHeight}px` }}
        >
          {options.map((option) => (
            <button
              aria-selected={mode === option.id}
              className={`mode-menu-item ${mode === option.id ? "selected" : ""}`}
              key={option.id}
              onClick={() => {
                onChange(option.id);
                setOpen(false);
              }}
              role="option"
              type="button"
            >
              <span>{getLabel(option)}</span>
              <small>{MODE_DETAILS[option.id].hint}</small>
              {mode === option.id && <Check aria-hidden="true" size={14} />}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
