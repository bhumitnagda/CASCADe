import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { ArrowUp, LoaderCircle, Plus, SlidersHorizontal, Upload } from "lucide-react";
import ModeSelector from "./ModeSelector.jsx";

export default function PromptComposer({
  value,
  onChange,
  onSubmit,
  disabled = false,
  onUploadScore,
  uploading = false,
  uploadDisabled = false,
  mode,
  modes = [],
  onModeChange,
  adaptiveTau,
  setAdaptiveTau,
  penaltyWeight,
  setPenaltyWeight,
}) {
  const [parametersOpen, setParametersOpen] = useState(false);
  const [parametersMenuMaxHeight, setParametersMenuMaxHeight] = useState(320);
  const [uploadMenuOpen, setUploadMenuOpen] = useState(false);
  const textareaRef = useRef(null);
  const parametersRef = useRef(null);
  const uploadMenuRef = useRef(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    if (!parametersOpen) return undefined;
    const closeOutsidePopovers = (event) => {
      if (!parametersRef.current?.contains(event.target)
        && !textareaRef.current?.contains(event.target)) {
        setParametersOpen(false);
      }
    };
    const closeOnEscape = (event) => {
      if (event.key === "Escape") setParametersOpen(false);
    };
    document.addEventListener("pointerdown", closeOutsidePopovers);
    document.addEventListener("focusin", closeOutsidePopovers);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOutsidePopovers);
      document.removeEventListener("focusin", closeOutsidePopovers);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [parametersOpen]);

  useEffect(() => {
    if (!uploadMenuOpen) return undefined;
    const closeOutsideMenu = (event) => {
      if (!uploadMenuRef.current?.contains(event.target)) setUploadMenuOpen(false);
    };
    const closeOnEscape = (event) => {
      if (event.key === "Escape") setUploadMenuOpen(false);
    };
    document.addEventListener("pointerdown", closeOutsideMenu);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOutsideMenu);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [uploadMenuOpen]);

  useLayoutEffect(() => {
    if (!parametersOpen || !parametersRef.current) return;
    const parametersBounds = parametersRef.current.getBoundingClientRect();
    const availableAbove = parametersBounds.top - 12;
    setParametersMenuMaxHeight(Math.max(100, Math.min(320, availableAbove)));
  }, [parametersOpen]);

  useEffect(() => {
    if (!textareaRef.current) return;
    textareaRef.current.style.height = "auto";
    textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 180)}px`;
  }, [value]);

  const submit = () => {
    if (!value.trim() || disabled) return;
    onSubmit(value.trim());
  };

  const uploadSelectedFile = (event) => {
    const file = event.currentTarget.files?.[0];
    if (file) onUploadScore?.(file);
    event.currentTarget.value = "";
  };

  return (
    <div className="composer">
      <label className="visually-hidden" htmlFor="cascade-prompt">Message CASCADe</label>
      <textarea
        id="cascade-prompt"
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            submit();
          }
        }}
        placeholder="Ask CASCADe to harmonize a chorale, switch guardrail modes, or explain a beat..."
        ref={textareaRef}
        rows={1}
        value={value}
      />
      <div className="composer-toolbar">
        <div className="composer-tools">
          <input
            accept=".mid,.midi,.musicxml,.mxl,.xml"
            className="visually-hidden"
            onChange={uploadSelectedFile}
            ref={fileInputRef}
            type="file"
          />
          <div className="composer-upload-wrap" ref={uploadMenuRef}>
            <button
              aria-expanded={uploadMenuOpen}
              aria-haspopup="menu"
              aria-label="Add files"
              className="composer-icon-button composer-tool-button composer-upload-button"
              disabled={uploadDisabled || uploading}
              onClick={() => setUploadMenuOpen((open) => !open)}
              title="Add files"
              type="button"
            >
              {uploading
                ? <LoaderCircle aria-hidden="true" className="score-upload-spinner" size={17} />
                : <Plus aria-hidden="true" size={17} />}
            </button>
            {uploadMenuOpen && (
              <div aria-label="Add to chat" className="composer-upload-menu" role="menu">
                <button
                  onClick={() => {
                    setUploadMenuOpen(false);
                    fileInputRef.current?.click();
                  }}
                  role="menuitem"
                  type="button"
                >
                  <Upload aria-hidden="true" size={17} />
                  <span>Upload files</span>
                </button>
                <span className="composer-upload-hint">MIDI or MusicXML</span>
              </div>
            )}
          </div>

          <ModeSelector
            compact
            contextLabel="Next"
            mode={mode}
            modes={modes}
            onChange={onModeChange}
            placement="up"
          />

          <div className="composer-tool-wrap" ref={parametersRef}>
            <button
              aria-expanded={parametersOpen}
              className="composer-icon-button"
              onClick={() => {
                setParametersOpen((open) => !open);
              }}
              type="button"
            >
              <SlidersHorizontal size={14} />
              <span>Parameters</span>
            </button>
            {parametersOpen && (
              <div
                aria-label="Generation parameters"
                className="popover-panel parameter-popover"
                style={{ maxHeight: `${parametersMenuMaxHeight}px` }}
              >
                <h4>Generation parameters</h4>
                <div className="parameter-row">
                  <span>Caution limit</span>
                  <strong>{(adaptiveTau * 100).toFixed(0)}%</strong>
                </div>
                <input
                  aria-label="Caution limit"
                  max="0.85"
                  min="0.3"
                  onChange={(event) => setAdaptiveTau(Number(event.target.value))}
                  step="0.005"
                  type="range"
                  value={adaptiveTau}
                />
                <div className="parameter-row">
                  <span>Penalty strength</span>
                  <strong>{penaltyWeight.toFixed(2)}</strong>
                </div>
                <input
                  aria-label="Penalty strength"
                  max="0.4"
                  min="0.02"
                  onChange={(event) => setPenaltyWeight(Number(event.target.value))}
                  step="0.01"
                  type="range"
                  value={penaltyWeight}
                />
                <div className="small-note">Settings apply to the next generation.</div>
              </div>
            )}
          </div>
        </div>
        <button
          aria-label="Send message"
          className={`send-button ${value.trim() ? "active" : ""}`}
          disabled={!value.trim() || disabled}
          onClick={submit}
          type="button"
        >
          <ArrowUp aria-hidden="true" size={18} strokeWidth={2.5} />
        </button>
      </div>
    </div>
  );
}
