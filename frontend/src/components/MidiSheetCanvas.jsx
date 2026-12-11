import { useEffect, useRef, useState } from "react";
import { OpenSheetMusicDisplay } from "opensheetmusicdisplay";

const ZOOM_LEVELS = {
  "75%": 0.75,
  "100%": 1,
  "125%": 1.25,
};

export default function MidiSheetCanvas({
  score,
  selectedStep,
  zoom: controlledZoom,
  onZoomChange,
}) {
  const containerRef = useRef(null);
  const displayRef = useRef(null);
  const loadedRef = useRef(false);
  const zoomValueRef = useRef(0.62);
  const [localZoom, setLocalZoom] = useState("Fit");
  const [fitZoom, setFitZoom] = useState(0.62);
  const [renderVersion, setRenderVersion] = useState(0);
  const [renderError, setRenderError] = useState("");
  const zoom = controlledZoom || localZoom;
  const setZoom = onZoomChange || setLocalZoom;

  useEffect(() => {
    const paper = containerRef.current?.parentElement;
    if (!paper) return undefined;
    const updateFitZoom = () => {
      setFitZoom(Math.max(0.45, Math.min(0.72, (paper.clientWidth - 48) / 1050)));
    };
    updateFitZoom();
    const observer = new ResizeObserver(updateFitZoom);
    observer.observe(paper);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    zoomValueRef.current = zoom === "Fit" ? fitZoom : ZOOM_LEVELS[zoom];
    const display = displayRef.current;
    if (!loadedRef.current || !display) return;
    try {
      display.Zoom = zoomValueRef.current;
      display.render();
      setRenderVersion((version) => version + 1);
    } catch (error) {
      setRenderError(`Notation could not be rendered: ${error?.message || "render failed"}`);
    }
  }, [fitZoom, zoom]);

  useEffect(() => {
    const container = containerRef.current;
    const xml = score?.sheet_musicxml;
    if (!container || !xml) return undefined;

    let active = true;
    loadedRef.current = false;
    setRenderError("");
    const display = new OpenSheetMusicDisplay(container, {
      autoResize: true,
      drawingParameters: "compacttight",
      backend: "svg",
      coloringEnabled: true,
      coloringMode: 0,
      drawCredits: false,
      drawTitle: true,
      drawSubtitle: false,
      drawComposer: false,
      drawPartNames: false,
    });
    displayRef.current = display;
    display.load(xml)
      .then(() => {
        if (!active) return;
        display.Zoom = zoomValueRef.current;
        display.render();
        loadedRef.current = true;
        setRenderVersion((version) => version + 1);
      })
      .catch((error) => {
        if (active && error?.name !== "AbortError") {
          setRenderError(`Notation could not be rendered: ${error?.message || "invalid MusicXML"}`);
        }
      });

    return () => {
      active = false;
      loadedRef.current = false;
      if (displayRef.current === display) displayRef.current = null;
      display.clear();
      display.destroy();
    };
  }, [score?.sheet_musicxml]);

  useEffect(() => {
    if (!loadedRef.current || selectedStep == null) return;
    const beat = (score?.active_beats || []).find(
      (item) => Number(item.step) === Number(selectedStep),
    );
    if (!beat?.measure) return;
    const container = containerRef.current;
    const paper = container?.parentElement;
    if (!container || !paper) return;
    const measureIndex = Math.max(0, Number(beat.measure) - 1);
    const measure = container.querySelector(`[id^="osmd-m${measureIndex}-"]`)
      || container.querySelectorAll(".vf-measure")[measureIndex];
    if (!measure) return;
    measure.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
  }, [renderVersion, score?.active_beats, selectedStep]);

  return (
    <section className="midi-sheet-card" aria-label="Rendered sheet score">
      <header className="midi-sheet-toolbar">
        <div className="midi-sheet-legend">
          <span><i className="midi-sheet-swatch suspicious" />Blue = Original Suspicious</span>
          <span><i className="midi-sheet-swatch repaired" />Green = Proposed Fix</span>
        </div>
      </header>
      {renderError && <p className="midi-sheet-error" role="alert">{renderError}</p>}
      {!score?.sheet_musicxml && (
        <p className="midi-sheet-error">This upload does not contain renderable MusicXML notation.</p>
      )}
      <div className="midi-sheet-paper">
        <div className="midi-sheet-render-target" ref={containerRef} />
      </div>
    </section>
  );
}
