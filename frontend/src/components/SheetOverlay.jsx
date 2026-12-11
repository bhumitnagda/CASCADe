import { useState } from "react";
import { API_BASE } from "../api/cascadeApi.js";

const QUADRANT_COLORS = {
  expressive_liberty: "var(--status-caution)",
  rule_slip: "var(--status-error)",
  critical_error: "var(--status-error)",
};

function boxFrom(value) {
  if (Array.isArray(value) && value.length >= 4) {
    const [x, y, right, bottom] = value.map(Number);
    return { x, y, width: right - x, height: bottom - y };
  }
  if (!value || typeof value !== "object") return null;
  const left = Number(value.x ?? value.left ?? value.x1);
  const top = Number(value.y ?? value.top ?? value.y1);
  const right = Number(value.right ?? value.x2);
  const bottom = Number(value.bottom ?? value.y2);
  const width = Number(value.width ?? value.w ?? (right - left));
  const height = Number(value.height ?? value.h ?? (bottom - top));
  return { x: left, y: top, width, height };
}

function cardBox(card) {
  const box = boxFrom(card.bbox ?? card.coords);
  if (!box) return null;
  if (
    !Object.values(box).every(Number.isFinite)
    || box.width <= 0
    || box.height <= 0
  ) return null;
  return box;
}

export default function SheetOverlay({ score, selectedStep = 0, onSelectStep }) {
  const [zoom, setZoom] = useState("fit");
  if (!score?.has_sheet_image || !score.page_image_url) {
    return <div className="small-note">A rendered sheet preview is not available.</div>;
  }
  const width = Number(score.image_width);
  const height = Number(score.image_height);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return <div className="small-note">The sheet preview has invalid image dimensions.</div>;
  }
  const coordinateCards = (score.audit_cards || [])
    .map((card) => ({ ...card, box: cardBox(card) }))
    .filter((card) => card.box);
  const flaggedCards = (score.audit_cards || []).filter((card) => (
    ["expressive_liberty", "rule_slip", "critical_error"].includes(card.quadrant)
  ));
  const zoomScale = zoom === "150%" ? 1.5 : 1;
  const fixedWidth = zoom === "fit" ? "100%" : `${width * zoomScale}px`;
  const fixedHeight = zoom === "fit" ? "auto" : `${height * zoomScale}px`;
  const imageUrl = `${API_BASE}${score.page_image_url}`;

  return (
    <section className="sheet-overlay" aria-label="Sheet music preview">
      <div className="sheet-toolbar">
        <span className="sheet-page-label">
          Sheet preview{Number.isInteger(score.page_index) ? ` · Page ${score.page_index + 1}` : ""}
        </span>
        <div aria-label="Sheet zoom" className="sheet-zoom-pills" role="group">
          {["fit", "100%", "150%"].map((level) => (
            <button
              aria-pressed={zoom === level}
              className={zoom === level ? "active" : ""}
              key={level}
              onClick={() => setZoom(level)}
              type="button"
            >
              {level === "fit" ? "Fit" : level}
            </button>
          ))}
        </div>
      </div>
      <div className="sheet-scroll-frame">
        <div
          className="sheet-page"
          style={{
            height: fixedHeight,
            maxWidth: zoom === "fit" ? "100%" : "none",
            width: fixedWidth,
          }}
        >
          <img
            alt={`Rendered sheet music page${Number.isInteger(score.page_index) ? ` ${score.page_index + 1}` : ""}`}
            height={height}
            src={imageUrl}
            width={width}
          />
          {coordinateCards.length > 0 && (
            <svg
              aria-label="Clickable beat locations on the sheet"
              className="sheet-coordinate-overlay"
              preserveAspectRatio="none"
              viewBox={`0 0 ${width} ${height}`}
            >
              {coordinateCards.map((card) => {
                const color = QUADRANT_COLORS[card.quadrant] || "var(--accent-primary)";
                const isSelected = Number(card.step) === selectedStep;
                return (
                  <rect
                    aria-label={`Inspect beat ${Number(card.step) + 1}`}
                    className="sheet-beat-box"
                    fill={color}
                    fillOpacity={isSelected ? 0.2 : 0.09}
                    height={card.box.height}
                    key={`beat-${card.step}`}
                    onClick={() => onSelectStep?.(Number(card.step))}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        onSelectStep?.(Number(card.step));
                      }
                    }}
                    rx="3"
                    role="button"
                    stroke={color}
                    strokeOpacity={isSelected ? 1 : 0.65}
                    strokeWidth={isSelected ? 4 : 2}
                    tabIndex={0}
                    width={card.box.width}
                    x={card.box.x}
                    y={card.box.y}
                  >
                    <title>{card.headline || `Beat ${Number(card.step) + 1}`}</title>
                  </rect>
                );
              })}
            </svg>
          )}
        </div>
      </div>
      {coordinateCards.length === 0 && (
        <div className="sheet-no-coordinates">
          <p>Sheet preview — select any flagged beat below to inspect and audition</p>
          {flaggedCards.length > 0 && (
            <div className="sheet-flagged-strip" aria-label="Flagged beats">
              {flaggedCards.map((card) => (
                <button
                  className={Number(card.step) === selectedStep ? "active" : ""}
                  key={card.step}
                  onClick={() => onSelectStep?.(Number(card.step))}
                  type="button"
                >
                  Beat {Number(card.step) + 1}
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
