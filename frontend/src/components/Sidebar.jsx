import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  AudioLines,
  Check,
  ChevronLeft,
  ChevronRight,
  LoaderCircle,
  MoreVertical,
  Pencil,
  FlaskConical,
  Plus,
  Trash2,
  X,
} from "lucide-react";

export default function Sidebar({
  collapsed,
  onToggle,
  onNewSession,
  onOpenAblation,
  activeView = "workspace",
  apiStatus,
  recentSessions = [],
  onOpenSession,
  onRenameSession,
  onDeleteSession,
  presets = [],
  presetId,
  onSelectPreset,
  busy = false,
  loadingPresetId = null,
}) {
  const [openMenuId, setOpenMenuId] = useState(null);
  const [editingSessionId, setEditingSessionId] = useState(null);
  const [renameValue, setRenameValue] = useState("");
  const [renameError, setRenameError] = useState("");
  const [menuPosition, setMenuPosition] = useState(null);
  const actionTriggerRef = useRef(null);
  const actionMenuRef = useRef(null);

  useLayoutEffect(() => {
    if (!openMenuId || !actionTriggerRef.current || !actionMenuRef.current) return undefined;
    const positionMenu = () => {
      const triggerBounds = actionTriggerRef.current.getBoundingClientRect();
      const menuBounds = actionMenuRef.current.getBoundingClientRect();
      const maxLeft = Math.max(8, window.innerWidth - menuBounds.width - 8);
      setMenuPosition({
        left: Math.max(8, Math.min(maxLeft, triggerBounds.right + 6)),
        top: Math.max(8, triggerBounds.top - menuBounds.height - 6),
      });
    };
    positionMenu();
    window.addEventListener("resize", positionMenu);
    document.addEventListener("scroll", positionMenu, true);
    return () => {
      window.removeEventListener("resize", positionMenu);
      document.removeEventListener("scroll", positionMenu, true);
    };
  }, [openMenuId]);

  useEffect(() => {
    if (!openMenuId) return undefined;
    const closeOnOutsideClick = (event) => {
      if (!event.target.closest("[data-session-action-menu]")) setOpenMenuId(null);
    };
    const closeOnEscape = (event) => {
      if (event.key === "Escape") setOpenMenuId(null);
    };
    document.addEventListener("pointerdown", closeOnOutsideClick);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOnOutsideClick);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [openMenuId]);

  const beginRename = (session) => {
    setRenameValue(session.title);
    setRenameError("");
    setEditingSessionId(session.id);
    setOpenMenuId(null);
    setMenuPosition(null);
  };

  const cancelRename = () => {
    setEditingSessionId(null);
    setRenameValue("");
    setRenameError("");
  };

  return (
    <aside aria-label="Sidebar" className="sidebar">
      <div className="sidebar-top">
        <div className="sidebar-brand-row">
          <div aria-label="CASCADe" className="brand-mark">
            <AudioLines aria-hidden="true" size={18} />
          </div>
          <span className="brand-wordmark">CASCADe</span>
        </div>
        <button
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          className="sidebar-toggle"
          onClick={onToggle}
          type="button"
        >
          {collapsed ? <ChevronRight size={17} /> : <ChevronLeft size={17} />}
        </button>
      </div>

      <button className="new-session-button" onClick={onNewSession} type="button">
        <Plus aria-hidden="true" size={17} />
        <span className="new-session-label">New Session</span>
      </button>

      <div className="sidebar-sessions">
        <div className="sidebar-library">
          {presets.length > 0 && (
            <section className="sidebar-library-section">
              <div className="sidebar-label">Bach Benchmarks</div>
              <div className="sidebar-score-list">
                {presets.map((preset) => (
                  <button
                    className={`sidebar-score${preset.id === presetId ? " active" : ""}`}
                    disabled={busy}
                    key={preset.id}
                    onClick={() => onSelectPreset?.(preset.id)}
                    title={preset.title}
                    aria-busy={loadingPresetId === preset.id}
                    type="button"
                  >
                    <span className="sidebar-score-title">{preset.title}</span>
                    <span className="sidebar-score-meta">
                      {loadingPresetId === preset.id
                        ? <><LoaderCircle aria-hidden="true" className="score-upload-spinner" size={11} /> Generating…</>
                        : "Curated chorale benchmark"}
                    </span>
                  </button>
                ))}
              </div>
            </section>
          )}
          <section className="sidebar-library-section">
            <div className="sidebar-label">Recent sessions</div>
            <div className="sidebar-session-list">
              {recentSessions.length
                ? recentSessions.map((session) => (
              <div className="sidebar-session-row" key={session.id}>
                {editingSessionId === session.id ? (
                  <form
                    className="sidebar-rename-form"
                    onSubmit={(event) => {
                      event.preventDefault();
                      const title = renameValue.trim();
                      if (!title) return;
                      if (onRenameSession(session.id, title)) {
                        cancelRename();
                      } else {
                        setRenameError("A session with this name already exists.");
                      }
                    }}
                  >
                    <input
                      aria-label={`Rename ${session.title}`}
                      autoFocus
                      maxLength={120}
                      onChange={(event) => {
                        setRenameValue(event.target.value);
                        setRenameError("");
                      }}
                      onKeyDown={(event) => {
                        if (event.key === "Escape") cancelRename();
                      }}
                      value={renameValue}
                    />
                    <button aria-label="Save session name" disabled={!renameValue.trim()} type="submit">
                      <Check aria-hidden="true" size={15} />
                    </button>
                    <button aria-label="Cancel rename" onClick={cancelRename} type="button">
                      <X aria-hidden="true" size={15} />
                    </button>
                    {renameError && <span className="sidebar-rename-error" role="alert">{renameError}</span>}
                  </form>
                ) : (
                  <>
                    <button
                      aria-label={session.title}
                      className="sidebar-session"
                      onClick={() => onOpenSession(session)}
                      title={session.title}
                      type="button"
                    >
                      <span>{session.title}</span>
                    </button>
                    <div className="sidebar-session-action-wrap" data-session-action-menu>
                      <button
                        aria-expanded={openMenuId === session.id}
                        aria-haspopup="menu"
                        aria-label={`Actions for ${session.title}`}
                        className="sidebar-session-actions-trigger"
                        onClick={(event) => {
                          actionTriggerRef.current = event.currentTarget;
                          setMenuPosition(null);
                          setOpenMenuId((current) => current === session.id ? null : session.id);
                        }}
                        type="button"
                      >
                        <MoreVertical aria-hidden="true" size={17} />
                      </button>
                      {openMenuId === session.id && (
                        createPortal(
                          <div
                            aria-label={`Actions for ${session.title}`}
                            className="sidebar-session-action-menu"
                            data-session-action-menu
                            ref={actionMenuRef}
                            role="menu"
                            style={menuPosition || { visibility: "hidden" }}
                          >
                            <button
                              onClick={() => beginRename(session)}
                              role="menuitem"
                              type="button"
                            >
                              <Pencil aria-hidden="true" size={14} />
                              <span>Rename</span>
                            </button>
                            <button
                              className="delete"
                              onClick={() => {
                                onDeleteSession(session.id);
                                setOpenMenuId(null);
                              }}
                              role="menuitem"
                              type="button"
                            >
                              <Trash2 aria-hidden="true" size={14} />
                              <span>Delete</span>
                            </button>
                          </div>,
                          document.body,
                        )
                      )}
                    </div>
                  </>
                )}
              </div>
                ))
                : <div className="sidebar-empty">No generated runs yet</div>}
            </div>
          </section>
        </div>
      </div>

      <div className="sidebar-footer">
        <button
          aria-current={activeView === "ablation" ? "page" : undefined}
          className={`sidebar-footer-link${activeView === "ablation" ? " active" : ""}`}
          onClick={onOpenAblation}
          type="button"
        >
          <FlaskConical aria-hidden="true" size={16} />
          <span>Ablation Lab</span>
        </button>
        <div className="api-status" title={apiStatus === "api" ? "FastAPI is reachable" : apiStatus === "checking" ? "Checking FastAPI connection" : "Using offline demo data"}>
          <span className={`status-dot ${apiStatus === "api" ? "online" : "demo"}`} />
          <span>{apiStatus === "api" ? "API Status: Connected" : apiStatus === "checking" ? "API Status: Connecting" : "API Status: Demo Mode"}</span>
        </div>
      </div>
    </aside>
  );
}
