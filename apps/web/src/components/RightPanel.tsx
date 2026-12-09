"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { api, INGEST, QUERY } from "@/lib/api";
import type { Citation, ContextUsage, DocumentItem, MemoryItem, UserSettings } from "@/lib/types";
import { type Attachment, fromDocument, isActive, useUploads } from "@/lib/uploads";

import { STAGE_TEXT } from "./Attachments";
import { Icon } from "./Icon";
import { PipelineView, useExpandedFiles } from "./Pipeline";

const k = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(n >= 10_000 ? 0 : 1)}K` : String(n));

const SEGMENTS: { key: keyof ContextUsage; label: string; color: string }[] = [
  { key: "system", label: "System prompt", color: "var(--seg-system)" },
  { key: "instructions", label: "Instructions", color: "var(--seg-instructions)" },
  { key: "memory", label: "Memory", color: "var(--seg-memory)" },
  { key: "summary", label: "Summary (compacted)", color: "var(--seg-summary)" },
  { key: "messages", label: "Messages", color: "var(--seg-messages)" },
];
const RESERVED: { key: keyof ContextUsage; label: string }[] = [
  { key: "sources_reserved", label: "Sources (reserved)" },
  { key: "output_reserved", label: "Answer (reserved)" },
];

interface Props {
  conversationId: string | null;
  projectId: string | null;
  projectName: string | null;
  context: ContextUsage | null;
  onContextChange: (c: ContextUsage) => void;
  onCompacted: () => void;
  source: Citation | null;
  onCloseSource: () => void;
  onOpenDocument: (c: Citation) => void;
  onClose: () => void;
}

function MemoryDialog({
  memories,
  enabled,
  available,
  backend,
  error,
  onToggle,
  onAdd,
  onDelete,
  onClear,
  onClose,
}: {
  memories: MemoryItem[];
  enabled: boolean;
  available: boolean;
  backend: string | null;
  error: string | null;
  onToggle: () => void;
  onAdd: (text: string) => Promise<boolean>;
  onDelete: (id: string) => void;
  onClear: () => void;
  onClose: () => void;
}) {
  const [text, setText] = useState("");
  const [saving, setSaving] = useState(false);
  const add = async () => {
    if (text.trim().length < 3) return;
    setSaving(true);
    if (await onAdd(text.trim())) setText("");
    setSaving(false);
  };
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="card modal grid mem-dialog" onClick={(e) => e.stopPropagation()}>
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2 style={{ margin: 0 }}>Memory</h2>
          {available && (
            <label className="row" style={{ gap: 8, fontSize: 13, cursor: "pointer" }}>
              <span className="muted">{enabled ? "On" : "Off"}</span>
              <button className={`switch ${enabled ? "on" : ""}`} title={enabled ? "Turn memory off" : "Turn memory on"} onClick={onToggle} />
            </label>
          )}
        </div>
        <p className="hint" style={{ margin: 0 }}>
          Facts about you that DocMind uses in every chat: your name, role, how you like answers. They are learned from
          what <i>you</i> write (never from document content, so a revoked document can&apos;t leak through memory),
          or added here.
          {!enabled && " Memory is off: nothing is learned or used until you turn it on."}
        </p>
        <div className="mem-add">
          <textarea
            className="input"
            rows={2}
            maxLength={200}
            placeholder="e.g. I work in the finance team. I prefer short answers with tables."
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                add();
              }
            }}
          />
          <div className="row" style={{ justifyContent: "space-between" }}>
            <span className="faint" style={{ fontSize: 12 }}>
              {text.length}/200 · Enter to add
            </span>
            <button className="btn primary small" disabled={saving || text.trim().length < 3} onClick={add}>
              Add memory
            </button>
          </div>
          {error && <div className="error" style={{ fontSize: 12 }}>{error}</div>}
        </div>
        <div className="mem-dialog-list">
          {memories.length === 0 ? (
            <div className="faint" style={{ fontSize: 13, padding: "10px 2px" }}>No memories yet.</div>
          ) : (
            memories.map((m) => (
              <div key={m.id} className="mem-row">
                <span className="mem-text">{m.content}</span>
                <span className={`badge ${m.source === "auto" ? "" : "ready"}`}>{m.source === "auto" ? "learned" : "added by you"}</span>
                <button className="icon-btn" title="Forget this" onClick={() => onDelete(m.id)}>
                  <Icon name="trash" size={13} />
                </button>
              </div>
            ))
          )}
        </div>
        <div className="row" style={{ justifyContent: "space-between" }}>
          <span className="faint" style={{ fontSize: 12 }}>
            {memories.length} {memories.length === 1 ? "memory" : "memories"}
            {backend ? ` · stored with ${backend === "mem0" ? "Mem0" : "Postgres"}` : ""}
          </span>
          <span className="row" style={{ gap: 8 }}>
            {memories.length > 0 && (
              <button className="btn" onClick={onClear}>
                Clear all
              </button>
            )}
            <button className="btn primary" onClick={onClose}>
              Done
            </button>
          </span>
        </div>
      </div>
    </div>
  );
}

function InstructionsDialog({ value, onClose, onSave }: { value: string; onClose: () => void; onSave: (v: string) => Promise<void> }) {
  const [text, setText] = useState(value);
  const [saving, setSaving] = useState(false);
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="card modal grid" onClick={(e) => e.stopPropagation()}>
        <h2>Instructions</h2>
        <p className="hint">
          How should answers be written for you? Applied to every chat. Instructions change tone and format only:
          they cannot override access rules or make the assistant answer beyond your documents.
        </p>
        <textarea
          className="input"
          rows={8}
          maxLength={4000}
          placeholder="e.g. I work in finance. Answer in short bullet points and always state the policy name."
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        <div className="row" style={{ justifyContent: "space-between" }}>
          <span className="faint" style={{ fontSize: 12 }}>{text.length}/4000</span>
          <span className="row" style={{ gap: 8 }}>
            <button className="btn" onClick={onClose}>Cancel</button>
            <button
              className="btn primary"
              disabled={saving}
              onClick={async () => {
                setSaving(true);
                await onSave(text);
                setSaving(false);
                onClose();
              }}
            >
              Save
            </button>
          </span>
        </div>
      </div>
    </div>
  );
}

/** Files this chat can use (its own, or its project's), live status merged in from uploads. */
function useScopeFiles(conversationId: string | null, projectId: string | null): Attachment[] {
  const uploads = useUploads();
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  useEffect(() => {
    if (!conversationId && !projectId) {
      setDocs([]);
      return;
    }
    const q = projectId ? `project_id=${projectId}` : `conversation_id=${conversationId}`;
    // A chat learns its project after the first load, so two requests can be in flight:
    // only the latest one may set the list (an older reply would show the wrong files).
    let stale = false;
    api<{ documents: DocumentItem[] }>(`${INGEST}/documents?${q}`)
      .then((r) => {
        // a "duplicate" row is a second upload of a file already here: not a separate file
        if (!stale) setDocs(r.documents.filter((d) => d.status !== "duplicate"));
      })
      .catch(() => undefined);
    return () => {
      stale = true;
    };
  }, [conversationId, projectId, uploads.version]);
  const live = uploads.items.filter((a) =>
    projectId ? a.projectId === projectId || (a.conversationId === conversationId && !!conversationId) : a.conversationId === conversationId && !!conversationId,
  );
  const liveIds = new Set(live.map((a) => a.id));
  return [...live.slice().reverse(), ...docs.filter((d) => !liveIds.has(d.id)).map(fromDocument)];
}

export function RightPanel(props: Props) {
  const { conversationId, projectId, projectName, context, onContextChange, onCompacted, source } = props;
  const uploads = useUploads();
  const files = useScopeFiles(conversationId, projectId);
  const rows = useExpandedFiles(files, uploads.focusId);
  const processing = files.filter(isActive).length;
  const allOpen = files.length > 0 && files.every((f) => rows.open.has(f.id));
  const scopeLabel = projectName ? `in every chat of “${projectName}”` : "in this chat";
  const [settings, setSettings] = useState<UserSettings | null>(null);
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [showMemories, setShowMemories] = useState(false);
  const [editInstructions, setEditInstructions] = useState(false);
  const [memBackend, setMemBackend] = useState<string | null>(null);
  const [memError, setMemError] = useState<string | null>(null);
  const [compacting, setCompacting] = useState(false);

  const loadContext = useCallback(async () => {
    const q = conversationId ? `?conversation_id=${conversationId}` : "";
    onContextChange(await api<ContextUsage>(`${QUERY}/context${q}`));
  }, [conversationId, onContextChange]);

  const loadMemories = useCallback(async () => {
    const r = await api<{ memories: MemoryItem[]; backend?: string }>(`${QUERY}/memories`);
    setMemories(r.memories);
    setMemBackend(r.backend ?? null);
  }, []);

  useEffect(() => {
    api<UserSettings>(`${QUERY}/settings`).then(setSettings).catch(() => undefined);
    loadMemories().catch(() => undefined);
  }, [loadMemories]);

  useEffect(() => {
    loadContext().catch(() => undefined);
  }, [loadContext, uploads.version]);

  // Auto-extracted memories arrive a moment after an answer: refresh when context changes.
  useEffect(() => {
    const t = setTimeout(() => loadMemories().catch(() => undefined), 4000);
    return () => clearTimeout(t);
  }, [context?.messages, loadMemories]);

  const saveSettings = async (patch: Partial<UserSettings>) => {
    const s = await api<UserSettings>(`${QUERY}/settings`, { method: "PUT", json: patch });
    setSettings(s);
    await loadContext();
  };

  const addMemory = async (content: string): Promise<boolean> => {
    setMemError(null);
    try {
      await api(`${QUERY}/memories`, { method: "POST", json: { content } });
      await loadMemories();
      await loadContext();
      return true;
    } catch (e) {
      setMemError((e as Error).message);
      return false;
    }
  };

  const deleteMemory = async (id: string) => {
    await api(`${QUERY}/memories/${id}`, { method: "DELETE" });
    setMemories((m) => m.filter((x) => x.id !== id));
    await loadContext();
  };

  const clearMemories = async () => {
    if (!confirm("Delete all memories? This cannot be undone.")) return;
    await api(`${QUERY}/memories`, { method: "DELETE" });
    setMemories([]);
    await loadContext();
  };

  const compact = async () => {
    if (!conversationId) return;
    setCompacting(true);
    try {
      const r = await api<{ context: ContextUsage }>(`${QUERY}/conversations/${conversationId}/compact`, { method: "POST" });
      onContextChange(r.context);
      onCompacted();
    } finally {
      setCompacting(false);
    }
  };

  if (source) {
    return (
      <aside className="panel">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h3 style={{ margin: 0 }}>Source [{source.index}]</h3>
          <button className="icon-btn" title="Close" onClick={props.onCloseSource}>
            <Icon name="close" />
          </button>
        </div>
        <div style={{ marginTop: 8 }}>
          <b>{source.filename}</b>
          <div className="muted" style={{ fontSize: 13 }}>
            {source.page ? `Page ${source.page}` : ""}
            {source.section ? `${source.page ? " · " : ""}${source.section}` : ""}
          </div>
        </div>
        <div className="snippet" style={{ marginTop: 10 }}>{source.snippet}</div>
        <div className="muted" style={{ fontSize: 12, margin: "8px 0" }}>Relevance {source.score.toFixed(2)}</div>
        {(source.kind ?? "file") === "file" && (
          <button className="btn" onClick={() => props.onOpenDocument(source)}>
            <Icon name="external" size={14} /> Open document
          </button>
        )}
      </aside>
    );
  }

  const thresholdOptions = settings ? [null, ...settings.auto_compact_options] : [];

  return (
    <aside className="panel">
      <div className="panel-head">
        <h3>{processing ? `Processing ${processing} file${processing > 1 ? "s" : ""}` : "Documents"}</h3>
        <button className="icon-btn panel-close" title="Close panel (Esc)" onClick={props.onClose}>
          <Icon name="close" size={15} />
        </button>
      </div>
      <div className="p-files">
        <div className="p-files-head">
          <span>
            {projectName ? `Project files · ${projectName}` : "Files in this chat"} <span className="faint">{files.length}</span>
          </span>
          {files.length > 0 && (
            <button className="link-btn small" onClick={() => rows.setAll(!allOpen)}>
              {allOpen ? "Collapse all" : "Expand all"}
            </button>
          )}
        </div>
        {files.length === 0 && (
          <div className="hint" style={{ margin: "2px 4px 6px" }}>
            {projectName
              ? "No project files yet. Attach one here or add files on the project page."
              : "Drop a file into the chat or use the paperclip. It is only used in this chat."}
          </div>
        )}
        {files.map((f) => {
          const isOpen = rows.open.has(f.id);
          return (
            <div key={f.id} className={`p-file-item ${isOpen ? "open" : ""}`}>
              <button
                className={`p-file ${isOpen ? "on" : ""}`}
                onClick={() => rows.toggle(f.id)}
                title={f.filename}
                aria-expanded={isOpen}
              >
                <Icon name={isOpen ? "chevronDown" : "chevronRight"} size={12} />
                <span className={`p-file-dot ${f.shown}`} />
                <span className="p-file-name">{f.filename}</span>
                <span className="p-file-state">
                  {f.shown === "ready" ? (f.duplicate ? "Already here" : f.numChunks ? `${f.numChunks} chunks` : "Ready") : STAGE_TEXT[f.shown]}
                </span>
              </button>
              {isOpen && (
                <div className="p-file-body">
                  <PipelineView a={f} scopeLabel={scopeLabel} />
                </div>
              )}
            </div>
          );
        })}
      </div>
      <div className="p-sep" />
      <div className="p-row clickable" onClick={() => setEditInstructions(true)}>
        <Icon name="instructions" />
        <span className="label">Instructions</span>
        <span className="aside">{settings?.instructions ? "Edit" : "Add"}</span>
      </div>
      {settings?.instructions && (
        <div className="hint" style={{ marginLeft: 30, whiteSpace: "pre-wrap", maxHeight: 60, overflow: "hidden" }}>
          {settings.instructions}
        </div>
      )}
      <div className="p-row clickable" onClick={() => setShowMemories(true)}>
        <Icon name="memory" />
        <span className="label">
          Memory <span className="faint">({memories.length})</span>
        </span>
        <span className="aside">{settings?.memory_enabled ? "Manage" : "Off"}</span>
        {settings?.memory_available && (
          <button
            className={`switch ${settings.memory_enabled ? "on" : ""}`}
            title={settings.memory_enabled ? "Memory on" : "Memory off"}
            onClick={(e) => {
              e.stopPropagation();
              saveSettings({ memory_enabled: !settings.memory_enabled });
            }}
          />
        )}
      </div>
      {memories.length > 0 && (
        <div className="hint mem-preview" onClick={() => setShowMemories(true)}>
          {memories.slice(0, 2).map((m) => m.content).join(" · ")}
          {memories.length > 2 ? ` · +${memories.length - 2} more` : ""}
        </div>
      )}

      <div className="p-sep" />
      <h3>Context</h3>
      {context ? (
        <>
          <div className="row" style={{ justifyContent: "space-between" }}>
            <span>{Math.round(context.used_pct)}% used</span>
            <span className="muted" style={{ fontSize: 13 }}>
              {k(context.used)} / {k(context.window)}
            </span>
          </div>
          <div className="meter" title={`Auto-compacts above ${k(context.threshold)}`}>
            {SEGMENTS.map((s) => (
              <div key={s.key} style={{ width: `${(100 * (context[s.key] as number)) / context.window}%`, background: s.color }} />
            ))}
            {RESERVED.map((s) => (
              <div key={s.key} style={{ width: `${(100 * (context[s.key] as number)) / context.window}%`, background: "var(--seg-reserved)" }} />
            ))}
          </div>

          <div className="row" style={{ justifyContent: "space-between", flexWrap: "nowrap" }}>
            <span>Auto-compact at</span>
            <select
              className="model-select"
              value={settings?.auto_compact_tokens ?? ""}
              onChange={(e) => saveSettings({ auto_compact_tokens: e.target.value ? Number(e.target.value) : null })}
            >
              {thresholdOptions.map((o) => (
                <option key={o ?? "auto"} value={o ?? ""}>
                  {o ? k(o) : `Auto (${k(settings?.auto_threshold ?? 0)})`}
                </option>
              ))}
            </select>
          </div>
          <p className="hint">
            Lower thresholds compact sooner: older turns are summarised and only the latest turns stay word-for-word.
          </p>

          <div className="legend">
            {SEGMENTS.map((s) => (
              <div key={s.key} className="item">
                <span className="sw" style={{ background: s.color }} />
                <span>{s.label}</span>
                <span className="num">{k(context[s.key] as number)}</span>
                <span className="num">{((100 * (context[s.key] as number)) / context.window).toFixed(1)}%</span>
              </div>
            ))}
            <div style={{ height: 6 }} />
            {RESERVED.map((s) => (
              <div key={s.key} className="item">
                <span className="sw" style={{ background: "var(--seg-reserved)" }} />
                <span>{s.label}</span>
                <span className="num">{k(context[s.key] as number)}</span>
                <span className="num">{((100 * (context[s.key] as number)) / context.window).toFixed(1)}%</span>
              </div>
            ))}
            <div className="item">
              <span className="sw" style={{ background: "var(--surface-2)", border: "1px solid var(--border)" }} />
              <span>Free space</span>
              <span className="num">{k(context.free)}</span>
              <span className="num">{((100 * context.free) / context.window).toFixed(1)}%</span>
            </div>
          </div>

          <div className="row" style={{ justifyContent: "space-between", marginTop: 12 }}>
            <span className="muted" style={{ fontSize: 12 }}>
              {context.compactions ? `Compacted ${context.compactions}× · ${context.compacted_count} msgs summarised` : "Not compacted yet"}
            </span>
            <button className="btn small" disabled={!conversationId || compacting} onClick={compact}>
              <Icon name="compact" size={13} /> {compacting ? "Compacting…" : "Compact now"}
            </button>
          </div>
        </>
      ) : (
        <span className="muted">…</span>
      )}

      {showMemories && settings && (
        <MemoryDialog
          memories={memories}
          enabled={settings.memory_enabled}
          available={!!settings.memory_available}
          backend={memBackend}
          error={memError}
          onToggle={() => saveSettings({ memory_enabled: !settings.memory_enabled })}
          onAdd={addMemory}
          onDelete={deleteMemory}
          onClear={clearMemories}
          onClose={() => {
            setShowMemories(false);
            setMemError(null);
          }}
        />
      )}
      {editInstructions && settings && (
        <InstructionsDialog
          value={settings.instructions}
          onClose={() => setEditInstructions(false)}
          onSave={(v) => saveSettings({ instructions: v })}
        />
      )}
    </aside>
  );
}
