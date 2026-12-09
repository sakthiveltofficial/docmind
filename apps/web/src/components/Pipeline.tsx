"use client";

/**
 * The live ingestion view in the right panel: what is happening to a file right now.
 * Each stage has its own small animation (pure CSS, see globals.css "Pipeline"), and the
 * stepper below shows the stages done, running and still to come.
 */

import { useEffect, useRef, useState } from "react";

import { type Attachment, fmtSize, isActive, type Stage, stageIndex } from "@/lib/uploads";

import { progressOf, STAGE_TEXT } from "./Attachments";
import { Icon, type IconName } from "./Icon";

/** How the file was actually split: by its headings, or by paragraph when it has none. */
function chunkDetail(a: Attachment): string {
  if (!a.numChunks) return "Splitting into passages by section";
  const chunks = `${a.numChunks} chunk${a.numChunks === 1 ? "" : "s"}`;
  if (a.numSections > 1) return `${chunks} from ${a.numSections} sections (split on headings)`;
  return `${chunks}, no headings found: split by paragraph`;
}

const STEPS: { stage: Stage; label: string; icon: IconName; detail: (a: Attachment, scope: string) => string }[] = [
  { stage: "uploading", label: "Upload", icon: "upload", detail: (a) => `${fmtSize(a.size)} sent straight to object storage` },
  { stage: "queued", label: "Queue", icon: "database", detail: () => "Event published to the ingestion stream" },
  { stage: "parsing", label: "Parse", icon: "scan", detail: (a) => (a.numPages ? `${a.numPages} page${a.numPages > 1 ? "s" : ""} of text extracted` : "Extracting text and structure") },
  { stage: "chunking", label: "Chunk", icon: "scissors", detail: chunkDetail },
  { stage: "embedding", label: "Embed", icon: "cpu", detail: (a) => `${a.embeddingModel ?? "bge-small-en"} · dense 384-d + sparse` },
  { stage: "indexing", label: "Index", icon: "database", detail: () => "Vectors stored in Qdrant with access filter" },
  { stage: "ready", label: "Ready", icon: "check", detail: (_, scope) => `Searchable ${scope}` },
];

const BLOCKS = [0, 1, 2, 3, 4, 5];
const DOTS = Array.from({ length: 24 }, (_, i) => i);

/** The animated "art" for the current stage. */
function StageArt({ a }: { a: Attachment }) {
  const s = a.shown;
  return (
    <div className={`pl-art pl-${s}`} aria-hidden>
      {s === "uploading" && (
        <>
          <div className="pl-doc rise">
            <i />
            <i />
            <i />
            <i />
          </div>
          <div className="pl-bar">
            <span style={{ width: `${a.uploadPct}%` }} />
          </div>
        </>
      )}
      {s === "queued" && (
        <div className="pl-conveyor">
          <span className="pl-pkt" />
          <span className="pl-pkt" />
          <span className="pl-pkt" />
        </div>
      )}
      {s === "parsing" && (
        <div className="pl-doc scan">
          <i />
          <i />
          <i />
          <i />
          <i />
          <b className="pl-scanline" />
        </div>
      )}
      {s === "chunking" && (
        <div className="pl-chunks">
          {BLOCKS.map((i) => (
            <span key={i} style={{ animationDelay: `${i * 90}ms` }} />
          ))}
        </div>
      )}
      {s === "embedding" && (
        <div className="pl-vectors">
          {DOTS.map((i) => (
            <span key={i} style={{ animationDelay: `${(i * 53) % 900}ms` }} />
          ))}
        </div>
      )}
      {s === "indexing" && (
        <div className="pl-index">
          <div className="pl-stream">
            {BLOCKS.map((i) => (
              <span key={i} style={{ animationDelay: `${i * 160}ms` }} />
            ))}
          </div>
          <div className="pl-db">
            <Icon name="database" size={40} />
          </div>
        </div>
      )}
      {s === "ready" && (
        <div className="pl-done">
          <Icon name="check" size={30} />
        </div>
      )}
      {s === "failed" && (
        <div className="pl-fail">
          <Icon name="alert" size={30} />
        </div>
      )}
    </div>
  );
}

export function PipelineView({ a, scopeLabel }: { a: Attachment; scopeLabel: string }) {
  const current = stageIndex(a.shown);
  const pct = Math.round(progressOf(a) * 100);
  return (
    <div className={`pl-card ${isActive(a) ? "live" : ""}`}>
      <div className="pl-head">
        <div className="pl-title" title={a.filename}>{a.filename}</div>
        <span className={`badge ${a.shown === "ready" ? "ready" : a.shown === "failed" ? "failed" : "working"}`}>
          {a.shown === "ready" ? (a.duplicate ? "Already here" : "Ready") : a.shown === "failed" ? "Failed" : `${pct}%`}
        </span>
      </div>
      <StageArt a={a} />
      <div className="pl-now">
        {a.shown === "failed" ? (
          <span className="error">{a.error ?? "Processing failed"}</span>
        ) : a.shown === "ready" && a.duplicate ? (
          <span>This exact file is already here, so the existing copy is used. Nothing was stored twice.</span>
        ) : a.shown === "ready" ? (
          <span>Ready to answer questions {scopeLabel}.</span>
        ) : (
          <span>
            <b>{STAGE_TEXT[a.shown]}</b> <span className="dots" />
          </span>
        )}
      </div>
      <ol className="pl-steps">
        {STEPS.map((step, i) => {
          const state = a.shown === "failed" ? (i < Math.max(0, stageIndex(a.status)) ? "done" : "todo") : i < current || a.shown === "ready" ? "done" : i === current ? "now" : "todo";
          return (
            <li key={step.stage} className={`pl-step ${state}`}>
              <span className="pl-dot">{state === "done" ? <Icon name="check" size={11} /> : <Icon name={step.icon} size={11} />}</span>
              <span className="pl-step-text">
                <span className="pl-step-label">{step.label}</span>
                {state !== "todo" && <span className="pl-step-detail">{step.detail(a, scopeLabel)}</span>}
              </span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/** Which file rows are open. Files open while they process and fold up shortly after they
 * are ready; a row the user opened or closed by hand keeps the user's choice. */
export function useExpandedFiles(files: Attachment[], focusId: string | null) {
  const [open, setOpen] = useState<Set<string>>(new Set());
  const manual = useRef<Set<string>>(new Set());
  const wasActive = useRef<Set<string>>(new Set());
  const activeKey = files.filter(isActive).map((f) => f.id).join(",");
  useEffect(() => {
    const timers: ReturnType<typeof setTimeout>[] = [];
    for (const f of files) {
      if (manual.current.has(f.id)) continue;
      if (isActive(f)) {
        wasActive.current.add(f.id);
        setOpen((s) => (s.has(f.id) ? s : new Set(s).add(f.id)));
      } else if (wasActive.current.has(f.id)) {
        wasActive.current.delete(f.id);
        // let the "Ready" tick show for a moment, then fold the row up
        timers.push(setTimeout(() => setOpen((s) => { const n = new Set(s); n.delete(f.id); return n; }), 1800));
      }
    }
    return () => timers.forEach(clearTimeout);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeKey, files.length]);
  useEffect(() => {
    if (focusId) setOpen((s) => new Set(s).add(focusId));
  }, [focusId]);
  const toggle = (id: string) => {
    manual.current.add(id);
    setOpen((s) => { const n = new Set(s); if (n.has(id)) n.delete(id); else n.add(id); return n; });
  };
  const setAll = (value: boolean) => {
    files.forEach((f) => manual.current.add(f.id));
    setOpen(value ? new Set(files.map((f) => f.id)) : new Set());
  };
  return { open, toggle, setAll };
}
