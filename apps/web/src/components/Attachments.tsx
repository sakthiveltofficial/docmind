"use client";

import { type Attachment, fmtSize, isActive, STAGES, stageIndex } from "@/lib/uploads";

import { Icon } from "./Icon";

export const STAGE_TEXT: Record<string, string> = {
  uploading: "Uploading",
  queued: "Queued",
  parsing: "Reading",
  chunking: "Chunking",
  embedding: "Embedding",
  indexing: "Indexing",
  ready: "Ready",
  failed: "Failed",
};

/** 0..1 overall progress through the pipeline (upload counts as the first slice). */
export function progressOf(a: Attachment): number {
  if (a.shown === "ready") return 1;
  if (a.shown === "failed") return 0;
  const steps = STAGES.length - 1;
  const i = stageIndex(a.shown);
  const within = a.shown === "uploading" ? a.uploadPct / 100 : 0.5;
  return Math.min(0.98, (i + within) / steps);
}

function Ring({ value, size = 30 }: { value: number; size?: number }) {
  const r = size / 2 - 3;
  const c = 2 * Math.PI * r;
  return (
    <svg width={size} height={size} className="ring" aria-hidden>
      <circle cx={size / 2} cy={size / 2} r={r} className="ring-bg" />
      <circle
        cx={size / 2}
        cy={size / 2}
        r={r}
        className="ring-fg"
        strokeDasharray={c}
        strokeDashoffset={c * (1 - value)}
        transform={`rotate(-90 ${size / 2} ${size / 2})`}
      />
    </svg>
  );
}

const ext = (name: string) => (name.includes(".") ? name.split(".").pop()!.toUpperCase().slice(0, 4) : "FILE");

/** A file chip like ChatGPT/Claude: a progress ring while it is processed, then "Ready". */
export function AttachmentChip({
  a,
  onClick,
  onRemove,
  focused,
}: {
  a: Attachment;
  onClick?: () => void;
  onRemove?: () => void;
  focused?: boolean;
}) {
  const active = isActive(a);
  return (
    <div
      className={`att-chip ${a.shown} ${focused ? "focused" : ""}`}
      onClick={onClick}
      title={a.error ?? `${a.filename} · ${STAGE_TEXT[a.shown]}`}
    >
      <span className="att-icon">
        {active ? (
          <>
            <Ring value={progressOf(a)} />
            <span className="att-ext small">{ext(a.filename)}</span>
          </>
        ) : a.shown === "failed" ? (
          <Icon name="alert" size={16} />
        ) : (
          <span className="att-ext">{ext(a.filename)}</span>
        )}
      </span>
      <span className="att-text">
        <span className="att-name">{a.filename}</span>
        <span className="att-sub">
          {a.shown === "uploading"
            ? `Uploading ${a.uploadPct}%`
            : a.shown === "ready" && a.duplicate
              ? `${fmtSize(a.size)} · already here, not stored twice`
              : a.shown === "ready"
                ? `${fmtSize(a.size)}${a.numChunks ? ` · ${a.numChunks} chunks` : ""}`
              : a.shown === "failed"
                ? a.error ?? "Failed"
                : `${STAGE_TEXT[a.shown]}…`}
        </span>
      </span>
      {onRemove && !active && (
        <button
          className="att-x"
          title="Remove from message"
          onClick={(e) => {
            e.stopPropagation();
            onRemove();
          }}
        >
          <Icon name="close" size={12} />
        </button>
      )}
    </div>
  );
}

/** A sent-message attachment (static: it was ready when the question was asked). */
export function SentAttachment({ filename, size }: { filename: string; size?: number }) {
  return (
    <div className="att-chip ready sent">
      <span className="att-icon">
        <span className="att-ext">{ext(filename)}</span>
      </span>
      <span className="att-text">
        <span className="att-name">{filename}</span>
        {size ? <span className="att-sub">{fmtSize(size)}</span> : null}
      </span>
    </div>
  );
}
