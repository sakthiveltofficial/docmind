"use client";

/**
 * Attachments: upload files into a chat or a project and follow each one through the
 * ingestion pipeline in real time.
 *
 * One live connection (SSE) per signed-in tab receives status updates for the user's own
 * documents. The pipeline can move faster than the eye, so each file keeps a `shown` stage
 * that steps forward one stage at a time (STEP_MS apart): every stage is visible at least
 * briefly, and the right-panel animation never jumps from "parsing" straight to "ready".
 */

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";

import { api, INGEST, streamSSE, uploadToStorage } from "./api";
import { useAuth } from "./auth";
import type { DocStatus, DocumentItem } from "./types";

export const STAGES = ["uploading", "queued", "parsing", "chunking", "embedding", "indexing", "ready"] as const;
export type Stage = (typeof STAGES)[number];
const STEP_MS = 650;

export interface Attachment {
  id: string; // server doc id (or a temporary id while the upload is being created)
  filename: string;
  size: number;
  conversationId: string | null;
  projectId: string | null;
  status: Stage | "failed";
  shown: Stage | "failed"; // what the UI animates (catches up with `status` step by step)
  uploadPct: number;
  error: string | null;
  numPages: number;
  numChunks: number;
  numSections: number;
  embeddingModel: string | null;
  startedAt: number;
  stageAt: Partial<Record<Stage, number>>; // when each stage was first shown (for timings)
  /** The same file was already here: this entry is (or points to) the existing copy. */
  duplicate?: boolean;
  sha256?: string | null;
}

export interface Notice {
  id: number;
  text: string;
}

export const stageIndex = (s: Stage | "failed") => (s === "failed" ? -1 : STAGES.indexOf(s));
export const isActive = (a: Attachment) => a.shown !== "ready" && a.shown !== "failed";

function toStage(status: DocStatus): Stage | "failed" | null {
  if (status === "duplicate") return "ready";
  if (status === "failed") return "failed";
  if (status === "pending_upload") return "uploading";
  if ((STAGES as readonly string[]).includes(status)) return status as Stage;
  return null; // deleting / deleted
}

export function fromDocument(d: DocumentItem): Attachment {
  const stage = toStage(d.status) ?? "ready";
  return {
    id: d.id,
    filename: d.filename,
    size: d.size_bytes,
    conversationId: d.conversation_id,
    projectId: d.project_id,
    status: stage,
    shown: stage,
    uploadPct: 100,
    error: d.error,
    numPages: d.num_pages,
    numChunks: d.num_chunks,
    numSections: d.num_sections ?? 0,
    embeddingModel: d.embedding_model,
    startedAt: Date.now(),
    stageAt: {},
    duplicate: d.status === "duplicate",
  };
}

/** SHA-256 of a file in the browser, so a file that is already here isn't uploaded again.
 * Skipped (null) for very large files or where Web Crypto is unavailable: the server-side
 * check still catches the duplicate after upload. */
async function fileSha256(file: File): Promise<string | null> {
  if (!globalThis.crypto?.subtle || file.size > 50 * 1024 * 1024) return null;
  try {
    const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
  } catch {
    return null;
  }
}

interface Uploads {
  items: Attachment[];
  /** Upload files into a chat (and its project, if any) or straight into a project. */
  attach: (files: File[], target: { conversationId?: string | null; projectId?: string | null }) => Promise<void>;
  dismiss: (id: string) => void;
  /** The file the right-panel pipeline view follows (latest active one by default). */
  focusId: string | null;
  setFocusId: (id: string | null) => void;
  /** Increments whenever a document finishes, so lists can reload. */
  version: number;
}

const where = (projectId: string | null | undefined) => (projectId ? "this project" : "this chat");
const alreadyHere = (name: string, projectId: string | null | undefined) =>
  `“${name}” is already in ${where(projectId)}, so the existing copy is used. Nothing was uploaded or stored twice.`;

const Ctx = createContext<Uploads | null>(null);

export function UploadsProvider({ children }: { children: React.ReactNode }) {
  const { user } = useAuth();
  const [items, setItems] = useState<Attachment[]>([]);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [version, setVersion] = useState(0);
  const [notices, setNotices] = useState<Notice[]>([]);
  const itemsRef = useRef<Attachment[]>([]);
  itemsRef.current = items;

  const notify = useCallback((text: string) => {
    const id = Date.now() + Math.random();
    setNotices((prev) => [...prev.filter((n) => n.text !== text), { id, text }].slice(-3));
    setTimeout(() => setNotices((prev) => prev.filter((n) => n.id !== id)), 7000);
  }, []);

  const update = useCallback((id: string, patch: Partial<Attachment> | ((a: Attachment) => Partial<Attachment>)) => {
    setItems((prev) => prev.map((a) => (a.id === id ? { ...a, ...(typeof patch === "function" ? patch(a) : patch) } : a)));
  }, []);

  // Live status for the user's own documents.
  useEffect(() => {
    if (!user) return;
    const ctrl = new AbortController();
    (async () => {
      for (let attempt = 0; !ctrl.signal.aborted; attempt++) {
        try {
          await streamSSE(
            `${INGEST}/documents/events`,
            { method: "GET" },
            (event, data) => {
              if (event !== "status") return;
              const d = data as {
                doc_id: string;
                status: DocStatus;
                error: string | null;
                num_pages?: number;
                num_chunks?: number;
                num_sections?: number;
                embedding_model?: string | null;
              };
              const stage = toStage(d.status);
              if (!stage) return;
              if (d.status === "duplicate") {
                // Caught by the server after upload (e.g. the same file dropped twice at once).
                const a = itemsRef.current.find((x) => x.id === d.doc_id && !x.duplicate);
                if (a) notify(alreadyHere(a.filename, a.projectId));
              }
              setItems((prev) =>
                prev.map((a) => {
                  if (a.id !== d.doc_id) return a;
                  // never move backwards (events can arrive out of order across workers)
                  const forward = stage === "failed" || stageIndex(stage) >= stageIndex(a.status);
                  return {
                    ...a,
                    status: forward ? stage : a.status,
                    error: d.error ?? a.error,
                    numPages: d.num_pages || a.numPages,
                    numChunks: d.num_chunks || a.numChunks,
                    numSections: d.num_sections ?? a.numSections,
                    embeddingModel: d.embedding_model ?? a.embeddingModel,
                    duplicate: a.duplicate || d.status === "duplicate",
                  };
                }),
              );
            },
            ctrl.signal,
          );
          attempt = 0;
        } catch {
          /* reconnect below */
        }
        if (ctrl.signal.aborted) break;
        await new Promise((r) => setTimeout(r, Math.min(15000, 1000 * 2 ** attempt)));
      }
    })();
    return () => ctrl.abort();
  }, [user]);

  // Step `shown` toward `status`, one stage per tick.
  useEffect(() => {
    if (!items.some((a) => a.shown !== a.status)) return;
    const t = setTimeout(() => {
      let finished = false;
      setItems((prev) =>
        prev.map((a) => {
          if (a.shown === a.status) return a;
          if (a.status === "failed") return { ...a, shown: "failed" };
          const next = STAGES[Math.min(stageIndex(a.shown) + 1, stageIndex(a.status))];
          if (next === "ready") finished = true;
          return { ...a, shown: next, stageAt: { ...a.stageAt, [next]: a.stageAt[next] ?? Date.now() } };
        }),
      );
      if (finished) setVersion((v) => v + 1);
    }, STEP_MS);
    return () => clearTimeout(t);
  }, [items]);

  const attach = useCallback<Uploads["attach"]>(
    async (files, target) => {
      await Promise.all(
        files.map(async (file) => {
          const sha256 = await fileSha256(file);
          // The same file is already attached here (maybe still processing): say so, skip it.
          const local =
            sha256 &&
            itemsRef.current.find(
              (a) =>
                a.sha256 === sha256 &&
                a.status !== "failed" &&
                ((!!target.conversationId && a.conversationId === target.conversationId) ||
                  (!!target.projectId && a.projectId === target.projectId)),
            );
          if (local) {
            notify(alreadyHere(file.name, local.projectId));
            setFocusId(local.id);
            return;
          }
          const tmp = `tmp-${Math.random().toString(36).slice(2)}`;
          const now = Date.now();
          setItems((prev) => [
            ...prev,
            {
              id: tmp,
              filename: file.name,
              size: file.size,
              conversationId: target.conversationId ?? null,
              projectId: target.projectId ?? null,
              status: "uploading",
              shown: "uploading",
              uploadPct: 0,
              error: null,
              numPages: 0,
              numChunks: 0,
              numSections: 0,
              embeddingModel: null,
              startedAt: now,
              stageAt: { uploading: now },
              sha256,
            },
          ]);
          setFocusId(tmp);
          let id = tmp;
          try {
            const created = await api<{
              document: DocumentItem;
              upload?: { url: string; headers: Record<string, string> };
              duplicate?: boolean;
            }>(`${INGEST}/documents`, {
              method: "POST",
              json: {
                filename: file.name,
                content_type: file.type,
                size_bytes: file.size,
                conversation_id: target.conversationId ?? undefined,
                project_id: target.projectId ?? undefined,
                sha256: sha256 ?? undefined,
              },
            });
            if (created.duplicate || !created.upload) {
              // Already in this chat/project: show the existing copy, upload nothing.
              notify(alreadyHere(file.name, created.document.project_id));
              const existing = { ...fromDocument(created.document), duplicate: true, sha256 };
              setItems((prev) => {
                const rest = prev.filter((a) => a.id !== tmp);
                return rest.some((a) => a.id === existing.id)
                  ? rest.map((a) => (a.id === existing.id ? { ...a, duplicate: true } : a))
                  : [...rest, existing];
              });
              setFocusId((f) => (f === tmp ? existing.id : f));
              setVersion((v) => v + 1);
              return;
            }
            id = created.document.id;
            update(tmp, { id, projectId: created.document.project_id });
            setFocusId((f) => (f === tmp ? id : f));
            await uploadToStorage(created.upload.url, file, created.upload.headers, (pct) => update(id, { uploadPct: pct }));
            await api(`${INGEST}/documents/${id}/complete`, { method: "POST" });
            update(id, (a) => (stageIndex(a.status) < stageIndex("queued") ? { status: "queued" } : {}));
          } catch (e) {
            update(id, { status: "failed", shown: "failed", error: (e as Error).message });
            // Don't leave a half-created record behind.
            if (id !== tmp) api(`${INGEST}/documents/${id}`, { method: "DELETE" }).catch(() => undefined);
          }
        }),
      );
    },
    [update, notify],
  );

  const dismiss = useCallback((id: string) => setItems((prev) => prev.filter((a) => a.id !== id)), []);

  const value = useMemo(
    () => ({ items, attach, dismiss, focusId, setFocusId, version }),
    [items, attach, dismiss, focusId, version],
  );
  return (
    <Ctx.Provider value={value}>
      {children}
      {notices.length > 0 && (
        <div className="toasts" role="status" aria-live="polite">
          {notices.map((n) => (
            <div key={n.id} className="toast">
              <span className="toast-icon" aria-hidden>
                i
              </span>
              <span>{n.text}</span>
              <button className="toast-close" aria-label="Dismiss" onClick={() => setNotices((prev) => prev.filter((x) => x.id !== n.id))}>
                ×
              </button>
            </div>
          ))}
        </div>
      )}
    </Ctx.Provider>
  );
}

export function useUploads(): Uploads {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("useUploads must be used inside UploadsProvider");
  return ctx;
}

export const fmtSize = (n: number) =>
  n >= 1024 * 1024 ? `${(n / 1024 / 1024).toFixed(1)} MB` : n >= 1024 ? `${Math.round(n / 1024)} KB` : `${n} B`;

export const ACCEPT = ".pdf,.docx,.txt,.md,.markdown";
