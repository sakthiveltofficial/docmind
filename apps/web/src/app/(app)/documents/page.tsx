"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";

import { Icon } from "@/components/Icon";
import { StatusBadge } from "@/components/StatusBadge";
import { api, INGEST } from "@/lib/api";
import type { DocumentItem } from "@/lib/types";
import { fmtSize, useUploads } from "@/lib/uploads";
import { chatPath, useWorkspace } from "@/lib/workspace";

type Filter = "all" | "chat" | "project";

/** Where a file is used: a chat only, a project only, or a project chat (both). */
function UsedIn({ d, onOpenChat }: { d: DocumentItem; onOpenChat: (id: string, projectId?: string | null) => void }) {
  const chat = d.conversation_id && (
    <button className="link-btn used-chat" onClick={() => onOpenChat(d.conversation_id!, d.project_id)} title="Open chat">
      <Icon name="chat" size={13} /> {d.chat_title ?? "Chat"}
    </button>
  );
  const project = d.project_id && (
    <Link href={`/projects/${d.project_id}`} className="used-project" title="Open project">
      <Icon name="folder" size={13} /> {d.project_name ?? "Project"}
    </Link>
  );
  if (project && chat)
    return (
      <span className="used">
        {project} <span className="faint">›</span> {chat}
      </span>
    );
  return <span className="used">{project || chat || <span className="faint">—</span>}</span>;
}

function DocumentsPage() {
  const router = useRouter();
  const { setActiveId } = useWorkspace();
  const uploads = useUploads();
  const [docs, setDocs] = useState<DocumentItem[] | null>(null);
  const [filter, setFilter] = useState<Filter>("all");
  const [q, setQ] = useState("");

  useEffect(() => {
    api<{ documents: DocumentItem[] }>(`${INGEST}/documents`)
      .then((r) => setDocs(r.documents))
      .catch(() => setDocs([]));
  }, [uploads.version]);

  // Live status for files still processing.
  const live = new Map(uploads.items.map((a) => [a.id, a]));
  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return (docs ?? []).filter((d) => {
      if (filter === "chat" && (d.project_id || !d.conversation_id)) return false;
      if (filter === "project" && !d.project_id) return false;
      return !needle || d.filename.toLowerCase().includes(needle);
    });
  }, [docs, filter, q]);

  const counts = {
    all: docs?.length ?? 0,
    chat: docs?.filter((d) => d.conversation_id && !d.project_id).length ?? 0,
    project: docs?.filter((d) => d.project_id).length ?? 0,
  };

  const openChat = (id: string, projectId?: string | null) => {
    setActiveId(id);
    router.push(chatPath(id, projectId));
  };

  const open = async (d: DocumentItem) => {
    const r = await api<{ url: string }>(`${INGEST}/documents/${d.id}/download`);
    window.open(r.url, "_blank", "noopener");
  };

  const remove = async (d: DocumentItem) => {
    const where = d.project_id ? `the project “${d.project_name}”` : `the chat “${d.chat_title}”`;
    if (!confirm(`Delete “${d.filename}”? It will no longer be used in ${where}.`)) return;
    await api(`${INGEST}/documents/${d.id}`, { method: "DELETE" });
    setDocs((prev) => prev?.filter((x) => x.id !== d.id) ?? null);
  };

  return (
    <div className="page">
      <h1 style={{ margin: 0 }}>Documents</h1>
      <p className="muted" style={{ margin: "4px 0 18px" }}>
        Every file you have added, and where it is used. Add files by attaching them in a chat or to a project.
      </p>

      <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
        <div className="seg">
          {(["all", "chat", "project"] as Filter[]).map((f) => (
            <button key={f} className={filter === f ? "on" : ""} onClick={() => setFilter(f)}>
              {f === "all" ? "All" : f === "chat" ? "Chat files" : "Project files"} <span className="faint">{counts[f]}</span>
            </button>
          ))}
        </div>
        <input className="input" style={{ width: 240 }} placeholder="Search files…" value={q} onChange={(e) => setQ(e.target.value)} />
      </div>

      {docs === null ? (
        <div className="muted">Loading…</div>
      ) : rows.length === 0 ? (
        <div className="card empty-card">
          <Icon name="file" size={28} />
          <h3>{docs.length ? "No files match" : "No documents yet"}</h3>
          <p className="muted">Drag a file into any chat, or add files to a project. They will all appear here.</p>
        </div>
      ) : (
        <div className="card" style={{ padding: 0, overflow: "hidden" }}>
          <table className="table">
            <thead>
              <tr>
                <th>Name</th>
                <th>Used in</th>
                <th>Status</th>
                <th className="num">Size</th>
                <th className="num">Chunks</th>
                <th>Added</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {rows.map((d) => {
                const a = live.get(d.id);
                const status = a && a.status !== "uploading" && a.status !== "failed" ? a.status : d.status;
                return (
                  <tr key={d.id}>
                    <td className="doc-name" title={d.filename}>
                      <Icon name="file" size={14} /> {d.filename}
                    </td>
                    <td>
                      <UsedIn d={d} onOpenChat={openChat} />
                    </td>
                    <td>
                      <StatusBadge status={status} error={d.error} />
                    </td>
                    <td className="num">{fmtSize(d.size_bytes)}</td>
                    <td className="num">{a?.numChunks || d.num_chunks || "—"}</td>
                    <td className="faint">{d.created_at ? new Date(d.created_at).toLocaleDateString() : ""}</td>
                    <td className="row-actions">
                      <button className="icon-btn" title="Open file" onClick={() => open(d)}>
                        <Icon name="external" size={14} />
                      </button>
                      <button className="icon-btn" title="Delete" onClick={() => remove(d)}>
                        <Icon name="trash" size={14} />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export default function Page() {
  return <DocumentsPage />;
}
