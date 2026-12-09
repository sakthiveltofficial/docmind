"use client";

import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { STAGE_TEXT } from "@/components/Attachments";
import { Icon } from "@/components/Icon";
import { PipelineView, useExpandedFiles } from "@/components/Pipeline";
import { api, INGEST, QUERY } from "@/lib/api";
import type { Conversation, DocumentItem, Project } from "@/lib/types";
import { ACCEPT, fromDocument, isActive, useUploads } from "@/lib/uploads";
import { chatPath, useWorkspace } from "@/lib/workspace";

type Tab = "chats" | "sources";
type Sort = "newest" | "oldest" | "name";
type Origin = "all" | "project" | "chats";

function ago(iso: string | null) {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return new Date(iso).toLocaleDateString();
}

function ProjectPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { setActiveId, setNewChatProjectId, setPendingPrompt, refreshProjects, remove } = useWorkspace();
  const uploads = useUploads();
  const [project, setProject] = useState<Project | null>(null);
  const [chats, setChats] = useState<Conversation[]>([]);
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [missing, setMissing] = useState(false);
  const [editing, setEditing] = useState(false);
  const [menu, setMenu] = useState(false);
  const [tab, setTab] = useState<Tab>("chats");
  const [sort, setSort] = useState<Sort>("newest");
  const [origin, setOrigin] = useState<Origin>("all");
  const [over, setOver] = useState(false);
  const [prompt, setPrompt] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    try {
      const [p, c, d] = await Promise.all([
        api<Project>(`${QUERY}/projects/${id}`),
        api<{ conversations: Conversation[] }>(`${QUERY}/conversations?project_id=${id}&limit=200`),
        api<{ documents: DocumentItem[] }>(`${INGEST}/documents?project_id=${id}`),
      ]);
      setProject(p);
      setChats(c.conversations);
      setDocs(d.documents.filter((x) => x.status !== "duplicate"));
    } catch {
      setMissing(true);
    }
  }, [id]);

  useEffect(() => {
    load();
  }, [load, uploads.version]);

  const live = uploads.items.filter((a) => a.projectId === id);
  const liveIds = new Set(live.map((a) => a.id));
  const allFiles = [...live.slice().reverse(), ...docs.filter((d) => !liveIds.has(d.id)).map(fromDocument)];
  // Rows open while their file is processing and fold up once it is ready; with several
  // files, finished ones start folded. A row opened or closed by hand keeps that choice.
  const rows = useExpandedFiles(allFiles, uploads.focusId);

  const files = useMemo(() => {
    const docOf = (fid: string) => docs.find((d) => d.id === fid);
    const list = allFiles.filter((f) => {
      if (origin === "all") return true;
      const fromChat = !!docOf(f.id)?.conversation_id;
      return origin === "chats" ? fromChat : !fromChat;
    });
    const when = (fid: string) => new Date(docOf(fid)?.created_at ?? Date.now()).getTime();
    return list.sort((a, b) =>
      sort === "name" ? a.filename.localeCompare(b.filename) : sort === "oldest" ? when(a.id) - when(b.id) : when(b.id) - when(a.id),
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [allFiles.map((f) => `${f.id}:${f.shown}`).join(","), docs, sort, origin]);

  const add = async (list: File[]) => {
    if (!list.length) return;
    setTab("sources");
    await uploads.attach(list, { projectId: id });
    refreshProjects().catch(() => undefined);
  };

  // "New chat in <project>": the chat page creates the chat and sends this first message.
  const startChat = (text: string) => {
    setNewChatProjectId(id);
    setActiveId(null);
    setPendingPrompt(text.trim() || null);
    router.push("/chat");
  };
  const openChat = (c: Conversation) => {
    setActiveId(c.id);
    router.push(chatPath(c.id, id));
  };

  const removeFile = async (docId: string, name: string) => {
    if (!confirm(`Remove “${name}” from this project? Chats in the project will no longer use it.`)) return;
    await api(`${INGEST}/documents/${docId}`, { method: "DELETE" });
    uploads.dismiss(docId);
    setDocs((d) => d.filter((x) => x.id !== docId));
    refreshProjects().catch(() => undefined);
  };

  const deleteProject = async () => {
    setMenu(false);
    if (!project) return;
    if (!confirm(`Delete “${project.name}”, its ${chats.length} chats and ${allFiles.length} files? This cannot be undone.`)) return;
    await api(`${QUERY}/projects/${id}`, { method: "DELETE" });
    await refreshProjects();
    router.push("/projects");
  };

  const editDescription = async () => {
    setMenu(false);
    if (!project) return;
    const description = window.prompt("Project description", project.description ?? "");
    if (description === null) return;
    setProject(await api<Project>(`${QUERY}/projects/${id}`, { method: "PATCH", json: { description } }));
  };

  if (missing) return <div className="center muted">Project not found.</div>;
  if (!project) return <div className="center muted">Loading…</div>;

  const dropProps = {
    onDragOver: (e: React.DragEvent) => {
      e.preventDefault();
      setOver(true);
    },
    onDragLeave: () => setOver(false),
    onDrop: (e: React.DragEvent) => {
      e.preventDefault();
      setOver(false);
      add(Array.from(e.dataTransfer.files));
    },
  };

  return (
    <div className="page pj" {...dropProps}>
      <input
        ref={fileInput}
        type="file"
        multiple
        accept={ACCEPT}
        hidden
        onChange={(e) => {
          add(Array.from(e.target.files ?? []));
          e.target.value = "";
        }}
      />

      <div className="pj-head">
        {editing ? (
          <input
            autoFocus
            className="input pj-title-input"
            defaultValue={project.name}
            maxLength={120}
            onBlur={async (e) => {
              const name = e.target.value.trim();
              setEditing(false);
              if (name && name !== project.name) {
                setProject(await api<Project>(`${QUERY}/projects/${id}`, { method: "PATCH", json: { name } }));
                refreshProjects().catch(() => undefined);
              }
            }}
            onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
          />
        ) : (
          <h1 className="pj-title">
            <Icon name="folder" size={24} /> <span>{project.name}</span>
          </h1>
        )}
        <div className="pj-menu-wrap">
          <button className="pj-round" title="Project options" onClick={() => setMenu((m) => !m)}>
            <Icon name="more" size={16} />
          </button>
          {menu && (
            <div className="pj-menu" onMouseLeave={() => setMenu(false)}>
              <button onClick={() => { setMenu(false); setEditing(true); }}>
                <Icon name="edit" size={14} /> Rename
              </button>
              <button onClick={editDescription}>
                <Icon name="instructions" size={14} /> Edit description
              </button>
              <button className="danger" onClick={deleteProject}>
                <Icon name="trash" size={14} /> Delete project
              </button>
            </div>
          )}
        </div>
      </div>
      {project.description && <p className="pj-desc muted">{project.description}</p>}

      <form
        className="pj-composer"
        onSubmit={(e) => {
          e.preventDefault();
          startChat(prompt);
        }}
      >
        <button type="button" className="pj-plus" title="Add sources to this project" onClick={() => fileInput.current?.click()}>
          <Icon name="plus" size={18} />
        </button>
        <input
          className="pj-input"
          placeholder={`New chat in ${project.name}`}
          value={prompt}
          maxLength={4000}
          onChange={(e) => setPrompt(e.target.value)}
        />
        <button type="submit" className="pj-send" title="Start chat">
          <Icon name="send" size={16} />
        </button>
      </form>

      <div className="pj-tabs">
        <div className="seg">
          <button className={tab === "chats" ? "on" : ""} onClick={() => setTab("chats")}>
            Chats {chats.length > 0 && <span className="faint">{chats.length}</span>}
          </button>
          <button className={tab === "sources" ? "on" : ""} onClick={() => setTab("sources")}>
            Sources {allFiles.length > 0 && <span className="faint">{allFiles.length}</span>}
          </button>
        </div>
        {tab === "sources" && allFiles.length > 0 && (
          <div className="pj-filters">
            <select className="pj-select" value={sort} onChange={(e) => setSort(e.target.value as Sort)}>
              <option value="newest">Newest</option>
              <option value="oldest">Oldest</option>
              <option value="name">Name</option>
            </select>
            <select className="pj-select" value={origin} onChange={(e) => setOrigin(e.target.value as Origin)}>
              <option value="all">All</option>
              <option value="project">Project files</option>
              <option value="chats">From chats</option>
            </select>
            <button className="btn small" onClick={() => fileInput.current?.click()}>
              <Icon name="plus" size={13} /> Add sources
            </button>
          </div>
        )}
      </div>

      {tab === "chats" &&
        (chats.length === 0 ? (
          <div className="pj-empty">
            <b>No chats yet</b>
            <span className="muted">Chats in {project.name} will live here</span>
          </div>
        ) : (
          <div className="pj-chats">
            {chats.map((c) => (
              <div key={c.id} className="pj-chat" onClick={() => openChat(c)}>
                <span className="title">{c.title}</span>
                <span className="faint">{ago(c.updated_at)}</span>
                <button
                  className="icon-btn"
                  title="Delete chat"
                  onClick={async (e) => {
                    e.stopPropagation();
                    if (!confirm(`Delete “${c.title}”? Files attached in it stay in the project.`)) return;
                    await remove(c.id);
                    setChats((prev) => prev.filter((x) => x.id !== c.id));
                  }}
                >
                  <Icon name="trash" size={14} />
                </button>
              </div>
            ))}
          </div>
        ))}

      {tab === "sources" &&
        (allFiles.length === 0 ? (
          <div className={`pj-drop ${over ? "over" : ""}`}>
            <b>Give DocMind more context</b>
            <span className="muted">Add sources to give every chat in this project deeper context</span>
            <button className="btn small light" onClick={() => fileInput.current?.click()}>Add sources</button>
          </div>
        ) : (
          <>
            {over && <div className="pj-drop over slim">Drop to add to {project.name}</div>}
            <div className="pj-files">
              {files.map((f) => {
                const doc = docs.find((d) => d.id === f.id);
                const isOpen = rows.open.has(f.id);
                return (
                  <div key={f.id} className={`pj-file-item ${isOpen ? "open" : ""}`}>
                    <div className="pj-file">
                      <button className="pj-file-toggle" onClick={() => rows.toggle(f.id)} aria-expanded={isOpen} title={f.filename}>
                        <Icon name={isOpen ? "chevronDown" : "chevronRight"} size={13} />
                        <span className={`p-file-dot ${f.shown}`} />
                        <span className="pj-file-name">{f.filename}</span>
                        <span className="faint pj-file-meta">
                          {f.shown === "ready" ? `${f.numChunks ? `${f.numChunks} chunks · ` : ""}` : `${STAGE_TEXT[f.shown]} · `}
                          {doc?.chat_title ? `from “${doc.chat_title}”` : "project file"} · {ago(doc?.created_at ?? null)}
                        </span>
                      </button>
                      {!isActive(f) && !f.id.startsWith("tmp-") && (
                        <button className="icon-btn" title="Remove from project" onClick={() => removeFile(f.id, f.filename)}>
                          <Icon name="trash" size={14} />
                        </button>
                      )}
                    </div>
                    {isOpen && (
                      <div className="pj-file-body">
                        <PipelineView a={f} scopeLabel={`in every chat of “${project.name}”`} />
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </>
        ))}
    </div>
  );
}

export default function Page() {
  return <ProjectPage />;
}
