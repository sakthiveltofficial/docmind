"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";

import { AgentTrail } from "@/components/AgentTrail";
import { AnswerText } from "@/components/AnswerText";
import { AttachmentChip, SentAttachment } from "@/components/Attachments";
import { Icon } from "@/components/Icon";
import { RightPanel } from "@/components/RightPanel";
import { api, INGEST, QUERY, streamSSE } from "@/lib/api";
import type { AgentStep, ChatMessage, Citation, ContextUsage, ConversationDetail } from "@/lib/types";
import { ACCEPT, isActive, useUploads } from "@/lib/uploads";
import { useMe } from "@/lib/useMe";
import { chatPath, useWorkspace } from "@/lib/workspace";

const STAGE_LABEL: Record<string, string> = {
  compacting: "Compacting earlier messages",
  planning: "Planning",
  thinking: "Thinking",
  searching: "Searching your files",
  reading: "Reading",
  web: "Searching the web",
  retrieving: "Searching your documents",
  generating: "Writing the answer",
};

function ChatPage() {
  const me = useMe();
  const { activeId, setActiveId, conversations, projects, newChatProjectId, pendingPrompt, setPendingPrompt, refresh, refreshProjects, patch } =
    useWorkspace();
  const uploads = useUploads();
  const router = useRouter();
  // The URL names the chat (/chat/<id> or /projects/<pid>/chat/<id>), so a refresh keeps it.
  const routeParams = useParams<{ chatId?: string; id?: string }>();
  const routeChatId = routeParams?.chatId ?? null;
  const routeProjectId = routeParams?.id ?? null; // /projects/<id>/chat/<chatId>
  useEffect(() => {
    if (routeChatId !== activeId) setActiveId(routeChatId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [routeChatId]);
  const [conv, setConv] = useState<ConversationDetail | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [models, setModels] = useState<string[]>([]);
  const [model, setModel] = useState("");
  const [source, setSource] = useState<Citation | null>(null);
  const openSource = (c: Citation) => {
    if (c.url) {
      window.open(c.url, "_blank", "noopener,noreferrer"); // web result: open the page itself
      return;
    }
    setSource(c);
    setPanelOpen(true); // the source view lives in the side panel
  };
  const [context, setContext] = useState<ContextUsage | null>(null);
  // Docked open on wide screens; on narrow ones it is an overlay drawer, closed until asked for.
  const [panelOpen, setPanelOpen] = useState(true);
  useEffect(() => {
    if (window.matchMedia("(max-width: 1100px)").matches) setPanelOpen(false);
  }, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && window.matchMedia("(max-width: 1100px)").matches) setPanelOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const [renaming, setRenaming] = useState(false);
  const [showSummary, setShowSummary] = useState(false);
  const [dragging, setDragging] = useState(0);
  const [sentIds, setSentIds] = useState<Set<string>>(new Set());
  const fileInput = useRef<HTMLInputElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);
  const streamingId = useRef<string | null>(null);

  useEffect(() => {
    api<{ default: string; models: string[] }>(`${QUERY}/models`)
      .then((r) => {
        setModels(r.models);
        const saved = localStorage.getItem("chat-model");
        setModel(saved && r.models.includes(saved) ? saved : r.default);
      })
      .catch(() => undefined);
  }, []);

  // Checkpoints: the latest rewind, while it can still be undone.
  const [restorable, setRestorable] = useState<{ rewind_id: string; count: number } | null>(null);

  const loadConversation = useCallback(async (id: string) => {
    const res = await api<{
      conversation: ConversationDetail;
      messages: ChatMessage[];
      restorable: { rewind_id: string; count: number } | null;
    }>(`${QUERY}/conversations/${id}/messages`);
    setConv(res.conversation);
    setMessages(res.messages);
    setRestorable(res.restorable);
  }, []);

  // React to the sidebar selecting a conversation (but not to the id we just created while streaming).
  useEffect(() => {
    setSource(null);
    if (!activeId) {
      abort.current?.abort();
      setConv(null);
      setMessages([]);
      return;
    }
    if (activeId === streamingId.current) {
      streamingId.current = null; // created here a moment ago: nothing to load yet
      return;
    }
    abort.current?.abort();
    loadConversation(activeId).catch(() => {
      setActiveId(null);
      router.replace("/chat"); // deleted, or not yours
    });
  }, [activeId, loadConversation, setActiveId]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const patchLast = (p: Partial<ChatMessage> | ((m: ChatMessage) => Partial<ChatMessage>)) =>
    setMessages((prev) => {
      const copy = [...prev];
      const last = copy[copy.length - 1];
      copy[copy.length - 1] = { ...last, ...(typeof p === "function" ? p(last) : p) };
      return copy;
    });

  // Project of this chat: the loaded chat's, or the one a new chat will be created in.
  // (a chat created moment ago has no `conv` yet: fall back to the URL and the new-chat project)
  const projectId =
    conv?.project_id ??
    routeProjectId ??
    conversations.find((c) => c.id === activeId)?.project_id ??
    (activeId && activeId !== streamingId.current ? null : newChatProjectId);
  const project = projectId ? projects.find((p) => p.id === projectId) : undefined;

  // Composer chips: files attached in this chat that have not been sent with a message yet.
  const sentInThread = new Set(messages.flatMap((m) => m.attachments?.map((x) => x.id) ?? []));
  const pending = uploads.items.filter(
    (a) => a.conversationId && a.conversationId === activeId && !sentIds.has(a.id) && !sentInThread.has(a.id),
  );
  const waiting = pending.filter(isActive);

  const ensureConversation = async (): Promise<string> => {
    if (activeId) return activeId;
    const c = await api<ConversationDetail>(`${QUERY}/conversations`, {
      method: "POST",
      json: { project_id: newChatProjectId ?? undefined },
    });
    streamingId.current = c.id;
    setConv(c);
    setActiveId(c.id);
    window.history.replaceState(null, "", chatPath(c.id, c.project_id));
    refresh().catch(() => undefined);
    return c.id;
  };

  const attachFiles = async (files: File[]) => {
    if (!files.length) return;
    setPanelOpen(true); // the pipeline animation lives in the side panel
    const conversationId = await ensureConversation();
    await uploads.attach(files, { conversationId });
    if (projectId) refreshProjects().catch(() => undefined);
  };

  const send = async (override?: string) => {
    const question = (override ?? input).trim();
    const attached = pending.filter((a) => a.shown === "ready");
    // Files alone are a message too: the agents reply with an overview of what was attached.
    if ((!question && !attached.length) || busy || waiting.length) return;
    setSentIds((prev) => new Set([...prev, ...pending.map((a) => a.id)]));
    setRestorable(null);
    setInput("");
    setBusy(true);
    setSource(null);
    const userTempId = `u-${Date.now()}`;
    setMessages((prev) => [
      ...prev,
      {
        id: userTempId,
        role: "user",
        content: question,
        citations: [],
        attachments: attached.map((a) => ({ id: a.id, filename: a.filename, size_bytes: a.size })),
      },
      { id: `a-${Date.now()}`, role: "assistant", content: "", citations: [], pending: true, stage: "planning", steps: [] },
    ]);
    const ctrl = new AbortController();
    abort.current = ctrl;
    let convId = activeId;
    try {
      await streamSSE(
        `${QUERY}/chat`,
        {
          method: "POST",
          json: {
            message: question,
            conversation_id: activeId,
            project_id: activeId ? undefined : newChatProjectId ?? undefined,
            model: model || undefined,
            attachment_ids: attached.map((a) => a.id),
          },
        },
        (event, data) => {
          const d = data as Record<string, unknown>;
          if (event === "meta") {
            convId = d.conversation_id as string;
            const realId = d.user_message_id as string | undefined;
            if (realId) setMessages((ms) => ms.map((m) => (m.id === userTempId ? { ...m, id: realId } : m)));
            if (!activeId) {
              streamingId.current = convId;
              setActiveId(convId);
              window.history.replaceState(null, "", chatPath(convId, newChatProjectId));
              refresh().catch(() => undefined);
            }
          } else if (event === "compacted") {
            setConv((c) =>
              c ? { ...c, summary: d.summary as string, compacted_count: d.compacted_count as number, compactions: c.compactions + 1 } : c,
            );
          } else if (event === "status") {
            patchLast({ stage: d.stage as string, detail: (d.detail as string) ?? "" });
          } else if (event === "step") {
            patchLast((m) => ({ steps: [...(m.steps ?? []), d as unknown as AgentStep] }));
          } else if (event === "sources") {
            patchLast({ citations: d.citations as Citation[] });
          } else if (event === "token") {
            patchLast((m) => ({ content: m.content + (d.text as string), stage: "generating" }));
          } else if (event === "done") {
            patchLast({
              id: d.message_id as string,
              content: d.answer as string,
              citations: d.citations as Citation[],
              cached: d.cached as string | null,
              grounded: d.grounded as boolean,
              mode: d.mode as string,
              refusal: d.refusal as string | null,
              latency_ms: d.latency_ms as number,
              model: d.model as string,
              steps: (d.agent_steps as AgentStep[]) ?? [],
              pending: false,
            });
            if (d.context) setContext(d.context as ContextUsage);
          } else if (event === "error") {
            patchLast({ content: (d.message as string) ?? "Something went wrong.", pending: false, refusal: "error" });
          }
        },
        ctrl.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") patchLast({ content: (err as Error).message, pending: false, refusal: "error" });
    } finally {
      setBusy(false);
      refresh().catch(() => undefined);
      if (convId) {
        // pick up the server's view (titles, compaction boundary) without flicker
        api<{ conversation: ConversationDetail }>(`${QUERY}/conversations/${convId}/messages`)
          .then((r) => setConv(r.conversation))
          .catch(() => undefined);
      }
      streamingId.current = null;
    }
  };

  // A first message typed on the project page ("New chat in <project>"): send it now.
  useEffect(() => {
    if (!pendingPrompt || activeId || busy) return;
    const text = pendingPrompt;
    setPendingPrompt(null);
    send(text);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingPrompt, activeId]);

  const rewindTo = async (m: ChatMessage) => {
    if (!activeId || busy) return;
    try {
      const r = await api<{ rewind_id: string; count: number; message: string; context: ContextUsage }>(
        `${QUERY}/conversations/${activeId}/rewind`,
        { method: "POST", json: { message_id: m.id } },
      );
      await loadConversation(activeId);
      setInput(r.message); // back in the composer, ready to edit and resend
      if (r.context) setContext(r.context);
    } catch (err) {
      alert((err as Error).message);
    }
  };

  const restore = async () => {
    if (!activeId || !restorable) return;
    try {
      const r = await api<{ context: ContextUsage }>(`${QUERY}/conversations/${activeId}/restore`, {
        method: "POST",
        json: { rewind_id: restorable.rewind_id },
      });
      setInput("");
      await loadConversation(activeId);
      if (r.context) setContext(r.context);
    } catch (err) {
      alert((err as Error).message);
      await loadConversation(activeId);
    }
  };

  const feedback = async (m: ChatMessage, score: number) => {
    await api(`${QUERY}/messages/${m.id}/feedback`, { method: "POST", json: { score } });
    setMessages((prev) => prev.map((x) => (x.id === m.id ? { ...x, feedback: score } : x)));
  };

  const openDocument = async (c: Citation) => {
    const res = await api<{ url: string }>(`${INGEST}/documents/${c.doc_id}/download${c.page ? `?page=${c.page}` : ""}`);
    window.open(res.url, "_blank", "noopener");
  };

  const title = conv?.title ?? (activeId ? conversations.find((c) => c.id === activeId)?.title : null) ?? "New chat";
  const pinned = !!(activeId && conversations.find((c) => c.id === activeId)?.pinned);
  const compactedCount = conv?.compacted_count ?? 0;

  return (
    <div className={`chat ${panelOpen ? "" : "no-panel"}`}>
      <section
        className="thread"
        onDragEnter={(e) => {
          if (!e.dataTransfer.types.includes("Files")) return;
          e.preventDefault();
          setDragging((n) => n + 1);
        }}
        onDragOver={(e) => e.dataTransfer.types.includes("Files") && e.preventDefault()}
        onDragLeave={() => setDragging((n) => Math.max(0, n - 1))}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(0);
          attachFiles(Array.from(e.dataTransfer.files)).catch(() => undefined);
        }}
      >
        {dragging > 0 && (
          <div className="drop-overlay">
            <div className="drop-card">
              <Icon name="upload" size={28} />
              <b>Drop to add to this chat</b>
              <span className="muted">
                {project ? `It will also be shared with every chat in “${project.name}”.` : "Only this chat will use it."}
              </span>
            </div>
          </div>
        )}
        <header className="thread-head">
          {project && (
            <Link href={`/projects/${project.id}`} className="crumb" title="Open project">
              <Icon name="folder" size={14} /> {project.name}
              <span className="faint">/</span>
            </Link>
          )}
          {renaming && activeId ? (
            <input
              autoFocus
              className="title input"
              defaultValue={title}
              maxLength={200}
              onBlur={async (e) => {
                const v = e.target.value.trim();
                setRenaming(false);
                if (v && v !== title) {
                  await patch(activeId, { title: v });
                  setConv((c) => (c ? { ...c, title: v } : c));
                }
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                if (e.key === "Escape") setRenaming(false);
              }}
            />
          ) : (
            <button className="title" title={activeId ? "Rename" : undefined} onClick={() => activeId && setRenaming(true)}>
              {title}
            </button>
          )}
          <span style={{ flex: 1 }} />
          {activeId && (
            <button className={`icon-btn ${pinned ? "on" : ""}`} title={pinned ? "Unpin" : "Pin"} onClick={() => patch(activeId, { pinned: !pinned })}>
              <Icon name={pinned ? "unpin" : "pin"} />
            </button>
          )}
          <button className={`icon-btn ${panelOpen ? "on" : ""}`} title="Toggle side panel" onClick={() => setPanelOpen((v) => !v)}>
            <Icon name="panel" />
          </button>
        </header>

        <div className="messages">
          {!messages.length && (
            <div className="empty">
              {project ? (
                <>
                  <h2>New chat in {project.name}</h2>
                  <p className="muted">
                    Answers use the project&apos;s {project.files} file{project.files === 1 ? "" : "s"}, plus anything you
                    attach here (which is added to the project too).
                  </p>
                </>
              ) : (
                <>
                  <h2>{me?.name ? `What do you need to know, ${me.name.split(" ")[0]}?` : "Chat with your documents"}</h2>
                  <p className="muted">
                    Ask anything, or attach a document and ask about it. Answers about your files link every claim
                    to its source.
                  </p>
                  {!pending.length && (
                    <button className="drop-hint" onClick={() => fileInput.current?.click()}>
                      <Icon name="upload" size={22} />
                      <span>
                        <b>Drop a file here</b> or click to browse
                      </span>
                      <span className="faint">PDF, Word, Markdown or text · up to 50 MB</span>
                    </button>
                  )}
                </>
              )}
            </div>
          )}
          {messages.map((m, i) => (
            <div key={m.id} style={{ display: "contents" }}>
              {compactedCount > 0 && i === compactedCount && (
                <>
                  <div className="divider">
                    <button className="link-btn" onClick={() => setShowSummary((v) => !v)}>
                      {compactedCount} earlier messages compacted into a summary · {showSummary ? "hide" : "show"}
                    </button>
                  </div>
                  {showSummary && conv?.summary && <div className="summary-box">{conv.summary}</div>}
                </>
              )}
              <div className={`msg ${m.role}`}>
                {m.role === "user" && !m.id.startsWith("u-") && !busy && (
                  <button
                    className="rewind-btn"
                    title="Rewind to here: hide this message and everything after it (you can restore)"
                    onClick={() => rewindTo(m)}
                  >
                    <Icon name="rewind" size={13} /> Rewind
                  </button>
                )}
                {m.role === "user" && !!m.attachments?.length && (
                  <div className="msg-atts">
                    {m.attachments.map((a) => (
                      <SentAttachment key={a.id} filename={a.filename} size={a.size_bytes} />
                    ))}
                  </div>
                )}
                <div className={`bubble ${m.pending && m.content ? "typing" : ""}`}>
                  {m.role === "assistant" ? (
                    m.content ? (
                      <AnswerText text={m.content} citations={m.citations} onCite={openSource} />
                    ) : (
                      <div className="stage-wrap">
                        <span className="stage">
                          <span className="dots">{STAGE_LABEL[m.stage ?? "planning"] ?? "Thinking"}</span>
                          {m.detail && <span className="stage-detail">{m.detail}</span>}
                        </span>
                        <AgentTrail steps={m.steps ?? []} live />
                      </div>
                    )
                  ) : (
                    m.content
                  )}
                </div>
                {m.role === "assistant" && !m.pending && (
                  <>
                    <AgentTrail steps={m.steps ?? []} />
                    {m.citations.length > 0 && (
                      <div className="sources">
                        {m.citations.map((c) => (
                          <button key={c.point_id + c.index} className="source-chip" onClick={() => openSource(c)}>
                            [{c.index}] {c.url && <Icon name="globe" size={12} />} {c.filename}
                            {c.page ? ` · p.${c.page}` : ""}
                          </button>
                        ))}
                      </div>
                    )}
                    <div className="meta">
                      {m.cached && (
                        <span
                          className="cache-chip"
                          title={
                            m.cached === "semantic"
                              ? "Served from the answer cache: a very similar question was already answered from the same files. No agents or model call were needed."
                              : "Served from the answer cache: this exact question was already answered from the same files. No agents or model call were needed."
                          }
                        >
                          ⚡ Cached{m.cached === "semantic" ? " · similar question" : m.cached === "exact" ? " · exact match" : ""}
                        </span>
                      )}
                      {m.mode === "general" && (
                        <span className="mode-chip" title="Answered directly from general knowledge and the conversation. Your files were not used, so there are no citations.">
                          General answer · not from your documents
                        </span>
                      )}
                      {m.grounded === false && m.mode !== "general" && <span className="badge warn" title="The answer did not cite any source">unverified</span>}
                      {m.model && <span>{m.model}</span>}
                      {m.latency_ms != null && <span>{(m.latency_ms / 1000).toFixed(1)}s</span>}
                      {m.refusal !== "error" && !m.id.startsWith("a-") && (
                        <>
                          <button className="icon-btn" title="Good answer" disabled={m.feedback === 1} onClick={() => feedback(m, 1)}>
                            <Icon name="thumbUp" size={14} />
                          </button>
                          <button className="icon-btn" title="Bad answer" disabled={m.feedback === -1} onClick={() => feedback(m, -1)}>
                            <Icon name="thumbDown" size={14} />
                          </button>
                        </>
                      )}
                    </div>
                  </>
                )}
              </div>
            </div>
          ))}
          <div ref={bottom} />
        </div>

        <div className="composer-wrap">
          {restorable && (
            <div className="restore-bar">
              <Icon name="rewind" size={14} />
              <span>
                Rewound to a checkpoint · {restorable.count} message{restorable.count === 1 ? "" : "s"} hidden
              </span>
              <button className="link-btn" onClick={restore}>Restore</button>
            </div>
          )}
          <div className="composer">
            {pending.length > 0 && (
              <div className="att-row">
                {pending.map((a) => (
                  <AttachmentChip
                    key={a.id}
                    a={a}
                    focused={uploads.focusId === a.id}
                    onClick={() => {
                      uploads.setFocusId(a.id);
                      setPanelOpen(true);
                    }}
                    onRemove={() => uploads.dismiss(a.id)}
                  />
                ))}
              </div>
            )}
            <textarea
              placeholder={pending.length ? "Ask about the attached file, or press Enter for an overview…" : "Ask anything, or ask about your documents…"}
              value={input}
              rows={1}
              onChange={(e) => {
                setInput(e.target.value);
                e.target.style.height = "auto";
                e.target.style.height = `${Math.min(e.target.scrollHeight, 200)}px`;
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send();
                }
              }}
            />
            <div className="composer-bar">
              <input
                ref={fileInput}
                type="file"
                multiple
                accept={ACCEPT}
                hidden
                onChange={(e) => {
                  attachFiles(Array.from(e.target.files ?? [])).catch(() => undefined);
                  e.target.value = "";
                }}
              />
              <button className="icon-btn" title="Attach files (or drag them into the chat)" onClick={() => fileInput.current?.click()}>
                <Icon name="clip" size={18} />
              </button>
              <span className="spacer" />
              {models.length > 0 && (
                <select
                  className="model-select"
                  value={model}
                  title="Model"
                  onChange={(e) => {
                    setModel(e.target.value);
                    localStorage.setItem("chat-model", e.target.value);
                  }}
                >
                  {models.map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              )}
              {busy ? (
                <button className="send" title="Stop" onClick={() => abort.current?.abort()}>
                  <Icon name="stop" size={14} />
                </button>
              ) : (
                <button
                  className="send"
                  title={waiting.length ? "Waiting for files to finish processing" : "Send"}
                  disabled={(!input.trim() && !pending.some((a) => a.shown === "ready")) || waiting.length > 0}
                  onClick={() => send()}
                >
                  <Icon name="send" size={16} />
                </button>
              )}
            </div>
          </div>
          <div className="composer-hint">
            {waiting.length
              ? `Processing ${waiting.length} file${waiting.length > 1 ? "s" : ""}… you can type, and send once ${waiting.length > 1 ? "they are" : "it is"} ready.`
              : "Answers about your documents cite their sources. General answers are marked."}
          </div>
        </div>
      </section>

      {panelOpen && (
        <RightPanel
          conversationId={activeId}
          projectId={projectId}
          projectName={project?.name ?? null}
          context={context}
          onContextChange={setContext}
          onCompacted={() => activeId && loadConversation(activeId)}
          source={source}
          onCloseSource={() => setSource(null)}
          onOpenDocument={openDocument}
          onClose={() => setPanelOpen(false)}
        />
      )}
    </div>
  );
}

export default function Page() {
  return <ChatPage />;
}
