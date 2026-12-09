"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useState } from "react";

import { useAuth } from "@/lib/auth";
import type { Conversation, Me } from "@/lib/types";
import { chatPath, useWorkspace } from "@/lib/workspace";

import { Icon } from "./Icon";

function ConversationRow({ c, active, onOpen }: { c: Conversation; active: boolean; onOpen: () => void }) {
  const { patch, remove } = useWorkspace();
  return (
    <div className={`sb-conv ${active ? "active" : ""}`} onClick={onOpen} title={c.title}>
      <span className="title">{c.title}</span>
      <span className="actions">
        <button
          className="icon-btn"
          title={c.pinned ? "Unpin" : "Pin"}
          onClick={(e) => {
            e.stopPropagation();
            patch(c.id, { pinned: !c.pinned });
          }}
        >
          <Icon name={c.pinned ? "unpin" : "pin"} size={14} />
        </button>
        <button
          className="icon-btn"
          title="Delete"
          onClick={(e) => {
            e.stopPropagation();
            if (confirm(`Delete “${c.title}”?`)) remove(c.id);
          }}
        >
          <Icon name="trash" size={14} />
        </button>
      </span>
    </div>
  );
}

export function Sidebar({ me, onCollapse }: { me: Me | null; onCollapse: () => void }) {
  const { conversations, projects, activeId, setActiveId, setNewChatProjectId, setSearchOpen } = useWorkspace();
  const { logout } = useAuth();
  const router = useRouter();
  const path = usePathname();
  const [showPinned, setShowPinned] = useState(true);
  const [showRecents, setShowRecents] = useState(true);

  // Project chats live on their project's page; the sidebar lists standalone chats.
  const standalone = conversations.filter((c) => !c.project_id);
  const pinned = standalone.filter((c) => c.pinned);
  const recents = standalone.filter((c) => !c.pinned);
  const open = (id: string | null) => {
    if (!id) setNewChatProjectId(null);
    setActiveId(id);
    router.push(id ? chatPath(id, conversations.find((c) => c.id === id)?.project_id) : "/chat");
  };
  const initials = (me?.name || me?.email || "?")
    .split(/[\s@.]+/)
    .slice(0, 2)
    .map((s) => s[0]?.toUpperCase())
    .join("");

  return (
    <aside className="sidebar">
      <div className="sb-top">
        <span className="brand">DocMind</span>
        <button className="icon-btn" title="Hide sidebar" onClick={onCollapse}>
          <Icon name="sidebar" />
        </button>
      </div>

      <nav className="sb-menu">
        <button className="sb-item" onClick={() => open(null)}>
          <Icon name="plus" /> New chat
        </button>
        <button className="sb-item" onClick={() => setSearchOpen(true)}>
          <Icon name="search" /> Search
        </button>
        <Link href="/projects" className={`sb-item ${path === "/projects" ? "active" : ""}`}>
          <Icon name="folder" /> Projects
        </Link>
        <Link href="/documents" className={`sb-item ${path?.startsWith("/documents") ? "active" : ""}`}>
          <Icon name="file" /> Documents
        </Link>
      </nav>

      <div className="sb-scroll">
        {projects.length > 0 && (
          <>
            <div className="sb-section" style={{ cursor: "default" }}>Projects</div>
            {projects.slice(0, 6).map((p) => (
              <Link
                key={p.id}
                href={`/projects/${p.id}`}
                className={`sb-conv sb-project ${path === `/projects/${p.id}` ? "active" : ""}`}
                title={p.name}
              >
                <Icon name="folder" size={14} />
                <span className="title">{p.name}</span>
              </Link>
            ))}
            {projects.length > 6 && (
              <Link href="/projects" className="sb-conv faint" style={{ fontSize: 13 }}>
                All projects…
              </Link>
            )}
          </>
        )}
        {pinned.length > 0 && (
          <>
            <button className="sb-section" onClick={() => setShowPinned((v) => !v)}>
              Pinned <Icon name={showPinned ? "chevronDown" : "chevronRight"} size={12} />
            </button>
            {showPinned &&
              pinned.map((c) => (
                <ConversationRow key={c.id} c={c} active={c.id === activeId && !!path?.includes(`/chat/${c.id}`)} onOpen={() => open(c.id)} />
              ))}
          </>
        )}
        <button className="sb-section" onClick={() => setShowRecents((v) => !v)}>
          Recents <Icon name={showRecents ? "chevronDown" : "chevronRight"} size={12} />
        </button>
        {showRecents &&
          recents.map((c) => (
            <ConversationRow key={c.id} c={c} active={c.id === activeId && !!path?.includes(`/chat/${c.id}`)} onOpen={() => open(c.id)} />
          ))}
        {showRecents && !recents.length && <div className="faint" style={{ padding: "4px 10px", fontSize: 13 }}>No chats yet</div>}
      </div>

      <div className="sb-user">
        <span className="avatar">{initials}</span>
        <div className="who">
          <div>{me?.name || me?.email || "…"}</div>
          <div className="faint" style={{ fontSize: 12 }}>{me?.name ? me.email : ""}</div>
        </div>
        <button className="icon-btn" title="Sign out" onClick={logout}>
          <Icon name="logout" />
        </button>
      </div>
    </aside>
  );
}
