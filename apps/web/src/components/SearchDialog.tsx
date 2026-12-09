"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { api, QUERY } from "@/lib/api";
import type { Conversation } from "@/lib/types";
import { chatPath, useWorkspace } from "@/lib/workspace";

import { Icon } from "./Icon";

/** Search chats by title (server-side, so it also finds chats beyond the sidebar list). */
export function SearchDialog() {
  const { searchOpen, setSearchOpen, setActiveId } = useWorkspace();
  const router = useRouter();
  const [q, setQ] = useState("");
  const [results, setResults] = useState<Conversation[]>([]);

  useEffect(() => {
    if (!searchOpen) return;
    const t = setTimeout(() => {
      api<{ conversations: Conversation[] }>(`${QUERY}/conversations?limit=30&q=${encodeURIComponent(q)}`)
        .then((r) => setResults(r.conversations))
        .catch(() => setResults([]));
    }, 200);
    return () => clearTimeout(t);
  }, [q, searchOpen]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setSearchOpen(true);
      }
      if (e.key === "Escape") setSearchOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setSearchOpen]);

  if (!searchOpen) return null;
  return (
    <div className="modal-backdrop" onClick={() => setSearchOpen(false)}>
      <div className="card modal grid" style={{ gap: 10 }} onClick={(e) => e.stopPropagation()}>
        <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
          <Icon name="search" />
          <input
            autoFocus
            className="input"
            style={{ flex: 1, border: 0, outline: "none" }}
            placeholder="Search chats…"
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
          <span className="faint" style={{ fontSize: 12 }}>Esc</span>
        </div>
        <div className="search-results">
          {results.map((c) => (
            <div
              key={c.id}
              className="sb-conv"
              onClick={() => {
                setActiveId(c.id);
                setSearchOpen(false);
                router.push(chatPath(c.id, c.project_id));
              }}
            >
              <span className="title">{c.title}</span>
              <span className="faint" style={{ fontSize: 12 }}>{new Date(c.updated_at).toLocaleDateString()}</span>
            </div>
          ))}
          {!results.length && <div className="faint" style={{ padding: 10 }}>No chats found.</div>}
        </div>
      </div>
    </div>
  );
}
