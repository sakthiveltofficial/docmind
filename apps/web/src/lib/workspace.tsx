"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

import { api, QUERY } from "./api";
import { useAuth } from "./auth";
import type { Conversation, Project } from "./types";

/** Where a chat lives: project chats under their project, standalone chats under /chat. */
export function chatPath(id: string, projectId?: string | null): string {
  return projectId ? `/projects/${projectId}/chat/${id}` : `/chat/${id}`;
}

/** Shared state between the sidebar (chats, projects) and the chat (active conversation). */
interface Workspace {
  conversations: Conversation[];
  projects: Project[];
  activeId: string | null;
  setActiveId: (id: string | null) => void;
  /** The project a NEW chat will be created in (null = a standalone chat). */
  newChatProjectId: string | null;
  setNewChatProjectId: (id: string | null) => void;
  /** A first message typed elsewhere (the project page): the chat page sends it on arrival. */
  pendingPrompt: string | null;
  setPendingPrompt: (text: string | null) => void;
  refresh: () => Promise<void>;
  refreshProjects: () => Promise<void>;
  patch: (id: string, fields: { title?: string; pinned?: boolean }) => Promise<void>;
  remove: (id: string) => Promise<void>;
  searchOpen: boolean;
  setSearchOpen: (open: boolean) => void;
}

const Ctx = createContext<Workspace | null>(null);

export function WorkspaceProvider({ children }: { children: React.ReactNode }) {
  const { user } = useAuth();
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [projects, setProjects] = useState<Project[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [newChatProjectId, setNewChatProjectId] = useState<string | null>(null);
  const [searchOpen, setSearchOpen] = useState(false);
  const [pendingPrompt, setPendingPrompt] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    const res = await api<{ conversations: Conversation[] }>(`${QUERY}/conversations?limit=200`);
    setConversations(res.conversations);
  }, []);

  const refreshProjects = useCallback(async () => {
    const res = await api<{ projects: Project[] }>(`${QUERY}/projects`);
    setProjects(res.projects);
  }, []);

  useEffect(() => {
    if (!user) return;
    refresh().catch(() => undefined);
    refreshProjects().catch(() => undefined);
  }, [user, refresh, refreshProjects]);

  const patch = useCallback(async (id: string, fields: { title?: string; pinned?: boolean }) => {
    setConversations((prev) => prev.map((c) => (c.id === id ? { ...c, ...fields } : c)));
    await api(`${QUERY}/conversations/${id}`, { method: "PATCH", json: fields });
  }, []);

  const remove = useCallback(
    async (id: string) => {
      await api(`${QUERY}/conversations/${id}`, { method: "DELETE" });
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (id === activeId) setActiveId(null);
      refreshProjects().catch(() => undefined);
    },
    [activeId, refreshProjects],
  );

  const value = useMemo(
    () => ({
      conversations,
      projects,
      activeId,
      setActiveId,
      newChatProjectId,
      setNewChatProjectId,
      pendingPrompt,
      setPendingPrompt,
      refresh,
      refreshProjects,
      patch,
      remove,
      searchOpen,
      setSearchOpen,
    }),
    [conversations, projects, activeId, newChatProjectId, refresh, refreshProjects, patch, remove, searchOpen, pendingPrompt],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useWorkspace(): Workspace {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("useWorkspace must be used inside WorkspaceProvider");
  return ctx;
}
