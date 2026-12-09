"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Icon } from "@/components/Icon";
import { api, QUERY } from "@/lib/api";
import type { Project } from "@/lib/types";
import { useWorkspace } from "@/lib/workspace";

function NewProjectDialog({ onClose }: { onClose: () => void }) {
  const { refreshProjects } = useWorkspace();
  const router = useRouter();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const create = async () => {
    setSaving(true);
    setError(null);
    try {
      const p = await api<Project>(`${QUERY}/projects`, { method: "POST", json: { name: name.trim(), description } });
      await refreshProjects();
      router.push(`/projects/${p.id}`);
    } catch (e) {
      setError((e as Error).message);
      setSaving(false);
    }
  };
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="card modal grid" onClick={(e) => e.stopPropagation()}>
        <h2>New project</h2>
        <p className="hint">
          A project keeps a shared set of files. Every chat you start inside it can answer from all of them.
        </p>
        <label className="grid" style={{ gap: 6 }}>
          <span>Name</span>
          <input
            autoFocus
            className="input"
            maxLength={120}
            placeholder="e.g. Q3 vendor contracts"
            value={name}
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && name.trim() && create()}
          />
        </label>
        <label className="grid" style={{ gap: 6 }}>
          <span>
            What is it about? <span className="faint">(optional)</span>
          </span>
          <textarea className="input" rows={3} maxLength={2000} value={description} onChange={(e) => setDescription(e.target.value)} />
        </label>
        {error && <div className="error">{error}</div>}
        <div className="row" style={{ justifyContent: "flex-end", gap: 8 }}>
          <button className="btn" onClick={onClose}>Cancel</button>
          <button className="btn primary" disabled={!name.trim() || saving} onClick={create}>
            {saving ? "Creating…" : "Create project"}
          </button>
        </div>
      </div>
    </div>
  );
}

function ProjectsPage() {
  const { projects } = useWorkspace();
  const [creating, setCreating] = useState(false);
  return (
    <div className="page">
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 18 }}>
        <div>
          <h1 style={{ margin: 0 }}>Projects</h1>
          <p className="muted" style={{ margin: "4px 0 0" }}>Shared files, many chats.</p>
        </div>
        <button className="btn primary" onClick={() => setCreating(true)}>
          <Icon name="plus" size={14} /> New project
        </button>
      </div>
      {projects.length === 0 ? (
        <div className="card empty-card">
          <Icon name="folder" size={28} />
          <h3>No projects yet</h3>
          <p className="muted">
            Create a project, add the documents it is about, then start as many chats as you like. They all share the
            project&apos;s files.
          </p>
          <button className="btn primary" onClick={() => setCreating(true)}>Create your first project</button>
        </div>
      ) : (
        <div className="proj-grid">
          {projects.map((p) => (
            <Link key={p.id} href={`/projects/${p.id}`} className="card proj-card">
              <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
                <Icon name="folder" />
                <b className="proj-name">{p.name}</b>
              </div>
              {p.description && <p className="muted proj-desc">{p.description}</p>}
              <div className="faint proj-meta">
                {p.files} file{p.files === 1 ? "" : "s"} · {p.chats} chat{p.chats === 1 ? "" : "s"}
              </div>
            </Link>
          ))}
        </div>
      )}
      {creating && <NewProjectDialog onClose={() => setCreating(false)} />}
    </div>
  );
}

export default function Page() {
  return <ProjectsPage />;
}
