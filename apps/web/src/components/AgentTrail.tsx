"use client";

import type { AgentStep } from "@/lib/types";

const VERB: Record<string, string> = {
  search: "Searched",
  read: "Read",
  web_search: "Searched the web for",
  finish: "Chose",
};

const AGENT: Record<string, string> = { supervisor: "Supervisor", rag: "RAG agent", research: "Research agent", memory: "Memory" };

function line(s: AgentStep) {
  if (s.action === "recall")
    return `Recalled ${s.found} earlier message${s.found === 1 ? "" : "s"} from the compacted part of this chat`;
  if (s.action === "general") return "No files or web needed: answering directly";
  if (s.action === "workspace") return "Checked this chat's workspace: project, files and where they came from";
  if (s.action === "finish") return `${VERB.finish} ${s.found} passage${s.found === 1 ? "" : "s"} as evidence`;
  const what = s.action === "read" ? s.input : `“${s.input}”`;
  const found = s.action === "read" ? `${s.found} passages` : `${s.found} result${s.found === 1 ? "" : "s"}`;
  return `${VERB[s.action] ?? s.action} ${what} · ${found}`;
}

function summary(steps: AgentStep[]) {
  const n = (a: string) => steps.filter((s) => s.action === a).length;
  const parts = [
    n("search") && `${n("search")} search${n("search") > 1 ? "es" : ""}`,
    n("read") && `${n("read")} file read${n("read") > 1 ? "s" : ""}`,
    n("web_search") && `${n("web_search")} web search${n("web_search") > 1 ? "es" : ""}`,
    n("workspace") && "workspace",
    n("general") && "answered directly",
    n("recall") && "recalled earlier messages",
  ].filter(Boolean);
  const agents = Array.from(new Set(steps.map((s) => AGENT[s.agent] ?? s.agent)));
  return `${agents.join(" + ")}: ${parts.join(", ") || "no tools used"}`;
}

/** What the agents did for an answer: live while it streams, folded once it is done. */
export function AgentTrail({ steps, live }: { steps: AgentStep[]; live?: boolean }) {
  if (!steps.length) return null;
  const list = (
    <ol className="trail-list">
      {steps.map((s, i) => (
        <li key={i} className={`trail-${s.action}`}>
          <span className="trail-agent">{AGENT[s.agent] ?? s.agent}</span>
          {line(s)}
        </li>
      ))}
    </ol>
  );
  if (live) return <div className="trail live">{list}</div>;
  return (
    <details className="trail">
      <summary>{summary(steps)}</summary>
      {list}
    </details>
  );
}
