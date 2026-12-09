import type { DocStatus } from "@/lib/types";

const WORKING: DocStatus[] = ["queued", "parsing", "chunking", "embedding", "indexing", "deleting"];

export function StatusBadge({ status, error }: { status: DocStatus; error?: string | null }) {
  const cls =
    status === "ready" ? "ready" : status === "failed" ? "failed" : WORKING.includes(status) ? "working" : "warn";
  return (
    <span className={`badge ${cls}`} title={error ?? undefined}>
      {WORKING.includes(status) ? `${status}…` : status.replace("_", " ")}
    </span>
  );
}
