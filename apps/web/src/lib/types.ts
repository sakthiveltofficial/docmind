export type DocStatus =
  | "pending_upload"
  | "queued"
  | "parsing"
  | "chunking"
  | "embedding"
  | "indexing"
  | "ready"
  | "failed"
  | "duplicate"
  | "deleting"
  | "deleted";

export interface DocumentItem {
  id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  status: DocStatus;
  error: string | null;
  owner_id: string;
  version: number;
  num_pages: number;
  num_chunks: number;
  /** sections (heading-tree nodes) the chunker found; 0 = no headings, split by paragraph */
  num_sections?: number;
  embedding_model: string | null;
  duplicate_of: string | null;
  created_at: string | null;
  conversation_id: string | null;
  project_id: string | null;
  chat_title: string | null;
  project_name: string | null;
}

export interface Me {
  user_id: string;
  email: string;
  name: string;
}

export interface Project {
  id: string;
  name: string;
  description: string;
  chats: number;
  files: number;
  created_at: string | null;
  updated_at: string | null;
}

export interface Citation {
  index: number;
  doc_id: string;
  filename: string;
  page: number | null;
  section: string | null;
  point_id: string;
  snippet: string;
  score: number;
  url?: string | null; // web results from the research agent
  kind?: "file" | "web" | "workspace";
}

export interface AgentStep {
  agent: string; // "rag" | "research"
  action: string; // "search" | "read" | "web_search" | "finish"
  input: string;
  found: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  cached?: string | null | boolean;
  grounded?: boolean;
  /** "documents": cited answer from the files / web. "general": direct answer, no sources. */
  mode?: string;
  refusal?: string | null;
  latency_ms?: number | null;
  feedback?: number | null;
  model?: string;
  pending?: boolean;
  stage?: string;
  detail?: string;
  steps?: AgentStep[];
  attachments?: { id: string; filename: string; size_bytes?: number }[];
}

export interface Conversation {
  id: string;
  title: string;
  project_id: string | null;
  pinned: boolean;
  updated_at: string;
}

export interface ConversationDetail extends Conversation {
  summary: string;
  compacted_count: number;
  compactions: number;
}

export interface ContextUsage {
  window: number;
  threshold: number;
  used: number;
  free: number;
  used_pct: number;
  needs_compaction: boolean;
  system: number;
  instructions: number;
  memory: number;
  summary: number;
  messages: number;
  sources_reserved: number;
  output_reserved: number;
  compacted_count?: number;
  compactions?: number;
  memories_in_context?: number;
  documents?: { ready: number; processing: number; failed: number };
}

export interface UserSettings {
  instructions: string;
  memory_enabled: boolean;
  memory_available: boolean;
  auto_compact_tokens: number | null;
  auto_compact_options: number[];
  context_window: number;
  auto_threshold: number;
}

export interface MemoryItem {
  id: string;
  content: string;
  source: "manual" | "auto";
  conversation_id: string | null;
  created_at: string;
}
