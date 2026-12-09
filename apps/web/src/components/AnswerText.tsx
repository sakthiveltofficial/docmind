"use client";

import type { ReactNode } from "react";
import type { Citation } from "@/lib/types";

/**
 * Renders an answer's markdown and turns [n] markers into clickable citation chips.
 *
 * Blocks: headings, paragraphs, bullet / numbered / nested lists, tables (GFM), fenced code,
 * block quotes and rules. Inline: bold, italic, strikethrough, code, links (http/https only).
 * It is tolerant of a half-streamed answer: an unfinished table or code fence still renders.
 *
 * Built as React elements, never innerHTML: answers quote document text, and documents are
 * user-supplied, so raw HTML in them must stay inert text.
 */
export function AnswerText({
  text,
  citations,
  onCite,
}: {
  text: string;
  citations: Citation[];
  onCite: (c: Citation) => void;
}) {
  const inline = (s: string, key: string) => renderInline(s, key, citations, onCite);
  return <div className="md">{renderBlocks(text.replace(/\r\n/g, "\n").split("\n"), "b", inline)}</div>;
}

type Inline = (s: string, key: string) => ReactNode[];

const FENCE = /^\s*(```|~~~)\s*([\w+-]*)\s*$/;
const HEADING = /^\s*(#{1,6})\s+(.*?)\s*#*\s*$/;
const RULE = /^\s*([-*_])(\s*\1){2,}\s*$/;
const QUOTE = /^\s*>\s?/;
const LIST = /^(\s*)([-*+•]|\d{1,3}[.)])\s+(.*)$/;
const TABLE_SEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
const isTableRow = (l: string) => /^\s*\|.*\|\s*$/.test(l) || (l.includes("|") && l.trim().startsWith("|"));

function startsBlock(line: string, next: string | undefined): boolean {
  return (
    FENCE.test(line) ||
    HEADING.test(line) ||
    RULE.test(line) ||
    QUOTE.test(line) ||
    LIST.test(line) ||
    (isTableRow(line) && next !== undefined && TABLE_SEP.test(next))
  );
}

function renderBlocks(lines: string[], prefix: string, inline: Inline): ReactNode[] {
  const out: ReactNode[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const key = `${prefix}${i}`;
    if (!line.trim()) {
      i++;
      continue;
    }

    const fence = line.match(FENCE);
    if (fence) {
      const body: string[] = [];
      i++;
      while (i < lines.length && !FENCE.test(lines[i])) body.push(lines[i++]);
      i++; // closing fence (absent while streaming: fine)
      out.push(
        <div key={key} className="md-code">
          {fence[2] && <span className="md-code-lang">{fence[2]}</span>}
          <pre>
            <code>{body.join("\n")}</code>
          </pre>
        </div>,
      );
      continue;
    }

    const heading = line.match(HEADING);
    if (heading) {
      const level = Math.min(heading[1].length, 4);
      out.push(
        <p key={key} className={`md-h md-h${level}`} role="heading" aria-level={level + 1}>
          {inline(heading[2], key)}
        </p>,
      );
      i++;
      continue;
    }

    if (RULE.test(line)) {
      out.push(<hr key={key} />);
      i++;
      continue;
    }

    if (isTableRow(line) && i + 1 < lines.length && TABLE_SEP.test(lines[i + 1])) {
      const head = splitRow(line);
      const align = splitRow(lines[i + 1]).map((c) => (c.startsWith(":") && c.endsWith(":") ? "center" : c.endsWith(":") ? "right" : undefined));
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) rows.push(splitRow(lines[i++]));
      out.push(
        <div key={key} className="md-table">
          <table>
            <thead>
              <tr>
                {head.map((c, j) => (
                  <th key={j} style={{ textAlign: align[j] }}>
                    {inline(c, `${key}h${j}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={ri}>
                  {head.map((_, j) => (
                    <td key={j} style={{ textAlign: align[j] }}>
                      {inline(r[j] ?? "", `${key}r${ri}c${j}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    if (QUOTE.test(line)) {
      const body: string[] = [];
      while (i < lines.length && QUOTE.test(lines[i])) body.push(lines[i++].replace(QUOTE, ""));
      out.push(<blockquote key={key}>{renderBlocks(body, `${key}q`, inline)}</blockquote>);
      continue;
    }

    if (LIST.test(line)) {
      const [node, next] = renderList(lines, i, key, inline);
      out.push(node);
      i = next;
      continue;
    }

    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && (para.length === 0 || !startsBlock(lines[i], lines[i + 1]))) {
      para.push(lines[i].trim());
      i++;
    }
    out.push(<p key={key}>{inline(para.join(" "), key)}</p>);
  }
  return out;
}

/** A list starting at `start`, with deeper-indented items nested inside the item above. */
function renderList(lines: string[], start: number, key: string, inline: Inline): [ReactNode, number] {
  const first = lines[start].match(LIST)!;
  const indent = first[1].length;
  const ordered = /\d/.test(first[2]);
  const items: ReactNode[] = [];
  let i = start;
  while (i < lines.length) {
    const m = lines[i].match(LIST);
    if (!m || m[1].length < indent || /\d/.test(m[2]) !== ordered) {
      if (!m && lines[i].trim() && /^\s{2,}/.test(lines[i]) && items.length) {
        i++; // a wrapped continuation line of the previous item: keep it in the list
        continue;
      }
      break;
    }
    if (m[1].length > indent) break;
    const itemKey = `${key}i${i}`;
    const children: ReactNode[] = [inline(m[3], itemKey)];
    i++;
    // continuation lines and nested lists belong to this item
    const cont: string[] = [];
    while (i < lines.length && lines[i].trim() && !LIST.test(lines[i]) && /^\s{2,}/.test(lines[i])) cont.push(lines[i++].trim());
    if (cont.length) children.push(" ", ...inline(cont.join(" "), `${itemKey}c`));
    while (i < lines.length) {
      const sub = lines[i].match(LIST);
      if (!sub || sub[1].length <= indent) break;
      const [node, next] = renderList(lines, i, `${itemKey}n`, inline);
      children.push(node);
      i = next;
    }
    items.push(<li key={itemKey}>{children}</li>);
    // a blank line between items keeps the list going
    if (i < lines.length && !lines[i].trim() && i + 1 < lines.length) {
      const after = lines[i + 1].match(LIST);
      if (after && after[1].length === indent && /\d/.test(after[2]) === ordered) i++;
    }
  }
  const startAt = ordered ? Number(first[2].replace(/\D/g, "")) : undefined;
  return [
    ordered ? (
      <ol key={key} start={startAt && startAt !== 1 ? startAt : undefined}>
        {items}
      </ol>
    ) : (
      <ul key={key}>{items}</ul>
    ),
    i,
  ];
}

function splitRow(line: string): string[] {
  let s = line.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|") && !s.endsWith("\\|")) s = s.slice(0, -1);
  return s.split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, "|"));
}

// **bold**, *italic* / _italic_, ~~strike~~, `code`, [text](https://…), [n] citations.
// Unclosed markers (mid-stream) stay literal.
const TOKEN = /(\*\*[^*\n]+\*\*|__[^_\n]+__|`[^`\n]+`|~~[^~\n]+~~|\[[^\]\n]+\]\(https?:\/\/[^)\s]+\)|\*[^*\n]+\*|(?<![\w])_[^_\n]+_(?![\w])|\[\d{1,3}\](?:\[\d{1,3}\])*)/g;

function renderInline(s: string, key: string, citations: Citation[], onCite: (c: Citation) => void): ReactNode[] {
  return s.split(TOKEN).map((part, j) => {
    const k = `${key}-${j}`;
    if (!part) return null;
    if (/^(\[\d{1,3}\])+$/.test(part)) {
      const nums = [...part.matchAll(/\[(\d{1,3})\]/g)].map((m) => Number(m[1]));
      return (
        <span key={k} className="cites">
          {nums.map((n, x) => {
            const c = citations.find((y) => y.index === n);
            if (!c) return <span key={x}>[{n}]</span>;
            return (
              <span key={x} className="cite" title={`${c.filename}${c.page ? ` · p.${c.page}` : ""}`} onClick={() => onCite(c)}>
                {c.index}
              </span>
            );
          })}
        </span>
      );
    }
    const link = part.match(/^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/);
    if (link)
      return (
        <a key={k} href={link[2]} target="_blank" rel="noopener noreferrer nofollow">
          {renderInline(link[1], k, citations, onCite)}
        </a>
      );
    if ((part.startsWith("**") && part.endsWith("**")) || (part.startsWith("__") && part.endsWith("__")))
      if (part.length > 4) return <strong key={k}>{renderInline(part.slice(2, -2), k, citations, onCite)}</strong>;
    if (part.startsWith("~~") && part.endsWith("~~") && part.length > 4) return <del key={k}>{renderInline(part.slice(2, -2), k, citations, onCite)}</del>;
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) return <code key={k}>{part.slice(1, -1)}</code>;
    if (part.length > 2 && ((part.startsWith("*") && part.endsWith("*")) || (part.startsWith("_") && part.endsWith("_"))))
      return <em key={k}>{renderInline(part.slice(1, -1), k, citations, onCite)}</em>;
    return <span key={k}>{part}</span>;
  });
}
