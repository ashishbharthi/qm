import { MAX_LLM_REQUEST_BYTES } from "../core/attachments.ts";
import type { Item } from "../sessions/items.ts";
import { visibleMessages } from "../sessions/session-share.ts";
import { countTokensUntilOverBudget } from "../util/tokens.ts";
import { HISTORY_BUDGET_DEFAULT_TOKENS } from "../model/pi-models.ts";
import { marked } from "marked";
import { isPullKey } from "./pull-watch.ts";
import { hashId } from "../util/crypto.ts";
import { numericChoice } from "./merge-choices.ts";
import { MergeDecisionError } from "./merge-intent.ts";

const tooLong = { why: "the selected evidence exceeds the policy model's history budget" } as const;
type Messages = ReturnType<typeof visibleMessages>;
type Report = { digest: string; bytes: number };
interface HistoryIndex {
  boundary: number;
  messages: Messages;
  links: Map<number, string[]>;
  archived: Map<number, Report>;
}
export type HistoryPage =
  { earlier: Item[]; shown: Messages; interrupted: boolean } | { prefix: HistoryIndex } | { why: string };

export async function projectEvidence(
  reply: Item,
  pages: AsyncIterable<HistoryPage>,
  budget = HISTORY_BUDGET_DEFAULT_TOKENS,
  prior?: readonly Item[],
  nonPersonal: readonly Item[] = [],
) {
  const blocks: Messages[] = [];
  const restrictions: string[] = [];
  const links = new Map<number, string[]>();
  const archived = new Map<number, Report>();
  const literal = new Set<string>();
  linkedPulls(reply.text ?? "", literal);
  let interrupted = false;
  let overflow = false;
  let recent = true;
  let remaining = budget;
  const firstReply = prior?.[0]?.seq ?? reply.seq;
  for await (const page of pages) {
    if ("why" in page) return page;
    if ("prefix" in page) {
      if (recent || page.prefix.messages.length + blocks.reduce((n, b) => n + b.length, 0) > budget) return tooLong;
      blocks.push(page.prefix.messages);
      for (const { role, sourceSeq } of page.prefix.messages) {
        if (role !== "assistant") continue;
        links.set(sourceSeq, page.prefix.links.get(sourceSeq)!);
        const report = page.prefix.archived.get(sourceSeq);
        if (report) archived.set(sourceSeq, report);
      }
      continue;
    }
    interrupted ||= page.interrupted;
    const { earlier, shown } = page;
    if (earlier.length) {
      for (const { text } of visibleMessages(earlier).reverse()) {
        restrictions.push(text);
      }
    }
    for (let i = shown.length - 1; i >= 0; i--) {
      const message = shown[i]!;
      const { role, text, sourceSeq } = message;
      if (role === "assistant") links.set(sourceSeq, linkedPulls(text));
      if (recent && (role !== "user" || sourceSeq < firstReply)) {
        remaining -= countTokensUntilOverBudget(text, remaining);
        if (remaining < 0) {
          if (!numericChoice(reply.text ?? "").single) return tooLong;
          overflow = true;
        }
        if (overflow || (role === "user" && message.turnId)) recent = false;
      }
      if (!recent && role === "assistant" && text) {
        archived.set(sourceSeq, { digest: hashId([text], 64), bytes: Buffer.byteLength(text) });
        message.text = "";
      }
    }
    if (shown.length) blocks.push(shown);
  }
  restrictions.reverse();
  const context = blocks
    .reverse()
    .flat()
    .sort((a, b) => a.deliveredSeq - b.deliveredSeq);
  const continuous =
    !prior?.length ||
    (context.length >= prior.length &&
      context
        .slice(-prior.length)
        .every((message, i) => message.role === "user" && message.sourceSeq === prior[i]!.seq));
  const questionRunId = context.findLast((message) => message.role === "assistant")?.turnId ?? reply.turnId!;
  let opening = 0;
  const dialogue = context.map((m, index) => {
    if (m.role === "user" && m.turnId) opening = index;
    return { ...m, opening };
  });
  const updates = nonPersonal.length
    ? JSON.stringify(
        [
          ...(prior ?? []).map(({ seq, text }) => ({ seq, person: text })),
          ...nonPersonal.map(({ seq, text }) => ({
            seq,
            position: seq < reply.seq ? "before reply" : "after reply",
            update: text,
          })),
        ].sort((a, b) => a.seq - b.seq),
      )
    : "";
  const fingerprint = hashId(
    [
      updates,
      JSON.stringify(restrictions),
      ...dialogue.map((m) =>
        JSON.stringify([m.sourceSeq, m.turnId, m.role, archived.get(m.sourceSeq)?.digest ?? m.text]),
      ),
    ],
    64,
  );
  if (continuous && prior?.length) {
    const replies = dialogue.splice(-prior.length);
    while (replies.length && replies.at(-1)!.text === reply.text) replies.pop();
    for (let i = 0; i < replies.length;) {
      const first = replies[i]!;
      let end = i + 1;
      while (end < replies.length && replies[end]!.text === first.text) end++;
      dialogue.push(end - i === 1 ? first : { ...first, text: `[repeated ${end - i} times] ${first.text}` });
      i = end;
    }
  }
  if (prior?.length && !overflow) {
    for (const message of dialogue) {
      if (message.role !== "user" || message.sourceSeq < firstReply) continue;
      remaining -= countTokensUntilOverBudget(message.text, remaining);
      if (remaining < 0) {
        if (!numericChoice(reply.text ?? "").single) return tooLong;
        overflow = true;
        break;
      }
    }
  }
  const focus = async (
    reload: (seqs: number[]) => Promise<Map<number, string>>,
    latest: number,
    reports?: ReadonlySet<number>,
    subjects?: ReadonlySet<number>,
    {
      verified,
      comparison,
      beforeSeq = Infinity,
    }: {
      verified?: ReadonlyMap<number, number | undefined>;
      comparison?: boolean;
      beforeSeq?: number | undefined;
    } = {},
  ) => {
    const selected = (opening: number) => opening >= latest || subjects?.has(opening) || reports?.has(opening);
    const messages = dialogue.filter(
      (m) => m.sourceSeq < beforeSeq && (selected(m.opening) || ((reports || comparison) && m.role === "user")),
    );
    const missing = messages.filter((m) => archived.has(m.sourceSeq) && !m.text);
    if (missing.reduce((n, m) => n + archived.get(m.sourceSeq)!.bytes, 0) > MAX_LLM_REQUEST_BYTES)
      throw new MergeDecisionError(tooLong.why);
    const texts = await reload(missing.map((m) => m.sourceSeq));
    for (const message of missing) {
      const text = texts.get(message.sourceSeq);
      if (!text || hashId([text], 64) !== archived.get(message.sourceSeq)!.digest)
        throw new MergeDecisionError("the selected report changed or disappeared");
    }
    const lines: string[] = [];
    const prior: (string | { prefix: string; suffixes: number[] })[] = reports ? [...restrictions] : [];
    let previousPrefix: string | undefined;
    const remember = (text: string, opening: number) => {
      const number = verified?.get(opening);
      const prefix = number && text.endsWith(`#${number}`) ? text.slice(0, -String(number).length) : undefined;
      const last = prior.at(-1);
      if (number && prefix && prefix === previousPrefix && last) {
        if (typeof last === "string")
          prior[prior.length - 1] = { prefix, suffixes: [Number(last.slice(prefix.length)), number] };
        else last.suffixes.push(number);
      } else prior.push(text);
      previousPrefix = prefix;
    };
    const flush = () => {
      if (prior.length)
        lines.push(
          `Earlier instructions from this person (intervening reports omitted; join each prefix to each suffix in order, one message per suffix): ${JSON.stringify(prior)}`,
        );
      prior.length = 0;
      previousPrefix = undefined;
    };
    for (const m of messages) {
      if (!selected(m.opening)) remember(m.text, m.opening);
      else {
        flush();
        lines.push(`${m.role === "assistant" ? "QM" : "Person"}: ${texts.get(m.sourceSeq) ?? m.text}`);
      }
    }
    flush();
    if (reports && updates)
      lines.push(
        `Turn order (person: earlier messages above; update: non-personal, restrictions only, not consent): ${updates}`,
      );
    const text = lines.join("\n\n");
    if (Buffer.byteLength(text) > MAX_LLM_REQUEST_BYTES || countTokensUntilOverBudget(text, budget) > budget)
      throw new MergeDecisionError(tooLong.why);
    return text;
  };
  return {
    why: undefined,
    prefix:
      opening > 0 && context.length <= budget && !interrupted
        ? { boundary: context[opening]!.sourceSeq, messages: context.slice(0, opening), links, archived }
        : undefined,
    links,
    fingerprint,
    literal,
    overflow,
    replyOpening: context.length,
    continuous,
    interrupted,
    focus,
    questionRunId,
    latestOpening: opening,
    posts: dialogue.filter((m) => m.role === "assistant"),
  };
}

function linkedPulls(text: string, literal?: Set<string>) {
  const links: string[] = [];
  marked.walkTokens(marked.lexer(text), (token) => {
    if (token.type !== "link" || !token.text.trim()) return;
    const url = URL.parse(token.href);
    if (url?.origin !== "https://github.com") return;
    const [, owner, repo, resource, number, extra] = url.pathname.toLowerCase().split("/");
    if (resource !== "pull" || !number || extra !== undefined) return;
    const ref = `${owner}/${repo}#${number}`;
    if (!isPullKey(`github.com/${ref}`)) return;
    links.push(ref);
    if (token.text === url.href) literal?.add(ref);
  });
  return links;
}
