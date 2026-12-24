import { isDeepStrictEqual } from "node:util";
import { samePerson } from "../directory/person.ts";
import type { Run } from "../runs/run-store.ts";
import { messageRevision } from "../sessions/message-revisions.ts";
import { isHidden, isOverheard, isUserItem, messageTs, typedBy, type Item } from "../sessions/items.ts";
import { assistantText, backwardMessages, type visibleMessages } from "../sessions/session-share.ts";
import type { SessionStore } from "../sessions/session-store.ts";
import type { Tenant } from "../tenants/context.ts";
import { withAbort } from "../util/async.ts";
import { HISTORY_BUDGET_DEFAULT_TOKENS } from "../model/pi-models.ts";
import { hashId } from "../util/crypto.ts";
import { MergeDecisionError } from "./merge-intent.ts";

import { projectEvidence, type HistoryPage } from "./merge-evidence.ts";

export const CHAT_PAGE = 50;
export const interruptedReply =
  "another message was delivered between replies; cannot verify whether the proposal changed";

export function interveningDelivery(messages: ReturnType<typeof visibleMessages>, seq: number, at: number) {
  return messages.some((m) => m.role === "assistant" && (m.deliveredSeq > seq || m.deliveredAt > at));
}
export const expired = {
  why: "the submission deadline elapsed or the request was cancelled while checking history",
} as const;
export type History = { sessionId: string; reply: Item };
export type HistoryWindow = { deadline: number; signal?: AbortSignal | undefined };
const stopped = ({ deadline, signal }: HistoryWindow) => signal?.aborted || Date.now() >= deadline;

export async function readHistory<T>(window: HistoryWindow, read: () => Promise<T>) {
  if (stopped(window)) return;
  try {
    const result = await withAbort(read, window.signal);
    if (!stopped(window)) return result;
  } catch (error) {
    if (!window.signal?.aborted) throw error;
  }
}

export const spoke = (item: Item): boolean => isUserItem(item) && !isHidden(item) && !isOverheard(item);

export function hasChatAttachments(item: Item) {
  const files = item.body.attachments;
  return files != null && (!Array.isArray(files) || files.length > 0);
}

export function historyWindow(deadline: number, disconnect?: AbortSignal) {
  const timeout = AbortSignal.timeout(Math.max(0, deadline - Date.now()));
  return { deadline, signal: disconnect ? AbortSignal.any([disconnect, timeout]) : timeout };
}

export async function recordedReply(
  sessions: Pick<SessionStore, "getByThread" | "getItems">,
  { sessionId, id, turnUserSeq }: Pick<Run, "sessionId" | "id" | "turnUserSeq">,
  window: HistoryWindow,
) {
  if (turnUserSeq == null) return { why: "the reply has no recorded turn boundary" } as const;
  const session = await readHistory(window, () => sessions.getByThread(sessionId));
  if (!session) return stopped(window) ? expired : ({ why: "the original conversation is unavailable" } as const);
  const items = await readHistory(window, () =>
    sessions.getItems(session.id, {
      turnId: id,
      seqs: [turnUserSeq],
      messagesOnly: true,
      sinceClear: true,
      signal: window.signal,
    }),
  );
  if (!items) return expired;
  const [reply] = items;
  if (!reply || !spoke(reply)) return { why: "the original reply is not a visible personal message" } as const;
  return { sessionId: session.id, reply, why: undefined };
}

type Projection = Extract<Awaited<ReturnType<typeof projectEvidence>>, { posts: unknown }>;
const projections = new WeakMap<
  Pick<SessionStore, "getItems">,
  {
    key: string;
    value: WeakRef<Projection>;
    scope: string;
    reusable: boolean;
  }
>();

export async function chatBefore(
  sessions: Pick<SessionStore, "getItems"> & Partial<Pick<SessionStore, "latestItemSeq">>,
  {
    sessionId,
    reply,
    prior,
    at,
    originalAt = at,
    nonPersonal = [],
  }: History & { prior?: readonly Item[]; at?: number; originalAt?: number; nonPersonal?: readonly Item[] },
  {
    budget,
    deadline = Infinity,
    signal,
    tenant,
  }: {
    budget?: number;
    tenant?: Tenant;
  } & Partial<HistoryWindow> = {},
) {
  const window = { deadline, signal };
  const speaker = typedBy(reply);
  const scope = JSON.stringify([tenant?.id, sessionId, speaker, budget, at, originalAt]);
  const rowBudget = budget ?? HISTORY_BUDGET_DEFAULT_TOKENS;
  let reusable = !!speaker && reply.seq <= rowBudget && !prior?.length && !nonPersonal.length;
  for (const item of nonPersonal) {
    if (
      item.kind !== "SteeringMessage" ||
      !spoke(item) ||
      !item.author ||
      (item.body.speakerId != null && !samePerson(typedBy(item), item.author))
    )
      return { why: "cannot verify who gave an earlier instruction" } as const;
    if (hasChatAttachments(item)) return { why: "cannot verify restrictions in a steering attachment" } as const;
  }
  async function* pages(): AsyncGenerator<HistoryPage, void, void> {
    const expected = new Map(prior?.map((item) => [item.seq, item]));
    const updates = new Map(nonPersonal.filter((item) => item.seq < reply.seq).map((item) => [item.seq, item]));
    const otherSpeaker = (item: Item) => speaker && spoke(item) && !samePerson(typedBy(item), speaker);
    let pastSpeaker = false;
    const project = backwardMessages(reply.seq);
    const revisions = new Map<string, Item[]>();
    const instructions: Item[] = [];
    let rows = rowBudget + expected.size + updates.size;
    for (let beforeSeq = reply.seq; ;) {
      const limit = Math.min(CHAT_PAGE, rows + 1);
      const page = await readHistory(window, () =>
        sessions.getItems(sessionId, {
          beforeSeq,
          signal,
          sinceClear: beforeSeq === reply.seq || pastSpeaker,
          messagesOnly: pastSpeaker ? "instructions" : "chat",
          limit,
        }),
      );
      if (!page) return yield expired;
      rows -= page.length;
      if (rows < 0) return yield { why: "the history budget cannot cover the conversation" };
      reusable &&= !page.some(
        (item) =>
          item.kind === "Retraction" ||
          (spoke(item) && (typedBy(item) !== speaker || (item.author != null && item.author !== speaker))),
      );
      const prefix = reusable && cached?.scope === scope && cached.reusable ? indexed?.prefix : undefined;
      const cut = prefix
        ? page.findIndex((item) => item.seq === prefix.boundary && item.kind === "UserMessage" && spoke(item))
        : -1;
      if (cut >= 0) page.splice(0, cut);
      const first = page[0]?.seq;
      if (updates.size)
        for (const [i, item] of page.entries()) {
          if (!updates.has(item.seq)) continue;
          if (!isDeepStrictEqual(updates.get(item.seq), item)) return yield { why: "the steering history changed" };
          updates.delete(item.seq);
          page[i] = { ...item, hidden: true };
        }
      if (first !== undefined && first >= beforeSeq)
        return yield { why: "the conversation history is incomplete" } as const;
      if (page.some((item) => spoke(item) && item.author != null && !samePerson(item.author, typedBy(item))))
        return yield { why: "cannot verify who gave an earlier instruction" } as const;
      if (page.some((item) => spoke(item) && !otherSpeaker(item) && hasChatAttachments(item)))
        return yield { why: "cannot verify restrictions in an earlier attachment from this person" } as const;
      const boundary: number = pastSpeaker
        ? page.length
        : page.findLastIndex((item) => item.kind === "Retraction" || otherSpeaker(item));
      pastSpeaker ||= boundary >= 0;
      for (let i = Math.min(boundary, page.length - 1); i >= 0; i--) {
        const item = page[i]!;
        if (item.kind === "Retraction") {
          const change = messageRevision(item);
          if (!change || isHidden(item)) return yield { why: "incomplete message revision" };
          if (change.sourceRole === "agent") continue;
          if (!change.ts || change.targetSeq !== undefined) return yield { why: "unverified instruction revision" };
          const edits = revisions.get(change.ts) ?? [];
          if (change.action === "edited") {
            if (typeof change.text !== "string" || !change.text.trim()) return yield { why: "missing edit text" };
            edits.push({ ...item, text: change.text });
          }
          revisions.set(change.ts, edits);
        } else if (spoke(item)) {
          const ts = messageTs(item);
          const edits = ts && revisions.get(ts);
          if (ts) revisions.delete(ts);
          if (otherSpeaker(item)) continue;
          instructions.push(item);
          if (edits)
            for (const edit of edits)
              instructions.push({
                ...item,
                seq: edit.seq,
                text: edit.text,
                body: { ...item.body, display: edit.text },
              });
        }
      }
      const done = cut >= 0 || page.length < limit;
      const earlier = done ? instructions.sort((a, b) => a.seq - b.seq) : [];
      const part = page.slice(boundary + 1);
      if (prior?.length) {
        for (const [index, item] of part.entries()) {
          if (item.seq < prior[0]!.seq || !spoke(item)) continue;
          if (!isDeepStrictEqual(expected.get(item.seq), item)) return yield { why: "the steering history changed" };
          expected.delete(item.seq);
          part[index] = { ...item, body: { ...item.body, display: item.text } };
        }
      }
      const shown = project(part, done || pastSpeaker);
      yield {
        earlier,
        interrupted: originalAt !== undefined && interveningDelivery(shown, prior?.[0]?.seq ?? reply.seq, originalAt),
        shown: at === undefined ? shown : shown.filter((m) => m.role !== "assistant" || m.deliveredAt <= at),
      };
      if (cut >= 0 && prefix) yield { prefix };
      if (done || first === undefined) break;
      beforeSeq = first;
    }
    if (revisions.size) yield { why: "cannot verify who revised an earlier instruction" };
    if (updates.size || expected.size) yield { why: "the original instructions are missing from the steering history" };
  }
  const reload = async (seqs: number[]) => {
    if (stopped(window)) throw new MergeDecisionError(expired.why);
    const texts = new Map<number, string>();
    for (let i = 0; i < seqs.length; i += CHAT_PAGE) {
      const batch = seqs.slice(i, i + CHAT_PAGE);
      const items = await readHistory(window, () =>
        sessions.getItems(sessionId, {
          seqs: batch,
          sinceClear: i + batch.length === seqs.length,
          signal: window.signal,
        }),
      );
      if (!items) throw new MergeDecisionError(expired.why);
      for (const item of items) texts.set(item.seq, assistantText(item));
    }
    return texts;
  };
  const latest =
    tenant && sessions.latestItemSeq ? await readHistory(window, () => sessions.latestItemSeq!(sessionId)) : undefined;
  if (stopped(window)) return expired;
  const key =
    tenant &&
    latest !== undefined &&
    latest >= reply.seq &&
    hashId([JSON.stringify([tenant.id, sessionId, reply, prior, nonPersonal, at, originalAt, budget, latest])], 64);
  const cached = key ? projections.get(sessions) : undefined;
  const indexed = cached?.value.deref();
  const previous = cached?.key === key ? indexed : undefined;
  const projection = previous ?? (await projectEvidence(reply, pages(), budget, prior, nonPersonal));
  if (projection.why !== undefined) return projection;
  const { prefix: _prefix, ...result } = projection;
  if (key && !previous) projections.set(sessions, { key, value: new WeakRef(projection), scope, reusable });
  const otherSenders = nonPersonal.filter((item) => !samePerson(item.author, speaker));
  return {
    ...result,
    continuous: projection.continuous && !otherSenders.length,
    interrupted: projection.interrupted || otherSenders.some((item) => item.seq < reply.seq),
    focus: projection.focus.bind(null, reload),
  };
}
