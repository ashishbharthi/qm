import { indexChoices } from "./merge-choices.ts";
import { hashId } from "../util/crypto.ts";
import type { CapabilityClaims } from "../auth/capability-token.ts";
import type { Run } from "../runs/run-store.ts";
import type { Tenant } from "../tenants/context.ts";
import { swallow } from "../util/errors.ts";
import { delegationBatch, liveBrokerRun, originalChatReply } from "./broker-chat-run.ts";
import { chatBefore } from "./merge-chat.ts";
import type { currentInstruction } from "./merge-instruction.ts";
import { pullRef, reviewedHead, sameRange, type ReviewedTarget } from "./merge-gate.ts";
import { mergeIntent } from "./merge-intent.ts";
import type { MergeQuestionStore } from "./merge-questions.ts";
import type { ReviewRecord } from "./review.ts";
import type { MergeReviewers } from "./service.ts";

type Exchange = Extract<Awaited<ReturnType<typeof chatBefore>>, { posts: unknown }>;
type Receipt = Exclude<Awaited<ReturnType<MergeQuestionStore["bindings"]>>, string>[number];
type ExchangeStores = Parameters<typeof delegationBatch>[1];

export const questionKey = (id: string) => `chat-pr-question:${id}`;

function contextKey(runId: string, ref: string) {
  return `chat-pr-context:${runId}:${ref.toLowerCase()}`;
}

export async function recordMergeContext(
  tenant: Tenant,
  questions: MergeQuestionStore,
  deps: ExchangeStores & { runs: Parameters<typeof liveBrokerRun>[0] },
  claims: CapabilityClaims,
  context: ReviewedTarget | (() => Promise<ReviewedTarget | undefined>),
) {
  const { chatReplyRunId, actorId } = claims;
  if (!claims.autoPilot || !chatReplyRunId) return;
  const source = async () => {
    const live = await liveBrokerRun(deps.runs, claims);
    if (!live || live.request.approval) return;
    if (live.id === chatReplyRunId) return originalChatReply(deps.runs, live, chatReplyRunId);
    return (await delegationBatch(tenant, deps, [live.id])).evidence(live, chatReplyRunId);
  };
  const original = await source();
  if (!original) return;
  const target = typeof context === "function" ? await context() : context;
  if (!target || (typeof context === "function" && (await source())?.sessionId !== original.sessionId)) return;
  const key = contextKey(original.id, pullRef(target));
  if (!(await questions.record(tenant, { key, actorId, threadRef: original.sessionId, ...target })))
    swallow("auto-pilot: conflicting PR context", key);
}

export async function readExchange(
  tenant: Tenant,
  deps: ExchangeStores & {
    sessions: Parameters<typeof chatBefore>[0];
    questions: MergeQuestionStore;
    reviews: Parameters<typeof reviewedHead>[1];
  },
  ask: MergeReviewers,
  replied: Run,
  message: ReturnType<typeof currentInstruction>,
  target: ReviewedTarget,
  deadline: number,
  signal?: AbortSignal,
) {
  const { questions } = deps;
  const budget = await ask.historyBudget();
  if (!budget) return { ok: false, why: "no verification history budget is available for the policy model" } as const;
  const policy = (system: string, prompt: string) => ask.policy(system, prompt, signal);
  const chat = await chatBefore(deps.sessions, message, {
    budget,
    deadline,
    signal,
    tenant,
  });
  if (chat.why !== undefined) return { ok: false, why: chat.why } as const;
  const evidence = await visibleEvidence(tenant, deps, chat, replied, message, target);
  if (typeof evidence === "string") return { ok: false, why: evidence } as const;
  const binding = evidence.target(pullRef(target).toLowerCase());
  if (typeof binding === "string") return { ok: false, why: binding } as const;
  return {
    ok: true,
    interrupted: chat.interrupted,
    overflow: chat.overflow,
    continuous: (replies: number) => chat.continuous && !chat.overflow && (replies === 1 || !chat.interrupted),
    binding,
    linkReview: evidence.linkReview,
    evidence,
    intent: mergeIntent(tenant, questions, policy, replied, evidence, message),
  } as const;
}

interface Binding {
  opening: number;
  range: Receipt;
  conflict: boolean;
  proposal?: Receipt;
  status?: Receipt;
}

async function visibleEvidence(
  tenant: Tenant,
  deps: ExchangeStores & { questions: MergeQuestionStore; reviews: Parameters<typeof reviewedHead>[1] },
  chat: Exchange,
  replied: Run,
  { at: issuedAt, text, direct, prior }: ReturnType<typeof currentInstruction>,
  target: ReviewedTarget,
) {
  const { questions, reviews } = deps;
  const party = { actorId: replied.request.actor.id, threadRef: replied.sessionId };
  const visible = new Set(chat.posts.flatMap((m) => (m.turnId ? [m.turnId] : [])));
  const { chain, evidence } = await delegationBatch(tenant, deps, [...visible]);
  const origins = new Map<string, string>();
  for (const run of chain) {
    if (!visible.has(run.id) || run.sessionId !== party.threadRef || run.request.actor.id !== party.actorId) continue;
    const parent = await evidence(run);
    if (parent) origins.set(run.id, parent.id);
  }
  const at = new Map<string, number>();
  const openings = new Map<string, number>();
  const subjects = new Map<string, string>();
  for (const { sourceSeq, turnId, createdAt, deliveredAt, opening } of chat.posts) {
    if (!turnId || !(deliveredAt <= issuedAt)) continue;
    const origin = origins.get(turnId);
    const links = chat.links.get(sourceSeq)!;
    const start = openings.get(questionKey(origin ?? turnId)) ?? opening;
    for (const id of origin ? [turnId, origin] : [turnId]) {
      at.set(questionKey(id), createdAt);
      openings.set(questionKey(id), start);
      for (const ref of links) {
        const key = contextKey(id, ref);
        subjects.set(key, ref);
        at.set(key, createdAt);
        openings.set(key, start);
      }
    }
  }
  const rows = await questions.bindings(tenant, at, party);
  if (typeof rows === "string") return rows;
  const bindings = new Map<string, Binding>();
  const disclosures = new Map<string, Set<string>>();
  let latest = rows.length ? 0 : chat.latestOpening,
    proposalAt = -1;
  for (const record of rows) {
    const ref = pullRef(record).toLowerCase(),
      opening = openings.get(record.key)!;
    const prior = bindings.get(ref);
    const current: Binding = prior?.opening === opening ? prior : { opening, range: record, conflict: false };
    latest = Math.max(latest, opening);
    current.conflict ||= !!record.ambiguous || !sameRange(current.range, record);
    if (subjects.has(record.key)) {
      if (subjects.get(record.key) !== ref) return "the registered status belongs to a different PR";
      current.status = record;
    } else {
      proposalAt = Math.max(proposalAt, opening);
      if (current.proposal && current.proposal.disclosure !== record.disclosure) current.conflict = true;
      current.proposal = record;
      if (record.disclosure) {
        const pending = disclosures.get(ref) ?? new Set<string>();
        for (const change of record.disclosure.split("\n")) pending.add(change);
        disclosures.set(ref, pending);
      }
    }
    bindings.set(ref, current);
  }
  const proposals = rows.filter((row) => !subjects.has(row.key) && openings.get(row.key) === proposalAt);
  const linked = pullRef(target).toLowerCase();
  const existing = bindings.get(linked);
  let linkReview: ReviewRecord | undefined;
  if (
    direct &&
    chat.literal.has(linked) &&
    !existing?.conflict &&
    !existing?.status &&
    existing?.opening !== proposalAt
  ) {
    const key = contextKey(replied.id, linked);
    const status = await questions.matches(tenant, { key, ...party, ...target }, Date.now());
    if (typeof status === "string") return status;
    if (!status || !sameRange(status, target))
      return "verify the linked PR and reviewed head with a read-only mergeQuestionFor check on this turn";
    const review = await reviewedHead(status, reviews);
    if (typeof review === "string") return review;
    const { record, subject } = review;
    if (
      record.id !== status.sha ||
      record.by !== party.actorId ||
      subject.from !== status.from ||
      !Number.isSafeInteger(record.at) ||
      record.at > issuedAt
    )
      return "the linked revision has no earlier accepted review by this person";
    bindings.set(linked, { opening: chat.replyOpening, range: status, status, conflict: false });
    linkReview = record;
  }
  const ranges = new Map<string, { base: string; head: string }>();
  for (const [ref, b] of bindings) if (!b.conflict) ranges.set(ref, { base: b.range.from, head: b.range.sha });
  const reportsFor = (refs: ReadonlySet<string>) => {
    const selected = new Set<number>();
    for (const row of rows) {
      const ref = pullRef(row).toLowerCase();
      const opening = openings.get(row.key)!;
      const current = bindings.get(ref)!;
      if (
        refs.has(ref) &&
        (row.disclosure || opening === current.opening || (opening === proposalAt && sameRange(row, current.range)))
      )
        selected.add(opening);
    }
    return selected;
  };
  const required = (ref: string) => [...(disclosures.get(ref) ?? [])].join("\n");
  const reports = new Map<number, Set<string>>();
  const include = (opening: number, ref: string) => {
    const refs = reports.get(opening) ?? new Set<string>();
    reports.set(opening, refs.add(ref));
  };
  for (const { sourceSeq, opening } of chat.posts) for (const ref of chat.links.get(sourceSeq)!) include(opening, ref);
  const verified = new Map<number, number | undefined>();
  for (const row of rows) {
    const start = openings.get(row.key)!;
    include(start, pullRef(row).toLowerCase());
    const unique = !verified.has(start) || verified.get(start) === row.number;
    verified.set(start, unique && !row.ambiguous ? row.number : undefined);
  }
  for (const ref of chat.literal) if (ranges.has(ref)) include(chat.replyOpening, ref);
  const requireExplicit = chat.overflow || (!!prior?.length && chat.interrupted);
  const choices = indexChoices(text, reports, latest, requireExplicit);
  if (chat.overflow && (!choices.explicit || !ranges.has(choices.explicit)))
    return "the exchange exceeds the history budget without a unique verified target";
  const referenced = reportsFor(choices.named);
  const comparison = new Set(reports.keys());
  const pending = proposals.length === 1 && !proposals[0]?.ambiguous ? proposals[0] : undefined;
  const span = pending && !choices.explicit && proposalAt < latest;
  if (span && !referenced.has(proposalAt)) choices.offered.delete(pullRef(pending).toLowerCase());
  const dialogueStart = (expanded: boolean) => {
    if (chat.overflow && !expanded) return chat.replyOpening;
    return span && (expanded || referenced.has(proposalAt)) ? proposalAt : latest;
  };
  return {
    linkReview,
    proposals,
    ranges,
    context: (refs: ReadonlySet<string>, expanded = false) =>
      chat.focus(dialogueStart(expanded), reportsFor(refs), expanded ? comparison : referenced, { verified }),
    dialogue: (expanded = false, beforeSeq?: number) =>
      chat.focus(dialogueStart(expanded), undefined, expanded ? comparison : referenced, {
        comparison: expanded,
        beforeSeq,
      }),
    complete: ![...comparison].some((opening) => opening < dialogueStart(false) && !referenced.has(opening)),
    choices,
    fingerprint: hashId(
      [
        chat.fingerprint,
        JSON.stringify(rows),
        String(dialogueStart(false)),
        String(dialogueStart(true)),
        String(requireExplicit),
      ],
      64,
    ),
    questionRunId: chat.questionRunId,
    target(ref: string) {
      const b = bindings.get(ref);
      if (!b) return;
      if (b.conflict) return "conflicting registrations for this PR";
      const proposal = b.opening === proposalAt ? b.proposal : undefined;
      if (!proposal && !b.status) return;
      const unique = !!proposal && pending === proposal;
      return { proposal, status: b.status, unique, required: required(ref) };
    },
  };
}

export async function requestEvidence(
  tenant: Tenant,
  questions: MergeQuestionStore,
  recorded: Receipt | undefined,
  resumeAt: number | undefined,
  replied: Run,
  target: ReviewedTarget,
  steeringSeq?: number,
) {
  if (!recorded) return "no verified status for this person, conversation and PR";
  const { at: _at, ...binding } = recorded;
  const source = steeringSeq === undefined ? replied.id : `${replied.id}:${steeringSeq}`;
  const request = { ...binding, key: `chat-pr-request:${source}:${pullRef(target).toLowerCase()}` };
  if (resumeAt !== undefined) {
    const receipt = await questions.matches(tenant, request, resumeAt);
    if (!receipt || typeof receipt === "string")
      return receipt ?? "the original turn did not record a request for this PR";
    if (!sameRange(receipt, recorded)) return "the verified PR changed since the request";
  }
  return { recorded, save: async () => resumeAt !== undefined || questions.record(tenant, request) };
}
