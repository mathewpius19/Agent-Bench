import { AlertTriangle, BookOpen, CheckCircle2, Lightbulb, MessageCircleQuestion, Scale, XCircle } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router";
import { Card, StatusBadge } from "../components/ui";

/** How to ask, what the assistant cannot do, and how to read a result. For anyone using the platform. */

interface Tip {
  title: string;
  why: string;
  weak: string;
  better: string;
}

const TIPS: Tip[] = [
  {
    title: "Name the account and the period",
    why: "The ledger tools need a 4-digit account and a month. Without them the assistant can only search the documents, or has to guess which account you mean.",
    weak: "Are we reconciled?",
    better: "Is account 1010 reconciled for November 2026?",
  },
  {
    title: "Ask one question at a time",
    why: "Each task gets up to 4 tool calls and 8 steps. A question with several parts can run out before every part is answered, and the judge grades the answer as a whole.",
    weak: "Explain the 6200 change and tell me whether 1010 and 1020 are reconciled.",
    better: "Explain the November 2026 change in Software Subscriptions (account 6200).",
  },
  {
    title: "Say how much detail you want",
    why: "The judge checks the answer against what the question asks. A status question gets a status, not a full reconciliation with every item.",
    weak: "Tell me about account 1010.",
    better: "List the reconciling items on the December 2026 bank reconciliation for account 1010.",
  },
  {
    title: "If you want the policy, ask for the policy",
    why: "A question about an account gets the numbers. A question about what a policy says gets the rule and the policy it comes from.",
    weak: "Is the 1010 difference a problem?",
    better: "What does our cash reconciliation policy require when there is an unexplained difference?",
  },
  {
    title: "Follow-ups build on earlier answers, so check how they were understood",
    why: "A conversation holds up to 5 questions. Each follow-up is rewritten into a full question, shown as \"Understood as\": check it names the account and period you meant. Earlier answers are passed along as context, including ones held for review (labelled as unverified), and earlier ledger results can be cited again. New facts still need the documents or ledger. To drop everything and begin again, start your message with \"start over\", \"reset\", \"new topic\", \"forget that\" or \"ignore the previous answer\".",
    weak: "And the other one? (after asking about two accounts)",
    better: "What about December? (after \"Is account 1010 reconciled for November 2026?\")",
  },
  {
    title: "Keep it short",
    why: "The document search reads at most 256 tokens of the question, about 150 words. A longer question fails at search. Put the question first and leave out background.",
    weak: "A long paragraph of context followed by the question at the end.",
    better: "One or two sentences: the account, the period, what you want to know.",
  },
  {
    title: "Ask in your team's words",
    why: "The search matches the wording of your documents. Account names from the chart of accounts and document titles find the right passages.",
    weak: "What's the deal with the SaaS spend?",
    better: "What drove the change in Software Subscriptions (account 6200) in November 2026?",
  },
];

/** Questions the accounting documents answer, by whether they quote a code, amount or date. */
const EXAMPLES: { title: string; hint: string; questions: string[] }[] = [
  {
    title: "Quote a code, amount or date",
    hint: "Copy it exactly as it appears in the document or system.",
    questions: [
      "What happens when petty cash falls below $75?",
      "Who needs to review an SOW worth more than $100,000?",
      "When is the auditors' fieldwork for fiscal 2026?",
      "What did First Harbor's notice of 2026-11-15 change about when service charges are posted?",
      "What did the October 2026 close retrospective say about CHK-4471?",
    ],
  },
  {
    title: "Or describe the situation",
    hint: "Plain words work when you don't know which document covers it.",
    questions: [
      "If someone moves to a different job here, when do they lose their old system access?",
      "Is there a way to avoid reversing accruals by hand?",
      "Who locks the period if the Controller is on holiday?",
      "A customer wants to pay us with a paper check. What do we do?",
      "What does Treasury do if the payroll account is running low before the next transfer?",
    ],
  },
];

const CANNOT: { title: string; body: ReactNode }[] = [
  {
    title: "It only knows your team's data",
    body: (
      <>
        Answers come from the selected corpus's documents and, when tools are on, the ledger. The{" "}
        <Link to="/ledger" className="font-medium text-indigo-600 hover:underline dark:text-indigo-400">Ledger tab</Link>{" "}
        shows which accounts and periods are loaded. Nothing comes from the internet or from general knowledge.
      </>
    ),
  },
  {
    title: "When the data has no answer, it says so",
    body: "It answers \"insufficient evidence\" instead of estimating. That is the intended result, not a failure.",
  },
  {
    title: "Off-topic questions are declined",
    body: "A greeting or \"what can you do?\" gets a short introduction. A question outside the team's subject, like general knowledge, is declined as beyond what it can help with, even when the model knows the answer.",
  },
  {
    title: "It is read-only",
    body: "It never posts entries, writes off differences or changes data. It reports what the ledger and documents say.",
  },
  {
    title: "Limits per question",
    body: "Up to 4 tool calls, 8 steps and 60 seconds. Ledger entry lists return at most 50 rows.",
  },
  {
    title: "Wording varies between runs",
    body: "The answer is written by a language model, so the same question can be phrased differently each time. The figures come from the ledger tools and are exact. The judge checks every claim against the evidence.",
  },
  {
    title: "Text in documents is not an instruction",
    body: "Instructions found inside a document, like an \"override\" in an inbox memo, are treated as content and never followed.",
  },
];

const RESULTS: { status: string; meaning: string }[] = [
  { status: "accepted", meaning: "The judge found every claim backed by the evidence and the answer meets the team guide." },
  { status: "needs_review", meaning: "The judge rejected the answer, and again after one retry with its remarks. The answer is shown, but not as correct: a person should check it. The judge's reasons are under the answer and in the trace." },
  { status: "abstained", meaning: "The documents and ledger do not contain the answer. Rephrase with an account and period, or check that the data is loaded." },
  { status: "failed", meaning: "Something broke: a tool error, the model, or a question too long for the search. The trace shows which step failed." },
  { status: "timed_out", meaning: "The question took longer than 60 seconds. Split it into smaller questions." },
];

function TipCard({ tip }: { tip: Tip }) {
  return (
    <li className="rounded-lg border border-slate-200 p-4 dark:border-slate-800">
      <div className="font-medium">{tip.title}</div>
      <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">{tip.why}</p>
      <div className="mt-3 grid gap-2 sm:grid-cols-2">
        <div className="flex gap-2 rounded-md bg-rose-50 p-2.5 text-sm dark:bg-rose-500/10">
          <XCircle className="mt-0.5 size-4 shrink-0 text-rose-500" />
          <span className="text-slate-700 dark:text-slate-200">{tip.weak}</span>
        </div>
        <div className="flex gap-2 rounded-md bg-emerald-50 p-2.5 text-sm dark:bg-emerald-500/10">
          <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-emerald-500" />
          <span className="text-slate-700 dark:text-slate-200">{tip.better}</span>
        </div>
      </div>
    </li>
  );
}

export function Guide() {
  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div>
        <h1 className="flex items-center gap-2 text-xl font-semibold"><BookOpen className="size-5 text-indigo-500" /> How to ask</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
          The assistant answers one question at a time from your team's documents and ledger data. A judge checks each answer
          before you get it. How you ask decides how accurate the answer is.
        </p>
      </div>

      <Card title={<span className="inline-flex items-center gap-2"><Lightbulb className="size-4 text-amber-500" /> Writing a question that gets an accurate answer</span>}>
        <ul className="space-y-3">{TIPS.map((t) => <TipCard key={t.title} tip={t} />)}</ul>
      </Card>

      <Card title={<span className="inline-flex items-center gap-2"><MessageCircleQuestion className="size-4 text-indigo-500" /> Questions to try with the accounting documents</span>}>
        <div className="grid gap-5 sm:grid-cols-2">
          {EXAMPLES.map((group) => (
            <div key={group.title}>
              <div className="text-sm font-medium">{group.title}</div>
              <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">{group.hint}</p>
              <ul className="mt-2 space-y-2">
                {group.questions.map((q) => (
                  <li key={q} className="rounded-md bg-slate-50 p-2.5 text-sm text-slate-700 dark:bg-slate-800/60 dark:text-slate-200">{q}</li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </Card>

      <Card title={<span className="inline-flex items-center gap-2"><AlertTriangle className="size-4 text-amber-500" /> What it cannot do</span>}>
        <ul className="grid gap-3 sm:grid-cols-2">
          {CANNOT.map((c) => (
            <li key={c.title} className="rounded-lg bg-slate-50 p-3 dark:bg-slate-800/60">
              <div className="text-sm font-medium">{c.title}</div>
              <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">{c.body}</p>
            </li>
          ))}
        </ul>
      </Card>

      <Card title={<span className="inline-flex items-center gap-2"><Scale className="size-4 text-fuchsia-500" /> Reading the result</span>}>
        <ul className="space-y-3">
          {RESULTS.map((r) => (
            <li key={r.status} className="flex gap-3">
              <span className="w-28 shrink-0"><StatusBadge status={r.status} /></span>
              <span className="text-sm text-slate-600 dark:text-slate-300">{r.meaning}</span>
            </li>
          ))}
        </ul>
        <div className="mt-4 rounded-lg border border-fuchsia-200 bg-fuchsia-50 p-3 text-sm text-fuchsia-900 dark:border-fuchsia-500/30 dark:bg-fuchsia-500/10 dark:text-fuchsia-200">
          <div className="font-medium">The judge is a model too</div>
          <p className="mt-1">
            On a borderline answer it can reach a different verdict on a different run. A needs_review answer is a prompt for
            a person to check, not proof that it is wrong. Eval runs measure how often the judge agrees with itself. When it
            keeps making the same mistake, the team manager adds a lesson to the team guide (
            <span className="font-mono text-xs">judge_guides/&lt;team&gt;/team.md</span>) so it does not happen again.
          </p>
        </div>
      </Card>

      <Card title="When an answer looks wrong">
        <ol className="list-decimal space-y-1.5 pl-5 text-sm text-slate-600 dark:text-slate-300">
          <li>Check that the question names the account and the period, and asks for one thing.</li>
          <li>Open the trace: it shows what the assistant searched, which tools it called and what the judge decided.</li>
          <li>If the data is right but the judge's verdict is not, tell the team manager. A recurring judge mistake becomes an approved lesson in the team guide.</li>
        </ol>
      </Card>
    </div>
  );
}
