import { Activity, BookOpen, BookOpenCheck, PlayCircle } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { NavLink } from "react-router";
import { getJSON } from "../api";
import { cx } from "./ui";

const NAV = [
  { to: "/", label: "Run", icon: PlayCircle, end: true },
  { to: "/traces", label: "Traces", icon: Activity, end: false },
  { to: "/ledger", label: "Ledger", icon: BookOpenCheck, end: false },
  { to: "/guide", label: "How to ask", icon: BookOpen, end: false },
];

export function Layout({ children }: { children: ReactNode }) {
  const [model, setModel] = useState<string | null>(null);
  useEffect(() => {
    getJSON<{ model: string }>("/readyz").then((r) => setModel(r.model)).catch(() => setModel(null));
  }, []);
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/80 backdrop-blur dark:border-slate-800 dark:bg-slate-950/80">
        <div className="mx-auto flex h-14 max-w-7xl items-center gap-4 px-4">
          <div className="flex items-center gap-2">
            <div className="grid size-7 place-items-center rounded-lg bg-indigo-600 text-white">
              <svg viewBox="0 0 32 32" className="size-4"><path d="M9 22l7-12 7 12" stroke="currentColor" strokeWidth="3.5" fill="none" strokeLinecap="round" strokeLinejoin="round" /></svg>
            </div>
            <span className="font-semibold tracking-tight">AgentBench</span>
          </div>
          <nav className="flex items-center gap-1">
            {NAV.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  cx(
                    "inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors",
                    isActive
                      ? "bg-slate-100 text-slate-900 dark:bg-slate-800 dark:text-white"
                      : "text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white",
                  )
                }
              >
                <Icon className="size-4" />
                <span className="hidden sm:inline">{label}</span>
              </NavLink>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-3">
            {model && (
              <span className="hidden items-center gap-1.5 font-mono text-xs text-slate-500 md:inline-flex dark:text-slate-400">
                <span className="size-1.5 rounded-full bg-emerald-500" />
                {model}
              </span>
            )}
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6">{children}</main>
    </div>
  );
}
