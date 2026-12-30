"use client";

import React from "react";
import { Languages, ShieldAlert } from "lucide-react";
import type { ExampleQueryItem, ScriptType } from "@/lib/types";

interface ExampleSwitcherProps {
  examples: ExampleQueryItem[];
  disabled: boolean;
  activeExampleKey: string | null;
  onSelectExample: (query: string, key: string) => void;
}

const SCRIPT_META: {
  key: ScriptType;
  label: string;
  badgeClass: string;
}[] = [
  {
    key: "devanagari",
    label: "नेपाली",
    badgeClass:
      "border-sky-200 bg-sky-50 text-sky-800 hover:bg-sky-100 hover:border-sky-300",
  },
  {
    key: "romanized",
    label: "Romanized",
    badgeClass:
      "border-amber-200 bg-amber-50 text-amber-900 hover:bg-amber-100 hover:border-amber-300",
  },
  {
    key: "english",
    label: "English",
    badgeClass:
      "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 hover:border-slate-300",
  },
];

export function ExampleSwitcher({
  examples,
  disabled,
  activeExampleKey,
  onSelectExample,
}: ExampleSwitcherProps) {
  return (
    <section aria-label="3-Script Example Switcher" className="space-y-2.5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
          <Languages className="h-3.5 w-3.5 text-[#0f4c81]" />
          <span>3-Script Example Switcher</span>
        </div>
        <span className="text-[11px] text-slate-400">
          Click any script to run the same question
        </span>
      </div>

      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
        {examples.map((ex) => (
          <div
            key={ex.id}
            className="rounded-xl border border-slate-200 bg-white p-3 transition-shadow hover:shadow-xs"
          >
            <div className="mb-2 flex items-start justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate text-xs font-semibold text-slate-800">
                  {ex.topic}
                </p>
              </div>
              <span
                className={[
                  "inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold",
                  ex.is_unanswerable
                    ? "bg-rose-50 text-rose-700 border border-rose-200"
                    : "bg-slate-100 text-slate-600 border border-slate-200",
                ].join(" ")}
              >
                {ex.is_unanswerable && <ShieldAlert className="h-2.5 w-2.5" />}
                {ex.authority}
              </span>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {SCRIPT_META.map(({ key, label, badgeClass }) => {
                const compositeKey = `${ex.id}:${key}`;
                const isActive = activeExampleKey === compositeKey;
                return (
                  <button
                    key={key}
                    type="button"
                    disabled={disabled}
                    onClick={() => onSelectExample(ex[key], compositeKey)}
                    title={ex[key]}
                    className={[
                      "rounded-lg border px-2.5 py-1 text-xs font-medium transition-all cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed",
                      isActive
                        ? "border-[#0f4c81] bg-[#0f4c81] text-white shadow-xs"
                        : badgeClass,
                    ].join(" ")}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
