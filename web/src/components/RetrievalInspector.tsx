"use client";

import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  BookOpen,
  ChevronDown,
  ChevronUp,
  Clock,
  Layers,
  Sparkles,
  X,
} from "lucide-react";
import type {
  RetrievalProvenance,
  RetrievedChunk,
  StageTimingsMs,
} from "@/lib/types";

interface RetrievalInspectorProps {
  chunks: RetrievedChunk[];
  comparisonChunks: RetrievedChunk[] | null;
  provenance: RetrievalProvenance | null;
  timings: StageTimingsMs | null;
  verifiedCitations: Set<string>;
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string | null) => void;
  onCloseMobile?: () => void;
}

function ScoreBar({
  label,
  value,
  rank,
  maxValue,
  barColor,
  isPercent = false,
}: {
  label: string;
  value: number | null;
  rank: number | null;
  maxValue: number;
  barColor: string;
  isPercent?: boolean;
}) {
  if (value === null) {
    return (
      <div className="flex items-center justify-between text-[11px] text-slate-400">
        <span>{label}</span>
        <span className="font-mono">—</span>
      </div>
    );
  }
  const pct =
    maxValue > 0 ? Math.max(4, Math.min(100, (value / maxValue) * 100)) : 0;

  return (
    <div className="space-y-0.5">
      <div className="flex items-center justify-between text-[11px]">
        <span className="font-medium text-slate-600">{label}</span>
        <span className="font-mono text-slate-700">
          {isPercent ? `${(value * 100).toFixed(1)}%` : value.toFixed(4)}
          {rank !== null && (
            <span className="ml-1 text-slate-400">#{rank}</span>
          )}
        </span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
        <div
          className={`h-full rounded-full transition-all ${barColor}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function LatencyWaterfall({ timings }: { timings: StageTimingsMs }) {
  const stages = [
    { key: "normalize", label: "Normalize", ms: timings.normalize, color: "bg-amber-500" },
    { key: "bm25", label: "BM25", ms: timings.bm25, color: "bg-sky-500" },
    { key: "dense", label: "BGE-M3", ms: timings.dense, color: "bg-indigo-500" },
    { key: "rrf", label: "RRF", ms: timings.rrf, color: "bg-teal-500" },
    { key: "rerank", label: "Rerank", ms: timings.rerank, color: "bg-violet-500" },
    { key: "generate", label: "Generate", ms: timings.generate, color: "bg-[#0f4c81]" },
  ].filter((s) => s.ms > 0);

  const totalRef = Math.max(
    timings.total,
    stages.reduce((acc, s) => acc + s.ms, 0),
    1
  );

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3 space-y-2.5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-700">
          <Clock className="h-3.5 w-3.5 text-[#0f4c81]" />
          <span>Latency Breakdown</span>
        </div>
        <span className="font-mono text-xs font-semibold text-slate-800">
          {timings.total > 0
            ? `${timings.total.toFixed(0)} ms total`
            : `${timings.retrieve.toFixed(0)} ms retrieve`}
        </span>
      </div>

      {/* Stacked bar */}
      <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
        {stages.map((s) => (
          <div
            key={s.key}
            className={`${s.color} h-full transition-all`}
            style={{ width: `${Math.max((s.ms / totalRef) * 100, 2)}%` }}
            title={`${s.label}: ${s.ms.toFixed(1)} ms`}
          />
        ))}
      </div>

      {/* Legend chips */}
      <div className="flex flex-wrap gap-x-3 gap-y-1">
        {stages.map((s) => (
          <div key={s.key} className="flex items-center gap-1 text-[11px] text-slate-600">
            <span className={`inline-block h-2 w-2 rounded-full ${s.color}`} />
            <span>{s.label}</span>
            <span className="font-mono text-slate-800 font-medium">
              {s.ms.toFixed(1)}ms
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function RetrievalInspector({
  chunks,
  comparisonChunks,
  provenance,
  timings,
  verifiedCitations,
  selectedChunkId,
  onSelectChunk,
  onCloseMobile,
}: RetrievalInspectorProps) {
  const [activeTab, setActiveTab] = useState<"primary" | "comparison">("primary");
  const [expandedIds, setExpandedIds] = useState<Set<string>>(new Set());

  // Automatically expand and scroll to the clicked citation chunk
  useEffect(() => {
    if (!selectedChunkId) return;
    setActiveTab("primary");
    setExpandedIds((prev) => {
      const next = new Set(prev);
      next.add(selectedChunkId);
      return next;
    });
    const el = document.getElementById(`chunk-card-${selectedChunkId}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [selectedChunkId]);

  const displayedChunks =
    activeTab === "comparison" && comparisonChunks ? comparisonChunks : chunks;

  const maxBm25 = Math.max(
    ...displayedChunks.map((c) => c.bm25_score ?? 0),
    1
  );
  const maxRrf = Math.max(
    ...displayedChunks.map((c) => c.rrf_score ?? 0),
    0.05
  );

  const toggleExpand = (cid: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(cid)) next.delete(cid);
      else next.add(cid);
      return next;
    });
  };

  return (
    <aside className="flex h-full flex-col bg-slate-50/80">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-[#0f4c81]" />
          <h2 className="text-sm font-semibold text-slate-900">
            Under the Hood — Retrieval Inspector
          </h2>
        </div>
        {onCloseMobile && (
          <button
            type="button"
            onClick={onCloseMobile}
            className="rounded-lg p-1 text-slate-500 hover:bg-slate-100 lg:hidden cursor-pointer"
            aria-label="Close Inspector"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {!provenance && chunks.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-300 bg-white p-6 text-center">
            <BookOpen className="mx-auto mb-2 h-6 w-6 text-slate-400" />
            <p className="text-sm font-medium text-slate-700">
              No retrieval trace yet
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Ask a question or click any 3-script example to inspect query
              normalization, BM25 / BGE-M3 / RRF / Reranker scores, and exact
              Nepali regulatory clauses.
            </p>
          </div>
        ) : (
          <>
            {/* Provenance Summary */}
            {provenance && (
              <div className="rounded-xl border border-slate-200 bg-white p-3 space-y-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="rounded-md bg-[#0f4c81]/10 px-2 py-0.5 font-mono text-[11px] font-semibold text-[#0f4c81]">
                    {provenance.retrieval_mode}
                  </span>
                  <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-700">
                    rrf={provenance.rrf_mode}
                  </span>
                  <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-700">
                    w_bm25={provenance.bm25_weight_applied} · w_dense=
                    {provenance.dense_weight_applied}
                  </span>
                  <span
                    className={[
                      "rounded-md px-2 py-0.5 font-mono text-[11px]",
                      provenance.reranker_applied
                        ? "bg-violet-50 text-violet-800"
                        : "bg-slate-100 text-slate-500",
                    ].join(" ")}
                  >
                    rerank={provenance.reranker_applied ? "on" : "off"}
                  </span>
                </div>

                {provenance.was_normalized && provenance.normalized_query && (
                  <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-2.5 text-xs">
                    <div className="mb-1 flex items-center justify-between text-[11px] font-semibold text-amber-900">
                      <span className="flex items-center gap-1">
                        <Sparkles className="h-3 w-3" />
                        Normalized Devanagari Query
                      </span>
                      <span className="font-mono text-[10px] text-amber-700">
                        {provenance.normalization_method}
                      </span>
                    </div>
                    <p className="flex items-center gap-1.5 text-slate-800 font-medium">
                      <ArrowRight className="h-3 w-3 shrink-0 text-amber-700" />
                      <span>{provenance.normalized_query}</span>
                    </p>
                  </div>
                )}
              </div>
            )}

            {/* Latency Waterfall */}
            {timings && <LatencyWaterfall timings={timings} />}

            {/* Optional Script-Aware vs Naive RRF Comparison Switch */}
            {comparisonChunks && comparisonChunks.length > 0 && provenance && (
              <div className="flex rounded-lg border border-slate-200 bg-white p-1 text-xs">
                <button
                  type="button"
                  onClick={() => setActiveTab("primary")}
                  className={[
                    "flex-1 rounded-md py-1.5 font-medium transition-colors cursor-pointer",
                    activeTab === "primary"
                      ? "bg-[#0f4c81] text-white"
                      : "text-slate-600 hover:bg-slate-50",
                  ].join(" ")}
                >
                  Primary ({provenance.rrf_mode})
                </button>
                <button
                  type="button"
                  onClick={() => setActiveTab("comparison")}
                  className={[
                    "flex-1 rounded-md py-1.5 font-medium transition-colors cursor-pointer",
                    activeTab === "comparison"
                      ? "bg-amber-600 text-white"
                      : "text-slate-600 hover:bg-slate-50",
                  ].join(" ")}
                >
                  Compare (
                  {provenance.rrf_mode === "script_aware"
                    ? "naive"
                    : "script_aware"}
                  )
                </button>
              </div>
            )}

            {/* Retrieved Chunk Cards */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between px-0.5 text-xs font-semibold text-slate-600">
                <span>Retrieved Regulatory Chunks ({displayedChunks.length})</span>
                {selectedChunkId && (
                  <button
                    type="button"
                    onClick={() => onSelectChunk(null)}
                    className="text-[11px] font-medium text-[#0f4c81] hover:underline cursor-pointer"
                  >
                    Clear highlight
                  </button>
                )}
              </div>

              {displayedChunks.map((ch) => {
                const isSelected = selectedChunkId === ch.chunk_id;
                const isCited = verifiedCitations.has(ch.chunk_id);
                const isExpanded = expandedIds.has(ch.chunk_id) || isSelected;

                return (
                  <article
                    key={ch.chunk_id}
                    id={`chunk-card-${ch.chunk_id}`}
                    className={[
                      "rounded-xl border bg-white p-3 transition-all",
                      isSelected
                        ? "border-emerald-600 ring-2 ring-emerald-200 shadow-sm"
                        : isCited
                          ? "border-emerald-200"
                          : "border-slate-200",
                    ].join(" ")}
                  >
                    {/* Top Metadata Row */}
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="inline-flex h-5 min-w-5 items-center justify-center rounded-md bg-slate-900 px-1.5 font-mono text-[11px] font-bold text-white">
                            #{ch.rank}
                          </span>
                          {ch.source && (
                            <span className="rounded-md bg-sky-50 border border-sky-200 px-1.5 py-0.5 text-[10px] font-bold text-sky-900">
                              {ch.source}
                            </span>
                          )}
                          {isCited && (
                            <span className="rounded-md bg-emerald-50 border border-emerald-200 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800">
                              Cited
                            </span>
                          )}
                          <span className="font-mono text-[11px] text-slate-600 break-all">
                            {ch.chunk_id}
                          </span>
                        </div>

                        <p className="text-xs font-medium text-slate-800 line-clamp-1">
                          {ch.title || ch.doc_id}
                        </p>
                        <p className="text-[11px] text-slate-500">
                          {ch.section ? `${ch.section} · ` : ""}
                          Page {ch.page}
                        </p>
                      </div>

                      <button
                        type="button"
                        onClick={() => toggleExpand(ch.chunk_id)}
                        className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700 cursor-pointer"
                        aria-label={isExpanded ? "Collapse clause" : "Expand clause"}
                      >
                        {isExpanded ? (
                          <ChevronUp className="h-4 w-4" />
                        ) : (
                          <ChevronDown className="h-4 w-4" />
                        )}
                      </button>
                    </div>

                    {/* Score Bars */}
                    <div className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-1.5 rounded-lg bg-slate-50 p-2">
                      <ScoreBar
                        label="BM25"
                        value={ch.bm25_score}
                        rank={ch.bm25_rank}
                        maxValue={maxBm25}
                        barColor="bg-sky-500"
                      />
                      <ScoreBar
                        label="Dense BGE-M3"
                        value={ch.dense_score}
                        rank={ch.dense_rank}
                        maxValue={1.0}
                        barColor="bg-indigo-500"
                      />
                      <ScoreBar
                        label="RRF Score"
                        value={ch.rrf_score}
                        rank={ch.rrf_rank}
                        maxValue={maxRrf}
                        barColor="bg-teal-500"
                      />
                      <ScoreBar
                        label="Rerank Prob"
                        value={ch.rerank_prob}
                        rank={ch.rerank_rank}
                        maxValue={1.0}
                        barColor="bg-violet-600"
                        isPercent
                      />
                    </div>

                    {/* Regulatory Clause Text */}
                    <div className="mt-2.5">
                      <p
                        className={[
                          "whitespace-pre-wrap text-xs leading-relaxed text-slate-700",
                          isExpanded ? "" : "line-clamp-3",
                        ].join(" ")}
                      >
                        {ch.text}
                      </p>
                      {!isExpanded && ch.text.length > 180 && (
                        <button
                          type="button"
                          onClick={() => toggleExpand(ch.chunk_id)}
                          className="mt-1 text-[11px] font-medium text-[#0f4c81] hover:underline cursor-pointer"
                        >
                          Show full Nepali clause
                        </button>
                      )}
                    </div>
                  </article>
                );
              })}
            </div>
          </>
        )}
      </div>
    </aside>
  );
}
