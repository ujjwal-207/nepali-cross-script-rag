"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Layers,
  Loader2,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
} from "lucide-react";
import {
  API_BASE_URL,
  FALLBACK_EXAMPLES,
  detectScriptClient,
  fetchExamples,
  fetchHealth,
  runQueryStream,
  runQuerySync,
} from "@/lib/api";
import type {
  ExampleQueryItem,
  HealthResponse,
  ProviderName,
  QueryRequest,
  QueryResponse,
  RetrievalProvenance,
  RetrievedChunk,
  RRFMode,
  ScriptType,
  StageTimingsMs,
} from "@/lib/types";
import { CitationAnswer } from "./CitationAnswer";
import { ExampleSwitcher } from "./ExampleSwitcher";
import { RetrievalInspector } from "./RetrievalInspector";

const SCRIPT_LABELS: Record<ScriptType, { label: string; cls: string }> = {
  devanagari: {
    label: "Devanagari",
    cls: "bg-sky-50 text-sky-800 border-sky-200",
  },
  romanized: {
    label: "Romanized Nepali",
    cls: "bg-amber-50 text-amber-900 border-amber-200",
  },
  english: {
    label: "English",
    cls: "bg-slate-100 text-slate-700 border-slate-200",
  },
};

export function GlassBoxApp() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [examples, setExamples] =
    useState<ExampleQueryItem[]>(FALLBACK_EXAMPLES);

  // Query & Glass-Box Controls
  const [query, setQuery] = useState("");
  const [activeExampleKey, setActiveExampleKey] = useState<string | null>(null);
  const [rrfMode, setRrfMode] = useState<RRFMode>("script_aware");
  const [includeComparison, setIncludeComparison] = useState(true);
  const [useNormalization, setUseNormalization] = useState(true);
  const [useReranker, setUseReranker] = useState(true);
  const [provider, setProvider] = useState<ProviderName>("gemini");
  const [useStreaming, setUseStreaming] = useState(true);

  // Live Execution State
  const [isLoading, setIsLoading] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [streamedAnswer, setStreamedAnswer] = useState("");
  const [finalResponse, setFinalResponse] = useState<QueryResponse | null>(
    null
  );
  const [liveChunks, setLiveChunks] = useState<RetrievedChunk[]>([]);
  const [liveComparisonChunks, setLiveComparisonChunks] = useState<
    RetrievedChunk[] | null
  >(null);
  const [liveProvenance, setLiveProvenance] =
    useState<RetrievalProvenance | null>(null);
  const [liveTimings, setLiveTimings] = useState<StageTimingsMs | null>(null);
  const [liveScript, setLiveScript] = useState<ScriptType | null>(null);

  // Inspector UI State
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [inspectorOpenDesktop, setInspectorOpenDesktop] = useState(true);
  const [inspectorOpenMobile, setInspectorOpenMobile] = useState(false);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then((h) => {
        setHealth(h);
        setHealthError(null);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setHealthError(
          err instanceof Error ? err.message : "Backend unreachable"
        );
      });

    fetchExamples(controller.signal)
      .then((exs) => {
        if (exs.length > 0) setExamples(exs);
      })
      .catch(() => {
        // Keep FALLBACK_EXAMPLES silently
      });

    return () => controller.abort();
  }, []);

  const typedScript = useMemo(() => detectScriptClient(query), [query]);

  const chunks = finalResponse?.retrieved_chunks ?? liveChunks;
  const comparisonChunks =
    finalResponse?.rrf_comparison_chunks ?? liveComparisonChunks;
  const provenance = finalResponse?.provenance ?? liveProvenance;
  const timings = finalResponse?.timings_ms ?? liveTimings;
  const displayedAnswer = finalResponse ? finalResponse.answer : streamedAnswer;

  const retrievedChunkIds = useMemo(
    () => new Set(chunks.map((c) => c.chunk_id)),
    [chunks]
  );
  const verifiedCitationSet = useMemo(
    () => new Set(finalResponse?.verified_citations ?? []),
    [finalResponse]
  );
  const hallucinatedCitationSet = useMemo(
    () => new Set(finalResponse?.hallucinated_citations ?? []),
    [finalResponse]
  );

  const handleStop = () => {
    abortRef.current?.abort();
    setIsLoading(false);
    setIsStreaming(false);
  };

  const executeQuery = async (queryText: string) => {
    const trimmed = queryText.trim();
    if (!trimmed) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsLoading(true);
    setIsStreaming(useStreaming);
    setErrorMsg(null);
    setFinalResponse(null);
    setStreamedAnswer("");
    setLiveChunks([]);
    setLiveComparisonChunks(null);
    setLiveProvenance(null);
    setLiveTimings(null);
    setLiveScript(detectScriptClient(trimmed));
    setSelectedChunkId(null);

    const payload: QueryRequest = {
      query: trimmed,
      top_k: 5,
      rrf_mode: rrfMode,
      include_rrf_comparison: includeComparison,
      use_normalization: useNormalization,
      use_reranker: useReranker,
      response_language: "auto",
      provider,
    };

    try {
      if (useStreaming) {
        await runQueryStream(
          payload,
          {
            onRetrieval: (evt) => {
              setLiveScript(evt.detected_script);
              setLiveChunks(evt.retrieved_chunks);
              setLiveComparisonChunks(evt.rrf_comparison_chunks);
              setLiveProvenance(evt.provenance);
              setLiveTimings(evt.timings_ms);
            },
            onToken: (delta) => {
              setStreamedAnswer((prev) => prev + delta);
            },
            onDone: (resp) => {
              setFinalResponse(resp);
              setIsStreaming(false);
              if (resp.error) setErrorMsg(resp.error);
            },
            onError: (detail) => {
              setErrorMsg(detail);
            },
          },
          controller.signal
        );
      } else {
        const resp = await runQuerySync(payload, controller.signal);
        setFinalResponse(resp);
        if (resp.error) setErrorMsg(resp.error);
      }
    } catch (err: unknown) {
      if (controller.signal.aborted) return;
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Request failed. Ensure the FastAPI backend is running."
      );
    } finally {
      if (!controller.signal.aborted) {
        setIsLoading(false);
        setIsStreaming(false);
      }
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setActiveExampleKey(null);
    void executeQuery(query);
  };

  const handleSelectExample = (exQuery: string, key: string) => {
    setQuery(exQuery);
    setActiveExampleKey(key);
    void executeQuery(exQuery);
  };

  const handleSelectCitation = (chunkId: string) => {
    setSelectedChunkId(chunkId);
    setInspectorOpenDesktop(true);
    setInspectorOpenMobile(true);
  };

  return (
    <div className="flex min-h-screen flex-col">
      {/* Top Navigation / Status Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-[#0f4c81] text-xs font-bold text-white">
                NR
              </span>
              <h1 className="truncate text-sm font-bold tracking-tight text-slate-900 sm:text-base">
                NEPSE Cross-Script RAG
              </h1>
              <span className="hidden rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] font-medium text-slate-600 md:inline-block">
                Glass-Box Regulatory Inspector
              </span>
            </div>
            <p className="mt-0.5 hidden text-[11px] text-slate-500 sm:block">
              NRB · SEBON · NEPSE · CDSC — Devanagari, Romanized Nepali &amp;
              English
            </p>
          </div>

          <div className="flex items-center gap-2">
            {/* Live Health Pill */}
            <div
              className="hidden items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs md:flex"
              title={`API: ${API_BASE_URL}`}
            >
              <span
                className={[
                  "h-2 w-2 rounded-full",
                  health
                    ? "bg-emerald-500"
                    : healthError
                      ? "bg-rose-500"
                      : "bg-amber-400 animate-pulse",
                ].join(" ")}
              />
              {health ? (
                <span className="text-slate-700">
                  <strong className="font-mono">{health.corpus_size}</strong>{" "}
                  chunks ·{" "}
                  <span className="font-mono text-[#0f4c81]">
                    {health.retrieval_mode}
                  </span>
                </span>
              ) : healthError ? (
                <span className="text-rose-700">API offline</span>
              ) : (
                <span className="text-slate-500">Connecting...</span>
              )}
            </div>

            {/* Desktop & Mobile Inspector Toggle */}
            <button
              type="button"
              onClick={() => {
                setInspectorOpenDesktop((v) => !v);
                setInspectorOpenMobile((v) => !v);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-2xs transition-colors hover:bg-slate-50 cursor-pointer"
            >
              <Layers className="h-3.5 w-3.5 text-[#0f4c81]" />
              <span>Inspector</span>
              {chunks.length > 0 && (
                <span className="rounded-full bg-[#0f4c81]/10 px-1.5 py-0.2 font-mono text-[10px] text-[#0f4c81]">
                  {chunks.length}
                </span>
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Main Split Workspace */}
      <div className="mx-auto flex w-full max-w-[1440px] flex-1">
        {/* Left Main Column */}
        <main className="flex-1 min-w-0 px-4 py-5 sm:px-6 lg:py-7">
          <div className="mx-auto max-w-3xl space-y-6">
            {/* Offline Backend Notice */}
            {healthError && (
              <div className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
                <div>
                  <p className="font-semibold">
                    Backend not reachable at{" "}
                    <code className="font-mono">{API_BASE_URL}</code>
                  </p>
                  <p className="mt-0.5 text-amber-800">
                    Start FastAPI locally with{" "}
                    <code className="rounded bg-amber-100 px-1 py-0.5 font-mono">
                      uvicorn api.main:app --reload --port 9000
                    </code>
                    .
                  </p>
                </div>
              </div>
            )}

            {/* Query Composer */}
            <form
              onSubmit={handleSubmit}
              className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs space-y-3"
            >
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="rag-query-input"
                  className="text-xs font-semibold text-slate-700"
                >
                  Ask a Nepali Financial Regulation Question
                </label>
                {query.trim() && (
                  <span
                    className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${SCRIPT_LABELS[typedScript].cls}`}
                  >
                    Detected: {SCRIPT_LABELS[typedScript].label}
                  </span>
                )}
              </div>

              <div className="flex flex-col gap-2 sm:flex-row">
                <input
                  id="rag-query-input"
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Ask in नेपाली, Romanized Nepali (e.g. share dhito karja ko limit kati cha?), or English..."
                  className="flex-1 rounded-xl border border-slate-300 bg-slate-50/60 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#0f4c81] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0f4c81]/15"
                />
                {isLoading ? (
                  <button
                    type="button"
                    onClick={handleStop}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-slate-800 px-4 py-2.5 text-sm font-semibold text-white hover:bg-slate-900 cursor-pointer"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                    <span>Stop</span>
                  </button>
                ) : (
                  <button
                    type="submit"
                    disabled={!query.trim()}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-[#0f4c81] px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition-colors hover:bg-[#0c3d68] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
                  >
                    <Send className="h-3.5 w-3.5" />
                    <span>Ask</span>
                  </button>
                )}
              </div>

              {/* Compact Glass-Box Pipeline Controls */}
              <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-slate-100 pt-2.5 text-xs text-slate-600">
                <div className="flex items-center gap-1.5">
                  <span className="font-medium text-slate-500">RRF:</span>
                  <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
                    {(["script_aware", "naive"] as RRFMode[]).map((mode) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => setRrfMode(mode)}
                        className={[
                          "rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors cursor-pointer",
                          rrfMode === mode
                            ? "bg-white text-[#0f4c81] shadow-2xs"
                            : "text-slate-500 hover:text-slate-800",
                        ].join(" ")}
                      >
                        {mode === "script_aware" ? "Script-Aware" : "Naive"}
                      </button>
                    ))}
                  </div>
                </div>

                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useNormalization}
                    onChange={(e) => setUseNormalization(e.target.checked)}
                    className="rounded border-slate-300 text-[#0f4c81] focus:ring-[#0f4c81]"
                  />
                  <span>Normalize Romanized</span>
                </label>

                <label
                  className="inline-flex items-center gap-1.5 cursor-pointer"
                  title={
                    health && !health.reranker_available
                      ? "Cross-encoder reranker is not loaded on this backend instance"
                      : "Enable BAAI/bge-reranker-v2-m3 cross-encoder reranking"
                  }
                >
                  <input
                    type="checkbox"
                    checked={useReranker}
                    onChange={(e) => setUseReranker(e.target.checked)}
                    className="rounded border-slate-300 text-[#0f4c81] focus:ring-[#0f4c81]"
                  />
                  <span>
                    Reranker
                    {health && !health.reranker_available && (
                      <span className="ml-1 text-[10px] text-slate-400">
                        (n/a)
                      </span>
                    )}
                  </span>
                </label>

                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={includeComparison}
                    onChange={(e) => setIncludeComparison(e.target.checked)}
                    className="rounded border-slate-300 text-[#0f4c81] focus:ring-[#0f4c81]"
                  />
                  <span>Compare RRF</span>
                </label>

                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useStreaming}
                    onChange={(e) => setUseStreaming(e.target.checked)}
                    className="rounded border-slate-300 text-[#0f4c81] focus:ring-[#0f4c81]"
                  />
                  <span>Stream SSE</span>
                </label>

                <div className="ml-auto flex items-center gap-1.5">
                  <Cpu className="h-3.5 w-3.5 text-slate-400" />
                  <select
                    aria-label="LLM Provider"
                    value={provider}
                    onChange={(e) =>
                      setProvider(e.target.value as ProviderName)
                    }
                    className="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-700 focus:border-[#0f4c81] focus:outline-none"
                  >
                    <option value="gemini">Gemini Flash-Lite</option>
                    <option value="groq">Groq Qwen3.8-27B</option>
                  </select>
                </div>
              </div>
            </form>

            {/* 3-Script Example Switcher */}
            <ExampleSwitcher
              examples={examples}
              disabled={isLoading}
              activeExampleKey={activeExampleKey}
              onSelectExample={handleSelectExample}
            />

            {/* Error Banner */}
            {errorMsg && (
              <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                <div>
                  <p className="font-semibold">Request Error</p>
                  <p className="mt-0.5">{errorMsg}</p>
                </div>
              </div>
            )}

            {/* Answer & Groundedness Card */}
            {(isLoading || displayedAnswer || finalResponse) && (
              <section
                aria-label="Grounded Regulatory Answer"
                className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs space-y-4"
              >
                {/* Answer Header */}
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                  <div className="flex items-center gap-2">
                    {isLoading ? (
                      <Loader2 className="h-4 w-4 animate-spin text-[#0f4c81]" />
                    ) : finalResponse?.is_refusal ? (
                      <ShieldAlert className="h-4 w-4 text-amber-600" />
                    ) : (
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                    )}
                    <h2 className="text-sm font-semibold text-slate-900">
                      {finalResponse?.is_refusal
                        ? "Refusal Guardrail Activated"
                        : "Citation-Grounded Answer"}
                    </h2>
                    {liveScript && (
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${SCRIPT_LABELS[liveScript].cls}`}
                      >
                        {SCRIPT_LABELS[liveScript].label}
                      </span>
                    )}
                  </div>

                  {finalResponse && (
                    <span className="font-mono text-[11px] text-slate-500">
                      {finalResponse.provider} · {finalResponse.model}
                    </span>
                  )}
                </div>

                {/* Inline Normalized Query Banner */}
                {provenance?.was_normalized && provenance.normalized_query && (
                  <div className="flex flex-wrap items-center gap-2 rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2 text-xs text-amber-950">
                    <Sparkles className="h-3.5 w-3.5 shrink-0 text-amber-700" />
                    <span className="font-semibold">Normalized Query:</span>
                    <span className="font-medium">
                      {provenance.normalized_query}
                    </span>
                    <span className="ml-auto font-mono text-[10px] text-amber-700">
                      {provenance.normalization_method} (
                      {timings?.normalize.toFixed(0)}ms)
                    </span>
                  </div>
                )}

                {/* Answer Text with Clickable Inline [chunk_id] Badges */}
                <CitationAnswer
                  answer={displayedAnswer}
                  retrievedChunkIds={retrievedChunkIds}
                  hallucinatedIds={hallucinatedCitationSet}
                  selectedChunkId={selectedChunkId}
                  isStreaming={isStreaming}
                  onSelectCitation={handleSelectCitation}
                />

                {/* Verification & Telemetry Footer */}
                {finalResponse && (
                  <div className="flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3 text-xs">
                    <span className="inline-flex items-center gap-1 rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-medium text-emerald-800">
                      <CheckCircle2 className="h-3 w-3" />
                      {finalResponse.verified_citations.length} Verified
                      Citation
                      {finalResponse.verified_citations.length === 1 ? "" : "s"}
                    </span>

                    <span
                      className={[
                        "inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-medium",
                        finalResponse.hallucinated_citations.length === 0
                          ? "border-slate-200 bg-slate-50 text-slate-600"
                          : "border-rose-300 bg-rose-50 text-rose-700",
                      ].join(" ")}
                    >
                      {finalResponse.hallucinated_citations.length} Hallucinated
                    </span>

                    {finalResponse.is_refusal && (
                      <span className="inline-flex items-center gap-1 rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 font-medium text-amber-800">
                        Unanswerable / Refused
                      </span>
                    )}

                    <span className="ml-auto font-mono text-[11px] text-slate-500">
                      {finalResponse.timings_ms.total.toFixed(0)} ms ·{" "}
                      {finalResponse.usage.total_tokens} tok
                    </span>
                  </div>
                )}
              </section>
            )}
          </div>
        </main>

        {/* Desktop Sticky Retrieval Inspector Column */}
        {inspectorOpenDesktop && (
          <div className="hidden w-[420px] shrink-0 border-l border-slate-200 lg:block xl:w-[460px]">
            <div className="sticky top-[57px] h-[calc(100vh-57px)]">
              <RetrievalInspector
                chunks={chunks}
                comparisonChunks={comparisonChunks}
                provenance={provenance}
                timings={timings}
                verifiedCitations={verifiedCitationSet}
                selectedChunkId={selectedChunkId}
                onSelectChunk={setSelectedChunkId}
              />
            </div>
          </div>
        )}
      </div>

      {/* Mobile Slide-Over Retrieval Inspector Drawer */}
      {inspectorOpenMobile && (
        <div className="fixed inset-0 z-50 flex justify-end lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40 backdrop-blur-[1px]"
            onClick={() => setInspectorOpenMobile(false)}
          />
          <div className="relative z-10 h-full w-full max-w-md shadow-2xl">
            <RetrievalInspector
              chunks={chunks}
              comparisonChunks={comparisonChunks}
              provenance={provenance}
              timings={timings}
              verifiedCitations={verifiedCitationSet}
              selectedChunkId={selectedChunkId}
              onSelectChunk={setSelectedChunkId}
              onCloseMobile={() => setInspectorOpenMobile(false)}
            />
          </div>
        </div>
      )}
    </div>
  );
}
