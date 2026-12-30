"use client";

import React from "react";
import { AlertTriangle, CheckCircle2 } from "lucide-react";

interface CitationAnswerProps {
  answer: string;
  retrievedChunkIds: Set<string>;
  hallucinatedIds: Set<string>;
  selectedChunkId: string | null;
  isStreaming: boolean;
  onSelectCitation: (chunkId: string) => void;
}

const CHUNK_ID_PATTERN = /^[a-z0-9]+(?:_[a-z0-9]+)+_c\d+$/i;

export function CitationAnswer({
  answer,
  retrievedChunkIds,
  hallucinatedIds,
  selectedChunkId,
  isStreaming,
  onSelectCitation,
}: CitationAnswerProps) {
  if (!answer && isStreaming) {
    return (
      <div className="flex items-center gap-2 text-sm text-slate-500">
        <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-[#0f4c81]" />
        <span>Generating citation-grounded answer...</span>
      </div>
    );
  }

  // Split text preserving bracketed groups like [nrb_mp_2082_83_ne_c003] or [id1, id2]
  const segments = answer.split(/(\[[^\[\]]+\])/g);

  return (
    <div className="whitespace-pre-wrap text-[15px] leading-7 text-slate-800">
      {segments.map((seg, idx) => {
        if (!seg.startsWith("[") || !seg.endsWith("]")) {
          return <React.Fragment key={idx}>{seg}</React.Fragment>;
        }

        const inner = seg.slice(1, -1).trim();
        const parts = inner
          .split(/[,;]/)
          .map((p) => p.trim())
          .filter(Boolean);

        const looksLikeCitations =
          parts.length > 0 &&
          parts.every(
            (p) => retrievedChunkIds.has(p) || CHUNK_ID_PATTERN.test(p)
          );

        if (!looksLikeCitations) {
          return <React.Fragment key={idx}>{seg}</React.Fragment>;
        }

        return (
          <span key={idx} className="inline-flex flex-wrap items-center gap-1 mx-0.5 align-baseline">
            {parts.map((cid) => {
              const isVerified = retrievedChunkIds.has(cid);
              const isHallucinated = !isVerified && hallucinatedIds.has(cid);
              const isSelected = selectedChunkId === cid;

              return (
                <button
                  key={`${idx}-${cid}`}
                  type="button"
                  onClick={() => onSelectCitation(cid)}
                  title={
                    isVerified
                      ? `Inspect verified regulatory clause ${cid}`
                      : `Unverified / hallucinated citation: ${cid}`
                  }
                  className={[
                    "inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 font-mono text-[11px] font-medium transition-all cursor-pointer",
                    isVerified
                      ? isSelected
                        ? "border-emerald-700 bg-emerald-700 text-white shadow-sm ring-2 ring-emerald-200"
                        : "border-emerald-200 bg-emerald-50 text-emerald-800 hover:border-emerald-400 hover:bg-emerald-100"
                      : isHallucinated
                        ? "border-red-300 bg-red-50 text-red-700 hover:bg-red-100"
                        : "border-slate-300 bg-slate-100 text-slate-700 hover:bg-slate-200",
                  ].join(" ")}
                >
                  {isVerified ? (
                    <CheckCircle2 className="h-3 w-3 shrink-0" />
                  ) : (
                    <AlertTriangle className="h-3 w-3 shrink-0" />
                  )}
                  <span>{cid}</span>
                </button>
              );
            })}
          </span>
        );
      })}
      {isStreaming && <span className="streaming-caret" aria-hidden="true" />}
    </div>
  );
}
