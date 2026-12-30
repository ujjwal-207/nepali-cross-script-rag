import type {
  ExampleQueryItem,
  HealthResponse,
  QueryRequest,
  QueryResponse,
  RetrievalStreamEvent,
  ScriptType,
} from "./types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:9000"
).replace(/\/+$/, "");

export const FALLBACK_EXAMPLES: ExampleQueryItem[] = [
  {
    id: "margin_lending_limit",
    topic: "Margin Lending Individual Limit",
    authority: "NRB",
    is_unanswerable: false,
    devanagari: "शेयर धितो कर्जाको व्यक्तिगत सीमा कति तोकिएको छ?",
    romanized: "share dhito karja ko individual limit kati tokeko chha?",
    english:
      "What is the individual limit set for share collateral (margin) loans?",
  },
  {
    id: "policy_bank_rate",
    topic: "NRB Monetary Policy Rates (FY 2082/83)",
    authority: "NRB",
    is_unanswerable: false,
    devanagari:
      "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीतिमा नीतिगत दर र बैंकदर कति तोकिएको छ?",
    romanized:
      "2082/83 ko monetary policy ma policy rate ra bank rate kati tokeko cha?",
    english:
      "What are the policy rate and bank rate set in the FY 2082/83 Monetary Policy?",
  },
  {
    id: "sebon_ipo_allotment",
    topic: "SEBON Public Issue & Allotment Rules",
    authority: "SEBON",
    is_unanswerable: false,
    devanagari:
      "सार्वजनिक निष्कासन (आईपीओ) मा धितोपत्र बाँडफाँड कति दिनभित्र गरिसक्नुपर्छ?",
    romanized: "IPO ma share badfad kati din bhitra garnuparcha?",
    english:
      "Within how many days must securities allotment be completed for a public issue (IPO)?",
  },
  {
    id: "unanswerable_live_price",
    topic: "Unanswerable Guardrail (Live Stock Price)",
    authority: "Refusal Test",
    is_unanswerable: true,
    devanagari: "आज नेप्सेमा नबिल बैंकको शेयर मूल्य कति छ?",
    romanized: "aaja NEPSE ma Nabil Bank ko share price kati chha?",
    english: "What is today's share price of Nabil Bank on NEPSE?",
  },
];

const ROMANIZED_MARKERS = new Set([
  "kati",
  "hunchha",
  "huncha",
  "parcha",
  "parchha",
  "parne",
  "garnu",
  "garna",
  "ko",
  "ma",
  "le",
  "ra",
  "ke",
  "kun",
  "kasari",
  "kahile",
  "samma",
  "cha",
  "chha",
  "xa",
  "tokeko",
  "lagi",
  "aaja",
  "bata",
  "bhane",
  "din",
]);

export function detectScriptClient(text: string): ScriptType {
  const trimmed = text.trim();
  if (!trimmed) return "english";
  if (/[\u0900-\u0963\u0966-\u097F]/.test(trimmed)) return "devanagari";
  const tokens = trimmed.toLowerCase().match(/[a-z]+/g) || [];
  const hits = tokens.filter((t) => ROMANIZED_MARKERS.has(t)).length;
  if (hits >= 2 || (hits >= 1 && tokens.length <= 5)) return "romanized";
  return "english";
}

export async function fetchHealth(
  signal?: AbortSignal
): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, {
    method: "GET",
    cache: "no-store",
    signal,
  });
  if (!res.ok) {
    throw new Error(`Health check failed (HTTP ${res.status})`);
  }
  return (await res.json()) as HealthResponse;
}

export async function fetchExamples(
  signal?: AbortSignal
): Promise<ExampleQueryItem[]> {
  const res = await fetch(`${API_BASE_URL}/examples`, {
    method: "GET",
    cache: "no-store",
    signal,
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch examples (HTTP ${res.status})`);
  }
  const data = (await res.json()) as { examples: ExampleQueryItem[] };
  return data.examples;
}

export async function runQuerySync(
  payload: QueryRequest,
  signal?: AbortSignal
): Promise<QueryResponse> {
  const res = await fetch(`${API_BASE_URL}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as QueryResponse;
}

export interface StreamCallbacks {
  onRetrieval: (event: RetrievalStreamEvent) => void;
  onToken: (delta: string) => void;
  onDone: (response: QueryResponse) => void;
  onError: (detail: string) => void;
}

export async function runQueryStream(
  payload: QueryRequest,
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/query/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  if (!res.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchBlock = (block: string) => {
    const trimmed = block.trim();
    if (!trimmed) return;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const rawJson = dataLines.join("\n");
    try {
      const parsed = JSON.parse(rawJson);
      if (eventName === "retrieval") {
        callbacks.onRetrieval(parsed as RetrievalStreamEvent);
      } else if (eventName === "token") {
        if (typeof parsed.text === "string") callbacks.onToken(parsed.text);
      } else if (eventName === "done") {
        callbacks.onDone(parsed as QueryResponse);
      } else if (eventName === "error") {
        callbacks.onError(String(parsed.detail || "Streaming error occurred."));
      }
    } catch {
      // ignore malformed frames
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      dispatchBlock(part);
    }
  }

  buffer += decoder.decode();
  if (buffer.trim()) {
    dispatchBlock(buffer);
  }
}
