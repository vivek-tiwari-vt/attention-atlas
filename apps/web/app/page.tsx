'use client';

import { FormEvent, useEffect, useMemo, useRef, useState } from 'react';

type SessionResponse = {
  id: string;
  model: string;
  adapter: string;
  capture_mode: string;
  status: string;
  max_tokens: number;
  current_token_index: number;
  last_event_index: number;
  created_at: string;
  updated_at?: string;
  started_at?: string;
  completed_at?: string;
  trace_parquet_path?: string;
  error_message?: string;
};

type EventType = 'token_step' | 'attention_frame' | 'anomaly_event' | 'stream_status' | 'session_status' | 'control_state';

type StreamEvent = {
  version: '1.0';
  event_type: EventType;
  timestamp: string;
  event_index?: number;
  payload: any;
};

const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? 'http://localhost:8000/v1';
const WS_BASE = process.env.NEXT_PUBLIC_WS_BASE ?? 'ws://localhost:8000/v1';

function reconstructSparse(payload: any): number[] {
  const sparse = payload?.weights;
  if (!sparse || sparse.encoding !== 'sparse-v1') return [];
  const size = sparse.shape?.[1] ?? 0;
  const out = Array.from({ length: size }, () => 0);
  for (let i = 0; i < sparse.indices.length; i += 1) {
    out[sparse.indices[i]] = sparse.values[i];
  }
  return out;
}

function parseTokenIndices(input: string): number[] {
  return input
    .split(',')
    .map((x) => x.trim())
    .filter(Boolean)
    .map((x) => Number(x))
    .filter((x) => Number.isInteger(x) && x >= 0);
}

export default function HomePage() {
  const wsRef = useRef<WebSocket | null>(null);
  const liveEventIndexSetRef = useRef<Set<number>>(new Set());

  const [model, setModel] = useState('meta-llama/Llama-3.1-8B-Instruct');
  const [adapter, setAdapter] = useState('mock');
  const [prompt, setPrompt] = useState('Find the key risk in this plan and explain it.');
  const [maxTokens, setMaxTokens] = useState(48);
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [sessionStatus, setSessionStatus] = useState('idle');
  const [tokens, setTokens] = useState<any[]>([]);
  const [frames, setFrames] = useState<any[]>([]);
  const [anomalies, setAnomalies] = useState<any[]>([]);
  const [layerFilter, setLayerFilter] = useState<number>(0);
  const [headFilter, setHeadFilter] = useState<number>(0);
  const [replayTotal, setReplayTotal] = useState(0);
  const [replayEvents, setReplayEvents] = useState<StreamEvent[]>([]);
  const [replayCursor, setReplayCursor] = useState(0);
  const [liveEventCount, setLiveEventCount] = useState(0);
  const [error, setError] = useState('');
  const [breakpointText, setBreakpointText] = useState('');
  const [breakOnShift, setBreakOnShift] = useState(false);
  const [breakOnDispersion, setBreakOnDispersion] = useState(false);
  const [breakOnDeadZone, setBreakOnDeadZone] = useState(false);
  const [breakOnRot, setBreakOnRot] = useState(false);

  const layers = useMemo(() => Array.from(new Set(frames.map((f) => f.layer))).sort((a, b) => a - b), [frames]);
  const heads = useMemo(() => Array.from(new Set(frames.map((f) => f.head))).sort((a, b) => a - b), [frames]);

  const selectedReplayEvent = replayEvents[replayCursor] ?? null;

  const latestLiveFrame = useMemo(() => {
    const filtered = frames.filter((f) => f.layer === layerFilter && f.head === headFilter);
    return filtered.at(-1) ?? frames.at(-1) ?? null;
  }, [frames, layerFilter, headFilter]);

  const selectedFramePayload = useMemo(() => {
    if (selectedReplayEvent?.event_type === 'attention_frame') {
      return selectedReplayEvent.payload;
    }
    return latestLiveFrame;
  }, [selectedReplayEvent, latestLiveFrame]);

  const heat = useMemo(() => (selectedFramePayload ? reconstructSparse(selectedFramePayload) : []), [selectedFramePayload]);

  const parityLabel = useMemo(() => {
    if (!session || replayTotal === 0) return 'not available';
    const diff = Math.abs(replayTotal - liveEventCount);
    if (diff === 0) return 'exact';
    if (diff <= 2) return `near (diff ${diff})`;
    return `mismatch (diff ${diff})`;
  }, [session, replayTotal, liveEventCount]);

  async function createSession(e: FormEvent) {
    e.preventDefault();
    setError('');
    setTokens([]);
    setFrames([]);
    setAnomalies([]);
    setReplayEvents([]);
    setReplayCursor(0);
    setReplayTotal(0);
    liveEventIndexSetRef.current = new Set();
    setLiveEventCount(0);

    const breakOnAnomalyTypes = [
      breakOnShift ? 'shift' : null,
      breakOnDispersion ? 'dispersion' : null,
      breakOnDeadZone ? 'dead_zone' : null,
      breakOnRot ? 'rot' : null,
    ].filter(Boolean);

    try {
      const response = await fetch(`${API_BASE}/sessions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model,
          prompt,
          adapter,
          capture_mode: 'sampled',
          max_tokens: maxTokens,
          adapter_config: {},
          metadata: { max_attention_frames: 96 },
          breakpoints_token_indices: parseTokenIndices(breakpointText),
          break_on_anomaly_types: breakOnAnomalyTypes,
        }),
      });

      if (!response.ok) {
        const body = await response.text();
        throw new Error(`Failed to create session: ${body}`);
      }

      const created: SessionResponse = await response.json();
      setSession(created);
      setSessionStatus(created.status);
    } catch (err: any) {
      setError(err?.message ?? 'Failed to create session');
    }
  }

  async function loadReplay() {
    if (!session) return;
    const response = await fetch(`${API_BASE}/sessions/${session.id}/replay?page=1&page_size=5000`);
    if (!response.ok) return;
    const data = await response.json();
    setReplayEvents(data.events);
    setReplayTotal(data.total_events);
    setReplayCursor(Math.max(0, data.events.length - 1));
  }

  async function loadAnomalies() {
    if (!session) return;
    const response = await fetch(`${API_BASE}/sessions/${session.id}/anomalies`);
    if (!response.ok) return;
    const data = await response.json();
    setAnomalies(data);
  }

  async function controlSession(action: string) {
    if (!session) return;
    setError('');
    const response = await fetch(`${API_BASE}/sessions/${session.id}/control`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, token_indices: [], anomaly_types: [] }),
    });
    if (!response.ok) {
      const body = await response.text();
      setError(`Control failed: ${body}`);
      return;
    }
    const updated: SessionResponse = await response.json();
    setSession(updated);
    setSessionStatus(updated.status);
  }

  async function applyBreakpoints() {
    if (!session) return;
    const anomalyTypes = [
      breakOnShift ? 'shift' : null,
      breakOnDispersion ? 'dispersion' : null,
      breakOnDeadZone ? 'dead_zone' : null,
      breakOnRot ? 'rot' : null,
    ].filter(Boolean);

    const response = await fetch(`${API_BASE}/sessions/${session.id}/control`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'set_breakpoints', token_indices: parseTokenIndices(breakpointText), anomaly_types: anomalyTypes }),
    });

    if (!response.ok) {
      const body = await response.text();
      setError(`Breakpoint update failed: ${body}`);
      return;
    }

    const updated: SessionResponse = await response.json();
    setSession(updated);
  }

  useEffect(() => {
    if (!session) return;

    const ws = new WebSocket(`${WS_BASE}/sessions/${session.id}/stream`);
    wsRef.current = ws;

    ws.onmessage = (message) => {
      const event: StreamEvent = JSON.parse(message.data);
      if (typeof event.event_index === 'number') {
        liveEventIndexSetRef.current.add(event.event_index);
        setLiveEventCount(liveEventIndexSetRef.current.size);
      }

      if (event.event_type === 'token_step') {
        setTokens((prev) => [...prev, event.payload]);
      } else if (event.event_type === 'attention_frame') {
        setFrames((prev) => [...prev, event.payload]);
      } else if (event.event_type === 'anomaly_event') {
        setAnomalies((prev) => [...prev, event.payload]);
      } else if (event.event_type === 'session_status') {
        setSessionStatus(event.payload.status);
      }
    };

    ws.onclose = () => {
      void loadReplay();
      void loadAnomalies();
    };

    return () => {
      ws.close();
    };
  }, [session]);

  return (
    <main>
      <h1>AttentionAtlas</h1>
      <p>Real-time attention debugging for local open-source models.</p>

      <section className="panel">
        <form className="grid" onSubmit={createSession}>
          <div>
            <label>Model</label>
            <input value={model} onChange={(e) => setModel(e.target.value)} />
          </div>
          <div>
            <label>Adapter</label>
            <select value={adapter} onChange={(e) => setAdapter(e.target.value)}>
              <option value="mock">mock</option>
              <option value="transformers">transformers</option>
              <option value="vllm">vllm</option>
            </select>
          </div>
          <div>
            <label>Max Tokens</label>
            <input
              type="number"
              value={maxTokens}
              min={1}
              max={512}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
            />
          </div>
          <div style={{ gridColumn: '1 / -1' }}>
            <label>Prompt</label>
            <textarea rows={3} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          </div>
          <div>
            <label>Token Breakpoints (comma-separated)</label>
            <input value={breakpointText} onChange={(e) => setBreakpointText(e.target.value)} placeholder="4,8,12" />
          </div>
          <div>
            <label>Break on Anomalies</label>
            <div className="checkbox-row">
              <label><input type="checkbox" checked={breakOnShift} onChange={(e) => setBreakOnShift(e.target.checked)} /> shift</label>
              <label><input type="checkbox" checked={breakOnDispersion} onChange={(e) => setBreakOnDispersion(e.target.checked)} /> dispersion</label>
              <label><input type="checkbox" checked={breakOnDeadZone} onChange={(e) => setBreakOnDeadZone(e.target.checked)} /> dead-zone</label>
              <label><input type="checkbox" checked={breakOnRot} onChange={(e) => setBreakOnRot(e.target.checked)} /> rot</label>
            </div>
          </div>
          <div style={{ gridColumn: '1 / -1' }}>
            <button type="submit">Start Session</button>
          </div>
        </form>
      </section>

      {error ? (
        <section className="panel" style={{ marginTop: 16 }}>
          <p className="warn mono">{error}</p>
        </section>
      ) : null}

      <section className="grid" style={{ marginTop: 16 }}>
        <div className="panel">
          <h3>Session</h3>
          <p className="mono">ID: {session?.id ?? 'none'}</p>
          <p>Status: {sessionStatus}</p>
          <p>Current token: {session?.current_token_index ?? '-'}</p>
          <p>Live events: {liveEventCount}</p>
          <p>Replay events: {replayTotal}</p>
          <p>Parity: {parityLabel}</p>
          <div className="control-grid">
            <button disabled={!session} onClick={() => controlSession('pause')}>Pause</button>
            <button disabled={!session} onClick={() => controlSession('resume')}>Resume</button>
            <button disabled={!session} onClick={() => controlSession('stop')}>Stop</button>
            <button disabled={!session} onClick={applyBreakpoints}>Apply Breakpoints</button>
            <button disabled={!session} onClick={loadReplay}>Refresh Replay</button>
          </div>
        </div>

        <div className="panel">
          <h3>Layer / Head</h3>
          <label>Layer</label>
          <select value={layerFilter} onChange={(e) => setLayerFilter(Number(e.target.value))}>
            {(layers.length ? layers : [0]).map((l) => (
              <option key={l} value={l}>
                {l}
              </option>
            ))}
          </select>
          <label style={{ marginTop: 8 }}>Head</label>
          <select value={headFilter} onChange={(e) => setHeadFilter(Number(e.target.value))}>
            {(heads.length ? heads : [0]).map((h) => (
              <option key={h} value={h}>
                {h}
              </option>
            ))}
          </select>
        </div>
      </section>

      <section className="panel" style={{ marginTop: 16 }}>
        <h3>Replay Timeline</h3>
        {replayEvents.length > 0 ? (
          <>
            <input
              type="range"
              min={0}
              max={Math.max(0, replayEvents.length - 1)}
              value={replayCursor}
              onChange={(e) => setReplayCursor(Number(e.target.value))}
            />
            <div className="timeline-row mono">
              <span>index: {selectedReplayEvent?.event_index ?? '-'}</span>
              <span>type: {selectedReplayEvent?.event_type ?? '-'}</span>
              <span>cursor: {replayCursor + 1}/{replayEvents.length}</span>
            </div>
          </>
        ) : (
          <p>No replay loaded yet.</p>
        )}
      </section>

      <section className="grid" style={{ marginTop: 16 }}>
        <div className="panel">
          <h3>Attention Heatmap</h3>
          <p>
            token: <span className="mono">{selectedFramePayload?.token_index ?? '-'}</span> layer:{' '}
            <span className="mono">{selectedFramePayload?.layer ?? '-'}</span> head: <span className="mono">{selectedFramePayload?.head ?? '-'}</span>
          </p>
          <div className="heatmap">
            {heat.map((v, idx) => (
              <div
                key={idx}
                className="cell"
                title={`${idx}: ${v.toFixed(4)}`}
                style={{ backgroundColor: `rgba(13,148,136,${Math.min(1, v * 8)})` }}
              />
            ))}
          </div>
        </div>

        <div className="panel">
          <h3>Token Trace</h3>
          <ul className="list mono">
            {tokens.map((t, idx) => (
              <li key={idx}>
                #{t.token_index} {t.token_text} logp={t.logprob} latency={t.latency_ms}ms
              </li>
            ))}
          </ul>
        </div>

        <div className="panel">
          <h3>Anomalies</h3>
          <ul className="list mono">
            {anomalies.map((a, idx) => (
              <li key={idx} className={a.severity === 'high' || a.severity === 'critical' ? 'warn' : ''}>
                {a.type} conf={Number(a.confidence).toFixed(2)} layer={a.evidence?.layer} head={a.evidence?.head} token={a.evidence?.token_index}
              </li>
            ))}
          </ul>
        </div>
      </section>
    </main>
  );
}
