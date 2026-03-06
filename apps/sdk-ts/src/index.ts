export type CreateSessionRequest = {
  model: string;
  prompt: string;
  adapter?: 'mock' | 'transformers' | 'vllm';
  adapter_config?: Record<string, unknown>;
  capture_mode?: 'full' | 'sampled';
  max_tokens?: number;
  metadata?: Record<string, unknown>;
  breakpoints_token_indices?: number[];
  break_on_anomaly_types?: Array<'shift' | 'dispersion' | 'dead_zone' | 'rot'>;
};

export type SessionControlRequest = {
  action: 'pause' | 'resume' | 'stop' | 'set_breakpoints' | 'clear_breakpoints';
  token_indices?: number[];
  anomaly_types?: Array<'shift' | 'dispersion' | 'dead_zone' | 'rot'>;
};

export class AttentionAtlasClient {
  constructor(private baseUrl = 'http://localhost:8000/v1') {}

  async createSession(input: CreateSessionRequest) {
    const res = await fetch(`${this.baseUrl}/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(input),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  async getSession(sessionId: string) {
    const res = await fetch(`${this.baseUrl}/sessions/${sessionId}`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  async controlSession(sessionId: string, input: SessionControlRequest) {
    const res = await fetch(`${this.baseUrl}/sessions/${sessionId}/control`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(input),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  async getReplay(
    sessionId: string,
    options: { page?: number; pageSize?: number; fromEventIndex?: number; toEventIndex?: number; eventType?: string } = {},
  ) {
    const params = new URLSearchParams();
    params.set('page', String(options.page ?? 1));
    params.set('page_size', String(options.pageSize ?? 200));
    if (typeof options.fromEventIndex === 'number') params.set('from_event_index', String(options.fromEventIndex));
    if (typeof options.toEventIndex === 'number') params.set('to_event_index', String(options.toEventIndex));
    if (options.eventType) params.set('event_type', options.eventType);

    const res = await fetch(`${this.baseUrl}/sessions/${sessionId}/replay?${params.toString()}`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  async getAnomalies(sessionId: string) {
    const res = await fetch(`${this.baseUrl}/sessions/${sessionId}/anomalies`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  async exportSession(sessionId: string) {
    const res = await fetch(`${this.baseUrl}/sessions/${sessionId}/export`);
    if (!res.ok) throw new Error(await res.text());
    return res.arrayBuffer();
  }

  async importSession(bundleBytes: ArrayBuffer | Uint8Array) {
    const body = bundleBytes instanceof Uint8Array ? bundleBytes : new Uint8Array(bundleBytes);
    const res = await fetch(`${this.baseUrl}/sessions/import`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/gzip' },
      body,
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }
}
