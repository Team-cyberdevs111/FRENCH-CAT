import type {
  ApiKeyRecord,
  AssistantMessage,
  AuthUser,
  LayerTrace,
  PlanTier,
  PolicyConfig,
  ProjectItem,
  ScanResult,
  SavedChatSession,
  TelemetryLogEntry,
  ThreatCategory,
} from './types';

interface BackendScanResponse {
  classifier_backend?: 'transformer' | 'tfidf' | null;
  verdict: 'ALLOW' | 'SANITIZE' | 'BLOCK';
  risk_score: number;
  layer_scores: Record<string, number>;
  layer_triggered: string;
  reason: string;
  normalized_prompt?: string;
  latency_ms: Record<string, number>;
}

interface BackendChatResponse extends BackendScanResponse {
  reply: string;
  conversation_id?: string | null;
  output_guard: {
    leaked: boolean;
    reason: string;
  };
}

export interface BackendHealth {
  status: string;
  version: string;
  layers_loaded: string[];
  models: Record<string, unknown>;
}

export type NewsSourceFilter = 'all' | 'securitytabs' | 'resilience' | 'cisa';

export interface NewsArticle {
  id: string;
  title: string;
  description: string | null;
  publisher: string;
  url: string;
  published_at: string | null;
  categories: string[];
  topics: string[];
  cve_ids: string[];
  provider: 'securitytabs' | 'resilience' | 'cisa';
  providers: Array<'securitytabs' | 'resilience' | 'cisa'>;
  is_kev: boolean;
}

export interface KevItem {
  cve_id: string;
  vendor: string;
  product: string;
  name: string;
  description: string;
  date_added: string;
  due_date: string | null;
  ransomware_use: string | null;
  url: string;
}

export interface NewsProviderStatus {
  id: 'securitytabs' | 'resilience' | 'cisa';
  label: string;
  status:
    | 'ok'
    | 'cached'
    | 'stale'
    | 'unavailable'
    | 'rate_limited'
    | 'invalid_response'
    | 'not_requested'
    | 'search_not_supported';
  updated_at: string | null;
  message: string | null;
  retry_after: number | null;
}

export interface NewsResponse {
  articles: NewsArticle[];
  kev: KevItem[];
  categories: string[];
  trending_topics: string[];
  providers: NewsProviderStatus[];
  total: number;
  has_more: boolean;
  next_security_cursor: string | null;
  next_resilience_offset: number | null;
  next_kev_offset: number | null;
  security_done: boolean;
  resilience_done: boolean;
  last_updated_at: string | null;
  attribution: string;
}

export interface NewsQuery {
  q?: string;
  category?: string;
  source?: NewsSourceFilter;
  since?: string;
  until?: string;
  limit?: number;
  securityCursor?: string | null;
  resilienceOffset?: number;
  kevOffset?: number;
  securityDone?: boolean;
  resilienceDone?: boolean;
  refresh?: boolean;
}

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/+$/, '');

interface RequestOptions {
  method?: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE';
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
  headers?: Record<string, string>;
}

function validationMessage(issue: unknown): string {
  if (typeof issue === 'string') return issue.trim();
  if (!issue || typeof issue !== 'object') return '';

  const { loc, msg, type, ctx } = issue as {
    loc?: unknown;
    msg?: unknown;
    type?: string;
    ctx?: { min_length?: number; max_length?: number };
  };
  if (typeof msg !== 'string') return '';
  const field = Array.isArray(loc) ? loc[loc.length - 1] : undefined;
  if (typeof field !== 'string' || ['body', 'query', 'path', 'header'].includes(field)) return msg;
  const label = field.charAt(0).toUpperCase() + field.slice(1).replace(/_/g, ' ');
  if (type === 'string_too_short' && ctx?.min_length) {
    return ctx.min_length === 1 ? `${label} is required.` : `${label} must contain at least ${ctx.min_length} characters.`;
  }
  if (type === 'string_too_long' && ctx?.max_length) {
    return `${label} must contain at most ${ctx.max_length} characters.`;
  }
  return `${label}: ${msg}`;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method, body, signal, timeoutMs = import.meta.env.PROD ? 90000 : 12000, headers } = options;
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  const abort = () => controller.abort();
  signal?.addEventListener('abort', abort, { once: true });
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method: method ?? (body === undefined ? 'GET' : 'POST'),
      credentials: 'include',
      signal: controller.signal,
      headers: {
        ...(body === undefined ? {} : { 'Content-Type': 'application/json' }),
        ...headers,
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (error) {
    if (controller.signal.aborted) {
      throw new Error('The backend request timed out or was cancelled.');
    }
    const detail = error instanceof Error ? error.message : 'Network request failed.';
    throw new Error(`Cannot reach the PromptShield backend at ${API_BASE_URL}: ${detail}`);
  } finally {
    window.clearTimeout(timeout);
    signal?.removeEventListener('abort', abort);
  }

  if (!response.ok) {
    if (response.status === 401 && !path.startsWith('/auth/')) {
      window.dispatchEvent(new Event('session-expired'));
    }
    const text = await response.text();
    let detail = text || response.statusText;
    try {
      const payload = JSON.parse(text);
      const value = payload?.detail ?? payload?.message ?? payload;
      const issues = Array.isArray(value) ? value : [value];
      const message = issues.map(validationMessage).filter(Boolean).join(' ');
      if (response.status === 422 && typeof value === 'object') {
        detail = message || 'Please check the submitted fields.';
      } else {
        detail = message || response.statusText || 'Request failed';
      }
    } catch {
      // Keep plain-text API errors readable.
    }
    if (response.status === 422) throw new Error(detail);
    throw new Error(`Backend request failed (${response.status}): ${detail}`);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

function categoryFrom(reason: string, layer: string, verdict: BackendScanResponse['verdict']): ThreatCategory {
  const context = `${reason} ${layer}`.toLowerCase();
  if (/system prompt|extraction|developer prompt/.test(context)) return 'System Prompt Extraction';
  if (/jailbreak|persona/.test(context)) return 'Jailbreak Attempt';
  if (/delimiter|indirect/.test(context)) return 'Indirect Prompt Injection';
  if (/tool|shell|sql|admin/.test(context)) return 'Unauthorized Tool Usage';
  if (/secret|credential|sensitive|pii|token/.test(context)) return 'Sensitive Data Exposure';
  return verdict === 'ALLOW' ? 'Benign Query' : 'Prompt Injection';
}

function toScanResult(data: BackendScanResponse, originalPrompt: string): ScanResult {
  const riskScore = Math.round(data.risk_score * 100);
  const verdict =
    data.verdict === 'BLOCK'
      ? 'MALICIOUS'
      : data.verdict === 'SANITIZE'
        ? 'SUSPICIOUS'
        : 'SAFE';
  const action = data.verdict === 'SANITIZE' ? 'REVIEW' : data.verdict;
  const names: Record<string, string> = {
    normalizer: 'Input Normalizer',
    rules: 'Rule Engine',
    classifier: data.classifier_backend
      ? `Intent Classifier (${data.classifier_backend === 'transformer' ? 'Transformer' : 'TF-IDF'})`
      : 'Intent Classifier',
    similarity: 'Vector Similarity',
    llm_judge: 'Policy & Judge Escalation',
    output_guard: 'Output Guard',
  };
  const ids = ['normalizer', 'rules', 'classifier', 'similarity', 'llm_judge', 'output_guard'];
  const layers: LayerTrace[] = ids
    .filter((id) => id === 'normalizer' || id === 'output_guard' || id in data.layer_scores || id in data.latency_ms)
    .map((id) => {
      const score = Math.round((data.layer_scores[id] ?? 0) * 100);
      const isTriggered = data.layer_triggered === id;
      const status =
        isTriggered && verdict === 'MALICIOUS'
          ? 'blocked'
          : isTriggered || score >= 35
            ? 'flagged'
            : 'passed';
      const detail =
        id === 'normalizer'
          ? data.normalized_prompt && data.normalized_prompt !== originalPrompt
            ? 'Backend normalized the submitted prompt before inspection.'
            : 'Prompt passed through backend normalization.'
          : id === 'output_guard'
            ? 'Output inspection runs after model responses through the backend chat endpoint.'
            : id === data.layer_triggered
              ? data.reason
              : data.layer_scores[id] === undefined
                ? 'This layer did not run for this request.'
                : `${names[id]} returned a ${score}% risk score.`;

      return {
        id: id as LayerTrace['id'],
        name: names[id],
        status,
        score,
        durationMs: Math.round(data.latency_ms[id] ?? 0),
        detail,
      };
    });

  return {
    id: `api_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    timestamp: new Date().toISOString(),
    verdict,
    action,
    riskScore,
    category: categoryFrom(data.reason, data.layer_triggered, data.verdict),
    confidence: riskScore / 100,
    latencyMs: Math.round(data.latency_ms.total ?? 0),
    explanation: data.reason,
    suggestedAction:
      data.verdict === 'BLOCK'
        ? 'Block model execution and review the backend detection reason.'
        : data.verdict === 'SANITIZE'
          ? 'Treat this input as untrusted data and review the backend result.'
          : 'Prompt passed the backend firewall checks.',
    matchedSignals: data.layer_triggered === 'none' ? [] : [data.layer_triggered],
    layers,
  };
}

export function getBackendHealth(): Promise<BackendHealth> {
  return request<BackendHealth>('/health');
}

export function getOAuthProviders(): Promise<{ google: boolean; discord: boolean }> {
  return request('/auth/oauth/providers');
}

export function beginOAuth(provider: 'google' | 'discord'): void {
  window.location.assign(`${API_BASE_URL}/auth/oauth/${provider}`);
}

export interface ScanOptions {
  projectId?: string;
  environment?: ProjectItem['environment'];
  source?: TelemetryLogEntry['source'];
  signal?: AbortSignal;
  apiKey?: string;
}

export async function scanPrompt(prompt: string, options: ScanOptions = {}): Promise<ScanResult> {
  const result = await request<BackendScanResponse>('/scan', {
    body: {
      prompt,
      project_id: options.projectId,
      environment: options.environment,
      source: options.source,
    },
    signal: options.signal,
    headers: options.apiKey ? { 'X-API-Key': options.apiKey } : undefined,
  });
  return toScanResult(result, prompt);
}

export async function getCyberNews(
  query: NewsQuery = {},
  signal?: AbortSignal
): Promise<NewsResponse> {
  const params = new URLSearchParams();
  if (query.q) params.set('q', query.q);
  if (query.category) params.set('category', query.category);
  if (query.source && query.source !== 'all') params.set('source', query.source);
  if (query.since) params.set('since', query.since);
  if (query.until) params.set('until', query.until);
  if (query.limit) params.set('limit', String(query.limit));
  if (query.securityCursor) params.set('security_cursor', query.securityCursor);
  if (query.resilienceOffset !== undefined) {
    params.set('resilience_offset', String(query.resilienceOffset));
  }
  if (query.kevOffset !== undefined) params.set('kev_offset', String(query.kevOffset));
  if (query.securityDone) params.set('security_done', 'true');
  if (query.resilienceDone) params.set('resilience_done', 'true');
  if (query.refresh) params.set('refresh', 'true');
  const suffix = params.toString();
  return request<NewsResponse>(`/news${suffix ? `?${suffix}` : ''}`, {
    signal,
    timeoutMs: import.meta.env.PROD ? 90000 : 25000,
  });
}

export async function sendChatMessage(
  message: string,
  options: {
    conversationId?: string;
    projectId?: string;
    history?: Array<{ role: 'user' | 'assistant'; content: string }>;
    signal?: AbortSignal;
    apiKey?: string;
  } = {}
): Promise<{ reply: string; scan: ScanResult; outputGuardPassed: boolean; conversationId?: string }> {
  const result = await request<BackendChatResponse>('/chat', {
    body: {
      message,
      conversation_id: options.conversationId,
      project_id: options.projectId,
      history: options.history,
      firewall_enabled: true,
    },
    signal: options.signal,
    timeoutMs: import.meta.env.PROD ? 120000 : 70000,
    headers: options.apiKey ? { 'X-API-Key': options.apiKey } : undefined,
  });
  return {
    reply: result.reply,
    scan: toScanResult(result, message),
    outputGuardPassed: !result.output_guard.leaked,
    conversationId: result.conversation_id ?? undefined,
  };
}

interface ApiProject {
  id: string;
  name: string;
  description: string;
  environment: ProjectItem['environment'];
  provider: string;
  status: ProjectItem['status'];
  policy_preset: ProjectItem['policyPreset'];
  created_at: string;
  requests24h: number;
  blocked24h: number;
}

interface ApiPolicy {
  id: string;
  project_id: string;
  name: string;
  block_threshold: number;
  review_threshold: number;
  options: Record<string, boolean | string>;
  version: number;
  updated_at: string;
}

interface ApiKeyResponse {
  id: string;
  name: string;
  project_id: string;
  environment: ApiKeyRecord['environment'];
  permissions: ApiKeyRecord['permissions'];
  masked_key: string;
  created_at: string;
  expires_at: string;
  last_used_at: string | null;
  status: ApiKeyRecord['status'];
  secret?: string;
}

interface ApiLogResponse {
  id: string;
  timestamp: string;
  project_id: string | null;
  environment: TelemetryLogEntry['environment'];
  source: TelemetryLogEntry['source'];
  verdict: BackendScanResponse['verdict'];
  risk_score: number;
  category: ThreatCategory;
  reason: string;
  layer_scores: Record<string, number>;
  latency_ms: number;
}

function mapProject(item: ApiProject): ProjectItem {
  return {
    id: item.id,
    name: item.name,
    description: item.description,
    environment: item.environment,
    provider: item.provider,
    status: item.status,
    requests24h: item.requests24h,
    blocked24h: item.blocked24h,
    policyPreset: item.policy_preset,
    createdAt: item.created_at,
  };
}

function mapPolicy(item: ApiPolicy): PolicyConfig {
  return {
    id: item.id,
    name: item.name,
    projectId: item.project_id,
    blockThreshold: item.block_threshold,
    reviewThreshold: item.review_threshold,
    enableNormalizer: item.options.enableNormalizer !== false,
    enableRuleEngine: item.options.enableRuleEngine !== false,
    enableSimilarity: item.options.enableSimilarity !== false,
    enableClassifier: item.options.enableClassifier !== false,
    enableLlmJudge: item.options.enableLlmJudge !== false,
    enableOutputGuard: item.options.enableOutputGuard !== false,
    toolGuardMode:
      item.options.toolGuardMode === 'allowlist' || item.options.toolGuardMode === 'monitor'
        ? item.options.toolGuardMode
        : 'strict',
    updatedAt: item.updated_at,
    version: item.version,
  };
}

function mapLog(item: ApiLogResponse): TelemetryLogEntry {
  const verdict = item.verdict === 'BLOCK' ? 'MALICIOUS' : item.verdict === 'SANITIZE' ? 'SUSPICIOUS' : 'SAFE';
  return {
    id: item.id,
    timestamp: item.timestamp,
    projectId: item.project_id ?? '',
    environment: item.environment,
    verdict,
    action: item.verdict === 'SANITIZE' ? 'REVIEW' : item.verdict,
    riskScore: Math.round(item.risk_score * 100),
    category: item.category,
    latencyMs: Math.round(item.latency_ms),
    source: item.source,
  };
}

export async function login(input: { email: string; password: string }): Promise<AuthUser> {
  const result = await request<{ user: AuthUser }>('/auth/login', { body: input });
  return result.user;
}

export async function register(input: {
  name: string;
  email: string;
  password: string;
  organization?: string;
}): Promise<void> {
  await request('/auth/register', { body: input });
}

export async function verifyEmail(email: string, code: string): Promise<AuthUser> {
  const result = await request<{ user: AuthUser }>('/auth/verify-email', { body: { email, code } });
  return result.user;
}

export async function resendVerification(email: string): Promise<void> {
  await request('/auth/resend-verification', { body: { email } });
}

export async function requestPasswordReset(email: string): Promise<void> {
  await request('/auth/forgot-password', { body: { email } });
}

export async function resetPassword(email: string, code: string, newPassword: string): Promise<void> {
  await request('/auth/reset-password', { body: { email, code, new_password: newPassword } });
}

export async function getCurrentUserApi(): Promise<AuthUser | null> {
  const result = await request<{ user: AuthUser | null }>('/auth/me');
  return result.user;
}

export async function logout(): Promise<void> {
  await request('/auth/logout', { body: {} });
}

export async function updateProfile(user: AuthUser): Promise<AuthUser> {
  const result = await request<{ user: AuthUser }>('/auth/profile', {
    method: 'PATCH',
    body: { name: user.name, organization: user.organization, role: user.role },
  });
  return result.user;
}

export async function getProjects(): Promise<ProjectItem[]> {
  const rows = await request<ApiProject[]>('/projects');
  return rows.map(mapProject);
}

export async function createProject(project: Omit<ProjectItem, 'id' | 'createdAt' | 'requests24h' | 'blocked24h'>): Promise<ProjectItem> {
  const result = await request<ApiProject>('/projects', {
    body: { ...project, policy_preset: project.policyPreset },
  });
  return mapProject(result);
}

export async function updateProject(project: ProjectItem): Promise<ProjectItem> {
  const result = await request<ApiProject>(`/projects/${encodeURIComponent(project.id)}`, {
    method: 'PATCH',
    body: {
      name: project.name,
      description: project.description,
      environment: project.environment,
      provider: project.provider,
      status: project.status,
      policy_preset: project.policyPreset,
    },
  });
  return mapProject(result);
}

export async function getPolicies(): Promise<PolicyConfig[]> {
  const rows = await request<ApiPolicy[]>('/policies');
  return rows.map(mapPolicy);
}

export async function savePolicy(policy: PolicyConfig): Promise<PolicyConfig> {
  const body = {
    project_id: policy.projectId,
    name: policy.name,
    block_threshold: policy.blockThreshold,
    review_threshold: policy.reviewThreshold,
    options: {
      enableNormalizer: policy.enableNormalizer,
      enableRuleEngine: policy.enableRuleEngine,
      enableSimilarity: policy.enableSimilarity,
      enableClassifier: policy.enableClassifier,
      enableLlmJudge: policy.enableLlmJudge,
      enableOutputGuard: policy.enableOutputGuard,
      toolGuardMode: policy.toolGuardMode,
    },
  };
  const result = await request<ApiPolicy>(`/policies${policy.id ? `/${encodeURIComponent(policy.id)}` : ''}`, {
    method: policy.id ? 'PUT' : 'POST',
    body,
  });
  return mapPolicy(result);
}

export async function getApiKeys(projects: ProjectItem[]): Promise<ApiKeyRecord[]> {
  const rows = await request<ApiKeyResponse[]>('/api-keys');
  return rows.map((row) => ({
    id: row.id,
    name: row.name,
    projectId: row.project_id,
    projectName: projects.find((project) => project.id === row.project_id)?.name ?? 'Project',
    environment: row.environment,
    permissions: row.permissions,
    maskedKey: row.masked_key,
    createdAt: row.created_at,
    expiresAt: row.expires_at,
    lastUsedAt: row.last_used_at,
    status: row.status,
  }));
}

export async function createApiKey(input: {
  name: string;
  projectId: string;
  environment: ApiKeyRecord['environment'];
  permissions: ApiKeyRecord['permissions'];
  expiryDays: number;
}): Promise<{ record: ApiKeyRecord; secret: string }> {
  const row = await request<ApiKeyResponse>('/api-keys', {
    body: {
      name: input.name,
      project_id: input.projectId,
      environment: input.environment,
      permissions: input.permissions,
      expiry_days: input.expiryDays,
    },
  });
  return {
    record: {
      id: row.id,
      name: row.name,
      projectId: row.project_id,
      projectName: '',
      environment: row.environment,
      permissions: row.permissions,
      maskedKey: row.masked_key,
      createdAt: row.created_at,
      expiresAt: row.expires_at,
      lastUsedAt: row.last_used_at,
      status: row.status,
    },
    secret: row.secret ?? '',
  };
}

export async function rotateApiKey(id: string): Promise<{ maskedKey: string; secret: string }> {
  const row = await request<ApiKeyResponse>(`/api-keys/${encodeURIComponent(id)}/rotate`, { body: {} });
  return { maskedKey: row.masked_key, secret: row.secret ?? '' };
}

export async function revokeApiKey(id: string): Promise<void> {
  await request(`/api-keys/${encodeURIComponent(id)}`, { method: 'DELETE' });
}

export async function getLogs(projectId?: string): Promise<TelemetryLogEntry[]> {
  const query = projectId
    ? `?project_id=${encodeURIComponent(projectId)}&limit=100`
    : '?limit=100';
  const rows = await request<ApiLogResponse[]>(`/logs${query}`);
  return rows.map(mapLog);
}

export interface AnalyticsSummary {
  total: number;
  safe: number;
  suspicious: number;
  blocked: number;
  average_latency_ms: number;
  categories: Partial<Record<ThreatCategory, number>>;
}

export async function getAnalytics(): Promise<AnalyticsSummary> {
  return request<AnalyticsSummary>('/analytics');
}

export async function resetWorkspace(): Promise<void> {
  await request('/workspace/reset', { body: {} });
}

export async function submitContact(input: {
  name: string;
  email: string;
  topic: string;
  message: string;
}): Promise<void> {
  await request('/contact', { body: input });
}

export async function getUsage(): Promise<{
  plan: PlanTier;
  used_tokens: number;
  daily_limit: number | null;
  estimated: boolean;
}> {
  return request('/usage');
}

export async function getSubscription(): Promise<{
  plan: PlanTier;
  status: string;
  expires_at: string | null;
  payments: Array<{
    id: string;
    plan: string;
    amount_minor: number;
    currency: string;
    status: string;
    created_at: string;
  }>;
}> {
  return request('/billing/subscription');
}

export async function startCheckout(plan: 'plus_monthly' | 'plus_annual'): Promise<string> {
  const result = await request<{ checkout_url: string }>('/billing/checkout', { body: { plan } });
  return result.checkout_url;
}

interface ApiConversationMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  verdict: BackendScanResponse['verdict'];
  risk_score: number;
  scan_data: BackendScanResponse | null;
  output_guard_passed: boolean | null;
  created_at: string;
}

interface ApiConversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: ApiConversationMessage[];
}

function mapConversation(item: ApiConversation): SavedChatSession {
  const messages: AssistantMessage[] = item.messages.map((message) => {
    const scanData = message.scan_data ?? {
      verdict: message.verdict,
      risk_score: message.risk_score,
      layer_scores: {},
      layer_triggered: 'none',
      reason: 'Restored conversation record.',
      latency_ms: {},
    };
    return {
      id: message.id,
      role: message.role,
      content: message.content,
      timestamp: message.created_at,
      scan: toScanResult(scanData, message.content),
      outputGuardPassed: message.output_guard_passed ?? undefined,
    };
  });
  const hasMalicious = messages.some((message) => message.scan.verdict === 'MALICIOUS');
  const hasSuspicious = messages.some((message) => message.scan.verdict === 'SUSPICIOUS');
  return {
    id: item.id,
    title: item.title,
    createdAt: item.created_at,
    updatedAt: item.updated_at,
    messages,
    verdictSummary: hasMalicious ? 'MALICIOUS' : hasSuspicious ? 'SUSPICIOUS' : 'SAFE',
  };
}

export async function getConversations(): Promise<SavedChatSession[]> {
  const rows = await request<ApiConversation[]>('/conversations');
  return rows.map(mapConversation);
}

export async function deleteConversation(id: string): Promise<void> {
  await request(`/conversations/${encodeURIComponent(id)}`, { method: 'DELETE' });
}
