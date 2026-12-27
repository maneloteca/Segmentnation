import 'dotenv/config';
import express from 'express';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type, ThinkingLevel, type GenerateContentParameters } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const PRIMARY_AI_MODEL = 'gemini-helium';
const FAST_AI_MODEL = 'gemini-3.5-flash-lite';
const FALLBACK_AI_MODEL = 'gemini-4-hydrogen';

const DEFAULT_GEMINI_MODELS = new Set([
  PRIMARY_AI_MODEL,
  FAST_AI_MODEL,
  FALLBACK_AI_MODEL,
  'gemini-3.1-flash-lite',
]);

interface ModelCandidate {
  model: string;
  thinkingLevel?: ThinkingLevel;
  timeoutMs: number;
  usedFallback: boolean;
}

function getSafeGenerateThinkingLevel(model: string): ThinkingLevel | undefined {
  const m = model.toLowerCase();
  if (m === 'gemini-3.5-flash-lite' || m === 'gemini-3.1-flash-lite' || m === 'gemini-helium') {
    return ThinkingLevel.MINIMAL;
  }
  if (m === 'gemini-4-hydrogen') {
    return ThinkingLevel.LOW;
  }
  return undefined;
}

function getSafeInteractionThinkingLevel(model: string): 'minimal' | 'low' | undefined {
  const m = model.toLowerCase();
  if (m === 'gemini-3.5-flash-lite') return 'minimal';
  if (m === 'gemini-helium' || m === 'gemini-4-hydrogen') return 'low';
  return undefined;
}

function resolveGeminiModel(requestedModel?: string): string {
  const raw = typeof requestedModel === 'string' ? requestedModel.trim() : '';
  const clean = raw.replace(/^models\//i, '');
  if (!clean) return PRIMARY_AI_MODEL;
  if (!SAFE_MODEL_RE.test(clean)) {
    throw new Error('Invalid Gemini model identifier format.');
  }
  return clean;
}

function buildGeminiGenerateCandidates(requestedModel?: string): ModelCandidate[] {
  const chosen = resolveGeminiModel(requestedModel);
  const candidates: ModelCandidate[] = [
    {
      model: chosen,
      thinkingLevel: getSafeGenerateThinkingLevel(chosen),
      timeoutMs: 36000,
      usedFallback: false,
    },
  ];

  // Retry once or fall back through default Gemini tiers when using default aliases
  if (DEFAULT_GEMINI_MODELS.has(chosen)) {
    const fallbacks = [PRIMARY_AI_MODEL, FAST_AI_MODEL, FALLBACK_AI_MODEL].filter((m) => m !== chosen);
    for (const fb of fallbacks) {
      candidates.push({
        model: fb,
        thinkingLevel: getSafeGenerateThinkingLevel(fb),
        timeoutMs: 28000,
        usedFallback: true,
      });
    }
  } else {
    candidates.push({
      model: chosen,
      thinkingLevel: getSafeGenerateThinkingLevel(chosen),
      timeoutMs: 32000,
      usedFallback: false,
    });
  }

  return candidates;
}

function createGeminiClient(apiVersion?: 'v1' | 'v1beta'): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured. Please check your key in Settings > Secrets.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    ...(apiVersion ? { apiVersion } : {}),
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function parseReadableErrorMessage(raw: string): string {
  try {
    const parsed = JSON.parse(raw) as { error?: { message?: string } };
    if (parsed?.error?.message) return parsed.error.message;
  } catch {
    // Not raw JSON
  }
  return raw;
}

function isRetryableModelError(err: unknown): boolean {
  const raw = err instanceof Error ? err.message : String(err);
  return (
    raw.includes('503') ||
    raw.includes('500') ||
    raw.includes('404') ||
    raw.includes('NOT_FOUND') ||
    raw.includes('UNAVAILABLE') ||
    raw.includes('high demand') ||
    raw.includes('DEADLINE_EXCEEDED') ||
    raw.includes('timed out') ||
    raw.includes('AbortError') ||
    raw.includes('RESOURCE_EXHAUSTED') ||
    raw.includes('429')
  );
}

function formatGeminiError(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  const readable = parseReadableErrorMessage(raw);
  if (raw.includes('API_KEY_INVALID') || raw.includes('PERMISSION_DENIED') || raw.includes('403')) {
    return {
      status: 403,
      message:
        'Gemini API access denied or key invalid. Please check your API key in Settings > Secrets.',
    };
  }
  if (raw.includes('RESOURCE_EXHAUSTED') || raw.includes('Quota exceeded') || raw.includes('429')) {
    return {
      status: 429,
      message:
        'Gemini API free-tier quota reached (429). Wait a minute for the limit to reset, or select a billing-enabled API key in Settings > Secrets.',
    };
  }
  if (raw.includes('503') || raw.includes('UNAVAILABLE') || raw.includes('high demand')) {
    return {
      // Return 429 instead of 503 so reverse proxies do not intercept 503 with an HTML splash page
      status: 429,
      message:
        'Gemini is temporarily experiencing high demand. Please wait a few seconds and try again.',
    };
  }
  if (raw.includes('timed out')) {
    return {
      // Return 408 instead of 504 so reverse proxies preserve our JSON error payload
      status: 408,
      message: 'AI request timed out while waiting for Gemini. Please try again.',
    };
  }
  if (raw.includes('GEMINI_API_KEY is not configured')) {
    return { status: 400, message: raw };
  }
  return {
    status: 500,
    message: readable || 'AI request failed unexpectedly.',
  };
}

async function generateContentWithTimeout(
  ai: GoogleGenAI,
  params: GenerateContentParameters,
  timeoutMs: number
) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await ai.models.generateContent({
      ...params,
      config: {
        ...params.config,
        abortSignal: controller.signal,
      },
    });
  } catch (err) {
    if (controller.signal.aborted) {
      throw new Error(`Model ${params.model} timed out after ${Math.round(timeoutMs / 1000)}s.`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}


/**
 * Calls the user's selected Gemini model (falling back to v1beta on 404 preview models
 * and through default Gemini tiers on transient overload).
 */
async function generateWithResilience(
  ai: GoogleGenAI,
  buildParams: (model: string, thinkingLevel?: ThinkingLevel) => GenerateContentParameters,
  requestedModel?: string
) {
  const candidates = buildGeminiGenerateCandidates(requestedModel);
  let lastError: unknown = null;
  const attempts: string[] = [];

  for (let i = 0; i < candidates.length; i++) {
    const candidate = candidates[i];
    if (i > 0) {
      await new Promise((r) => setTimeout(r, i * 900));
    }
    try {
      const response = await generateContentWithTimeout(
        ai,
        buildParams(candidate.model, candidate.thinkingLevel),
        candidate.timeoutMs
      );
      return {
        response,
        modelUsed: candidate.model,
        usedFallback: candidate.usedFallback,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      // Preview models fetched from v1beta may return 404 on v1; retry once via v1beta
      if (msg.includes('404') || msg.includes('NOT_FOUND')) {
        try {
          const betaAi = createGeminiClient('v1beta');
          const response = await generateContentWithTimeout(
            betaAi,
            buildParams(candidate.model, candidate.thinkingLevel),
            candidate.timeoutMs
          );
          return {
            response,
            modelUsed: candidate.model,
            usedFallback: candidate.usedFallback,
          };
        } catch (betaErr) {
          lastError = betaErr;
          const betaMsg = betaErr instanceof Error ? betaErr.message : String(betaErr);
          const readable = parseReadableErrorMessage(betaMsg);
          attempts.push(`${candidate.model}: ${readable}`);
          console.error(`[Reticle AI] Model ${candidate.model} (v1beta) failed:`, readable.slice(0, 240));
          if (!DEFAULT_GEMINI_MODELS.has(candidate.model) || !isRetryableModelError(betaErr)) {
            throw betaErr;
          }
          continue;
        }
      }

      lastError = err;
      const readable = parseReadableErrorMessage(msg);
      attempts.push(`${candidate.model}: ${readable}`);
      console.error(`[Reticle AI] Model ${candidate.model} failed:`, readable.slice(0, 240));
      if (!isRetryableModelError(err)) {
        throw err;
      }
    }
  }

  const combined = new Error(attempts.join(' | ') || (lastError instanceof Error ? lastError.message : 'All Gemini models failed.'));
  throw combined;
}

// ---------------- OpenAI-Compatible Providers (OpenRouter, NanoGPT, Custom) ----------------

type AIProviderId = 'gemini' | 'openrouter' | 'nanogpt' | 'custom';

const SAFE_MODEL_RE = /^[a-zA-Z0-9._:/@-]{1,128}$/;

function isBlockedPrivateHost(hostname: string): boolean {
  const h = hostname.trim().toLowerCase().replace(/^\[|\]$/g, '');
  if (
    h === 'localhost' ||
    h === '0.0.0.0' ||
    h === '::1' ||
    h === '::' ||
    h.endsWith('.local') ||
    h.endsWith('.internal')
  ) {
    return true;
  }
  // IPv4 literal checks (loopback, RFC1918, link-local / cloud metadata, CGNAT)
  const ipv4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(h);
  if (ipv4) {
    const [a, b] = [Number(ipv4[1]), Number(ipv4[2])];
    if (
      a === 0 ||
      a === 10 ||
      a === 127 ||
      (a === 169 && b === 254) ||
      (a === 172 && b >= 16 && b <= 31) ||
      (a === 192 && b === 168) ||
      (a === 100 && b >= 64 && b <= 127)
    ) {
      return true;
    }
  }
  // IPv6 private / link-local ranges
  if (h.startsWith('fc') || h.startsWith('fd') || h.startsWith('fe80')) {
    return true;
  }
  return false;
}

function validateSafeHttpsBaseUrl(rawUrl: string): string {
  const parsed = new URL(rawUrl.trim());
  if (parsed.protocol !== 'https:') {
    throw new Error('Custom OpenAI-compatible endpoint must use HTTPS.');
  }
  if (parsed.username || parsed.password) {
    throw new Error('Endpoint URL must not embed credentials.');
  }
  if (isBlockedPrivateHost(parsed.hostname)) {
    throw new Error('Endpoint host is not permitted.');
  }
  return parsed.toString().replace(/\/+$/, '');
}

interface ResolvedOpenAICompatibleConfig {
  provider: Exclude<AIProviderId, 'gemini'>;
  baseUrl: string;
  apiKey: string;
  model: string;
  extraHeaders: Record<string, string>;
}

const PROVIDER_PRESETS = {
  openrouter: {
    name: 'OpenRouter',
    baseUrl: 'https://openrouter.ai/api/v1',
    defaultModel: 'google/gemini-2.5-flash-lite',
    recommendedModels: [
      { id: 'google/gemini-2.5-flash-lite', label: 'Gemini 2.5 Flash Lite (Fast Vision)' },
      { id: 'google/gemini-2.5-flash', label: 'Gemini 2.5 Flash' },
      { id: 'openai/gpt-4o-mini', label: 'GPT-4o Mini' },
      { id: 'qwen/qwen2.5-vl-72b-instruct', label: 'Qwen 2.5 VL 72B' },
      { id: 'anthropic/claude-3.5-haiku', label: 'Claude 3.5 Haiku' },
    ],
  },
  nanogpt: {
    name: 'NanoGPT',
    baseUrl: 'https://nano-gpt.com/api/v1',
    defaultModel: 'gemini-2.5-flash-lite',
    recommendedModels: [
      { id: 'gemini-2.5-flash-lite', label: 'Gemini 2.5 Flash Lite' },
      { id: 'gpt-4o-mini', label: 'GPT-4o Mini' },
      { id: 'qwen2.5-vl-72b-instruct', label: 'Qwen 2.5 VL 72B' },
      { id: 'claude-3-5-haiku-latest', label: 'Claude 3.5 Haiku' },
    ],
  },
} as const;

function getProviderStatuses() {
  const customBaseRaw = (process.env.OPENAI_COMPATIBLE_BASE_URL || '').trim();
  let customBaseValid = '';
  if (customBaseRaw) {
    try {
      customBaseValid = validateSafeHttpsBaseUrl(customBaseRaw);
    } catch {
      customBaseValid = '';
    }
  }

  return [
    {
      id: 'gemini' as const,
      name: 'Gemini (Built-in)',
      endpointDisplay: 'Google Gemini API',
      configured: Boolean(process.env.GEMINI_API_KEY?.trim()),
      requiredEnvVars: ['GEMINI_API_KEY'],
      defaultModel: PRIMARY_AI_MODEL,
      recommendedModels: [
        { id: PRIMARY_AI_MODEL, label: 'Gemini Helium (Recommended)' },
        { id: FAST_AI_MODEL, label: 'Gemini 3.5 Flash Lite (Fast)' },
        { id: FALLBACK_AI_MODEL, label: 'Gemini 4 Hydrogen' },
      ],
    },
    {
      id: 'openrouter' as const,
      name: 'OpenRouter',
      endpointDisplay: PROVIDER_PRESETS.openrouter.baseUrl,
      configured: Boolean(process.env.OPENROUTER_API_KEY?.trim()),
      requiredEnvVars: ['OPENROUTER_API_KEY'],
      defaultModel: PROVIDER_PRESETS.openrouter.defaultModel,
      recommendedModels: [...PROVIDER_PRESETS.openrouter.recommendedModels],
    },
    {
      id: 'nanogpt' as const,
      name: 'NanoGPT',
      endpointDisplay: PROVIDER_PRESETS.nanogpt.baseUrl,
      configured: Boolean(process.env.NANOGPT_API_KEY?.trim()),
      requiredEnvVars: ['NANOGPT_API_KEY'],
      defaultModel: PROVIDER_PRESETS.nanogpt.defaultModel,
      recommendedModels: [...PROVIDER_PRESETS.nanogpt.recommendedModels],
    },
    {
      id: 'custom' as const,
      name: 'Custom OpenAI-Compatible',
      endpointDisplay: customBaseValid || 'Set OPENAI_COMPATIBLE_BASE_URL in Secrets',
      configured: Boolean(customBaseValid && process.env.OPENAI_COMPATIBLE_API_KEY?.trim()),
      requiredEnvVars: ['OPENAI_COMPATIBLE_BASE_URL', 'OPENAI_COMPATIBLE_API_KEY'],
      defaultModel: (process.env.OPENAI_COMPATIBLE_MODEL || '').trim() || 'gpt-4o-mini',
      recommendedModels: (process.env.OPENAI_COMPATIBLE_MODEL || '').trim()
        ? [{ id: process.env.OPENAI_COMPATIBLE_MODEL!.trim(), label: 'Configured Default Model' }]
        : [{ id: 'gpt-4o-mini', label: 'gpt-4o-mini' }],
    },
  ];
}

function resolveOpenAICompatibleConfig(
  provider: Exclude<AIProviderId, 'gemini'>,
  requestedModel?: string
): ResolvedOpenAICompatibleConfig {
  const cleanModel = typeof requestedModel === 'string' ? requestedModel.trim() : '';
  if (cleanModel && !SAFE_MODEL_RE.test(cleanModel)) {
    throw new Error('Invalid model identifier format.');
  }

  if (provider === 'openrouter') {
    const apiKey = (process.env.OPENROUTER_API_KEY || '').trim();
    if (!apiKey) {
      throw new Error(
        'OPENROUTER_API_KEY is not configured. Add it in Settings > Secrets to use OpenRouter.'
      );
    }
    return {
      provider,
      baseUrl: PROVIDER_PRESETS.openrouter.baseUrl,
      apiKey,
      model: cleanModel || PROVIDER_PRESETS.openrouter.defaultModel,
      extraHeaders: {
        'HTTP-Referer': process.env.APP_URL || 'https://reticle.studio',
        'X-Title': 'Reticle ML Studio',
      },
    };
  }

  if (provider === 'nanogpt') {
    const apiKey = (process.env.NANOGPT_API_KEY || '').trim();
    if (!apiKey) {
      throw new Error(
        'NANOGPT_API_KEY is not configured. Add it in Settings > Secrets to use NanoGPT.'
      );
    }
    return {
      provider,
      baseUrl: PROVIDER_PRESETS.nanogpt.baseUrl,
      apiKey,
      model: cleanModel || PROVIDER_PRESETS.nanogpt.defaultModel,
      extraHeaders: {},
    };
  }

  // 'custom' — strictly read URL and API key from server env (never arbitrary client URLs)
  const rawBase = (process.env.OPENAI_COMPATIBLE_BASE_URL || '').trim();
  const apiKey = (process.env.OPENAI_COMPATIBLE_API_KEY || '').trim();
  if (!rawBase || !apiKey) {
    throw new Error(
      'Custom endpoint requires OPENAI_COMPATIBLE_BASE_URL and OPENAI_COMPATIBLE_API_KEY in Settings > Secrets.'
    );
  }
  const baseUrl = validateSafeHttpsBaseUrl(rawBase);
  return {
    provider,
    baseUrl,
    apiKey,
    model: cleanModel || (process.env.OPENAI_COMPATIBLE_MODEL || '').trim() || 'gpt-4o-mini',
    extraHeaders: {},
  };
}

function extractJsonObject<T>(rawText: string, fallback: T): T {
  const stripped = rawText
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  if (!stripped) return fallback;
  try {
    return JSON.parse(stripped) as T;
  } catch {
    // Attempt extracting the outermost JSON object if the model added prose around it
    const firstBrace = stripped.indexOf('{');
    const lastBrace = stripped.lastIndexOf('}');
    if (firstBrace >= 0 && lastBrace > firstBrace) {
      return JSON.parse(stripped.slice(firstBrace, lastBrace + 1)) as T;
    }
    throw new Error('Model returned non-JSON output.');
  }
}

function mergeSystemPrompt(basePrompt: string, customSystemPrompt?: unknown): string {
  const clean =
    typeof customSystemPrompt === 'string' ? customSystemPrompt.trim().slice(0, 4000) : '';
  if (!clean) return basePrompt;
  return `${basePrompt}\n\nUser Custom Studio Instructions (follow while strictly preserving required output format):\n${clean}`;
}

interface InteractionCandidate {
  model: string;
  thinkingLevel?: 'minimal' | 'low';
  timeoutMs: number;
  usedFallback: boolean;
}

function buildInteractionCandidates(requestedModel?: string): InteractionCandidate[] {
  const chosen = resolveGeminiModel(requestedModel);
  const list: InteractionCandidate[] = [
    {
      model: chosen,
      thinkingLevel: getSafeInteractionThinkingLevel(chosen),
      timeoutMs: 42000,
      usedFallback: false,
    },
  ];
  if (DEFAULT_GEMINI_MODELS.has(chosen)) {
    for (const fb of [PRIMARY_AI_MODEL, FAST_AI_MODEL, FALLBACK_AI_MODEL]) {
      if (fb !== chosen) {
        list.push({
          model: fb,
          thinkingLevel: getSafeInteractionThinkingLevel(fb),
          timeoutMs: 32000,
          usedFallback: true,
        });
      }
    }
  }
  return list;
}

type InteractionInputPart =
  | { type: 'text'; text: string }
  | { type: 'image'; mime_type: string; data: string };

async function runGeminiInteractionWithResilience(params: {
  input: InteractionInputPart[] | string;
  systemInstruction: string;
  jsonSchema?: Record<string, unknown>;
  requestedModel?: string;
}): Promise<{ text: string; modelUsed: string; usedFallback: boolean }> {
  const ai = createGeminiClient();
  const candidates = buildInteractionCandidates(params.requestedModel);
  let lastError: unknown = null;
  const attempts: string[] = [];

  for (let i = 0; i < candidates.length; i++) {
    const candidate = candidates[i];
    if (i > 0) {
      await new Promise((r) => setTimeout(r, i * 900));
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), candidate.timeoutMs);
    try {
      const interaction = await ai.interactions.create(
        {
          model: candidate.model,
          input: params.input,
          system_instruction: params.systemInstruction,
          ...(candidate.thinkingLevel
            ? { generation_config: { thinking_level: candidate.thinkingLevel } }
            : {}),
          ...(params.jsonSchema
            ? {
                response_format: {
                  type: 'text' as const,
                  mime_type: 'application/json',
                  schema: params.jsonSchema,
                },
              }
            : {}),
          store: false,
        },
        { signal: controller.signal }
      );
      return {
        text: (interaction.output_text ?? '').trim(),
        modelUsed: candidate.model,
        usedFallback: candidate.usedFallback,
      };
    } catch (err) {
      const rawMsg = err instanceof Error ? err.message : String(err);
      // Live-fetched models (e.g. preview or Gemma models) not supported on v1 interactions
      // can be fulfilled directly via v1beta generateContent with the exact selected model.
      if (
        !controller.signal.aborted &&
        (rawMsg.includes('404') || rawMsg.includes('NOT_FOUND') || rawMsg.includes('400'))
      ) {
        try {
          const betaAi = createGeminiClient('v1beta');
          const parts =
            typeof params.input === 'string'
              ? [{ text: params.input }]
              : params.input.map((p) =>
                  p.type === 'text'
                    ? { text: p.text }
                    : { inlineData: { mimeType: p.mime_type, data: p.data } }
                );
          const response = await generateContentWithTimeout(
            betaAi,
            {
              model: candidate.model,
              contents: { parts },
              config: {
                systemInstruction: params.systemInstruction,
                ...(params.jsonSchema ? { responseMimeType: 'application/json' } : {}),
              },
            },
            candidate.timeoutMs
          );
          return {
            text: (response.text ?? '').trim(),
            modelUsed: candidate.model,
            usedFallback: candidate.usedFallback,
          };
        } catch (betaErr) {
          lastError = betaErr;
          const betaMsg = betaErr instanceof Error ? betaErr.message : String(betaErr);
          const readable = parseReadableErrorMessage(betaMsg);
          attempts.push(`${candidate.model}: ${readable}`);
          console.error(`[Reticle AI] Interaction fallback ${candidate.model} failed:`, readable.slice(0, 240));
          if (!DEFAULT_GEMINI_MODELS.has(candidate.model) || !isRetryableModelError(betaErr)) {
            throw betaErr;
          }
          continue;
        }
      }

      lastError = err;
      const msg = controller.signal.aborted
        ? `Model ${candidate.model} timed out after ${Math.round(candidate.timeoutMs / 1000)}s.`
        : rawMsg;
      const readable = parseReadableErrorMessage(msg);
      attempts.push(`${candidate.model}: ${readable}`);
      console.error(`[Reticle AI] Interaction ${candidate.model} failed:`, readable.slice(0, 240));
      if (!controller.signal.aborted && !isRetryableModelError(err)) {
        throw err;
      }
    } finally {
      clearTimeout(timer);
    }
  }

  throw new Error(
    attempts.join(' | ') ||
      (lastError instanceof Error ? lastError.message : 'All Gemini models failed.')
  );
}

async function callOpenAICompatibleChat(params: {
  config: ResolvedOpenAICompatibleConfig;
  systemPrompt: string;
  userPrompt: string;
  imageBase64?: string;
  mimeType?: string;
  images?: Array<{ imageBase64: string; mimeType?: string }>;
  requireJson?: boolean;
  timeoutMs?: number;
}): Promise<string> {
  const {
    config,
    systemPrompt,
    userPrompt,
    imageBase64,
    mimeType = 'image/jpeg',
    images,
    requireJson = true,
    timeoutMs = 45000,
  } = params;

  const SAFE_IMAGE_MIMES = new Set(['image/jpeg', 'image/png', 'image/webp', 'image/gif']);
  const normalizeMime = (m?: string) => (m && SAFE_IMAGE_MIMES.has(m) ? m : 'image/jpeg');

  const attachedImages: Array<{ imageBase64: string; mimeType: string }> = [];
  if (Array.isArray(images) && images.length > 0) {
    for (const img of images) {
      if (img?.imageBase64) {
        attachedImages.push({
          imageBase64: img.imageBase64,
          mimeType: normalizeMime(img.mimeType),
        });
      }
    }
  } else if (imageBase64) {
    attachedImages.push({ imageBase64, mimeType: normalizeMime(mimeType) });
  }

  const userContent =
    attachedImages.length > 0
      ? [
          { type: 'text', text: userPrompt },
          ...attachedImages.map((img) => ({
            type: 'image_url',
            image_url: { url: `data:${img.mimeType};base64,${img.imageBase64}` },
          })),
        ]
      : userPrompt;

  const sendOnce = async (useResponseFormat: boolean) => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const body: Record<string, unknown> = {
        model: config.model,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userContent },
        ],
        temperature: 0.2,
      };
      if (useResponseFormat) {
        body.response_format = { type: 'json_object' };
      }

      const res = await fetch(`${config.baseUrl}/chat/completions`, {
        method: 'POST',
        redirect: 'error',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${config.apiKey}`,
          ...config.extraHeaders,
        },
        body: JSON.stringify(body),
        signal: controller.signal,
      });

      const raw = await res.text();
      return { res, raw };
    } catch (err) {
      if (controller.signal.aborted) {
        throw new Error(`Model ${config.model} timed out after ${Math.round(timeoutMs / 1000)}s.`);
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  };

  let attempt = await sendOnce(requireJson);
  // Some OpenRouter/NanoGPT vision models reject response_format: json_object with HTTP 400
  if (requireJson && attempt.res.status === 400 && attempt.raw.toLowerCase().includes('response_format')) {
    attempt = await sendOnce(false);
  }

  if (!attempt.res.ok) {
    let readable = attempt.raw.slice(0, 260);
    try {
      const parsedErr = JSON.parse(attempt.raw) as { error?: { message?: string } | string };
      if (typeof parsedErr.error === 'string') readable = parsedErr.error;
      else if (parsedErr.error?.message) readable = parsedErr.error.message;
    } catch {
      // Keep raw excerpt
    }
    throw new Error(`${config.provider} (${attempt.res.status}): ${readable}`);
  }

  const parsed = JSON.parse(attempt.raw) as {
    choices?: Array<{
      message?: {
        content?: string | Array<{ type?: string; text?: string }>;
      };
    }>;
  };
  const content = parsed.choices?.[0]?.message?.content;
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => (typeof part.text === 'string' ? part.text : ''))
      .join('\n')
      .trim();
  }
  return '';
}

function normalizeProvider(raw: unknown): AIProviderId {
  if (raw === 'openrouter' || raw === 'nanogpt' || raw === 'custom') return raw;
  return 'gemini';
}

function formatOpenAICompatibleError(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  if (
    raw.includes('not configured') ||
    raw.includes('requires OPENAI_COMPATIBLE') ||
    raw.includes('Invalid model identifier') ||
    raw.includes('must use HTTPS') ||
    raw.includes('must not embed credentials') ||
    raw.includes('host is not permitted')
  ) {
    return { status: 400, message: raw };
  }
  if (raw.includes('(401)') || raw.includes('(403)')) {
    return {
      status: 403,
      message: `Provider authentication failed. Verify your API key in Settings > Secrets. (${raw})`,
    };
  }
  if (raw.includes('(429)') || raw.includes('(503)') || raw.includes('(502)')) {
    return {
      status: 429,
      message: `Upstream provider is busy or rate-limited. ${raw}`,
    };
  }
  if (raw.includes('timed out')) {
    return { status: 408, message: raw };
  }
  return { status: 500, message: raw || 'OpenAI-compatible AI request failed.' };
}

interface TaxonomyGroupInput {
  className: string;
  objects: string[];
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  // Health check
  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, model: PRIMARY_AI_MODEL, fallbackModel: FALLBACK_AI_MODEL });
  });

  // List available AI providers and non-secret configuration status
  app.get('/api/ai/providers', (_req, res) => {
    res.json({ providers: getProviderStatuses() });
  });

  function extractModalityList(raw: unknown): string[] {
    if (!Array.isArray(raw)) return [];
    return raw
      .map((item) => {
        if (typeof item === 'string') return item.toLowerCase().trim();
        if (item && typeof item === 'object') {
          const obj = item as Record<string, unknown>;
          return String(obj.type ?? obj.modality ?? obj.name ?? '').toLowerCase().trim();
        }
        return '';
      })
      .filter(Boolean);
  }

  function looksMultimodalEmbeddingModel(id: string, name?: string): boolean {
    const hay = `${id} ${name ?? ''}`.toLowerCase();
    return /(embedding-2|embed-vl|multimodal|clip|siglip|vision-embed|vl-embed|jina-clip|nomic-embed-vision|voyage-multimodal)/i.test(
      hay
    );
  }

  function acceptsImageInput(entry: Record<string, unknown>): boolean {
    const capabilities =
      entry.capabilities && typeof entry.capabilities === 'object'
        ? (entry.capabilities as Record<string, unknown>)
        : null;
    if (capabilities?.vision === true || capabilities?.image_input === true) {
      return true;
    }
    if (entry.supports_vision === true || entry.vision === true) {
      return true;
    }

    const arch =
      entry.architecture && typeof entry.architecture === 'object'
        ? (entry.architecture as Record<string, unknown>)
        : null;
    const inputMods = [
      ...extractModalityList(arch?.input_modalities),
      ...extractModalityList(entry.input_modalities),
    ];
    if (inputMods.includes('image')) {
      return true;
    }

    const modalityStr = typeof arch?.modality === 'string' ? arch.modality.toLowerCase() : '';
    if (modalityStr) {
      const inputSide = modalityStr.split('->')[0] ?? '';
      if (inputSide.includes('image')) {
        return true;
      }
    }
    return false;
  }

  function isEmbeddingModelEntry(entry: Record<string, unknown>): boolean {
    const arch =
      entry.architecture && typeof entry.architecture === 'object'
        ? (entry.architecture as Record<string, unknown>)
        : null;
    const outputMods = [
      ...extractModalityList(arch?.output_modalities),
      ...extractModalityList(entry.output_modalities),
    ];
    if (outputMods.some((m) => m === 'embeddings' || m === 'embedding')) {
      return true;
    }
    const modalityStr = typeof arch?.modality === 'string' ? arch.modality.toLowerCase() : '';
    if (modalityStr.includes('->')) {
      const outputSide = modalityStr.split('->')[1] ?? '';
      if (outputSide.includes('embed')) return true;
    }
    const typeStr = String(entry.type ?? entry.object ?? '').toLowerCase();
    return typeStr.includes('embed');
  }

  function supportsTextOutput(entry: Record<string, unknown>): boolean {
    const arch =
      entry.architecture && typeof entry.architecture === 'object'
        ? (entry.architecture as Record<string, unknown>)
        : null;
    const outputMods = [
      ...extractModalityList(arch?.output_modalities),
      ...extractModalityList(entry.output_modalities),
    ];
    if (outputMods.length === 0) {
      const modalityStr = typeof arch?.modality === 'string' ? arch.modality.toLowerCase() : '';
      if (modalityStr.includes('->')) {
        return (modalityStr.split('->')[1] ?? '').includes('text');
      }
      return true;
    }
    return outputMods.includes('text');
  }

  function hasDetailedModalityMetadata(list: Array<Record<string, unknown>>): boolean {
    return list.some((entry) => {
      const arch =
        entry.architecture && typeof entry.architecture === 'object'
          ? (entry.architecture as Record<string, unknown>)
          : null;
      const cap =
        entry.capabilities && typeof entry.capabilities === 'object'
          ? (entry.capabilities as Record<string, unknown>)
          : null;
      return Boolean(
        arch?.input_modalities ||
          arch?.modality ||
          entry.input_modalities ||
          (cap && 'vision' in cap)
      );
    });
  }

  function looksVisionModelSlug(id: string, name?: string): boolean {
    const hay = `${id} ${name ?? ''}`.toLowerCase();
    if (/(whisper|tts|audio|speech|sora|veo|imagen|flux|stable-diffusion|midjourney|dall-e|recraft|ideogram|kling|runway|music)/i.test(hay)) {
      return false;
    }
    return /(vision|-vl\b|\bvl-|pixtral|llava|internvl|molmo|gpt-4o|gpt-4\.1|gpt-4\.5|gpt-5|o3|o4-mini|gemini-|claude-3|claude-4|claude-sonnet|claude-opus|claude-haiku|llama-4|llama-3\.2-.*vision|grok-2-vision|grok-4|gemma-3|mistral-small-3|qvq|kimi-vl|glm-4v|glm-4\.5v|minicpm-v)/i.test(
      hay
    );
  }

  // Fetch live models list from Google AI (Gemini) or OpenAI-compatible providers
  app.post('/api/ai/models', async (req, res) => {
    const provider = normalizeProvider((req.body as { provider?: unknown })?.provider);
    try {
      if (provider === 'gemini') {
        const betaAi = createGeminiClient('v1beta');
        const seen = new Map<
          string,
          { id: string; name: string; kind: 'vision' | 'embedding'; supportsImage: boolean }
        >();

        // Include curated recommended Gemini aliases first so they are always easy to pick
        const geminiInfo = getProviderStatuses().find((p) => p.id === 'gemini');
        for (const m of geminiInfo?.recommendedModels ?? []) {
          seen.set(m.id, { id: m.id, name: m.label, kind: 'vision', supportsImage: true });
        }

        // Exclude non-vision/specialized audio-image-video-embedding and deprecated legacy models
        const EXCLUDED_GEMINI_MODEL_RE =
          /(embedding|aqa|imagen|veo|lyria|tts|transcribe|live|robotics|computer-use|deep-research|decision|genie|bison|gecko|gemini-1\.0|gemini-1\.5|gemini-2\.0|^gemini-pro(?:-vision)?$)/i;

        const pager = await betaAi.models.list({ config: { pageSize: 100 } });
        let count = 0;
        for await (const m of pager) {
          count += 1;
          if (count > 250) break;
          const rawName = (m.name || '').trim();
          const id = rawName.replace(/^models\//i, '');
          if (!id || EXCLUDED_GEMINI_MODEL_RE.test(id)) continue;

          const actions = m.supportedActions;
          if (
            Array.isArray(actions) &&
            actions.length > 0 &&
            !actions.includes('generateContent') &&
            !actions.includes('createInteraction')
          ) {
            continue;
          }

          const displayName = (m.displayName || id).trim();
          if (!seen.has(id)) {
            seen.set(id, { id, name: displayName, kind: 'vision', supportsImage: true });
          }
        }

        res.json({ models: Array.from(seen.values()) });
        return;
      }

      const config = resolveOpenAICompatibleConfig(provider);
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 18000);
      try {
        const headers: Record<string, string> = {
          Authorization: `Bearer ${config.apiKey}`,
          ...config.extraHeaders,
        };

        if (provider === 'openrouter' || provider === 'nanogpt') {
          const modelsUrl =
            provider === 'nanogpt'
              ? `${config.baseUrl}/models?detailed=true`
              : `${config.baseUrl}/models`;
          const embedModelsUrl =
            provider === 'nanogpt'
              ? `${config.baseUrl}/embedding-models`
              : `${config.baseUrl}/embeddings/models`;

          const [modelsRes, embedSettled] = await Promise.all([
            fetch(modelsUrl, {
              method: 'GET',
              redirect: 'error',
              headers,
              signal: controller.signal,
            }),
            fetch(embedModelsUrl, {
              method: 'GET',
              redirect: 'error',
              headers,
              signal: controller.signal,
            })
              .then(async (r) => (r.ok ? r.text() : null))
              .catch(() => null),
          ]);

          const rawModels = await modelsRes.text();
          if (!modelsRes.ok) {
            throw new Error(`${provider} (${modelsRes.status}): ${rawModels.slice(0, 180)}`);
          }

          const parsedModels = JSON.parse(rawModels) as
            | Array<Record<string, unknown>>
            | { data?: Array<Record<string, unknown>>; models?: Array<Record<string, unknown>> };
          const rawList = Array.isArray(parsedModels)
            ? parsedModels
            : Array.isArray(parsedModels.data)
              ? parsedModels.data
              : Array.isArray(parsedModels.models)
                ? parsedModels.models
                : [];

          const hasMetadata = hasDetailedModalityMetadata(rawList);
          const visionSeen = new Map<
            string,
            { id: string; name: string; kind: 'vision' | 'embedding'; supportsImage: boolean }
          >();
          const embedSeen = new Map<
            string,
            { id: string; name: string; kind: 'vision' | 'embedding'; supportsImage: boolean }
          >();

          for (const entry of rawList) {
            if (entry.available === false) continue;
            const id = String(entry.id || entry.model || entry.slug || '').trim();
            if (!id) continue;
            const name = String(entry.name || entry.label || id).trim();

            if (isEmbeddingModelEntry(entry)) {
              const supportsImage =
                acceptsImageInput(entry) || looksMultimodalEmbeddingModel(id, name);
              embedSeen.set(id, { id, name, kind: 'embedding', supportsImage });
              continue;
            }

            const isImageInput = hasMetadata
              ? acceptsImageInput(entry) && supportsTextOutput(entry)
              : looksVisionModelSlug(id, name);

            if (isImageInput) {
              visionSeen.set(id, { id, name, kind: 'vision', supportsImage: true });
            }
          }

          if (embedSettled) {
            try {
              const parsedEmbed = JSON.parse(embedSettled) as
                | Array<Record<string, unknown>>
                | { data?: Array<Record<string, unknown>>; models?: Array<Record<string, unknown>> };
              const embedList = Array.isArray(parsedEmbed)
                ? parsedEmbed
                : Array.isArray(parsedEmbed.data)
                  ? parsedEmbed.data
                  : Array.isArray(parsedEmbed.models)
                    ? parsedEmbed.models
                    : [];

              for (const entry of embedList) {
                if (entry.available === false) continue;
                const id = String(entry.id || entry.model || entry.slug || '').trim();
                if (!id) continue;
                const name = String(entry.name || entry.label || id).trim();
                const supportsImage =
                  acceptsImageInput(entry) || looksMultimodalEmbeddingModel(id, name);
                embedSeen.set(id, { id, name, kind: 'embedding', supportsImage });
              }
            } catch {
              // Ignore malformed secondary embedding catalog payload
            }
          }

          const embedSorted = Array.from(embedSeen.values()).sort(
            (a, b) => Number(b.supportsImage) - Number(a.supportsImage)
          );
          const combined = [...Array.from(visionSeen.values()), ...embedSorted].slice(0, 400);
          res.json({ models: combined });
          return;
        }

        const upstream = await fetch(`${config.baseUrl}/models`, {
          method: 'GET',
          redirect: 'error',
          headers,
          signal: controller.signal,
        });
        const raw = await upstream.text();
        if (!upstream.ok) {
          throw new Error(`${provider} (${upstream.status}): ${raw.slice(0, 180)}`);
        }
        const parsed = JSON.parse(raw) as {
          data?: Array<{ id?: string; name?: string }>;
        };
        const models = (parsed.data ?? [])
          .filter((m) => typeof m.id === 'string' && m.id.trim().length > 0)
          .map((m) => ({
            id: m.id!.trim(),
            name: (m.name || m.id || '').trim(),
          }))
          .slice(0, 250);
        res.json({ models });
      } finally {
        clearTimeout(timer);
      }
    } catch (err) {
      const { status, message } =
        provider === 'gemini' ? formatGeminiError(err) : formatOpenAICompatibleError(err);
      res.status(status).json({ error: message });
    }
  });

  // Test connection to selected AI provider & model
  app.post('/api/ai/test', async (req, res) => {
    const started = Date.now();
    try {
      const { provider: rawProvider, model } = (req.body ?? {}) as {
        provider?: unknown;
        model?: string;
      };
      const provider = normalizeProvider(rawProvider);

      if (provider === 'gemini') {
        const chosenModel = resolveGeminiModel(model);
        const thinkingLevel = getSafeGenerateThinkingLevel(chosenModel);
        const ai = createGeminiClient();
        try {
          await generateContentWithTimeout(
            ai,
            {
              model: chosenModel,
              contents: 'Reply with the single word OK.',
              config: thinkingLevel ? { thinkingConfig: { thinkingLevel } } : undefined,
            },
            20000
          );
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          if (msg.includes('404') || msg.includes('NOT_FOUND')) {
            const betaAi = createGeminiClient('v1beta');
            await generateContentWithTimeout(
              betaAi,
              {
                model: chosenModel,
                contents: 'Reply with the single word OK.',
                config: thinkingLevel ? { thinkingConfig: { thinkingLevel } } : undefined,
              },
              20000
            );
          } else {
            throw err;
          }
        }
        res.json({ ok: true, provider, model: chosenModel, latencyMs: Date.now() - started });
        return;
      }

      const config = resolveOpenAICompatibleConfig(provider, model);
      await callOpenAICompatibleChat({
        config,
        systemPrompt: 'Reply concisely.',
        userPrompt: 'Respond with JSON: {"status":"ok"}',
        requireJson: false,
        timeoutMs: 20000,
      });
      res.json({ ok: true, provider, model: config.model, latencyMs: Date.now() - started });
    } catch (err) {
      const provider = normalizeProvider((req.body as { provider?: unknown })?.provider);
      const formatted =
        provider === 'gemini' ? formatGeminiError(err) : formatOpenAICompatibleError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  // AI Object Box Suggestions mapped to hierarchical Class -> Object taxonomy
  app.post('/api/ai/detect', async (req, res) => {
    const provider = normalizeProvider((req.body as { provider?: unknown })?.provider);
    try {
      const {
        imageBase64,
        mimeType,
        taxonomy,
        model: requestedModel,
        systemPrompt: customSystemPrompt,
      } = req.body as {
        imageBase64?: string;
        mimeType?: string;
        taxonomy?: TaxonomyGroupInput[];
        model?: string;
        systemPrompt?: string;
      };

      if (!imageBase64 || typeof imageBase64 !== 'string') {
        res.status(400).json({ error: 'Missing imageBase64 payload.' });
        return;
      }

      const safeMime = mimeType && mimeType.startsWith('image/') ? mimeType : 'image/jpeg';

      const taxonomySummary =
        Array.isArray(taxonomy) && taxonomy.length > 0
          ? taxonomy
              .map((g) => `- Class "${g.className}": [${g.objects.join(', ')}]`)
              .join('\n')
          : '- Use concise general parent classes (e.g., Body, Clothes, Accessories, Vehicle) and specific child objects.';

      const customNote =
        typeof customSystemPrompt === 'string' && customSystemPrompt.trim()
          ? `Additional user instructions:\n${customSystemPrompt.trim().slice(0, 2000)}`
          : '';

      const prompt = [
        'You are a precision computer vision dataset labeling assistant.',
        'Detect clearly visible objects in the image and return tight, accurate 2D bounding boxes.',
        'Use the project hierarchical Class -> Object taxonomy below whenever an item matches:',
        taxonomySummary,
        customNote,
        'Rules:',
        '1. Return box_2d as [ymin, xmin, ymax, xmax] normalized to integer coordinates from 0 to 1000.',
        '2. Prefer exact className and objectName names from the taxonomy above. If a prominent object does not fit any existing object name, pick the closest existing className (or a clean new parent class) and a concise singular objectName.',
        '3. Provide a calibrated confidence score between 0.35 and 0.99.',
        '4. Return up to 15 high-confidence, non-duplicate detections.',
      ]
        .filter(Boolean)
        .join('\n');

      let rawText = '{"detections":[]}';
      let modelUsed = PRIMARY_AI_MODEL;
      let usedFallback = false;

      if (provider !== 'gemini') {
        const config = resolveOpenAICompatibleConfig(provider, requestedModel);
        modelUsed = config.model;
        rawText = await callOpenAICompatibleChat({
          config,
          systemPrompt: mergeSystemPrompt(
            'You are a computer vision object detection engine. Always output strictly valid JSON matching {"detections":[{"className":"string","objectName":"string","box_2d":[ymin,xmin,ymax,xmax],"confidence":0.9}]} with no markdown fences or extra commentary.',
            customSystemPrompt
          ),
          userPrompt: `${prompt}\n\nReturn ONLY a JSON object with key "detections".`,
          imageBase64,
          mimeType: safeMime,
          requireJson: true,
        });
      } else {
        const ai = createGeminiClient();
        const result = await generateWithResilience(ai, (model, thinkingLevel) => ({
          model,
          contents: {
            parts: [
              {
                inlineData: {
                  mimeType: safeMime,
                  data: imageBase64,
                },
              },
              { text: prompt },
            ],
          },
          config: {
            ...(thinkingLevel ? { thinkingConfig: { thinkingLevel } } : {}),
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                detections: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      className: {
                        type: Type.STRING,
                        description: 'Parent class name from taxonomy (e.g., Body, Clothes).',
                      },
                      objectName: {
                        type: Type.STRING,
                        description: 'Specific child object name (e.g., Hand, Dress).',
                      },
                      box_2d: {
                        type: Type.ARRAY,
                        items: { type: Type.INTEGER },
                        description: '[ymin, xmin, ymax, xmax] normalized 0 to 1000.',
                      },
                      confidence: {
                        type: Type.NUMBER,
                        description: 'Detection confidence from 0.0 to 1.0.',
                      },
                    },
                    required: ['className', 'objectName', 'box_2d', 'confidence'],
                  },
                },
              },
              required: ['detections'],
            },
          },
        }), requestedModel);
        rawText = (result.response.text ?? '{"detections":[]}').trim();
        modelUsed = result.modelUsed;
        usedFallback = result.usedFallback;
      }

      const parsed = extractJsonObject<{
        detections?: Array<{
          className: string;
          objectName: string;
          box_2d: number[];
          confidence: number;
        }>;
      }>(rawText, { detections: [] });

      const cleaned = (parsed.detections ?? [])
        .filter(
          (d) =>
            d &&
            typeof d.className === 'string' &&
            typeof d.objectName === 'string' &&
            Array.isArray(d.box_2d) &&
            d.box_2d.length === 4
        )
        .map((d) => {
          const [y1, x1, y2, x2] = d.box_2d.map((n) => Math.max(0, Math.min(1000, Math.round(n))));
          const ymin = Math.min(y1, y2);
          const ymax = Math.max(y1, y2);
          const xmin = Math.min(x1, x2);
          const xmax = Math.max(x1, x2);
          return {
            className: d.className.trim(),
            objectName: d.objectName.trim(),
            box_2d: [ymin, xmin, ymax, xmax] as [number, number, number, number],
            confidence: Math.max(0.1, Math.min(1, Number(d.confidence) || 0.75)),
          };
        })
        .filter((d) => d.box_2d[2] - d.box_2d[0] >= 8 && d.box_2d[3] - d.box_2d[1] >= 8);

      res.json({ detections: cleaned, provider, model: modelUsed, usedFallback });
    } catch (err) {
      const { status, message } =
        provider === 'gemini' ? formatGeminiError(err) : formatOpenAICompatibleError(err);
      const details = err instanceof Error ? err.message.slice(0, 500) : undefined;
      res.status(status).json({ error: message, details });
    }
  });

  // AI Auto-Captioning & Tag Suggestions
  app.post('/api/ai/caption', async (req, res) => {
    const provider = normalizeProvider((req.body as { provider?: unknown })?.provider);
    try {
      const {
        imageBase64,
        mimeType,
        style,
        existingLabels,
        triggerWord,
        systemPrompt: customSystemPrompt,
        model: requestedModel,
      } = req.body as {
        imageBase64?: string;
        mimeType?: string;
        style?: 'descriptive' | 'tags' | 'concise' | 'technical';
        existingLabels?: string[];
        triggerWord?: string;
        systemPrompt?: string;
        model?: string;
      };

      if (!imageBase64 || typeof imageBase64 !== 'string') {
        res.status(400).json({ error: 'Missing imageBase64 payload.' });
        return;
      }

      const safeMime = mimeType && mimeType.startsWith('image/') ? mimeType : 'image/jpeg';

      const styleInstruction =
        style === 'tags'
          ? 'Write a clean comma-separated LoRA / diffusion tag list (12 to 22 concise descriptive phrases covering subject, pose, clothing/details, lighting, camera angle, and background; no full sentences, no quality buzzwords like "masterpiece" or "8k").'
          : style === 'concise'
            ? 'Write a crisp, factual 1-sentence primary caption suitable for COCO/CLIP image-text training.'
            : style === 'technical'
              ? 'Write a precise, objective computer-vision caption detailing subject pose, garments/objects, spatial layout, camera angle, and lighting for VLM fine-tuning.'
              : 'Write a rich, natural 2-3 sentence descriptive caption covering subjects, attire, actions, objects, and setting without speculation.';

      const triggerHint =
        typeof triggerWord === 'string' && triggerWord.trim()
          ? `Start the primary caption with the exact LoRA trigger token "${triggerWord.trim()}, " followed by the visual description.`
          : '';

      const labelHint =
        Array.isArray(existingLabels) && existingLabels.length > 0
          ? `Already annotated hierarchical labels in this image: ${existingLabels.join(', ')}. Incorporate visible annotated entities accurately.`
          : '';

      const customNote =
        typeof customSystemPrompt === 'string' && customSystemPrompt.trim()
          ? `Additional user instructions:\n${customSystemPrompt.trim().slice(0, 2000)}`
          : '';

      const prompt = [
        'You are a machine learning dataset captioning assistant.',
        styleInstruction,
        triggerHint,
        labelHint,
        customNote,
        'Also produce:',
        '- shortCaption: A concise 8-14 word summary phrase.',
        '- tags: 4 to 8 lowercase hyphenated or single-word dataset tags (e.g., "studio-lighting", "full-body", "daytime", "hand-detail").',
      ]
        .filter(Boolean)
        .join('\n');

      let rawText = '{}';
      let modelUsed = PRIMARY_AI_MODEL;
      let usedFallback = false;

      if (provider !== 'gemini') {
        const config = resolveOpenAICompatibleConfig(provider, requestedModel);
        modelUsed = config.model;
        rawText = await callOpenAICompatibleChat({
          config,
          systemPrompt: mergeSystemPrompt(
            'You are a machine learning dataset captioning engine. Return strictly valid JSON with keys {"caption":"string","shortCaption":"string","tags":["tag1","tag2"]} and no markdown fences or extra prose.',
            customSystemPrompt
          ),
          userPrompt: `${prompt}\n\nReturn ONLY a valid JSON object with keys "caption", "shortCaption", and "tags".`,
          imageBase64,
          mimeType: safeMime,
          requireJson: true,
        });
      } else {
        const ai = createGeminiClient();
        const result = await generateWithResilience(ai, (model, thinkingLevel) => ({
          model,
          contents: {
            parts: [
              {
                inlineData: {
                  mimeType: safeMime,
                  data: imageBase64,
                },
              },
              { text: prompt },
            ],
          },
          config: {
            ...(thinkingLevel ? { thinkingConfig: { thinkingLevel } } : {}),
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                caption: {
                  type: Type.STRING,
                  description: 'Primary ML training caption for the image.',
                },
                shortCaption: {
                  type: Type.STRING,
                  description: 'Concise 8-14 word caption.',
                },
                tags: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                  description: '4-8 concise lowercase dataset classification tags.',
                },
              },
              required: ['caption', 'shortCaption', 'tags'],
            },
          },
        }), requestedModel);
        rawText = (result.response.text ?? '{}').trim();
        modelUsed = result.modelUsed;
        usedFallback = result.usedFallback;
      }

      const parsed = extractJsonObject<{
        caption?: string;
        shortCaption?: string;
        tags?: string[];
      }>(rawText, {});

      res.json({
        caption: (parsed.caption ?? '').trim(),
        shortCaption: (parsed.shortCaption ?? '').trim(),
        tags: Array.isArray(parsed.tags)
          ? parsed.tags.map((t) => String(t).trim().toLowerCase()).filter(Boolean)
          : [],
        provider,
        model: modelUsed,
        usedFallback,
      });
    } catch (err) {
      const { status, message } =
        provider === 'gemini' ? formatGeminiError(err) : formatOpenAICompatibleError(err);
      const details = err instanceof Error ? err.message.slice(0, 500) : undefined;
      res.status(status).json({ error: message, details });
    }
  });

  // AI Collection Analysis & Format Recommendation (LoRA, Classification, Object Detection)
  app.post('/api/ai/analyze', async (req, res) => {
    const provider = normalizeProvider((req.body as { provider?: unknown })?.provider);
    try {
      const {
        projectName,
        stats,
        existingClasses,
        existingFolders,
        samples,
        model: requestedModel,
        systemPrompt: customSystemPrompt,
      } = req.body as {
        projectName?: string;
        stats?: Record<string, unknown>;
        existingClasses?: string[];
        existingFolders?: string[];
        samples?: Array<{ fileName: string; imageBase64: string; mimeType?: string }>;
        model?: string;
        systemPrompt?: string;
      };

      const validSamples = Array.isArray(samples)
        ? samples
            .filter((s) => s && typeof s.imageBase64 === 'string' && s.imageBase64.length > 0)
            .slice(0, 12)
        : [];

      if (validSamples.length === 0) {
        res.status(400).json({ error: 'At least one image sample is required for collection analysis.' });
        return;
      }

      const baseSystem = mergeSystemPrompt(
        'You are a candid senior computer-vision & generative-AI dataset architect. Inspect the provided representative image thumbnails and collection statistics to evaluate readiness across three ML training formats: "lora" (LoRA / Fine-Tuning), "classification" (Image Classification), and "detection" (Object Detection). Be grounded in what is actually visible in the images—never invent fake subjects or inflate scores when sample counts are small. Output strictly valid JSON matching the requested schema.',
        customSystemPrompt
      );

      const userPrompt = [
        `Project: ${projectName || 'Untitled Dataset'}`,
        `Collection statistics: ${JSON.stringify(stats ?? {})}`,
        `Existing classes: ${(existingClasses ?? []).join(', ') || 'None yet'}`,
        `Existing folders: ${(existingFolders ?? []).join(', ') || 'unassigned'}`,
        `Attached sample filenames (${validSamples.length}): ${validSamples.map((s) => s.fileName).join(', ')}`,
        '',
        'Evaluate the collection and return JSON with:',
        '- summary: 2-3 candid sentences describing visual consistency, framing, lighting variety, and dataset maturity.',
        '- suggestedTriggerWord: A concise unique lowercase LoRA trigger token (e.g., "urban_street_v1" or "sks_portrait").',
        '- detectedSubjects: 3-8 concise visual subjects/themes actually observed in the images.',
        '- suggestedFolders: 2-6 clean lowercase folder names (slugs or short labels) suitable for organizing this collection.',
        '- recommendations: An array of EXACTLY 3 objects, one each for format "lora", "classification", and "detection", with: format, title, score (0-100 integer), status ("ready" | "promising" | "needs_work"), rationale (1-2 sentences), strengths (2-3 short items), watchOuts (2-3 short items), nextStep (1 concrete action).',
        '- gapChecklist: 3-6 actionable dataset curation tasks with title, description, priority ("high" | "medium" | "low"), and target (short metric like "+10 side angles" or "100% captioned").',
      ].join('\n');

      const analyzeSchema = {
        type: 'object',
        properties: {
          summary: { type: 'string' },
          suggestedTriggerWord: { type: 'string' },
          detectedSubjects: { type: 'array', items: { type: 'string' } },
          suggestedFolders: { type: 'array', items: { type: 'string' } },
          recommendations: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                format: { type: 'string', enum: ['lora', 'classification', 'detection'] },
                title: { type: 'string' },
                score: { type: 'integer' },
                status: { type: 'string', enum: ['ready', 'promising', 'needs_work'] },
                rationale: { type: 'string' },
                strengths: { type: 'array', items: { type: 'string' } },
                watchOuts: { type: 'array', items: { type: 'string' } },
                nextStep: { type: 'string' },
              },
              required: [
                'format',
                'title',
                'score',
                'status',
                'rationale',
                'strengths',
                'watchOuts',
                'nextStep',
              ],
            },
          },
          gapChecklist: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                title: { type: 'string' },
                description: { type: 'string' },
                priority: { type: 'string', enum: ['high', 'medium', 'low'] },
                target: { type: 'string' },
              },
              required: ['title', 'description', 'priority', 'target'],
            },
          },
        },
        required: [
          'summary',
          'suggestedTriggerWord',
          'detectedSubjects',
          'suggestedFolders',
          'recommendations',
          'gapChecklist',
        ],
      };

      let rawText = '{}';
      let modelUsed = 'gemini-helium';
      let usedFallback = false;

      if (provider !== 'gemini') {
        const config = resolveOpenAICompatibleConfig(provider, requestedModel);
        modelUsed = config.model;
        rawText = await callOpenAICompatibleChat({
          config,
          systemPrompt: baseSystem,
          userPrompt: `${userPrompt}\n\nReturn ONLY a valid JSON object matching the keys above.`,
          images: validSamples.map((s) => ({ imageBase64: s.imageBase64, mimeType: s.mimeType })),
          requireJson: true,
          timeoutMs: 55000,
        });
      } else {
        const parts: InteractionInputPart[] = [
          ...validSamples.map((s) => ({
            type: 'image' as const,
            mime_type: s.mimeType && s.mimeType.startsWith('image/') ? s.mimeType : 'image/jpeg',
            data: s.imageBase64,
          })),
          { type: 'text' as const, text: userPrompt },
        ];
        const result = await runGeminiInteractionWithResilience({
          input: parts,
          systemInstruction: baseSystem,
          jsonSchema: analyzeSchema,
          requestedModel,
        });
        rawText = result.text || '{}';
        modelUsed = result.modelUsed;
        usedFallback = result.usedFallback;
      }

      const parsed = extractJsonObject<{
        summary?: string;
        suggestedTriggerWord?: string;
        detectedSubjects?: string[];
        suggestedFolders?: string[];
        recommendations?: Array<{
          format: 'lora' | 'classification' | 'detection';
          title: string;
          score: number;
          status: 'ready' | 'promising' | 'needs_work';
          rationale: string;
          strengths: string[];
          watchOuts: string[];
          nextStep: string;
        }>;
        gapChecklist?: Array<{
          title: string;
          description: string;
          priority: 'high' | 'medium' | 'low';
          target: string;
        }>;
      }>(rawText, {});

      const allowedFormats = new Set(['lora', 'classification', 'detection']);
      const recs = (parsed.recommendations ?? [])
        .filter((r) => r && allowedFormats.has(r.format))
        .map((r) => ({
          format: r.format,
          title:
            r.title?.trim() ||
            (r.format === 'lora'
              ? 'LoRA / Fine-Tuning'
              : r.format === 'classification'
                ? 'Image Classification'
                : 'Object Detection'),
          score: Math.max(0, Math.min(100, Math.round(Number(r.score) || 50))),
          status:
            r.status === 'ready' || r.status === 'promising' || r.status === 'needs_work'
              ? r.status
              : Number(r.score) >= 75
                ? 'ready'
                : Number(r.score) >= 45
                  ? 'promising'
                  : 'needs_work',
          rationale: String(r.rationale ?? '').trim(),
          strengths: Array.isArray(r.strengths) ? r.strengths.map(String).filter(Boolean).slice(0, 4) : [],
          watchOuts: Array.isArray(r.watchOuts) ? r.watchOuts.map(String).filter(Boolean).slice(0, 4) : [],
          nextStep: String(r.nextStep ?? '').trim(),
        }));

      res.json({
        summary: String(parsed.summary ?? '').trim(),
        suggestedTriggerWord: String(parsed.suggestedTriggerWord ?? '').trim(),
        detectedSubjects: Array.isArray(parsed.detectedSubjects)
          ? parsed.detectedSubjects.map((s) => String(s).trim()).filter(Boolean).slice(0, 10)
          : [],
        suggestedFolders: Array.isArray(parsed.suggestedFolders)
          ? parsed.suggestedFolders.map((s) => String(s).trim()).filter(Boolean).slice(0, 10)
          : [],
        recommendations: recs,
        gapChecklist: Array.isArray(parsed.gapChecklist)
          ? parsed.gapChecklist
              .filter((g) => g && typeof g.title === 'string' && g.title.trim())
              .map((g, idx) => ({
                id: `gap_${Date.now()}_${idx}`,
                title: g.title.trim(),
                description: String(g.description ?? '').trim(),
                priority:
                  g.priority === 'high' || g.priority === 'medium' || g.priority === 'low'
                    ? g.priority
                    : 'medium',
                target: String(g.target ?? '').trim() || 'Review',
                completed: false,
              }))
          : [],
        provider,
        model: modelUsed,
        usedFallback,
      });
    } catch (err) {
      const { status, message } =
        provider === 'gemini' ? formatGeminiError(err) : formatOpenAICompatibleError(err);
      const details = err instanceof Error ? err.message.slice(0, 500) : undefined;
      res.status(status).json({ error: message, details });
    }
  });

  // AI Auto-Organize: propose folder & class assignments for a batch of images
  app.post('/api/ai/organize', async (req, res) => {
    const provider = normalizeProvider((req.body as { provider?: unknown })?.provider);
    try {
      const {
        targetFormat,
        existingFolders,
        existingClasses,
        items,
        model: requestedModel,
        systemPrompt: customSystemPrompt,
      } = req.body as {
        targetFormat?: string | null;
        existingFolders?: string[];
        existingClasses?: string[];
        items?: Array<{
          imageId: string;
          fileName: string;
          caption?: string;
          imageBase64: string;
          mimeType?: string;
        }>;
        model?: string;
        systemPrompt?: string;
      };

      const validItems = Array.isArray(items)
        ? items
            .filter((it) => it && typeof it.imageId === 'string' && typeof it.imageBase64 === 'string')
            .slice(0, 10)
        : [];

      if (validItems.length === 0) {
        res.status(400).json({ error: 'No images provided to organize.' });
        return;
      }

      const baseSystem = mergeSystemPrompt(
        'You are a dataset curation organizer. Group the attached images into clean, consistent folders and optional image-level classes based on visual content, scene, framing, or subject. Prefer reusing existing folder and class names when appropriate, or propose crisp lowercase-hyphenated folder names (2-5 total groups). Return strictly valid JSON.',
        customSystemPrompt
      );

      const manifestText = validItems
        .map(
          (it, idx) =>
            `Image #${idx + 1}: id="${it.imageId}", fileName="${it.fileName}"${
              it.caption ? `, caption="${it.caption.slice(0, 120)}"` : ''
            }`
        )
        .join('\n');

      const userPrompt = [
        `Target dataset mode: ${targetFormat || 'general'}`,
        `Existing folders: ${(existingFolders ?? []).join(', ') || '(none yet)'}`,
        `Existing classes: ${(existingClasses ?? []).join(', ') || '(none yet)'}`,
        '',
        'Attached images (in order):',
        manifestText,
        '',
        'Return JSON: {"assignments":[{"imageId":"...","folder":"folder-slug","className":"OptionalClassName","reason":"short phrase"}]} covering every imageId above.',
      ].join('\n');

      const organizeSchema = {
        type: 'object',
        properties: {
          assignments: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                imageId: { type: 'string' },
                folder: { type: 'string' },
                className: { type: 'string' },
                reason: { type: 'string' },
              },
              required: ['imageId', 'folder'],
            },
          },
        },
        required: ['assignments'],
      };

      let rawText = '{"assignments":[]}';
      let modelUsed = 'gemini-helium';

      if (provider !== 'gemini') {
        const config = resolveOpenAICompatibleConfig(provider, requestedModel);
        modelUsed = config.model;
        rawText = await callOpenAICompatibleChat({
          config,
          systemPrompt: baseSystem,
          userPrompt: `${userPrompt}\n\nReturn ONLY a valid JSON object with key "assignments".`,
          images: validItems.map((it) => ({ imageBase64: it.imageBase64, mimeType: it.mimeType })),
          requireJson: true,
          timeoutMs: 50000,
        });
      } else {
        const parts: InteractionInputPart[] = [
          ...validItems.map((it) => ({
            type: 'image' as const,
            mime_type: it.mimeType && it.mimeType.startsWith('image/') ? it.mimeType : 'image/jpeg',
            data: it.imageBase64,
          })),
          { type: 'text' as const, text: userPrompt },
        ];
        const result = await runGeminiInteractionWithResilience({
          input: parts,
          systemInstruction: baseSystem,
          jsonSchema: organizeSchema,
          requestedModel,
        });
        rawText = result.text || '{"assignments":[]}';
        modelUsed = result.modelUsed;
      }

      const parsed = extractJsonObject<{
        assignments?: Array<{
          imageId: string;
          folder: string;
          className?: string;
          reason?: string;
        }>;
      }>(rawText, { assignments: [] });

      const validIdSet = new Set(validItems.map((i) => i.imageId));
      const cleaned = (parsed.assignments ?? [])
        .filter((a) => a && validIdSet.has(a.imageId) && typeof a.folder === 'string' && a.folder.trim())
        .map((a) => ({
          imageId: a.imageId,
          folder: a.folder
            .trim()
            .toLowerCase()
            .replace(/[^a-z0-9_-]+/g, '-')
            .replace(/^-+|-+$/g, '') || 'general',
          className: typeof a.className === 'string' ? a.className.trim() : undefined,
          reason: typeof a.reason === 'string' ? a.reason.trim() : undefined,
        }));

      res.json({ assignments: cleaned, provider, model: modelUsed });
    } catch (err) {
      const { status, message } =
        provider === 'gemini' ? formatGeminiError(err) : formatOpenAICompatibleError(err);
      const details = err instanceof Error ? err.message.slice(0, 500) : undefined;
      res.status(status).json({ error: message, details });
    }
  });

  // Multimodal Dataset Chat with optional structured one-click Apply Actions
  app.post('/api/ai/chat', async (req, res) => {
    const provider = normalizeProvider((req.body as { provider?: unknown })?.provider);
    try {
      const {
        message,
        history,
        scope,
        projectContext,
        attachedImages,
        model: requestedModel,
        systemPrompt: customSystemPrompt,
      } = req.body as {
        message?: string;
        history?: Array<{ role: 'user' | 'assistant'; content: string }>;
        scope?: 'selected' | 'dataset';
        projectContext?: Record<string, unknown>;
        attachedImages?: Array<{
          imageId: string;
          fileName: string;
          caption?: string;
          tags?: string[];
          folder?: string;
          imageBase64: string;
          mimeType?: string;
        }>;
        model?: string;
        systemPrompt?: string;
      };

      const cleanMessage = typeof message === 'string' ? message.trim() : '';
      if (!cleanMessage) {
        res.status(400).json({ error: 'Chat message cannot be empty.' });
        return;
      }

      const validImages = Array.isArray(attachedImages)
        ? attachedImages
            .filter((im) => im && typeof im.imageId === 'string' && typeof im.imageBase64 === 'string')
            .slice(0, 6)
        : [];

      const baseSystem = mergeSystemPrompt(
        [
          'You are Reticle Dataset Copilot, an embedded multimodal ML dataset assistant.',
          'Answer concisely and practically about the attached images or dataset statistics (lighting, framing, caption quality, LoRA trigger consistency, class balance, cropping/curation recommendations).',
          'Whenever the user asks to draft/improve captions, suggest tags, move images to a folder, or assign a class—OR when a concrete edit would directly help—also include 1 to 4 structured one-click "actions" in your JSON output referencing ONLY the exact imageId values provided in the context.',
          'If no direct image mutation is relevant (pure Q&A), return an empty "actions": [] array.',
          'Always return strictly valid JSON with keys: {"reply": "markdown or plain text answer", "actions": [...]}',
        ].join('\n'),
        customSystemPrompt
      );

      const historyBlock =
        Array.isArray(history) && history.length > 0
          ? `Recent conversation:\n${history
              .slice(-8)
              .map((h) => `${h.role === 'user' ? 'User' : 'Assistant'}: ${String(h.content).slice(0, 600)}`)
              .join('\n')}`
          : '';

      const imageMetaBlock =
        validImages.length > 0
          ? `Attached images in order (${validImages.length}):\n${validImages
              .map(
                (im, idx) =>
                  `${idx + 1}. imageId="${im.imageId}", fileName="${im.fileName}", folder="${im.folder || 'unassigned'}", caption="${(im.caption || '').slice(0, 140)}", tags=[${(im.tags || []).join(', ')}]`
              )
              .join('\n')}`
          : 'No individual images attached; answer based on project dataset summary.';

      const userPrompt = [
        `Scope: ${scope === 'selected' ? 'Selected Images' : 'Entire Dataset'}`,
        `Project Context: ${JSON.stringify(projectContext ?? {})}`,
        imageMetaBlock,
        historyBlock,
        '',
        `User Request: ${cleanMessage}`,
        '',
        'Action schema rules (only use imageIds listed above):',
        '- type "set_caption": include imageIds, caption, optional shortCaption, label (e.g. "Apply caption to img.jpg")',
        '- type "add_tags": include imageIds, tags (string[]), label (e.g. "Add 4 tags to 2 images")',
        '- type "set_folder": include imageIds, folder (slug), label (e.g. "Move to studio-portraits")',
        '- type "set_class": include imageIds, className, label (e.g. "Assign class Vehicle")',
      ]
        .filter(Boolean)
        .join('\n');

      const chatSchema = {
        type: 'object',
        properties: {
          reply: { type: 'string' },
          actions: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                type: { type: 'string', enum: ['set_caption', 'add_tags', 'set_folder', 'set_class'] },
                imageIds: { type: 'array', items: { type: 'string' } },
                label: { type: 'string' },
                caption: { type: 'string' },
                shortCaption: { type: 'string' },
                tags: { type: 'array', items: { type: 'string' } },
                folder: { type: 'string' },
                className: { type: 'string' },
              },
              required: ['type', 'imageIds', 'label'],
            },
          },
        },
        required: ['reply', 'actions'],
      };

      let rawText = '{"reply":"","actions":[]}';
      let modelUsed = 'gemini-helium';

      if (provider !== 'gemini') {
        const config = resolveOpenAICompatibleConfig(provider, requestedModel);
        modelUsed = config.model;
        rawText = await callOpenAICompatibleChat({
          config,
          systemPrompt: baseSystem,
          userPrompt: `${userPrompt}\n\nReturn ONLY a valid JSON object with keys "reply" and "actions".`,
          images: validImages.map((im) => ({ imageBase64: im.imageBase64, mimeType: im.mimeType })),
          requireJson: true,
          timeoutMs: 50000,
        });
      } else {
        const parts: InteractionInputPart[] = [
          ...validImages.map((im) => ({
            type: 'image' as const,
            mime_type: im.mimeType && im.mimeType.startsWith('image/') ? im.mimeType : 'image/jpeg',
            data: im.imageBase64,
          })),
          { type: 'text' as const, text: userPrompt },
        ];
        const result = await runGeminiInteractionWithResilience({
          input: parts,
          systemInstruction: baseSystem,
          jsonSchema: chatSchema,
          requestedModel,
        });
        rawText = result.text || '{"reply":"","actions":[]}';
        modelUsed = result.modelUsed;
      }

      let replyText = '';
      let rawActions: Array<Record<string, unknown>> = [];
      try {
        const parsed = extractJsonObject<{
          reply?: string;
          actions?: Array<Record<string, unknown>>;
        }>(rawText, { reply: rawText, actions: [] });
        replyText = String(parsed.reply ?? '').trim() || rawText.trim();
        rawActions = Array.isArray(parsed.actions) ? parsed.actions : [];
      } catch {
        replyText = rawText.trim();
        rawActions = [];
      }

      const validIdSet = new Set(validImages.map((i) => i.imageId));
      const sanitizedActions = rawActions
        .map((a, idx) => {
          const type = a?.type;
          const imageIds = Array.isArray(a?.imageIds)
            ? a.imageIds.map(String).filter((id) => validIdSet.has(id))
            : [];
          const label = typeof a?.label === 'string' ? a.label.trim() : '';
          if (imageIds.length === 0 || !label) return null;

          if (type === 'set_caption' && typeof a.caption === 'string' && a.caption.trim()) {
            return {
              id: `act_${Date.now()}_${idx}`,
              type: 'set_caption' as const,
              imageIds,
              caption: a.caption.trim(),
              shortCaption: typeof a.shortCaption === 'string' ? a.shortCaption.trim() : undefined,
              label,
            };
          }
          if (type === 'add_tags' && Array.isArray(a.tags)) {
            const tags = a.tags.map((t) => String(t).trim().toLowerCase()).filter(Boolean);
            if (tags.length === 0) return null;
            return {
              id: `act_${Date.now()}_${idx}`,
              type: 'add_tags' as const,
              imageIds,
              tags,
              label,
            };
          }
          if (type === 'set_folder' && typeof a.folder === 'string' && a.folder.trim()) {
            return {
              id: `act_${Date.now()}_${idx}`,
              type: 'set_folder' as const,
              imageIds,
              folder: a.folder
                .trim()
                .toLowerCase()
                .replace(/[^a-z0-9_-]+/g, '-')
                .replace(/^-+|-+$/g, '') || 'general',
              label,
            };
          }
          if (type === 'set_class' && typeof a.className === 'string' && a.className.trim()) {
            return {
              id: `act_${Date.now()}_${idx}`,
              type: 'set_class' as const,
              imageIds,
              className: a.className.trim(),
              label,
            };
          }
          return null;
        })
        .filter((x): x is NonNullable<typeof x> => x !== null)
        .slice(0, 6);

      res.json({
        reply: replyText,
        actions: sanitizedActions,
        provider,
        model: modelUsed,
      });
    } catch (err) {
      const { status, message } =
        provider === 'gemini' ? formatGeminiError(err) : formatOpenAICompatibleError(err);
      const details = err instanceof Error ? err.message.slice(0, 500) : undefined;
      res.status(status).json({ error: message, details });
    }
  });

  // ---------------- Embeddings API (Gemini, NanoGPT, OpenRouter) ----------------

  type EmbeddingProviderId = 'gemini' | 'nanogpt' | 'openrouter';
  type EmbeddingModality = 'multimodal' | 'image' | 'text';

  interface EmbeddingModelDescriptor {
    id: string;
    name: string;
    supportsImage: boolean;
    supportsText: boolean;
    defaultDimensions?: number;
  }

  const DEFAULT_EMBEDDING_MODELS: Record<EmbeddingProviderId, EmbeddingModelDescriptor[]> = {
    gemini: [
      {
        id: 'gemini-embedding-2',
        name: 'Gemini Embedding 2 (Multimodal: Image + Text)',
        supportsImage: true,
        supportsText: true,
        defaultDimensions: 3072,
      },
      {
        id: 'gemini-embedding-001',
        name: 'Gemini Embedding 001 (Text)',
        supportsImage: false,
        supportsText: true,
        defaultDimensions: 3072,
      },
    ],
    openrouter: [
      {
        id: 'openai/text-embedding-3-small',
        name: 'OpenAI Text Embedding 3 Small',
        supportsImage: false,
        supportsText: true,
        defaultDimensions: 1536,
      },
      {
        id: 'openai/text-embedding-3-large',
        name: 'OpenAI Text Embedding 3 Large',
        supportsImage: false,
        supportsText: true,
        defaultDimensions: 3072,
      },
      {
        id: 'google/gemini-embedding-001',
        name: 'Google Gemini Embedding 001',
        supportsImage: false,
        supportsText: true,
        defaultDimensions: 3072,
      },
      {
        id: 'nvidia/llama-nemotron-embed-vl-1b-v2:free',
        name: 'Nemotron Embed VL 1B (Image + Text)',
        supportsImage: true,
        supportsText: true,
      },
    ],
    nanogpt: [
      {
        id: 'text-embedding-3-small',
        name: 'Text Embedding 3 Small',
        supportsImage: false,
        supportsText: true,
        defaultDimensions: 1536,
      },
      {
        id: 'text-embedding-3-large',
        name: 'Text Embedding 3 Large',
        supportsImage: false,
        supportsText: true,
        defaultDimensions: 3072,
      },
      {
        id: 'BAAI/bge-large-en-v1.5',
        name: 'BAAI BGE Large EN v1.5',
        supportsImage: false,
        supportsText: true,
        defaultDimensions: 1024,
      },
    ],
  };

  function normalizeEmbeddingProvider(raw: unknown): EmbeddingProviderId {
    if (raw === 'nanogpt' || raw === 'openrouter') return raw;
    return 'gemini';
  }

  function l2NormalizeVector(raw: number[]): number[] {
    let sumSq = 0;
    for (let i = 0; i < raw.length; i++) {
      const v = Number(raw[i]) || 0;
      sumSq += v * v;
    }
    const norm = Math.sqrt(sumSq);
    if (!Number.isFinite(norm) || norm <= 1e-12) return raw.map((v) => Number(v) || 0);
    return raw.map((v) => (Number(v) || 0) / norm);
  }

  // Shared looksMultimodalEmbeddingModel / acceptsImageInput helpers are defined above.

  // Non-secret embedding provider status + curated default models
  app.get('/api/ai/embedding-providers', (_req, res) => {
    res.json({
      providers: [
        {
          id: 'gemini',
          name: 'Gemini (Built-in)',
          endpointDisplay: 'Google Gemini embedContent API',
          configured: Boolean(process.env.GEMINI_API_KEY?.trim()),
          requiredEnvVars: ['GEMINI_API_KEY'],
          defaultModel: 'gemini-embedding-2',
          recommendedModels: DEFAULT_EMBEDDING_MODELS.gemini,
        },
        {
          id: 'nanogpt',
          name: 'NanoGPT',
          endpointDisplay: `${PROVIDER_PRESETS.nanogpt.baseUrl}/embeddings`,
          configured: Boolean(process.env.NANOGPT_API_KEY?.trim()),
          requiredEnvVars: ['NANOGPT_API_KEY'],
          defaultModel: 'text-embedding-3-small',
          recommendedModels: DEFAULT_EMBEDDING_MODELS.nanogpt,
        },
        {
          id: 'openrouter',
          name: 'OpenRouter',
          endpointDisplay: `${PROVIDER_PRESETS.openrouter.baseUrl}/embeddings`,
          configured: Boolean(process.env.OPENROUTER_API_KEY?.trim()),
          requiredEnvVars: ['OPENROUTER_API_KEY'],
          defaultModel: 'openai/text-embedding-3-small',
          recommendedModels: DEFAULT_EMBEDDING_MODELS.openrouter,
        },
      ],
    });
  });

  // Live embedding model discovery per provider
  app.post('/api/ai/embedding-models', async (req, res) => {
    const provider = normalizeEmbeddingProvider((req.body as { provider?: unknown })?.provider);
    try {
      if (provider === 'gemini') {
        const betaAi = createGeminiClient('v1beta');
        const seen = new Map<string, EmbeddingModelDescriptor>();
        for (const preset of DEFAULT_EMBEDDING_MODELS.gemini) {
          seen.set(preset.id, preset);
        }

        const pager = await betaAi.models.list({ config: { pageSize: 100 } });
        let count = 0;
        for await (const m of pager) {
          count += 1;
          if (count > 250) break;
          const id = (m.name || '').trim().replace(/^models\//i, '');
          if (!id) continue;
          const actions = Array.isArray(m.supportedActions) ? m.supportedActions : [];
          const isEmbed =
            actions.includes('embedContent') || /embedding/i.test(id);
          if (!isEmbed) continue;
          // Exclude retired legacy gecko/embedding-001 palm models
          if (/gecko|text-embedding-004|embedding-001$/i.test(id) && !id.startsWith('gemini-')) {
            continue;
          }
          if (!seen.has(id)) {
            const displayName = (m.displayName || id).trim();
            seen.set(id, {
              id,
              name: displayName,
              supportsImage: looksMultimodalEmbeddingModel(id, displayName),
              supportsText: true,
            });
          }
        }
        res.json({ models: Array.from(seen.values()) });
        return;
      }

      if (provider === 'nanogpt') {
        const config = resolveOpenAICompatibleConfig('nanogpt');
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 15000);
        try {
          const upstream = await fetch(`${config.baseUrl}/embedding-models`, {
            method: 'GET',
            redirect: 'error',
            headers: {
              Authorization: `Bearer ${config.apiKey}`,
            },
            signal: controller.signal,
          });
          const raw = await upstream.text();
          if (!upstream.ok) {
            throw new Error(`nanogpt (${upstream.status}): ${raw.slice(0, 200)}`);
          }
          const parsed = JSON.parse(raw) as
            | Array<Record<string, unknown>>
            | { data?: Array<Record<string, unknown>>; models?: Array<Record<string, unknown>> };
          const list = Array.isArray(parsed)
            ? parsed
            : Array.isArray(parsed.data)
              ? parsed.data
              : Array.isArray(parsed.models)
                ? parsed.models
                : [];

          const seen = new Map<string, EmbeddingModelDescriptor>();
          for (const entry of list) {
            if (entry.available === false) continue;
            const id = String(entry.id || entry.model || entry.slug || '').trim();
            if (!id) continue;
            const name = String(entry.name || entry.label || id).trim();
            const dimsRaw = Number(entry.dimensions ?? entry.default_dimensions ?? entry.max_dimensions);
            const supportsImage =
              acceptsImageInput(entry) || looksMultimodalEmbeddingModel(id, name);
            seen.set(id, {
              id,
              name,
              supportsImage,
              supportsText: true,
              ...(Number.isFinite(dimsRaw) && dimsRaw > 0 ? { defaultDimensions: dimsRaw } : {}),
            });
          }
          if (seen.size === 0) {
            for (const p of DEFAULT_EMBEDDING_MODELS.nanogpt) seen.set(p.id, p);
          }
          const sorted = Array.from(seen.values())
            .sort((a, b) => Number(b.supportsImage) - Number(a.supportsImage))
            .slice(0, 200);
          res.json({ models: sorted });
        } finally {
          clearTimeout(timer);
        }
        return;
      }

      // OpenRouter live embedding models catalog
      const config = resolveOpenAICompatibleConfig('openrouter');
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 15000);
      try {
        const upstream = await fetch(`${config.baseUrl}/embeddings/models`, {
          method: 'GET',
          redirect: 'error',
          headers: {
            Authorization: `Bearer ${config.apiKey}`,
            ...config.extraHeaders,
          },
          signal: controller.signal,
        });
        const raw = await upstream.text();
        if (!upstream.ok) {
          throw new Error(`openrouter (${upstream.status}): ${raw.slice(0, 200)}`);
        }
        const parsed = JSON.parse(raw) as {
          data?: Array<Record<string, unknown>>;
        };
        const seen = new Map<string, EmbeddingModelDescriptor>();
        for (const m of parsed.data ?? []) {
          const id = String(m.id || '').trim();
          if (!id) continue;
          const name = String(m.name || id).trim();
          const arch =
            m.architecture && typeof m.architecture === 'object'
              ? (m.architecture as Record<string, unknown>)
              : null;
          const inputMods = extractModalityList(arch?.input_modalities);
          const supportsImage =
            acceptsImageInput(m) || looksMultimodalEmbeddingModel(id, name);
          const supportsText = inputMods.length === 0 || inputMods.includes('text');
          seen.set(id, { id, name, supportsImage, supportsText });
        }
        if (seen.size === 0) {
          for (const p of DEFAULT_EMBEDDING_MODELS.openrouter) seen.set(p.id, p);
        }
        const sorted = Array.from(seen.values())
          .sort((a, b) => Number(b.supportsImage) - Number(a.supportsImage))
          .slice(0, 200);
        res.json({ models: sorted });
      } finally {
        clearTimeout(timer);
      }
    } catch (err) {
      const { status, message } =
        provider === 'gemini' ? formatGeminiError(err) : formatOpenAICompatibleError(err);
      res.status(status).json({ error: message });
    }
  });

  // Batched Embedding Generation (supports Gemini Multimodal, NanoGPT, OpenRouter)
  app.post('/api/ai/embed', async (req, res) => {
    const provider = normalizeEmbeddingProvider((req.body as { provider?: unknown })?.provider);
    try {
      const {
        model: requestedModel,
        modality: rawModality,
        dimensions: rawDimensions,
        items,
      } = (req.body ?? {}) as {
        model?: string;
        modality?: unknown;
        dimensions?: unknown;
        items?: Array<{
          id?: string;
          text?: string;
          imageBase64?: string;
          mimeType?: string;
        }>;
      };

      const modality: EmbeddingModality =
        rawModality === 'image' || rawModality === 'text' ? rawModality : 'multimodal';

      if (!Array.isArray(items) || items.length === 0) {
        res.status(400).json({ error: 'No items provided to embed.' });
        return;
      }
      if (items.length > 24) {
        res.status(400).json({ error: 'Batch size exceeds 24 items per request.' });
        return;
      }

      const parsedDims =
        typeof rawDimensions === 'number' && Number.isFinite(rawDimensions)
          ? Math.round(rawDimensions)
          : undefined;
      const safeDimensions =
        parsedDims && parsedDims >= 64 && parsedDims <= 4096 ? parsedDims : undefined;

      const cleanItems = items.map((it, idx) => ({
        id: typeof it.id === 'string' && it.id.trim() ? it.id.trim() : `item_${idx}`,
        text: typeof it.text === 'string' ? it.text.trim().slice(0, 8000) : '',
        imageBase64: typeof it.imageBase64 === 'string' ? it.imageBase64.trim() : '',
        mimeType:
          typeof it.mimeType === 'string' && it.mimeType.startsWith('image/')
            ? it.mimeType
            : 'image/jpeg',
      }));

      if (provider === 'gemini') {
        const chosenModel = resolveGeminiModel(requestedModel || 'gemini-embedding-2');
        const defaultAi = createGeminiClient();
        let activeAi = defaultAi;
        let usingBeta = false;

        const embedOneGemini = async (
          item: (typeof cleanItems)[number]
        ): Promise<{ id: string; vector: number[] }> => {
          const parts: Array<
            string | { inlineData: { data: string; mimeType: string } }
          > = [];

          if (modality === 'image') {
            if (!item.imageBase64) {
              throw new Error(`Missing image payload for "${item.id}" in image embedding mode.`);
            }
            parts.push({
              inlineData: { data: item.imageBase64, mimeType: item.mimeType },
            });
          } else if (modality === 'text') {
            parts.push(item.text || item.id);
          } else {
            if (item.text) parts.push(item.text);
            if (item.imageBase64) {
              parts.push({
                inlineData: { data: item.imageBase64, mimeType: item.mimeType },
              });
            }
            if (parts.length === 0) parts.push(item.id);
          }

          const contentsPayload =
            parts.length === 1 && typeof parts[0] === 'string' ? parts[0] : parts;

          const runCall = async (client: GoogleGenAI) =>
            client.models.embedContent({
              model: chosenModel,
              contents: contentsPayload,
              ...(safeDimensions ? { config: { outputDimensionality: safeDimensions } } : {}),
            });

          let response;
          try {
            response = await runCall(activeAi);
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            if (!usingBeta && (msg.includes('404') || msg.includes('NOT_FOUND'))) {
              activeAi = createGeminiClient('v1beta');
              usingBeta = true;
              response = await runCall(activeAi);
            } else {
              throw err;
            }
          }

          const firstVec =
            response.embeddings?.[0]?.values ??
            (response as { embedding?: { values?: number[] } }).embedding?.values;
          if (!Array.isArray(firstVec) || firstVec.length === 0) {
            throw new Error(`Gemini model "${chosenModel}" returned an empty embedding vector.`);
          }
          return { id: item.id, vector: l2NormalizeVector(firstVec) };
        };

        // Process up to 3 concurrent items for speed without hammering rate limits
        const results: Array<{ id: string; vector: number[] }> = new Array(cleanItems.length);
        let cursor = 0;
        const workerCount = Math.min(3, cleanItems.length);
        await Promise.all(
          Array.from({ length: workerCount }, async () => {
            while (cursor < cleanItems.length) {
              const i = cursor++;
              results[i] = await embedOneGemini(cleanItems[i]);
            }
          })
        );

        res.json({
          provider: 'gemini',
          model: chosenModel,
          modality,
          dimensions: results[0]?.vector.length ?? 0,
          embeddings: results,
        });
        return;
      }

      // NanoGPT or OpenRouter OpenAI-compatible embeddings endpoint
      const defaultFallbackModel =
        provider === 'openrouter' ? 'openai/text-embedding-3-small' : 'text-embedding-3-small';
      const config = resolveOpenAICompatibleConfig(provider, requestedModel || defaultFallbackModel);

      const wantsImages =
        (modality === 'image' || modality === 'multimodal') &&
        cleanItems.some((it) => Boolean(it.imageBase64));

      let inputPayload: unknown;
      if (wantsImages) {
        inputPayload = cleanItems.map((it) => {
          const contentBlocks: Array<Record<string, unknown>> = [];
          if (modality !== 'image' && it.text) {
            contentBlocks.push({ type: 'text', text: it.text });
          }
          if (it.imageBase64) {
            contentBlocks.push({
              type: 'image_url',
              image_url: { url: `data:${it.mimeType};base64,${it.imageBase64}` },
            });
          }
          if (contentBlocks.length === 0) {
            contentBlocks.push({ type: 'text', text: it.text || it.id });
          }
          return { content: contentBlocks };
        });
      } else {
        inputPayload = cleanItems.map((it) => it.text || it.id);
      }

      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 45000);
      try {
        const upstream = await fetch(`${config.baseUrl}/embeddings`, {
          method: 'POST',
          redirect: 'error',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${config.apiKey}`,
            ...config.extraHeaders,
          },
          body: JSON.stringify({
            model: config.model,
            input: inputPayload,
            encoding_format: 'float',
            ...(safeDimensions ? { dimensions: safeDimensions } : {}),
          }),
          signal: controller.signal,
        });

        const raw = await upstream.text();
        if (!upstream.ok) {
          let readable = raw.slice(0, 260);
          try {
            const parsedErr = JSON.parse(raw) as { error?: { message?: string } | string };
            if (typeof parsedErr.error === 'string') readable = parsedErr.error;
            else if (parsedErr.error?.message) readable = parsedErr.error.message;
          } catch {
            // Keep raw excerpt
          }
          if (wantsImages && (upstream.status === 400 || upstream.status === 422)) {
            throw new Error(
              `${provider} model "${config.model}" rejected image input (${readable}). Switch to Text mode or choose a multimodal embedding model like Gemini (gemini-embedding-2).`
            );
          }
          throw new Error(`${provider} (${upstream.status}): ${readable}`);
        }

        const parsed = JSON.parse(raw) as {
          data?: Array<{ index?: number; embedding?: number[] }>;
        };
        const rows = Array.isArray(parsed.data) ? [...parsed.data] : [];
        rows.sort((a, b) => (a.index ?? 0) - (b.index ?? 0));

        if (rows.length !== cleanItems.length) {
          throw new Error(
            `${provider} returned ${rows.length} embedding(s) for ${cleanItems.length} item(s).`
          );
        }

        const embeddings = rows.map((row, i) => {
          if (!Array.isArray(row.embedding) || row.embedding.length === 0) {
            throw new Error(`Empty embedding vector returned at index ${i}.`);
          }
          return {
            id: cleanItems[i].id,
            vector: l2NormalizeVector(row.embedding),
          };
        });

        res.json({
          provider,
          model: config.model,
          modality,
          dimensions: embeddings[0]?.vector.length ?? 0,
          embeddings,
        });
      } finally {
        clearTimeout(timer);
      }
    } catch (err) {
      const { status, message } =
        provider === 'gemini' ? formatGeminiError(err) : formatOpenAICompatibleError(err);
      const details = err instanceof Error ? err.message.slice(0, 500) : undefined;
      res.status(status).json({ error: message, details });
    }
  });

  // Never let unmatched /api/* requests fall through to SPA index.html
  app.use('/api', (_req, res) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });

  // Ensure Express body-parser / middleware errors on /api/* return JSON, never HTML
  app.use(
    (
      err: Error & { status?: number; type?: string },
      req: express.Request,
      res: express.Response,
      next: express.NextFunction
    ) => {
      if (req.path.startsWith('/api')) {
        const status = err.status || (err.type === 'entity.too.large' ? 413 : 500);
        const message =
          err.type === 'entity.too.large'
            ? 'Image payload is too large for the AI endpoint.'
            : err.message || 'Unexpected server error.';
        res.status(status).json({ error: message });
        return;
      }
      next(err);
    }
  );

  const httpServer = http.createServer(app);

  if (process.env.NODE_ENV === 'production') {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const disableHmr = process.env.DISABLE_HMR === 'true' || Boolean(process.env.K_SERVICE);
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        allowedHosts: true,
        hmr: disableHmr ? false : { server: httpServer },
        ws: disableHmr ? false : undefined,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`Reticle studio server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Reticle server:', err);
  process.exit(1);
});
