import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Loader2,
  Maximize2,
  MessageSquare,
  Minimize2,
  Send,
  Sparkles,
  Square,
  Trash2,
  Wand2,
} from 'lucide-react';
import type {
  AIProviderSelection,
  DatasetChatAction,
  DatasetChatMessage,
  DatasetImage,
  Project,
} from '../types/annotation';
import { generateId, prepareImageForAI } from '../utils/geometry';
import { inspectCollection, sampleRepresentativeImages } from '../utils/inspection';
import { AI_PROVIDER_LABELS } from './AIProviderModal';

interface DatasetChatDockProps {
  project: Project;
  images: DatasetImage[];
  imageUrls: Record<string, string>;
  activeImageId: string | null;
  selectedImageIds: string[];
  aiSelection: AIProviderSelection;
  messages: DatasetChatMessage[];
  onChangeMessages: (updater: (prev: DatasetChatMessage[]) => DatasetChatMessage[]) => void;
  onApplyAction: (messageId: string, action: DatasetChatAction) => Promise<void> | void;
  onOpenAIProvider: () => void;
}

type DockMode = 'collapsed' | 'compact' | 'expanded';
type ChatResizeEdge = 'n' | 'w' | 'e' | 'nw' | 'ne';

const CHAT_SIZE_STORAGE_KEY = 'reticle_chat_dock_size_v1';
const DEFAULT_CHAT_WIDTH = 820;
const DEFAULT_CHAT_HEIGHT = 290;
const EXPANDED_CHAT_HEIGHT = 430;
const MIN_CHAT_WIDTH = 420;
const MAX_CHAT_WIDTH = 1360;
const MIN_CHAT_HEIGHT = 200;
const MAX_CHAT_HEIGHT = 760;

function loadSavedChatSize(): { width: number; height: number } {
  try {
    const raw = window.localStorage.getItem(CHAT_SIZE_STORAGE_KEY);
    if (!raw) return { width: DEFAULT_CHAT_WIDTH, height: DEFAULT_CHAT_HEIGHT };
    const parsed = JSON.parse(raw) as Partial<{ width: number; height: number }>;
    const w =
      typeof parsed.width === 'number' && Number.isFinite(parsed.width)
        ? Math.max(MIN_CHAT_WIDTH, Math.min(MAX_CHAT_WIDTH, Math.round(parsed.width)))
        : DEFAULT_CHAT_WIDTH;
    const h =
      typeof parsed.height === 'number' && Number.isFinite(parsed.height)
        ? Math.max(MIN_CHAT_HEIGHT, Math.min(MAX_CHAT_HEIGHT, Math.round(parsed.height)))
        : DEFAULT_CHAT_HEIGHT;
    return { width: w, height: h };
  } catch {
    return { width: DEFAULT_CHAT_WIDTH, height: DEFAULT_CHAT_HEIGHT };
  }
}

const QUICK_PROMPTS = [
  'Review lighting, framing, and consistency of these images',
  'Draft crisp LoRA captions for the attached images',
  'Suggest tags and folder grouping for these images',
  'Audit dataset balance and recommend what to capture next',
];

export default function DatasetChatDock({
  project,
  images,
  imageUrls,
  activeImageId,
  selectedImageIds,
  aiSelection,
  messages,
  onChangeMessages,
  onApplyAction,
  onOpenAIProvider,
}: DatasetChatDockProps) {
  const [dockMode, setDockMode] = useState<DockMode>('collapsed');
  const [scope, setScope] = useState<'selected' | 'dataset'>('selected');
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [panelSize, setPanelSize] = useState<{ width: number; height: number }>(() =>
    loadSavedChatSize()
  );
  const [resizingEdge, setResizingEdge] = useState<ChatResizeEdge | null>(null);
  const sizeRef = useRef(panelSize);
  sizeRef.current = panelSize;
  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const persistPanelSize = useCallback((next: { width: number; height: number }) => {
    try {
      window.localStorage.setItem(CHAT_SIZE_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage write issues
    }
  }, []);

  const handleStartResize = useCallback(
    (edge: ChatResizeEdge) => (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();

      const startX = e.clientX;
      const startY = e.clientY;
      const startW = sizeRef.current.width;
      const startH = sizeRef.current.height;
      setResizingEdge(edge);

      const cursorMap: Record<ChatResizeEdge, string> = {
        n: 'ns-resize',
        w: 'ew-resize',
        e: 'ew-resize',
        nw: 'nwse-resize',
        ne: 'nesw-resize',
      };
      const prevCursor = document.body.style.cursor;
      const prevSelect = document.body.style.userSelect;
      document.body.style.cursor = cursorMap[edge];
      document.body.style.userSelect = 'none';

      const onMove = (ev: PointerEvent) => {
        const dx = ev.clientX - startX;
        const dy = ev.clientY - startY;
        const maxW = Math.min(MAX_CHAT_WIDTH, Math.max(MIN_CHAT_WIDTH, window.innerWidth - 24));
        const maxH = Math.min(MAX_CHAT_HEIGHT, Math.max(MIN_CHAT_HEIGHT, window.innerHeight - 96));

        let nextW = startW;
        let nextH = startH;

        if (edge === 'n' || edge === 'nw' || edge === 'ne') {
          nextH = Math.max(MIN_CHAT_HEIGHT, Math.min(maxH, Math.round(startH - dy)));
        }
        // Panel is centered horizontally (left-1/2 -translate-x-1/2), so 2*dx keeps the dragged edge 1:1 with cursor
        if (edge === 'w' || edge === 'nw') {
          nextW = Math.max(MIN_CHAT_WIDTH, Math.min(maxW, Math.round(startW - dx * 2)));
        } else if (edge === 'e' || edge === 'ne') {
          nextW = Math.max(MIN_CHAT_WIDTH, Math.min(maxW, Math.round(startW + dx * 2)));
        }

        setPanelSize({ width: nextW, height: nextH });
        setDockMode(nextH >= 380 ? 'expanded' : 'compact');
      };

      const onUp = () => {
        setResizingEdge(null);
        document.body.style.cursor = prevCursor;
        document.body.style.userSelect = prevSelect;
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
        persistPanelSize(sizeRef.current);
      };

      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    },
    [persistPanelSize]
  );

  const handleResetChatSize = useCallback(() => {
    const next = { width: DEFAULT_CHAT_WIDTH, height: DEFAULT_CHAT_HEIGHT };
    setPanelSize(next);
    setDockMode('compact');
    persistPanelSize(next);
  }, [persistPanelSize]);

  const imageById = useMemo(() => new Map(images.map((i) => [i.id, i])), [images]);
  const inspection = useMemo(() => inspectCollection(images), [images]);

  // Resolved selected images: explicit multi-select if non-empty, else active image
  const resolvedSelectedImages = useMemo(() => {
    if (selectedImageIds.length > 0) {
      return selectedImageIds
        .map((id) => imageById.get(id))
        .filter((i): i is DatasetImage => Boolean(i));
    }
    if (activeImageId) {
      const active = imageById.get(activeImageId);
      if (active) return [active];
    }
    return [];
  }, [selectedImageIds, activeImageId, imageById]);

  const attachedPreviewImages = useMemo(() => {
    if (scope === 'selected') return resolvedSelectedImages.slice(0, 6);
    return sampleRepresentativeImages(images, 4);
  }, [scope, resolvedSelectedImages, images]);

  useEffect(() => {
    if (dockMode !== 'collapsed' && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, dockMode, sending]);

  const handleCancel = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setSending(false);
  };

  const handleSend = async (promptOverride?: string) => {
    const text = (promptOverride ?? input).trim();
    if (!text || sending) return;

    if (dockMode === 'collapsed') setDockMode('compact');
    if (!promptOverride) setInput('');
    setError(null);

    const userMsg: DatasetChatMessage = {
      id: generateId('msg'),
      role: 'user',
      content: text,
      scope,
      imageCount: scope === 'selected' ? resolvedSelectedImages.length : images.length,
      createdAt: Date.now(),
    };

    const historySnapshot = messages.slice(-8).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    onChangeMessages((prev) => [...prev, userMsg]);

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setSending(true);

    try {
      const targets =
        scope === 'selected'
          ? resolvedSelectedImages.slice(0, 6)
          : sampleRepresentativeImages(images, 4);

      const attachedImages: Array<{
        imageId: string;
        fileName: string;
        caption: string;
        tags: string[];
        folder: string;
        imageBase64: string;
        mimeType: string;
      }> = [];

      for (const img of targets) {
        if (controller.signal.aborted) throw new DOMException('Cancelled', 'AbortError');
        const src = imageUrls[img.id] || img.seedUrl;
        if (!src) continue;
        const encoded = await prepareImageForAI(src, 512);
        attachedImages.push({
          imageId: img.id,
          fileName: img.fileName,
          caption: img.caption,
          tags: img.tags,
          folder: img.folder || 'unassigned',
          imageBase64: encoded.imageBase64,
          mimeType: encoded.mimeType,
        });
      }

      const captionedCount = images.filter((i) => i.caption.trim().length > 0).length;
      const projectContext = {
        projectName: project.name,
        targetFormat: project.targetFormat ?? 'general',
        triggerWord: project.triggerWord ?? '',
        totalImages: images.length,
        captionedCount,
        classes: project.classes.map((c) => c.name),
        folders: project.folders ?? [],
        duplicates: inspection.duplicateIds.size,
        lowResCount: inspection.lowResIds.size,
        meanDimensions: `${inspection.meanWidth}x${inspection.meanHeight}`,
      };

      const res = await fetch('/api/ai/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: text,
          history: historySnapshot,
          scope,
          projectContext,
          attachedImages,
          provider: aiSelection.provider,
          model: aiSelection.model,
          systemPrompt: aiSelection.systemPrompt,
        }),
        signal: controller.signal,
      });

      const raw = await res.text();
      const data = JSON.parse(raw) as {
        reply?: string;
        actions?: DatasetChatAction[];
        error?: string;
      };

      if (!res.ok) {
        throw new Error(data.error || `Dataset Chat failed (HTTP ${res.status}).`);
      }

      const assistantMsg: DatasetChatMessage = {
        id: generateId('msg'),
        role: 'assistant',
        content: data.reply || 'No response generated.',
        scope,
        imageCount: attachedImages.length,
        createdAt: Date.now(),
        actions: Array.isArray(data.actions) ? data.actions : [],
        appliedActionIds: [],
      };

      onChangeMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        setError(err instanceof Error ? err.message : 'Chat request failed.');
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setSending(false);
      }
    }
  };

  return (
    <section
      aria-label="Dataset AI Chat Dock"
      className="relative shrink-0 h-[36px] border-t border-[#232834] bg-[#0F1218] z-40"
    >
      {/* Slim Persistent Bottom Trigger Bar (visible behind or when collapsed) */}
      <div className="h-full px-4 flex items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={() =>
              setDockMode((m) =>
                m === 'collapsed'
                  ? sizeRef.current.height >= 380
                    ? 'expanded'
                    : 'compact'
                  : 'collapsed'
              )
            }
            className="flex items-center gap-2 text-xs font-semibold text-[#E8ECF2] hover:text-white transition-colors whitespace-nowrap"
          >
            <MessageSquare className="w-3.5 h-3.5 text-[#38BDF8]" />
            <span>Dataset Chat</span>
            {messages.length > 0 && (
              <span className="text-[11px] font-mono text-[#8B95A5] tabular-nums">
                ({messages.length})
              </span>
            )}
          </button>

          <div className="h-3.5 w-px bg-[#232834]" />

          {/* Scope Toggle */}
          <div className="flex items-center rounded bg-[#0B0D10] border border-[#232834] p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => setScope('selected')}
              className={`px-2 py-0.5 rounded transition-colors whitespace-nowrap tabular-nums ${
                scope === 'selected'
                  ? 'bg-[#181C24] text-[#38BDF8] font-medium'
                  : 'text-[#8B95A5] hover:text-[#E8ECF2]'
              }`}
            >
              Selected ({resolvedSelectedImages.length})
            </button>
            <button
              type="button"
              onClick={() => setScope('dataset')}
              className={`px-2 py-0.5 rounded transition-colors whitespace-nowrap tabular-nums ${
                scope === 'dataset'
                  ? 'bg-[#181C24] text-[#38BDF8] font-medium'
                  : 'text-[#8B95A5] hover:text-[#E8ECF2]'
              }`}
            >
              Entire Dataset ({images.length})
            </button>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={onOpenAIProvider}
            className="hidden sm:inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] text-[#8B95A5] hover:text-[#E8ECF2] hover:bg-[#181C24] transition-colors"
            title="AI provider & system prompt settings"
          >
            <Sparkles className="w-3 h-3 text-[#38BDF8]" />
            <span>{AI_PROVIDER_LABELS[aiSelection.provider]}</span>
          </button>

          <button
            type="button"
            onClick={() =>
              setDockMode((m) =>
                m === 'collapsed'
                  ? sizeRef.current.height >= 380
                    ? 'expanded'
                    : 'compact'
                  : 'collapsed'
              )
            }
            className="p-1 rounded text-[#8B95A5] hover:text-[#E8ECF2] hover:bg-[#181C24] transition-colors"
            title={dockMode === 'collapsed' ? 'Open Dataset Chat' : 'Collapse Dataset Chat'}
            aria-label={dockMode === 'collapsed' ? 'Open Dataset Chat' : 'Collapse Dataset Chat'}
          >
            {dockMode === 'collapsed' ? (
              <ChevronUp className="w-4 h-4" />
            ) : (
              <ChevronDown className="w-4 h-4" />
            )}
          </button>
        </div>
      </div>

      {/* Centered Bottom-Anchored Resizable Chat Panel (does not crush sidebars or canvas) */}
      {dockMode !== 'collapsed' && (
        <div
          style={{
            width: panelSize.width,
            height: panelSize.height,
            maxWidth: 'calc(100vw - 24px)',
            maxHeight: 'calc(100vh - 96px)',
          }}
          className={`absolute bottom-0 left-1/2 -translate-x-1/2 rounded-t-lg border border-b-0 border-[#2D3545] bg-[#12151B] shadow-[0_-12px_40px_rgba(0,0,0,0.65)] flex flex-col overflow-visible ${
            resizingEdge ? '' : 'transition-[height,width] duration-150'
          }`}
        >
          {/* Top-edge vertical resize handle */}
          <div
            role="separator"
            aria-orientation="horizontal"
            aria-label="Resize Dataset Chat height"
            title="Drag to resize height · Double-click to reset size"
            onPointerDown={handleStartResize('n')}
            onDoubleClick={handleResetChatSize}
            className="absolute top-0 left-3 right-3 h-2.5 -translate-y-1/2 cursor-ns-resize z-30 group flex items-center justify-center touch-none"
          >
            <div
              className={`absolute inset-x-0 top-1/2 -translate-y-1/2 h-[2px] transition-colors ${
                resizingEdge === 'n' || resizingEdge === 'nw' || resizingEdge === 'ne'
                  ? 'bg-[#38BDF8]'
                  : 'bg-transparent group-hover:bg-[#38BDF8]/70'
              }`}
            />
            <div
              className={`relative w-10 h-[3px] rounded-full transition-colors ${
                resizingEdge === 'n' || resizingEdge === 'nw' || resizingEdge === 'ne'
                  ? 'bg-[#38BDF8]'
                  : 'bg-[#323949] group-hover:bg-[#38BDF8]'
              }`}
            />
          </div>

          {/* Left-edge horizontal resize handle */}
          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize Dataset Chat width from left edge"
            title="Drag to resize width · Double-click to reset size"
            onPointerDown={handleStartResize('w')}
            onDoubleClick={handleResetChatSize}
            className="absolute top-3 bottom-0 left-0 w-2.5 -translate-x-1/2 cursor-ew-resize z-30 group flex justify-center touch-none"
          >
            <div
              className={`w-[2px] h-full transition-colors ${
                resizingEdge === 'w' || resizingEdge === 'nw'
                  ? 'bg-[#38BDF8]'
                  : 'bg-transparent group-hover:bg-[#38BDF8]/80'
              }`}
            />
          </div>

          {/* Right-edge horizontal resize handle */}
          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize Dataset Chat width from right edge"
            title="Drag to resize width · Double-click to reset size"
            onPointerDown={handleStartResize('e')}
            onDoubleClick={handleResetChatSize}
            className="absolute top-3 bottom-0 right-0 w-2.5 translate-x-1/2 cursor-ew-resize z-30 group flex justify-center touch-none"
          >
            <div
              className={`w-[2px] h-full transition-colors ${
                resizingEdge === 'e' || resizingEdge === 'ne'
                  ? 'bg-[#38BDF8]'
                  : 'bg-transparent group-hover:bg-[#38BDF8]/80'
              }`}
            />
          </div>

          {/* Top-left & Top-right corner resize handles */}
          <div
            aria-label="Resize Dataset Chat from top-left corner"
            title="Drag corner to resize · Double-click to reset size"
            onPointerDown={handleStartResize('nw')}
            onDoubleClick={handleResetChatSize}
            className="absolute top-0 left-0 w-3.5 h-3.5 -translate-x-1/2 -translate-y-1/2 cursor-nwse-resize z-40 touch-none"
          />
          <div
            aria-label="Resize Dataset Chat from top-right corner"
            title="Drag corner to resize · Double-click to reset size"
            onPointerDown={handleStartResize('ne')}
            onDoubleClick={handleResetChatSize}
            className="absolute top-0 right-0 w-3.5 h-3.5 translate-x-1/2 -translate-y-1/2 cursor-nesw-resize z-40 touch-none"
          />

          <div className="flex-1 min-h-0 flex flex-col rounded-t-lg overflow-hidden">
          {/* Panel Header */}
          <div className="h-[36px] shrink-0 px-3.5 flex items-center justify-between gap-3 border-b border-[#232834] bg-[#0F1218]">
            <div className="flex items-center gap-2.5 min-w-0">
              <button
                type="button"
                onClick={() => setDockMode('collapsed')}
                className="flex items-center gap-2 text-xs font-semibold text-[#E8ECF2] hover:text-white transition-colors whitespace-nowrap"
              >
                <MessageSquare className="w-3.5 h-3.5 text-[#38BDF8]" />
                <span>Dataset Chat</span>
                {messages.length > 0 && (
                  <span className="text-[11px] font-mono text-[#8B95A5] tabular-nums">
                    ({messages.length})
                  </span>
                )}
              </button>

              <div className="h-3.5 w-px bg-[#232834]" />

              <div className="flex items-center rounded bg-[#0B0D10] border border-[#232834] p-0.5 text-[11px]">
                <button
                  type="button"
                  onClick={() => setScope('selected')}
                  className={`px-2 py-0.5 rounded transition-colors whitespace-nowrap tabular-nums ${
                    scope === 'selected'
                      ? 'bg-[#181C24] text-[#38BDF8] font-medium'
                      : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                  }`}
                >
                  Selected ({resolvedSelectedImages.length})
                </button>
                <button
                  type="button"
                  onClick={() => setScope('dataset')}
                  className={`px-2 py-0.5 rounded transition-colors whitespace-nowrap tabular-nums ${
                    scope === 'dataset'
                      ? 'bg-[#181C24] text-[#38BDF8] font-medium'
                      : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                  }`}
                >
                  Entire Dataset ({images.length})
                </button>
              </div>
            </div>

            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={onOpenAIProvider}
                className="hidden sm:inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] text-[#8B95A5] hover:text-[#E8ECF2] hover:bg-[#181C24] transition-colors"
                title="AI provider & system prompt settings"
              >
                <Sparkles className="w-3 h-3 text-[#38BDF8]" />
                <span>{AI_PROVIDER_LABELS[aiSelection.provider]}</span>
              </button>

              {messages.length > 0 && (
                <button
                  type="button"
                  onClick={() => onChangeMessages(() => [])}
                  className="p-1 rounded text-[#8B95A5] hover:text-[#EF4444] hover:bg-[#181C24] transition-colors"
                  title="Clear conversation"
                  aria-label="Clear conversation"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              )}

              <button
                type="button"
                onClick={() => {
                  const nextExpanded = dockMode !== 'expanded';
                  const targetH = nextExpanded
                    ? Math.min(EXPANDED_CHAT_HEIGHT, Math.max(MIN_CHAT_HEIGHT, Math.floor(window.innerHeight * 0.62)))
                    : DEFAULT_CHAT_HEIGHT;
                  const next = { width: sizeRef.current.width, height: targetH };
                  setPanelSize(next);
                  setDockMode(nextExpanded ? 'expanded' : 'compact');
                  persistPanelSize(next);
                }}
                className="p-1 rounded text-[#8B95A5] hover:text-[#E8ECF2] hover:bg-[#181C24] transition-colors"
                title={dockMode === 'expanded' ? 'Default size' : 'Taller panel'}
                aria-label={dockMode === 'expanded' ? 'Default size' : 'Taller panel'}
              >
                {dockMode === 'expanded' ? (
                  <Minimize2 className="w-3.5 h-3.5" />
                ) : (
                  <Maximize2 className="w-3.5 h-3.5" />
                )}
              </button>

              <button
                type="button"
                onClick={() => setDockMode('collapsed')}
                className="p-1 rounded text-[#8B95A5] hover:text-[#E8ECF2] hover:bg-[#181C24] transition-colors"
                title="Collapse Dataset Chat"
                aria-label="Collapse Dataset Chat"
              >
                <ChevronDown className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* Context Strip with Attached Thumbnails */}
          <div className="shrink-0 px-3.5 py-1.5 border-b border-[#232834]/70 bg-[#0B0D10]/70 flex items-center justify-between gap-2 overflow-x-auto">
            <div className="flex items-center gap-2 min-w-0">
              <span className="text-[11px] text-[#8B95A5] shrink-0">
                {scope === 'selected' ? 'Attached context:' : 'Sampled thumbnails:'}
              </span>
              {attachedPreviewImages.length === 0 ? (
                <span className="text-[11px] text-[#5B6577]">
                  No images selected — switch to Entire Dataset or select images.
                </span>
              ) : (
                <div className="flex items-center gap-1.5">
                  {attachedPreviewImages.map((img) => {
                    const src = imageUrls[img.id] || img.seedUrl;
                    return (
                      <div
                        key={img.id}
                        className="flex items-center gap-1.5 pr-2 pl-0.5 py-0.5 rounded bg-[#12151B] border border-[#232834] shrink-0"
                        title={img.fileName}
                      >
                        <div className="w-4 h-4 rounded-xs overflow-hidden bg-[#0B0D10]">
                          {src && (
                            <img
                              src={src}
                              alt={img.fileName}
                              className="w-full h-full object-cover"
                            />
                          )}
                        </div>
                        <span className="text-[10px] font-mono text-[#CBD5E1] max-w-[110px] truncate">
                          {img.fileName}
                        </span>
                      </div>
                    );
                  })}
                  {scope === 'selected' && resolvedSelectedImages.length > 6 && (
                    <span className="text-[10px] font-mono text-[#8B95A5]">
                      +{resolvedSelectedImages.length - 6} more
                    </span>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Messages Area */}
          <div ref={scrollRef} className="flex-1 min-h-0 overflow-y-auto px-3.5 py-2.5 space-y-2.5">
            {messages.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-center gap-2.5 py-1">
                <p className="text-xs text-[#8B95A5] max-w-lg leading-relaxed">
                  Ask questions about image lighting, caption quality, LoRA trigger consistency, or ask AI to propose one-click captions, tags, folders, and classes.
                </p>
                <div className="flex flex-wrap items-center justify-center gap-1.5 max-w-2xl">
                  {QUICK_PROMPTS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => void handleSend(q)}
                      disabled={sending}
                      className="px-2.5 py-1 rounded bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-[11px] text-[#CBD5E1] hover:text-white transition-colors"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`flex flex-col gap-1.5 ${
                    msg.role === 'user' ? 'items-end' : 'items-start'
                  }`}
                >
                  <div
                    className={`max-w-[88%] rounded-lg px-3 py-2 text-xs leading-relaxed whitespace-pre-wrap ${
                      msg.role === 'user'
                        ? 'bg-[#38BDF8]/15 border border-[#38BDF8]/30 text-[#E8ECF2]'
                        : 'bg-[#0B0D10] border border-[#232834] text-[#CBD5E1]'
                    }`}
                  >
                    {msg.content}
                  </div>

                  {/* Structured One-Click Apply Actions */}
                  {msg.role === 'assistant' && msg.actions && msg.actions.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 max-w-[88%]">
                      {msg.actions.map((action) => {
                        const applied = Boolean(msg.appliedActionIds?.includes(action.id));
                        return (
                          <button
                            key={action.id}
                            type="button"
                            disabled={applied}
                            onClick={() => void onApplyAction(msg.id, action)}
                            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-medium border transition-colors ${
                              applied
                                ? 'bg-[#22C55E]/10 border-[#22C55E]/30 text-[#22C55E] cursor-default'
                                : 'bg-[#181C24] hover:bg-[#232834] border-[#38BDF8]/40 text-[#E8ECF2]'
                            }`}
                          >
                            {applied ? (
                              <Check className="w-3 h-3" />
                            ) : (
                              <Wand2 className="w-3 h-3 text-[#38BDF8]" />
                            )}
                            <span>{applied ? `Applied: ${action.label}` : action.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              ))
            )}

            {sending && (
              <div className="flex items-center gap-2 text-xs text-[#8B95A5]">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[#38BDF8]" />
                <span>Inspecting context with {AI_PROVIDER_LABELS[aiSelection.provider]}...</span>
              </div>
            )}

            {error && (
              <div className="px-3 py-2 rounded bg-[#EF4444]/10 border border-[#EF4444]/30 text-xs text-[#FCA5A5]">
                {error}
              </div>
            )}
          </div>

          {/* Input Composer */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleSend();
            }}
            className="shrink-0 px-3 py-2 border-t border-[#232834] bg-[#0F1218] flex items-center gap-2"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={
                scope === 'selected'
                  ? `Ask about ${resolvedSelectedImages.length} selected image${
                      resolvedSelectedImages.length === 1 ? '' : 's'
                    } or request captions/tags/folders...`
                  : `Ask about all ${images.length} images in ${project.name}...`
              }
              className="flex-1 min-w-0 h-8 px-3 rounded-md bg-[#0B0D10] border border-[#232834] text-xs leading-normal text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
            />

            {sending ? (
              <button
                type="button"
                onClick={handleCancel}
                className="h-8 flex items-center gap-1.5 px-3 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#EF4444]/40 text-xs text-[#FCA5A5] shrink-0"
              >
                <Square className="w-3 h-3 fill-current" />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                className="h-8 flex items-center gap-1.5 px-3.5 rounded-md bg-[#38BDF8] hover:bg-[#56CCF9] disabled:opacity-40 text-[#07090C] text-xs font-semibold transition-colors shrink-0"
              >
                <Send className="w-3.5 h-3.5" />
                <span>Send</span>
              </button>
            )}
          </form>
          </div>
        </div>
      )}
    </section>
  );
}
