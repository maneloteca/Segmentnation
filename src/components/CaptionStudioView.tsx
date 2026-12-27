import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  ImagePlus,
  Loader2,
  Replace,
  Search,
  Sparkles,
  Tag,
  Wand2,
  X,
} from 'lucide-react';
import type {
  AIProviderSelection,
  CaptionStyle,
  DatasetImage,
  Project,
} from '../types/annotation';
import { prepareImageForAI, resolveTaxonomy } from '../utils/geometry';

interface CaptionStudioViewProps {
  project: Project;
  images: DatasetImage[];
  imageUrls: Record<string, string>;
  activeImageId: string | null;
  aiSelection: AIProviderSelection;
  onSelectImage: (id: string) => void;
  onUpdateImage: (imageId: string, patch: Partial<DatasetImage>) => void;
  onUpdateImagesBulk: (
    patches: Array<{ imageId: string; patch: Partial<DatasetImage> }>,
    summary?: string
  ) => Promise<void> | void;
  onUpdateProject: (patch: Partial<Project>) => void;
  onTriggerUpload: () => void;
  onNotify: (text: string, tone?: 'info' | 'success' | 'error') => void;
}

type QueueFilter = 'all' | 'todo' | 'done';

const CAPTION_QUEUE_WIDTH_KEY = 'reticle_caption_queue_width_v1';
const CAPTION_INSPECTOR_WIDTH_KEY = 'reticle_caption_inspector_width_v1';
const DEFAULT_LEFT_WIDTH = 256;
const MIN_LEFT_WIDTH = 180;
const MAX_LEFT_WIDTH = 480;
const DEFAULT_RIGHT_WIDTH = 384;
const MIN_RIGHT_WIDTH = 280;
const MAX_RIGHT_WIDTH = 620;

function loadSavedWidth(key: string, fallback: number, min: number, max: number): number {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    const parsed = Number(raw);
    if (Number.isFinite(parsed)) {
      return Math.max(min, Math.min(max, Math.round(parsed)));
    }
  } catch {
    // Ignore storage read issues
  }
  return fallback;
}

export default function CaptionStudioView({
  project,
  images,
  imageUrls,
  activeImageId,
  aiSelection,
  onSelectImage,
  onUpdateImage,
  onUpdateImagesBulk,
  onUpdateProject,
  onTriggerUpload,
  onNotify,
}: CaptionStudioViewProps) {
  const [queueFilter, setQueueFilter] = useState<QueueFilter>('all');
  const [queueSearch, setQueueSearch] = useState('');
  const [captionStyle, setCaptionStyle] = useState<CaptionStyle>(
    project.targetFormat === 'lora' ? 'tags' : 'descriptive'
  );
  const [tagDraft, setTagDraft] = useState('');
  const [triggerInput, setTriggerInput] = useState(project.triggerWord ?? '');

  // Bulk find & replace
  const [findReplaceOpen, setFindReplaceOpen] = useState(false);
  const [findText, setFindText] = useState('');
  const [replaceText, setReplaceText] = useState('');
  const [caseSensitive, setCaseSensitive] = useState(false);

  // Single & Batch AI drafting
  const [draftingCurrent, setDraftingCurrent] = useState(false);
  const [batchDrafting, setBatchDrafting] = useState(false);
  const [batchProgress, setBatchProgress] = useState<{ done: number; total: number } | null>(null);
  const [batchOverwriteAll, setBatchOverwriteAll] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  // Resizable sidebars
  const [leftWidth, setLeftWidth] = useState<number>(() =>
    loadSavedWidth(CAPTION_QUEUE_WIDTH_KEY, DEFAULT_LEFT_WIDTH, MIN_LEFT_WIDTH, MAX_LEFT_WIDTH)
  );
  const [rightWidth, setRightWidth] = useState<number>(() =>
    loadSavedWidth(
      CAPTION_INSPECTOR_WIDTH_KEY,
      DEFAULT_RIGHT_WIDTH,
      MIN_RIGHT_WIDTH,
      MAX_RIGHT_WIDTH
    )
  );
  const [resizingSide, setResizingSide] = useState<'left' | 'right' | null>(null);
  const leftWidthRef = useRef(leftWidth);
  leftWidthRef.current = leftWidth;
  const rightWidthRef = useRef(rightWidth);
  rightWidthRef.current = rightWidth;

  const persistWidth = useCallback((key: string, w: number) => {
    try {
      window.localStorage.setItem(key, String(Math.round(w)));
    } catch {
      // Ignore storage write issues
    }
  }, []);

  const handleStartResize = useCallback(
    (side: 'left' | 'right') => (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      const startX = e.clientX;
      const startW = side === 'left' ? leftWidthRef.current : rightWidthRef.current;
      setResizingSide(side);

      const prevCursor = document.body.style.cursor;
      const prevSelect = document.body.style.userSelect;
      document.body.style.cursor = 'col-resize';
      document.body.style.userSelect = 'none';

      const onMove = (ev: PointerEvent) => {
        if (side === 'left') {
          const maxAllowed = Math.min(
            MAX_LEFT_WIDTH,
            Math.max(MIN_LEFT_WIDTH, window.innerWidth - rightWidthRef.current - 260)
          );
          const next = Math.max(
            MIN_LEFT_WIDTH,
            Math.min(maxAllowed, Math.round(startW + (ev.clientX - startX)))
          );
          setLeftWidth(next);
        } else {
          const maxAllowed = Math.min(
            MAX_RIGHT_WIDTH,
            Math.max(MIN_RIGHT_WIDTH, window.innerWidth - leftWidthRef.current - 260)
          );
          const next = Math.max(
            MIN_RIGHT_WIDTH,
            Math.min(maxAllowed, Math.round(startW + (startX - ev.clientX)))
          );
          setRightWidth(next);
        }
      };

      const onUp = () => {
        setResizingSide(null);
        document.body.style.cursor = prevCursor;
        document.body.style.userSelect = prevSelect;
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
        if (side === 'left') {
          persistWidth(CAPTION_QUEUE_WIDTH_KEY, leftWidthRef.current);
        } else {
          persistWidth(CAPTION_INSPECTOR_WIDTH_KEY, rightWidthRef.current);
        }
      };

      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    },
    [persistWidth]
  );

  const handleResetSide = useCallback(
    (side: 'left' | 'right') => () => {
      if (side === 'left') {
        setLeftWidth(DEFAULT_LEFT_WIDTH);
        persistWidth(CAPTION_QUEUE_WIDTH_KEY, DEFAULT_LEFT_WIDTH);
      } else {
        setRightWidth(DEFAULT_RIGHT_WIDTH);
        persistWidth(CAPTION_INSPECTOR_WIDTH_KEY, DEFAULT_RIGHT_WIDTH);
      }
    },
    [persistWidth]
  );

  useEffect(() => {
    const onWinResize = () => {
      const maxLeft = Math.min(
        MAX_LEFT_WIDTH,
        Math.max(MIN_LEFT_WIDTH, window.innerWidth - rightWidthRef.current - 260)
      );
      const maxRight = Math.min(
        MAX_RIGHT_WIDTH,
        Math.max(MIN_RIGHT_WIDTH, window.innerWidth - leftWidthRef.current - 260)
      );
      setLeftWidth((prev) => Math.min(prev, maxLeft));
      setRightWidth((prev) => Math.min(prev, maxRight));
    };
    window.addEventListener('resize', onWinResize);
    return () => window.removeEventListener('resize', onWinResize);
  }, []);

  useEffect(() => {
    setTriggerInput(project.triggerWord ?? '');
  }, [project.triggerWord]);

  const activeIndex = useMemo(
    () => images.findIndex((i) => i.id === activeImageId),
    [images, activeImageId]
  );
  const activeImage = activeIndex >= 0 ? images[activeIndex] : images[0] ?? null;

  const captionedCount = useMemo(
    () => images.filter((i) => i.caption.trim().length > 0).length,
    [images]
  );

  const filteredQueue = useMemo(() => {
    const q = queueSearch.trim().toLowerCase();
    return images.filter((img) => {
      const hasCaption = img.caption.trim().length > 0;
      if (queueFilter === 'todo' && hasCaption) return false;
      if (queueFilter === 'done' && !hasCaption) return false;
      if (q) {
        const hay = `${img.fileName} ${img.folder ?? ''} ${img.caption} ${img.tags.join(' ')}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [images, queueFilter, queueSearch]);

  // Keyboard shortcuts specific to Caption Studio (Left/Right nav + 1-9 class assignment when not typing)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);
      if (inInput || e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === 'ArrowLeft') {
        if (activeIndex > 0) {
          e.preventDefault();
          onSelectImage(images[activeIndex - 1].id);
        }
      } else if (e.key === 'ArrowRight') {
        if (activeIndex >= 0 && activeIndex < images.length - 1) {
          e.preventDefault();
          onSelectImage(images[activeIndex + 1].id);
        }
      } else if (/^[1-9]$/.test(e.key) && activeImage && project.targetFormat === 'classification') {
        const idx = Number(e.key) - 1;
        const cls = project.classes[idx];
        if (cls) {
          e.preventDefault();
          onUpdateImage(activeImage.id, { imageClassId: cls.id });
          onNotify(`Assigned "${cls.name}" to ${activeImage.fileName}.`, 'info');
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeIndex, activeImage, images, project.classes, project.targetFormat, onSelectImage, onUpdateImage, onNotify]);

  // Quality diagnostics for current caption
  const activeTrigger = (project.triggerWord ?? '').trim();
  const captionStats = useMemo(() => {
    const text = activeImage?.caption.trim() ?? '';
    const chars = text.length;
    const words = text ? text.split(/\s+/).filter(Boolean).length : 0;
    const missingTrigger =
      Boolean(activeTrigger) &&
      chars > 0 &&
      !text.toLowerCase().includes(activeTrigger.toLowerCase());
    const tooShort = chars > 0 && chars < 18;
    return { chars, words, missingTrigger, tooShort, isEmpty: chars === 0 };
  }, [activeImage?.caption, activeTrigger]);

  // Find & Replace match stats
  const findStats = useMemo(() => {
    const needle = findText;
    if (!needle) return { totalMatches: 0, imageCount: 0 };
    const escaped = needle.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const regex = new RegExp(escaped, caseSensitive ? 'g' : 'gi');
    let totalMatches = 0;
    let imageCount = 0;
    for (const img of images) {
      const m = img.caption.match(regex);
      if (m && m.length > 0) {
        totalMatches += m.length;
        imageCount += 1;
      }
    }
    return { totalMatches, imageCount };
  }, [images, findText, caseSensitive]);

  const requestCaptionForImage = async (
    img: DatasetImage,
    signal: AbortSignal
  ): Promise<{ caption: string; shortCaption: string; tags: string[] }> => {
    const src = imageUrls[img.id] || img.seedUrl;
    if (!src) throw new Error(`Missing image data for ${img.fileName}`);
    const { imageBase64, mimeType } = await prepareImageForAI(src, 768);
    const existingLabels = Array.from(
      new Set(
        img.annotations
          .filter((a) => a.source !== 'ai_suggestion')
          .map((a) => resolveTaxonomy(project.classes, a.classId, a.objectId).fullLabel)
      )
    );

    const res = await fetch('/api/ai/caption', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        imageBase64,
        mimeType,
        style: captionStyle,
        existingLabels,
        triggerWord: activeTrigger || undefined,
        provider: aiSelection.provider,
        model: aiSelection.model,
        systemPrompt: aiSelection.systemPrompt,
      }),
      signal,
    });

    const raw = await res.text();
    const data = JSON.parse(raw) as {
      caption?: string;
      shortCaption?: string;
      tags?: string[];
      error?: string;
    };
    if (!res.ok) throw new Error(data.error || `Caption request failed (HTTP ${res.status}).`);

    return {
      caption: (data.caption ?? '').trim(),
      shortCaption: (data.shortCaption ?? '').trim(),
      tags: Array.isArray(data.tags) ? data.tags : [],
    };
  };

  const handleDraftCurrent = async () => {
    if (!activeImage) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setDraftingCurrent(true);
    try {
      const result = await requestCaptionForImage(activeImage, controller.signal);
      const mergedTags = Array.from(new Set([...activeImage.tags, ...result.tags]));
      onUpdateImage(activeImage.id, {
        caption: result.caption,
        shortCaption: result.shortCaption || activeImage.shortCaption,
        tags: mergedTags,
        status: activeImage.status === 'unlabeled' ? 'in_progress' : activeImage.status,
      });
      onNotify(`Drafted ${captionStyle} caption for ${activeImage.fileName}.`, 'success');
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        onNotify(err instanceof Error ? err.message : 'AI captioning failed.', 'error');
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setDraftingCurrent(false);
      }
    }
  };

  const handleBatchDraft = async () => {
    const targets = batchOverwriteAll
      ? images
      : images.filter((i) => i.caption.trim().length === 0);

    if (targets.length === 0) {
      onNotify('All images already have captions. Enable "Include captioned" to regenerate.', 'info');
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setBatchDrafting(true);
    setBatchProgress({ done: 0, total: targets.length });

    let succeeded = 0;
    try {
      for (let i = 0; i < targets.length; i++) {
        if (controller.signal.aborted) break;
        const img = targets[i];
        try {
          const result = await requestCaptionForImage(img, controller.signal);
          const mergedTags = Array.from(new Set([...img.tags, ...result.tags]));
          onUpdateImage(img.id, {
            caption: result.caption,
            shortCaption: result.shortCaption || img.shortCaption,
            tags: mergedTags,
            status: img.status === 'unlabeled' ? 'in_progress' : img.status,
          });
          succeeded += 1;
        } catch (err) {
          if (err instanceof DOMException && err.name === 'AbortError') break;
          // Continue remaining items on single failure
        }
        setBatchProgress({ done: i + 1, total: targets.length });
      }
      if (succeeded > 0) {
        onNotify(`Drafted captions for ${succeeded} of ${targets.length} images.`, 'success');
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setBatchDrafting(false);
        setBatchProgress(null);
      }
    }
  };

  const handleCancelAI = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setDraftingCurrent(false);
    setBatchDrafting(false);
    setBatchProgress(null);
  };

  const handleSaveTriggerWord = () => {
    const clean = triggerInput.trim();
    onUpdateProject({ triggerWord: clean });
    onNotify(clean ? `Saved trigger word "${clean}".` : 'Cleared trigger word.', 'success');
  };

  const handlePrefixAllCaptions = () => {
    const trigger = triggerInput.trim();
    if (!trigger) {
      onNotify('Enter a trigger word first before prefixing.', 'error');
      return;
    }
    if (trigger !== (project.triggerWord ?? '')) {
      onUpdateProject({ triggerWord: trigger });
    }

    const lowerTrigger = trigger.toLowerCase();
    const patches: Array<{ imageId: string; patch: Partial<DatasetImage> }> = [];
    for (const img of images) {
      const current = img.caption.trim();
      if (!current) {
        patches.push({ imageId: img.id, patch: { caption: trigger } });
      } else if (!current.toLowerCase().includes(lowerTrigger)) {
        patches.push({ imageId: img.id, patch: { caption: `${trigger}, ${current}` } });
      }
    }

    if (patches.length === 0) {
      onNotify(`Every image caption already includes "${trigger}".`, 'info');
      return;
    }

    void onUpdateImagesBulk(
      patches,
      `Prefixed "${trigger}" onto ${patches.length} caption${patches.length === 1 ? '' : 's'}.`
    );
  };

  const handleApplyFindReplace = () => {
    if (!findText) return;
    const escaped = findText.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const regex = new RegExp(escaped, caseSensitive ? 'g' : 'gi');
    const patches: Array<{ imageId: string; patch: Partial<DatasetImage> }> = [];

    for (const img of images) {
      if (regex.test(img.caption)) {
        regex.lastIndex = 0;
        const nextCaption = img.caption.replace(regex, replaceText);
        if (nextCaption !== img.caption) {
          patches.push({ imageId: img.id, patch: { caption: nextCaption } });
        }
      }
    }

    if (patches.length === 0) {
      onNotify('No matching captions found.', 'info');
      return;
    }
    void onUpdateImagesBulk(
      patches,
      `Replaced "${findText}" in ${patches.length} caption${patches.length === 1 ? '' : 's'}.`
    );
  };

  const handleAddTags = () => {
    if (!activeImage || !tagDraft.trim()) return;
    const incoming = tagDraft
      .split(',')
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean);
    if (incoming.length === 0) return;
    const merged = Array.from(new Set([...activeImage.tags, ...incoming]));
    onUpdateImage(activeImage.id, { tags: merged });
    setTagDraft('');
  };

  const handleRemoveTag = (tag: string) => {
    if (!activeImage) return;
    onUpdateImage(activeImage.id, { tags: activeImage.tags.filter((t) => t !== tag) });
  };

  const activeImageUrl = activeImage ? imageUrls[activeImage.id] || activeImage.seedUrl || null : null;

  return (
    <div className="flex-1 flex min-h-0 overflow-hidden bg-[#0B0D10]">
      {/* Left Thumbnail Queue */}
      <aside
        style={{ width: leftWidth }}
        className="relative shrink-0 border-r border-[#232834] bg-[#12151B] flex flex-col min-h-0"
      >
        {/* Right-edge mouse drag resize handle */}
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize Caption Queue panel"
          title="Drag to resize · Double-click to reset"
          onPointerDown={handleStartResize('left')}
          onDoubleClick={handleResetSide('left')}
          className="absolute top-0 bottom-0 -right-1 w-2.5 cursor-col-resize z-30 group flex justify-center touch-none"
        >
          <div
            className={`w-[2px] h-full transition-colors ${
              resizingSide === 'left'
                ? 'bg-[#38BDF8]'
                : 'bg-transparent group-hover:bg-[#38BDF8]/80'
            }`}
          />
        </div>

        <div className="p-3 border-b border-[#232834] space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-[#E8ECF2]">Caption Queue</span>
            <span className="text-[11px] font-mono text-[#38BDF8] tabular-nums">
              {captionedCount}/{images.length}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-1 bg-[#0B0D10] p-0.5 rounded border border-[#232834] text-[11px]">
            {([
              { id: 'all', label: 'All' },
              { id: 'todo', label: 'Todo' },
              { id: 'done', label: 'Done' },
            ] as Array<{ id: QueueFilter; label: string }>).map((tab) => (
              <button
                key={tab.id}
                onClick={() => setQueueFilter(tab.id)}
                className={`py-1 rounded transition-colors ${
                  queueFilter === tab.id
                    ? 'bg-[#181C24] text-[#E8ECF2] font-medium'
                    : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[#8B95A5] absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={queueSearch}
              onChange={(e) => setQueueSearch(e.target.value)}
              placeholder="Search queue..."
              className="w-full pl-8 pr-2.5 py-1 rounded bg-[#0B0D10] border border-[#232834] text-xs text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
            />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-2 space-y-1 pb-14">
          {filteredQueue.length === 0 ? (
            <div className="py-10 text-center text-xs text-[#8B95A5] space-y-2">
              <p>No images in this filter.</p>
              {images.length === 0 && (
                <button
                  onClick={onTriggerUpload}
                  className="inline-flex items-center gap-1 text-[#38BDF8] hover:underline"
                >
                  <ImagePlus className="w-3.5 h-3.5" />
                  <span>Import images</span>
                </button>
              )}
            </div>
          ) : (
            filteredQueue.map((img) => {
              const isSelected = activeImage?.id === img.id;
              const src = imageUrls[img.id] || img.seedUrl;
              const hasCaption = img.caption.trim().length > 0;
              const missingTrigger =
                hasCaption &&
                Boolean(activeTrigger) &&
                !img.caption.toLowerCase().includes(activeTrigger.toLowerCase());

              return (
                <button
                  key={img.id}
                  onClick={() => onSelectImage(img.id)}
                  className={`w-full flex items-center gap-2.5 p-2 rounded-md text-left transition-colors border ${
                    isSelected
                      ? 'bg-[#181C24] border-[#38BDF8]/60'
                      : 'bg-transparent border-transparent hover:bg-[#181C24]/60'
                  }`}
                >
                  <div className="w-11 h-11 rounded bg-[#0B0D10] overflow-hidden shrink-0 border border-[#232834]">
                    {src && (
                      <img
                        src={src}
                        alt={img.fileName}
                        loading="lazy"
                        className="w-full h-full object-cover"
                      />
                    )}
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="text-xs font-medium text-[#E8ECF2] truncate">
                        {img.fileName}
                      </span>
                      <span
                        className={`w-2 h-2 rounded-full shrink-0 ${
                          !hasCaption
                            ? 'bg-[#323949]'
                            : missingTrigger
                              ? 'bg-[#F59E0B]'
                              : 'bg-[#22C55E]'
                        }`}
                        title={
                          !hasCaption
                            ? 'Uncaptioned'
                            : missingTrigger
                              ? 'Missing trigger word'
                              : 'Captioned'
                        }
                      />
                    </div>
                    <p className="text-[11px] text-[#8B95A5] truncate mt-0.5">
                      {hasCaption ? img.caption : 'No caption yet'}
                    </p>
                  </div>
                </button>
              );
            })
          )}
        </div>
      </aside>

      {/* Center Image Stage */}
      <main className="flex-1 flex flex-col min-w-0 overflow-hidden bg-[#0B0D10]">
        <div className="flex-1 min-h-0 flex items-center justify-center p-6 overflow-hidden">
          {activeImage && activeImageUrl ? (
            <img
              src={activeImageUrl}
              alt={activeImage.fileName}
              className="max-w-full max-h-full object-contain rounded-md border border-[#232834] shadow-2xl"
            />
          ) : (
            <div className="text-center space-y-3">
              <p className="text-sm text-[#8B95A5]">No image selected</p>
              <button
                onClick={onTriggerUpload}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#38BDF8] text-[#0B0D10] text-xs font-semibold"
              >
                <ImagePlus className="w-3.5 h-3.5" />
                <span>Upload Images</span>
              </button>
            </div>
          )}
        </div>

        {/* Classification Quick-Assign Bar (when project targetFormat === 'classification') */}
        {activeImage && project.targetFormat === 'classification' && project.classes.length > 0 && (
          <div className="shrink-0 px-4 py-2 border-t border-[#232834] bg-[#12151B]/90 flex items-center gap-2 overflow-x-auto">
            <span className="text-[11px] text-[#8B95A5] shrink-0 font-medium">
              Image Class (keys 1–9):
            </span>
            {project.classes.map((cls, idx) => {
              const selected = activeImage.imageClassId === cls.id;
              return (
                <button
                  key={cls.id}
                  onClick={() => onUpdateImage(activeImage.id, { imageClassId: cls.id })}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs border transition-colors whitespace-nowrap ${
                    selected
                      ? 'bg-[#38BDF8]/15 border-[#38BDF8] text-[#E8ECF2] font-medium'
                      : 'bg-[#181C24] border-[#232834] text-[#8B95A5] hover:text-[#E8ECF2]'
                  }`}
                >
                  {idx < 9 && (
                    <span className="font-mono text-[10px] opacity-60">{idx + 1}</span>
                  )}
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{ backgroundColor: cls.color }}
                  />
                  <span>{cls.name}</span>
                </button>
              );
            })}
          </div>
        )}

        {/* Bottom Navigation Bar */}
        {activeImage && (
          <div className="shrink-0 px-4 py-2 border-t border-[#232834] bg-[#12151B] flex items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2 min-w-0">
              <span className="font-medium text-[#E8ECF2] truncate">{activeImage.fileName}</span>
              <span className="text-[#8B95A5] font-mono text-[11px] shrink-0 tabular-nums">
                {activeImage.width}×{activeImage.height} · {activeImage.folder || 'unassigned'} · {activeImage.split}
              </span>
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <button
                onClick={() => activeIndex > 0 && onSelectImage(images[activeIndex - 1].id)}
                disabled={activeIndex <= 0}
                className="p-1 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-35 border border-[#232834] text-[#E8ECF2]"
                title="Previous image (Left arrow)"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <span className="px-2 font-mono text-[11px] text-[#8B95A5] tabular-nums">
                {activeIndex + 1} / {images.length}
              </span>
              <button
                onClick={() =>
                  activeIndex >= 0 &&
                  activeIndex < images.length - 1 &&
                  onSelectImage(images[activeIndex + 1].id)
                }
                disabled={activeIndex < 0 || activeIndex >= images.length - 1}
                className="p-1 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-35 border border-[#232834] text-[#E8ECF2]"
                title="Next image (Right arrow)"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        )}
      </main>

      {/* Right Caption Inspector */}
      <aside
        style={{ width: rightWidth }}
        className="relative shrink-0 border-l border-[#232834] bg-[#12151B] flex flex-col min-h-0"
      >
        {/* Left-edge mouse drag resize handle */}
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize Caption Inspector panel"
          title="Drag to resize · Double-click to reset"
          onPointerDown={handleStartResize('right')}
          onDoubleClick={handleResetSide('right')}
          className="absolute top-0 bottom-0 -left-1 w-2.5 cursor-col-resize z-30 group flex justify-center touch-none"
        >
          <div
            className={`w-[2px] h-full transition-colors ${
              resizingSide === 'right'
                ? 'bg-[#38BDF8]'
                : 'bg-transparent group-hover:bg-[#38BDF8]/80'
            }`}
          />
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-4 pb-16">
        {/* AI Caption Generation Controls */}
        <div className="space-y-2.5 pb-4 border-b border-[#232834]">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#8B95A5]">
              AI Caption Drafting
            </span>
          </div>

          <div className="grid grid-cols-4 gap-1 bg-[#0B0D10] p-0.5 rounded border border-[#232834] text-[11px]">
            {([
              { id: 'descriptive', label: 'Descriptive' },
              { id: 'tags', label: 'Tags' },
              { id: 'concise', label: 'Concise' },
              { id: 'technical', label: 'Technical' },
            ] as Array<{ id: CaptionStyle; label: string }>).map((st) => (
              <button
                key={st.id}
                onClick={() => setCaptionStyle(st.id)}
                className={`py-1 rounded transition-colors ${
                  captionStyle === st.id
                    ? 'bg-[#38BDF8]/15 text-[#38BDF8] font-medium'
                    : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                }`}
              >
                {st.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => void handleDraftCurrent()}
              disabled={!activeImage || draftingCurrent || batchDrafting}
              className="flex-1 flex items-center justify-center gap-1.5 py-2 px-3 rounded-md bg-[#38BDF8] hover:bg-[#56CCF9] disabled:opacity-40 text-[#0B0D10] text-xs font-semibold transition-colors"
            >
              {draftingCurrent ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Sparkles className="w-3.5 h-3.5" />
              )}
              <span>AI Draft Current</span>
            </button>

            <button
              onClick={() => void handleBatchDraft()}
              disabled={images.length === 0 || draftingCurrent || batchDrafting}
              className="flex-1 flex items-center justify-center gap-1.5 py-2 px-3 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] disabled:opacity-40 text-xs font-medium text-[#E8ECF2] transition-colors"
            >
              {batchDrafting ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[#38BDF8]" />
              ) : (
                <Wand2 className="w-3.5 h-3.5 text-[#38BDF8]" />
              )}
              <span>Batch AI Draft</span>
            </button>
          </div>

          <div className="flex items-center justify-between text-[11px] text-[#8B95A5]">
            <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={batchOverwriteAll}
                onChange={(e) => setBatchOverwriteAll(e.target.checked)}
                className="rounded border-[#232834] bg-[#0B0D10] text-[#38BDF8]"
              />
              <span>Include already captioned in batch</span>
            </label>

            {(draftingCurrent || batchDrafting) && (
              <button onClick={handleCancelAI} className="text-[#FB7185] hover:underline">
                Cancel
              </button>
            )}
          </div>

          {batchDrafting && batchProgress && (
            <div className="space-y-1">
              <div className="flex justify-between text-[11px] font-mono text-[#CBD5E1] tabular-nums">
                <span>Drafting batch...</span>
                <span>
                  {batchProgress.done}/{batchProgress.total}
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-[#0B0D10] overflow-hidden">
                <div
                  className="h-full bg-[#38BDF8] transition-all"
                  style={{
                    width: `${(batchProgress.done / Math.max(1, batchProgress.total)) * 100}%`,
                  }}
                />
              </div>
            </div>
          )}
        </div>

        {/* Active Image Caption Editor */}
        {activeImage && (
          <div className="space-y-3 pb-4 border-b border-[#232834]">
            <div className="flex items-center justify-between">
              <label className="text-[11px] font-semibold uppercase tracking-wider text-[#8B95A5]">
                Training Caption
              </label>
              <span className="text-[11px] font-mono text-[#8B95A5] tabular-nums">
                {captionStats.words}w · {captionStats.chars}c
              </span>
            </div>

            <textarea
              rows={5}
              value={activeImage.caption}
              onChange={(e) => onUpdateImage(activeImage.id, { caption: e.target.value })}
              placeholder="Write a detailed training caption or comma-separated LoRA tags..."
              className="w-full p-2.5 rounded-md bg-[#0B0D10] border border-[#232834] text-xs text-[#E8ECF2] leading-relaxed placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8] resize-y"
            />

            {/* Inline Quality Warnings */}
            {(captionStats.isEmpty || captionStats.tooShort || captionStats.missingTrigger) && (
              <div className="space-y-1 text-[11px]">
                {captionStats.isEmpty && (
                  <div className="flex items-center gap-1.5 text-[#8B95A5]">
                    <AlertTriangle className="w-3.5 h-3.5 text-[#F59E0B] shrink-0" />
                    <span>Empty caption — draft with AI or type manually.</span>
                  </div>
                )}
                {captionStats.tooShort && (
                  <div className="flex items-center gap-1.5 text-[#F59E0B]">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                    <span>Very short caption (&lt;18 chars) — consider adding lighting &amp; setting.</span>
                  </div>
                )}
                {captionStats.missingTrigger && (
                  <div className="flex items-center justify-between gap-2 text-[#F59E0B]">
                    <span className="flex items-center gap-1.5 truncate">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                      <span className="truncate">Missing trigger "{activeTrigger}"</span>
                    </span>
                    <button
                      onClick={() =>
                        onUpdateImage(activeImage.id, {
                          caption: `${activeTrigger}, ${activeImage.caption.trim()}`,
                        })
                      }
                      className="text-[#38BDF8] hover:underline shrink-0"
                    >
                      Prepend
                    </button>
                  </div>
                )}
              </div>
            )}

            {/* Short Caption */}
            <div className="space-y-1">
              <label className="text-[11px] font-medium text-[#8B95A5]">Short Summary</label>
              <input
                type="text"
                value={activeImage.shortCaption}
                onChange={(e) => onUpdateImage(activeImage.id, { shortCaption: e.target.value })}
                placeholder="8-14 word summary phrase..."
                className="w-full px-2.5 py-1.5 rounded bg-[#0B0D10] border border-[#232834] text-xs text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
              />
            </div>

            {/* Tags */}
            <div className="space-y-1.5">
              <label className="text-[11px] font-medium text-[#8B95A5]">Tags</label>
              <div className="flex flex-wrap gap-1.5">
                {activeImage.tags.map((tag) => (
                  <span
                    key={tag}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#181C24] border border-[#232834] text-[11px] text-[#CBD5E1] font-mono"
                  >
                    <Tag className="w-2.5 h-2.5 opacity-60" />
                    <span>{tag}</span>
                    <button
                      onClick={() => handleRemoveTag(tag)}
                      className="text-[#8B95A5] hover:text-[#EF4444]"
                      aria-label={`Remove tag ${tag}`}
                    >
                      <X className="w-2.5 h-2.5" />
                    </button>
                  </span>
                ))}
              </div>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  handleAddTags();
                }}
                className="flex items-center gap-1.5"
              >
                <input
                  type="text"
                  value={tagDraft}
                  onChange={(e) => setTagDraft(e.target.value)}
                  placeholder="Add tags (comma separated)..."
                  className="flex-1 min-w-0 px-2.5 py-1 rounded bg-[#0B0D10] border border-[#232834] text-xs text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
                />
                <button
                  type="submit"
                  disabled={!tagDraft.trim()}
                  className="px-2.5 py-1 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 border border-[#232834] text-xs text-[#E8ECF2]"
                >
                  Add
                </button>
              </form>
            </div>
          </div>
        )}

        {/* Trigger Word Prefixer */}
        <div className="space-y-2 pb-4 border-b border-[#232834]">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#8B95A5]">
              LoRA Trigger Word Prefixer
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              value={triggerInput}
              onChange={(e) => setTriggerInput(e.target.value)}
              onBlur={() => {
                if (triggerInput.trim() !== (project.triggerWord ?? '')) {
                  handleSaveTriggerWord();
                }
              }}
              placeholder="e.g. sks_subject"
              className="flex-1 min-w-0 px-2.5 py-1.5 rounded bg-[#0B0D10] border border-[#232834] text-xs font-mono text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
            />
            <button
              onClick={handlePrefixAllCaptions}
              disabled={!triggerInput.trim() || images.length === 0}
              className="px-3 py-1.5 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 border border-[#232834] text-xs font-medium text-[#E8ECF2] whitespace-nowrap"
            >
              Prefix All
            </button>
          </div>
          <p className="text-[11px] text-[#8B95A5]">
            Idempotently prepends the trigger token to every caption that does not already contain it.
          </p>
        </div>

        {/* Collapsible Bulk Find & Replace */}
        <div className="space-y-2">
          <button
            onClick={() => setFindReplaceOpen((v) => !v)}
            className="w-full flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[#8B95A5] hover:text-[#E8ECF2]"
          >
            <span className="flex items-center gap-1.5">
              <Replace className="w-3.5 h-3.5 text-[#38BDF8]" />
              <span>Bulk Find &amp; Replace</span>
            </span>
            {findReplaceOpen ? (
              <ChevronUp className="w-3.5 h-3.5" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" />
            )}
          </button>

          {findReplaceOpen && (
            <div className="space-y-2 pt-1">
              <input
                type="text"
                value={findText}
                onChange={(e) => setFindText(e.target.value)}
                placeholder="Find text across all captions..."
                className="w-full px-2.5 py-1.5 rounded bg-[#0B0D10] border border-[#232834] text-xs text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
              />
              <input
                type="text"
                value={replaceText}
                onChange={(e) => setReplaceText(e.target.value)}
                placeholder="Replace with..."
                className="w-full px-2.5 py-1.5 rounded bg-[#0B0D10] border border-[#232834] text-xs text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
              />
              <div className="flex items-center justify-between text-[11px]">
                <label className="inline-flex items-center gap-1.5 text-[#8B95A5] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={caseSensitive}
                    onChange={(e) => setCaseSensitive(e.target.checked)}
                    className="rounded border-[#232834] bg-[#0B0D10]"
                  />
                  <span>Case sensitive</span>
                </label>
                {findText && (
                  <span className="font-mono text-[#38BDF8] tabular-nums">
                    {findStats.totalMatches} in {findStats.imageCount} img
                    {findStats.imageCount === 1 ? '' : 's'}
                  </span>
                )}
              </div>
              <button
                onClick={handleApplyFindReplace}
                disabled={!findText || findStats.totalMatches === 0}
                className="w-full py-1.5 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 border border-[#232834] text-xs font-medium text-[#E8ECF2]"
              >
                Replace All ({findStats.totalMatches})
              </button>
            </div>
          )}
        </div>
        </div>
      </aside>
    </div>
  );
}
