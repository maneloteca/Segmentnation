import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Archive,
  Circle,
  Copy,
  Crosshair,
  Download,
  ExternalLink,
  FileJson,
  FileSpreadsheet,
  FolderOpen,
  Hand,
  Image as ImageIcon,
  Lasso,
  Layers,
  Loader2,
  Maximize2,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Tag,
  Trash2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  DatasetImage,
  EmbeddingModality,
  EmbeddingModelInfo,
  EmbeddingProviderId,
  EmbeddingProviderInfo,
  ImageEmbeddingRecord,
  Project,
  SplitType,
} from '../types/annotation';
import {
  deleteEmbeddingKeys,
  getProjectEmbeddings,
  saveEmbeddingRecordsBulk,
} from '../utils/db';
import { clamp, prepareImageForAI } from '../utils/geometry';
import {
  buildEmbeddingKey,
  buildEmbeddingTextForImage,
  buildExportRows,
  computeEmbeddingSignature,
  computeKMeans,
  computeNearestNeighbors,
  computeOutlierScores,
  computePCA2D,
  computeUMAP2D,
  cosineSimilarity,
  exportEmbeddingsCsv,
  exportEmbeddingsJson,
  exportEmbeddingsNpy,
  exportEmbeddingsNumpyBundleZip,
  findNearDuplicates,
  isPointInPolygon,
  type Point2D,
} from '../utils/embeddings';

interface EmbeddingsViewProps {
  project: Project;
  images: DatasetImage[];
  imageUrls: Record<string, string>;
  selectedIds: string[];
  onChangeSelectedIds: (ids: string[]) => void;
  onUpdateImagesBulk: (
    patches: Array<{ imageId: string; patch: Partial<DatasetImage> }>,
    summary?: string
  ) => Promise<void> | void;
  onBulkUpdateSplit: (ids: string[], split: SplitType) => Promise<void> | void;
  onDeleteImage: (id: string) => Promise<void> | void;
  onOpenImage: (id: string, mode?: 'geometry' | 'caption') => void;
  onGoToDataset: () => void;
  onGoToCaptionStudio: () => void;
  onNotify: (text: string, tone?: 'info' | 'success' | 'error') => void;
}

type ProjectionMethod = 'umap' | 'pca';
type ColorByMode = 'cluster' | 'class' | 'folder' | 'split' | 'status';
type RenderMode = 'thumbnails' | 'dots';
type CursorMode = 'pan' | 'lasso';
type InspectorTab = 'inspect' | 'duplicates' | 'outliers';

const EMBED_CONFIG_STORAGE_KEY = 'reticle_embedding_config_v1';
const LEFT_WIDTH_KEY = 'reticle_embed_left_w_v1';
const RIGHT_WIDTH_KEY = 'reticle_embed_right_w_v1';
const DEFAULT_LEFT_W = 296;
const DEFAULT_RIGHT_W = 336;

const CATEGORY_PALETTE = [
  '#38BDF8',
  '#22C55E',
  '#F59E0B',
  '#F472B6',
  '#A78BFA',
  '#FB7185',
  '#2DD4BF',
  '#FACC15',
  '#60A5FA',
  '#FB923C',
  '#34D399',
  '#C084FC',
];

const FALLBACK_PROVIDERS: EmbeddingProviderInfo[] = [
  {
    id: 'gemini',
    name: 'Gemini (Built-in)',
    endpointDisplay: 'Google Gemini embedContent API',
    configured: true,
    requiredEnvVars: ['GEMINI_API_KEY'],
    defaultModel: 'gemini-embedding-2',
    recommendedModels: [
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
  },
  {
    id: 'nanogpt',
    name: 'NanoGPT',
    endpointDisplay: 'https://nano-gpt.com/api/v1/embeddings',
    configured: false,
    requiredEnvVars: ['NANOGPT_API_KEY'],
    defaultModel: 'text-embedding-3-small',
    recommendedModels: [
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
  },
  {
    id: 'openrouter',
    name: 'OpenRouter',
    endpointDisplay: 'https://openrouter.ai/api/v1/embeddings',
    configured: false,
    requiredEnvVars: ['OPENROUTER_API_KEY'],
    defaultModel: 'openai/text-embedding-3-small',
    recommendedModels: [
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
  },
];

function loadSavedWidth(key: string, fallback: number, min: number, max: number): number {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    const n = Number(raw);
    if (Number.isFinite(n)) return Math.max(min, Math.min(max, Math.round(n)));
  } catch {
    // ignore
  }
  return fallback;
}

interface SavedEmbedConfig {
  provider: EmbeddingProviderId;
  model: string;
  modality: EmbeddingModality;
  dimensions?: number;
}

function loadSavedEmbedConfig(): SavedEmbedConfig {
  try {
    const raw = window.localStorage.getItem(EMBED_CONFIG_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<SavedEmbedConfig>;
      const provider: EmbeddingProviderId =
        parsed.provider === 'nanogpt' || parsed.provider === 'openrouter'
          ? parsed.provider
          : 'gemini';
      const modality: EmbeddingModality =
        parsed.modality === 'image' || parsed.modality === 'text'
          ? parsed.modality
          : 'multimodal';
      const model =
        typeof parsed.model === 'string' && parsed.model.trim()
          ? parsed.model.trim()
          : provider === 'gemini'
            ? 'gemini-embedding-2'
            : provider === 'openrouter'
              ? 'openai/text-embedding-3-small'
              : 'text-embedding-3-small';
      const dimensions =
        typeof parsed.dimensions === 'number' && parsed.dimensions >= 64
          ? parsed.dimensions
          : undefined;
      return { provider, model, modality, dimensions };
    }
  } catch {
    // ignore
  }
  return { provider: 'gemini', model: 'gemini-embedding-2', modality: 'multimodal' };
}

export default function EmbeddingsView({
  project,
  images,
  imageUrls,
  selectedIds,
  onChangeSelectedIds,
  onUpdateImagesBulk,
  onBulkUpdateSplit,
  onDeleteImage,
  onOpenImage,
  onGoToDataset,
  onGoToCaptionStudio,
  onNotify,
}: EmbeddingsViewProps) {
  const [providers, setProviders] = useState<EmbeddingProviderInfo[]>(FALLBACK_PROVIDERS);
  const [liveModelsByProvider, setLiveModelsByProvider] = useState<
    Partial<Record<EmbeddingProviderId, EmbeddingModelInfo[]>>
  >({});
  const [fetchingModels, setFetchingModels] = useState(false);

  const initialCfg = useMemo(() => loadSavedEmbedConfig(), []);
  const [provider, setProvider] = useState<EmbeddingProviderId>(initialCfg.provider);
  const [model, setModel] = useState<string>(initialCfg.model);
  const [modality, setModality] = useState<EmbeddingModality>(initialCfg.modality);
  const [dimensions, setDimensions] = useState<number | undefined>(initialCfg.dimensions);

  // Cached embeddings in IndexedDB for current project
  const [allProjectEmbeddings, setAllProjectEmbeddings] = useState<ImageEmbeddingRecord[]>([]);
  const [loadingCache, setLoadingCache] = useState(true);

  // Generation progress
  const [generating, setGenerating] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [embedError, setEmbedError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Visualization controls
  const [projection, setProjection] = useState<ProjectionMethod>('umap');
  const [umapNeighbors, setUmapNeighbors] = useState(8);
  const [umapMinDist, setUmapMinDist] = useState(0.25);
  const [colorBy, setColorBy] = useState<ColorByMode>('cluster');
  const [clusterK, setClusterK] = useState(4);
  const [isolatedGroup, setIsolatedGroup] = useState<string | null>(null);
  const [renderMode, setRenderMode] = useState<RenderMode>('thumbnails');
  const [thumbSize, setThumbSize] = useState(48);
  const [cursorMode, setCursorMode] = useState<CursorMode>('pan');

  // Viewport transform
  const viewportRef = useRef<HTMLDivElement>(null);
  const [viewportSize, setViewportSize] = useState({ width: 800, height: 600 });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<Point2D>({ x: 0, y: 0 });
  const [spacePressed, setSpacePressed] = useState(false);
  const [isPanning, setIsPanning] = useState(false);
  const panStartRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);

  // Lasso polygon in screen coordinates relative to viewport
  const [lassoPoints, setLassoPoints] = useState<Point2D[] | null>(null);

  // Hover, Focus & Inspector
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [focusedId, setFocusedId] = useState<string | null>(null);
  const [highlightedPair, setHighlightedPair] = useState<[string, string] | null>(null);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('inspect');
  const [dupThreshold, setDupThreshold] = useState(0.92);

  // Semantic search
  const [searchQuery, setSearchQuery] = useState('');
  const [searching, setSearching] = useState(false);
  const [activeSearchLabel, setActiveSearchLabel] = useState<string | null>(null);
  const [searchScores, setSearchScores] = useState<Map<string, number> | null>(null);

  // Bulk curation inputs for lasso selection
  const [bulkFolder, setBulkFolder] = useState('');
  const [bulkTagInput, setBulkTagInput] = useState('');
  const [bulkClassId, setBulkClassId] = useState('');

  // Export busy state
  const [exportingBundle, setExportingBundle] = useState(false);

  // Resizable sidebars
  const [leftWidth, setLeftWidth] = useState(() => loadSavedWidth(LEFT_WIDTH_KEY, DEFAULT_LEFT_W, 240, 440));
  const [rightWidth, setRightWidth] = useState(() => loadSavedWidth(RIGHT_WIDTH_KEY, DEFAULT_RIGHT_W, 260, 520));
  const [resizingSide, setResizingSide] = useState<'left' | 'right' | null>(null);
  const leftWRef = useRef(leftWidth);
  leftWRef.current = leftWidth;
  const rightWRef = useRef(rightWidth);
  rightWRef.current = rightWidth;

  // Persist embedding config
  useEffect(() => {
    try {
      window.localStorage.setItem(
        EMBED_CONFIG_STORAGE_KEY,
        JSON.stringify({ provider, model, modality, dimensions })
      );
    } catch {
      // ignore
    }
  }, [provider, model, modality, dimensions]);

  // Fetch embedding provider status from server
  useEffect(() => {
    let cancelled = false;
    fetch('/api/ai/embedding-providers')
      .then((r) => (r.ok ? r.json() : null))
      .then((data: { providers?: EmbeddingProviderInfo[] } | null) => {
        if (!cancelled && data?.providers?.length) {
          setProviders(data.providers);
        }
      })
      .catch(() => {
        // Keep fallback metadata
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Load cached project embeddings from IndexedDB
  useEffect(() => {
    let cancelled = false;
    setLoadingCache(true);
    getProjectEmbeddings(project.id)
      .then((rows) => {
        if (!cancelled) {
          setAllProjectEmbeddings(rows);
          setLoadingCache(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setAllProjectEmbeddings([]);
          setLoadingCache(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [project.id]);

  // Observe center map viewport dimensions
  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setViewportSize({ width: rect.width, height: rect.height });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Spacebar temporary pan shortcut
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')
      ) {
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        setSpacePressed(true);
      } else if (e.key === 'Escape') {
        setLassoPoints(null);
        setHighlightedPair(null);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') setSpacePressed(false);
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, []);

  // Resizable sidebar pointer handler
  const handleStartPanelResize = useCallback(
    (side: 'left' | 'right') => (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      const startX = e.clientX;
      const startW = side === 'left' ? leftWRef.current : rightWRef.current;
      setResizingSide(side);
      const prevCursor = document.body.style.cursor;
      const prevSelect = document.body.style.userSelect;
      document.body.style.cursor = 'col-resize';
      document.body.style.userSelect = 'none';

      const onMove = (ev: PointerEvent) => {
        if (side === 'left') {
          const maxW = Math.min(440, Math.max(240, window.innerWidth - rightWRef.current - 320));
          setLeftWidth(Math.max(240, Math.min(maxW, Math.round(startW + (ev.clientX - startX)))));
        } else {
          const maxW = Math.min(520, Math.max(260, window.innerWidth - leftWRef.current - 320));
          setRightWidth(Math.max(260, Math.min(maxW, Math.round(startW + (startX - ev.clientX)))));
        }
      };

      const onUp = () => {
        setResizingSide(null);
        document.body.style.cursor = prevCursor;
        document.body.style.userSelect = prevSelect;
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
        try {
          if (side === 'left') window.localStorage.setItem(LEFT_WIDTH_KEY, String(leftWRef.current));
          else window.localStorage.setItem(RIGHT_WIDTH_KEY, String(rightWRef.current));
        } catch {
          // ignore
        }
      };

      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    },
    []
  );

  const activeProviderInfo = useMemo(
    () => providers.find((p) => p.id === provider) ?? providers[0],
    [providers, provider]
  );

  const availableModels = useMemo(() => {
    const live = liveModelsByProvider[provider];
    const base = live && live.length > 0 ? live : activeProviderInfo.recommendedModels;
    const exists = base.some((m) => m.id === model);
    if (!exists && model.trim()) {
      return [
        ...base,
        {
          id: model.trim(),
          name: `${model.trim()} (Custom)`,
          supportsImage: provider === 'gemini' && /embedding-2/i.test(model),
          supportsText: true,
        },
      ];
    }
    return base;
  }, [liveModelsByProvider, provider, activeProviderInfo, model]);

  const activeModelInfo = useMemo(
    () => availableModels.find((m) => m.id === model) ?? availableModels[0],
    [availableModels, model]
  );

  const modelSupportsImage = activeModelInfo?.supportsImage ?? false;

  // Switching provider selects sensible default model & modality
  const handleSelectProvider = (nextProvider: EmbeddingProviderId) => {
    setProvider(nextProvider);
    setEmbedError(null);
    setSearchScores(null);
    setActiveSearchLabel(null);
    const info = providers.find((p) => p.id === nextProvider);
    const nextList = liveModelsByProvider[nextProvider] ?? info?.recommendedModels ?? [];
    const nextModel = info?.defaultModel ?? nextList[0]?.id ?? '';
    setModel(nextModel);
    const nextDesc = nextList.find((m) => m.id === nextModel);
    if (nextDesc && !nextDesc.supportsImage && modality !== 'text') {
      setModality('text');
    } else if (nextProvider === 'gemini' && nextDesc?.supportsImage) {
      setModality('multimodal');
    }
  };

  const handleSelectModel = (nextModelId: string) => {
    setModel(nextModelId);
    setEmbedError(null);
    setSearchScores(null);
    setActiveSearchLabel(null);
    const found = availableModels.find((m) => m.id === nextModelId);
    if (found && !found.supportsImage && modality !== 'text') {
      setModality('text');
    }
  };

  const handleFetchLiveModels = async () => {
    setFetchingModels(true);
    setEmbedError(null);
    try {
      const res = await fetch('/api/ai/embedding-models', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider }),
      });
      const raw = await res.text();
      const data = JSON.parse(raw) as { models?: EmbeddingModelInfo[]; error?: string };
      if (!res.ok) throw new Error(data.error || `Failed to fetch models (HTTP ${res.status}).`);
      const list = Array.isArray(data.models) ? data.models : [];
      setLiveModelsByProvider((prev) => ({ ...prev, [provider]: list }));
      onNotify(`Loaded ${list.length} live embedding model${list.length === 1 ? '' : 's'} from ${activeProviderInfo.name}.`, 'success');
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to fetch embedding models.';
      setEmbedError(msg);
      onNotify(msg, 'error');
    } finally {
      setFetchingModels(false);
    }
  };

  // Discover distinct cached embedding spaces for quick switching
  const cachedSpaces = useMemo(() => {
    const map = new Map<
      string,
      {
        provider: EmbeddingProviderId;
        model: string;
        modality: EmbeddingModality;
        count: number;
        dimensions: number;
      }
    >();
    const validIds = new Set(images.map((i) => i.id));
    for (const rec of allProjectEmbeddings) {
      if (!validIds.has(rec.imageId)) continue;
      const spaceKey = `${rec.provider}::${rec.model}::${rec.modality}`;
      const existing = map.get(spaceKey);
      if (existing) {
        existing.count += 1;
      } else {
        map.set(spaceKey, {
          provider: rec.provider,
          model: rec.model,
          modality: rec.modality,
          count: 1,
          dimensions: rec.dimensions,
        });
      }
    }
    return Array.from(map.values()).sort((a, b) => b.count - a.count);
  }, [allProjectEmbeddings, images]);

  const imageById = useMemo(() => new Map(images.map((i) => [i.id, i])), [images]);

  // Active embedding records matching current (provider, model, modality)
  const activeRecordsByImageId = useMemo(() => {
    const map = new Map<string, ImageEmbeddingRecord>();
    for (const rec of allProjectEmbeddings) {
      if (
        rec.provider === provider &&
        rec.model === model &&
        rec.modality === modality &&
        imageById.has(rec.imageId)
      ) {
        map.set(rec.imageId, rec);
      }
    }
    return map;
  }, [allProjectEmbeddings, provider, model, modality, imageById]);

  const coverageStats = useMemo(() => {
    let embedded = 0;
    let stale = 0;
    let uncaptioned = 0;
    let dims = 0;
    for (const img of images) {
      if (!img.caption.trim()) uncaptioned += 1;
      const rec = activeRecordsByImageId.get(img.id);
      if (rec) {
        embedded += 1;
        if (!dims) dims = rec.dimensions;
        const currentSig = computeEmbeddingSignature(img, project.classes, modality, dimensions);
        if (rec.inputSignature !== currentSig) stale += 1;
      }
    }
    return { embedded, missing: images.length - embedded, stale, uncaptioned, dims };
  }, [images, activeRecordsByImageId, project.classes, modality, dimensions]);

  // Embedded vector items ready for projection/analytics
  const vectorItems = useMemo(() => {
    const list: Array<{ id: string; vector: number[] }> = [];
    for (const img of images) {
      const rec = activeRecordsByImageId.get(img.id);
      if (rec && rec.vector.length > 0) {
        list.push({ id: img.id, vector: rec.vector });
      }
    }
    return list;
  }, [images, activeRecordsByImageId]);

  // 2D Projection (UMAP or PCA)
  const projectionResult = useMemo(() => {
    if (vectorItems.length === 0) return { coords: {} as Record<string, Point2D> };
    if (projection === 'pca') {
      return computePCA2D(vectorItems);
    }
    return computeUMAP2D(vectorItems, {
      nNeighbors: Math.max(2, Math.min(vectorItems.length - 1, umapNeighbors)),
      minDist: umapMinDist,
    });
  }, [vectorItems, projection, umapNeighbors, umapMinDist]);

  // K-Means auto-clustering
  const kmeansResult = useMemo(
    () => computeKMeans(vectorItems, Math.min(clusterK, Math.max(1, vectorItems.length))),
    [vectorItems, clusterK]
  );

  // Near-duplicate pairs & outlier ranking
  const duplicatePairs = useMemo(
    () => findNearDuplicates(vectorItems, dupThreshold, 120),
    [vectorItems, dupThreshold]
  );
  const outlierScores = useMemo(() => computeOutlierScores(vectorItems, 5), [vectorItems]);

  // Nearest neighbors for currently focused image
  const focusedNeighbors = useMemo(() => {
    if (!focusedId) return [];
    return computeNearestNeighbors(focusedId, vectorItems, 6);
  }, [focusedId, vectorItems]);

  // Group/Color mapping for each image
  const colorModel = useMemo(() => {
    const labelByImageId = new Map<string, string>();
    const colorByGroup = new Map<string, string>();
    const countByGroup = new Map<string, number>();

    const classById = new Map(project.classes.map((c) => [c.id, c]));
    const splitColors: Record<SplitType, string> = {
      train: '#38BDF8',
      val: '#22C55E',
      test: '#F59E0B',
    };
    const statusColors: Record<string, string> = {
      verified: '#22C55E',
      labeled: '#38BDF8',
      in_progress: '#F59E0B',
      unlabeled: '#64748B',
    };

    const assignGroup = (imgId: string, groupName: string, explicitColor?: string) => {
      labelByImageId.set(imgId, groupName);
      countByGroup.set(groupName, (countByGroup.get(groupName) ?? 0) + 1);
      if (!colorByGroup.has(groupName)) {
        colorByGroup.set(
          groupName,
          explicitColor || CATEGORY_PALETTE[colorByGroup.size % CATEGORY_PALETTE.length]
        );
      }
    };

    for (const item of vectorItems) {
      const img = imageById.get(item.id);
      if (!img) continue;
      if (colorBy === 'cluster') {
        const cIdx = kmeansResult.assignments[img.id] ?? 0;
        assignGroup(
          img.id,
          `Cluster ${cIdx + 1}`,
          CATEGORY_PALETTE[cIdx % CATEGORY_PALETTE.length]
        );
      } else if (colorBy === 'class') {
        const directCls = img.imageClassId ? classById.get(img.imageClassId) : null;
        const firstAnnCls = !directCls && img.annotations[0]
          ? classById.get(img.annotations[0].classId)
          : null;
        const resolved = directCls ?? firstAnnCls;
        assignGroup(
          img.id,
          resolved ? resolved.name : 'Unassigned',
          resolved ? resolved.color : '#64748B'
        );
      } else if (colorBy === 'folder') {
        const folder = img.folder && img.folder !== 'unassigned' ? img.folder : 'unassigned';
        assignGroup(img.id, folder, folder === 'unassigned' ? '#64748B' : undefined);
      } else if (colorBy === 'split') {
        assignGroup(img.id, img.split.toUpperCase(), splitColors[img.split]);
      } else {
        const statusLabel =
          img.status === 'in_progress'
            ? 'In Progress'
            : img.status.charAt(0).toUpperCase() + img.status.slice(1);
        assignGroup(img.id, statusLabel, statusColors[img.status] ?? '#64748B');
      }
    }

    const legend = Array.from(countByGroup.entries())
      .map(([label, count]) => ({
        label,
        count,
        color: colorByGroup.get(label) ?? '#38BDF8',
      }))
      .sort((a, b) => b.count - a.count);

    return { labelByImageId, colorByGroup, legend };
  }, [vectorItems, imageById, colorBy, kmeansResult, project.classes]);

  // Clear isolated group if colorBy changes
  useEffect(() => {
    setIsolatedGroup(null);
  }, [colorBy, provider, model, modality]);

  // Coordinate transform helpers: normalized [-1..1] -> screen pixel inside viewport
  const baseScale = useMemo(
    () => Math.max(120, Math.min(viewportSize.width, viewportSize.height) * 0.4),
    [viewportSize]
  );

  const worldToScreen = useCallback(
    (pt: Point2D): Point2D => ({
      x: viewportSize.width / 2 + pt.x * baseScale * zoom + pan.x,
      y: viewportSize.height / 2 + pt.y * baseScale * zoom + pan.y,
    }),
    [viewportSize, baseScale, zoom, pan]
  );

  const handleFitView = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const focusImagesOnMap = useCallback(
    (ids: string[]) => {
      const pts = ids
        .map((id) => projectionResult.coords[id])
        .filter((p): p is Point2D => Boolean(p));
      if (pts.length === 0) return;
      const avgX = pts.reduce((a, p) => a + p.x, 0) / pts.length;
      const avgY = pts.reduce((a, p) => a + p.y, 0) / pts.length;
      const targetZoom = pts.length === 1 ? Math.max(zoom, 1.8) : Math.max(zoom, 1.35);
      setZoom(targetZoom);
      setPan({
        x: -avgX * baseScale * targetZoom,
        y: -avgY * baseScale * targetZoom,
      });
    },
    [projectionResult.coords, baseScale, zoom]
  );

  // Generate or update embeddings
  const handleGenerateEmbeddings = async (recomputeAll: boolean) => {
    if (images.length === 0 || generating) return;
    if (!model.trim()) {
      setEmbedError('Select or enter an embedding model identifier.');
      return;
    }

    const targets = recomputeAll
      ? images
      : images.filter((img) => {
          const rec = activeRecordsByImageId.get(img.id);
          if (!rec) return true;
          const sig = computeEmbeddingSignature(img, project.classes, modality, dimensions);
          return rec.inputSignature !== sig;
        });

    if (targets.length === 0) {
      onNotify('All images already have up-to-date embeddings for this model & modality.', 'info');
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setGenerating(true);
    setEmbedError(null);
    setProgress({ done: 0, total: targets.length });

    const batchSize = modality === 'text' ? 16 : 6;
    let doneCount = 0;
    const createdRecords: ImageEmbeddingRecord[] = [];

    try {
      for (let i = 0; i < targets.length; i += batchSize) {
        if (controller.signal.aborted) break;
        const slice = targets.slice(i, i + batchSize);

        const payloadItems: Array<{
          id: string;
          text?: string;
          imageBase64?: string;
          mimeType?: string;
        }> = [];

        for (const img of slice) {
          if (controller.signal.aborted) break;
          const text = buildEmbeddingTextForImage(img, project.classes);
          let imageBase64: string | undefined;
          let mimeType: string | undefined;
          if (modality === 'image' || modality === 'multimodal') {
            const src = imageUrls[img.id] || img.seedUrl;
            if (src) {
              const encoded = await prepareImageForAI(src, 512);
              imageBase64 = encoded.imageBase64;
              mimeType = encoded.mimeType;
            }
          }
          payloadItems.push({
            id: img.id,
            ...(modality !== 'image' ? { text } : {}),
            ...(imageBase64 ? { imageBase64, mimeType } : {}),
          });
        }

        if (controller.signal.aborted) break;

        const res = await fetch('/api/ai/embed', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            provider,
            model: model.trim(),
            modality,
            ...(dimensions ? { dimensions } : {}),
            items: payloadItems,
          }),
          signal: controller.signal,
        });

        const raw = await res.text();
        const data = JSON.parse(raw) as {
          embeddings?: Array<{ id: string; vector: number[] }>;
          dimensions?: number;
          error?: string;
        };

        if (!res.ok) {
          throw new Error(data.error || `Embedding request failed (HTTP ${res.status}).`);
        }

        const now = Date.now();
        const batchRecords: ImageEmbeddingRecord[] = [];
        for (const item of data.embeddings ?? []) {
          const img = imageById.get(item.id);
          if (!img || !Array.isArray(item.vector) || item.vector.length === 0) continue;
          batchRecords.push({
            key: buildEmbeddingKey(project.id, provider, model.trim(), modality, img.id),
            projectId: project.id,
            imageId: img.id,
            provider,
            model: model.trim(),
            modality,
            dimensions: item.vector.length,
            vector: item.vector,
            inputSignature: computeEmbeddingSignature(img, project.classes, modality, dimensions),
            createdAt: now,
          });
        }

        if (batchRecords.length > 0) {
          await saveEmbeddingRecordsBulk(batchRecords);
          createdRecords.push(...batchRecords);
          setAllProjectEmbeddings((prev) => {
            const byKey = new Map(prev.map((r) => [r.key, r]));
            for (const rec of batchRecords) byKey.set(rec.key, rec);
            return Array.from(byKey.values());
          });
        }

        doneCount += slice.length;
        setProgress({ done: doneCount, total: targets.length });
      }

      if (createdRecords.length > 0) {
        onNotify(
          `Embedded ${createdRecords.length} image${createdRecords.length === 1 ? '' : 's'} (${createdRecords[0].dimensions}d) with ${model.trim()}.`,
          'success'
        );
        handleFitView();
      }
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const msg = err instanceof Error ? err.message : 'Embedding generation failed.';
        setEmbedError(msg);
        onNotify(msg, 'error');
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setGenerating(false);
        setProgress(null);
      }
    }
  };

  const handleStopGenerating = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setGenerating(false);
    setProgress(null);
  };

  const handleClearActiveSpace = async () => {
    const keys = Array.from(activeRecordsByImageId.values()).map((r) => r.key);
    if (keys.length === 0) return;
    await deleteEmbeddingKeys(keys);
    const keySet = new Set(keys);
    setAllProjectEmbeddings((prev) => prev.filter((r) => !keySet.has(r.key)));
    setFocusedId(null);
    setSearchScores(null);
    setActiveSearchLabel(null);
    onNotify(`Cleared ${keys.length} cached embedding${keys.length === 1 ? '' : 's'} for this model.`, 'info');
  };

  // Semantic Search: embed query text using same provider/model & rank by cosine similarity
  const handleSemanticSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = searchQuery.trim();
    if (!q || vectorItems.length === 0 || searching) return;

    setSearching(true);
    setEmbedError(null);
    try {
      const dimsToMatch = coverageStats.dims || dimensions;
      const res = await fetch('/api/ai/embed', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          provider,
          model: model.trim(),
          modality: 'text',
          ...(dimsToMatch ? { dimensions: dimsToMatch } : {}),
          items: [{ id: '__query__', text: q }],
        }),
      });
      const raw = await res.text();
      const data = JSON.parse(raw) as {
        embeddings?: Array<{ id: string; vector: number[] }>;
        error?: string;
      };
      if (!res.ok) throw new Error(data.error || `Search embedding failed (HTTP ${res.status}).`);
      const qVec = data.embeddings?.[0]?.vector;
      if (!qVec || qVec.length === 0) throw new Error('Empty query vector returned.');

      const scoreMap = new Map<string, number>();
      let topId: string | null = null;
      let topScore = -Infinity;
      for (const item of vectorItems) {
        const sim = cosineSimilarity(qVec, item.vector);
        scoreMap.set(item.id, sim);
        if (sim > topScore) {
          topScore = sim;
          topId = item.id;
        }
      }
      setSearchScores(scoreMap);
      setActiveSearchLabel(q);
      setInspectorTab('inspect');
      if (topId) {
        setFocusedId(topId);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Semantic search failed.';
      setEmbedError(msg);
      onNotify(msg, 'error');
    } finally {
      setSearching(false);
    }
  };

  const rankedSearchMatches = useMemo(() => {
    if (!searchScores) return [];
    return Array.from(searchScores.entries())
      .map(([imageId, similarity]) => ({ imageId, similarity }))
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, 12);
  }, [searchScores]);

  // Viewport wheel zoom & pointer pan/lasso
  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (vectorItems.length === 0) return;
    e.preventDefault();
    const rect = viewportRef.current?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const nextZoom = clamp(zoom * factor, 0.35, 10);
    const ratio = nextZoom / zoom;
    const cx = viewportSize.width / 2;
    const cy = viewportSize.height / 2;
    setPan({
      x: mx - cx - (mx - cx - pan.x) * ratio,
      y: my - cy - (my - cy - pan.y) * ratio,
    });
    setZoom(nextZoom);
  };

  const handleViewportPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || vectorItems.length === 0) return;
    const rect = viewportRef.current?.getBoundingClientRect();
    if (!rect) return;
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    if (cursorMode === 'lasso' && !spacePressed) {
      e.currentTarget.setPointerCapture(e.pointerId);
      setLassoPoints([{ x, y }]);
      return;
    }

    e.currentTarget.setPointerCapture(e.pointerId);
    setIsPanning(true);
    panStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
  };

  const handleViewportPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = viewportRef.current?.getBoundingClientRect();
    if (!rect) return;
    if (lassoPoints) {
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      setLassoPoints((prev) => {
        if (!prev) return prev;
        const last = prev[prev.length - 1];
        if (last && Math.hypot(last.x - x, last.y - y) < 4) return prev;
        return [...prev, { x, y }];
      });
      return;
    }

    if (isPanning && panStartRef.current) {
      setPan({
        x: panStartRef.current.panX + (e.clientX - panStartRef.current.x),
        y: panStartRef.current.panY + (e.clientY - panStartRef.current.y),
      });
    }
  };

  const handleViewportPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }

    if (lassoPoints) {
      if (lassoPoints.length >= 3) {
        const hitIds: string[] = [];
        for (const item of vectorItems) {
          const pt = projectionResult.coords[item.id];
          if (!pt) continue;
          const scr = worldToScreen(pt);
          if (isPointInPolygon(scr.x, scr.y, lassoPoints)) {
            hitIds.push(item.id);
          }
        }
        onChangeSelectedIds(hitIds);
        if (hitIds.length > 0) {
          setFocusedId(hitIds[0]);
          onNotify(`Selected ${hitIds.length} image${hitIds.length === 1 ? '' : 's'} via lasso.`, 'info');
        }
      }
      setLassoPoints(null);
      return;
    }

    setIsPanning(false);
    panStartRef.current = null;
  };

  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const selectedEmbeddedIds = useMemo(
    () => selectedIds.filter((id) => activeRecordsByImageId.has(id)),
    [selectedIds, activeRecordsByImageId]
  );

  // Bulk Curation Actions on Lasso Selection
  const handleBulkAssignFolder = () => {
    const clean = bulkFolder.trim();
    if (!clean || selectedEmbeddedIds.length === 0) return;
    void onUpdateImagesBulk(
      selectedEmbeddedIds.map((imageId) => ({ imageId, patch: { folder: clean } })),
      `Moved ${selectedEmbeddedIds.length} image${selectedEmbeddedIds.length === 1 ? '' : 's'} to folder "${clean}".`
    );
    setBulkFolder('');
  };

  const handleBulkAddTags = () => {
    const incoming = bulkTagInput
      .split(',')
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean);
    if (incoming.length === 0 || selectedEmbeddedIds.length === 0) return;
    const patches = selectedEmbeddedIds
      .map((imageId) => {
        const img = imageById.get(imageId);
        if (!img) return null;
        return {
          imageId,
          patch: { tags: Array.from(new Set([...img.tags, ...incoming])) },
        };
      })
      .filter((p): p is { imageId: string; patch: { tags: string[] } } => p !== null);
    void onUpdateImagesBulk(
      patches,
      `Added ${incoming.length} tag${incoming.length === 1 ? '' : 's'} to ${patches.length} image${patches.length === 1 ? '' : 's'}.`
    );
    setBulkTagInput('');
  };

  const handleBulkAssignClass = (clsId: string) => {
    setBulkClassId(clsId);
    if (!clsId || selectedEmbeddedIds.length === 0) return;
    const cls = project.classes.find((c) => c.id === clsId);
    void onUpdateImagesBulk(
      selectedEmbeddedIds.map((imageId) => ({ imageId, patch: { imageClassId: clsId } })),
      `Assigned class "${cls?.name ?? clsId}" to ${selectedEmbeddedIds.length} image${selectedEmbeddedIds.length === 1 ? '' : 's'}.`
    );
  };

  // Vector Exports (.npy, NumPy Bundle .zip, JSON, CSV)
  const buildCurrentExportRows = () =>
    buildExportRows(
      images,
      project.classes,
      activeRecordsByImageId,
      projectionResult.coords,
      kmeansResult.assignments
    );

  const handleExportNpy = () => {
    const rows = buildCurrentExportRows();
    if (rows.length === 0) return;
    exportEmbeddingsNpy(project, rows);
    onNotify(`Exported embeddings.npy (${rows.length} × ${rows[0].vector.length}, float32).`, 'success');
  };

  const handleExportNumpyBundle = async () => {
    const rows = buildCurrentExportRows();
    if (rows.length === 0 || exportingBundle) return;
    setExportingBundle(true);
    try {
      await exportEmbeddingsNumpyBundleZip(
        project,
        {
          provider,
          model,
          modality,
          projection,
          dimensions: rows[0].vector.length,
        },
        rows
      );
      onNotify(
        `Exported NumPy Bundle ZIP (embeddings.npy + coords_2d.npy + metadata.json for ${rows.length} images).`,
        'success'
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : 'NumPy bundle export failed.', 'error');
    } finally {
      setExportingBundle(false);
    }
  };

  const handleExportJson = () => {
    const rows = buildCurrentExportRows();
    if (rows.length === 0) return;
    exportEmbeddingsJson(
      project,
      {
        provider,
        model,
        modality,
        projection,
        dimensions: rows[0].vector.length,
      },
      rows
    );
    onNotify(`Exported ${rows.length} embeddings as JSON.`, 'success');
  };

  const handleExportCsv = () => {
    const rows = buildCurrentExportRows();
    if (rows.length === 0) return;
    exportEmbeddingsCsv(project, rows);
    onNotify(`Exported ${rows.length} embeddings as CSV.`, 'success');
  };

  const hoveredImage = hoveredId ? imageById.get(hoveredId) ?? null : null;
  const focusedImage = focusedId ? imageById.get(focusedId) ?? null : null;

  const projectFolders = useMemo(() => {
    const set = new Set<string>(project.folders ?? []);
    for (const img of images) {
      if (img.folder && img.folder !== 'unassigned') set.add(img.folder);
    }
    return Array.from(set).sort();
  }, [project.folders, images]);

  const maxSearchScore = useMemo(() => {
    if (!searchScores || searchScores.size === 0) return 1;
    let m = -Infinity;
    for (const v of searchScores.values()) if (v > m) m = v;
    return m;
  }, [searchScores]);

  return (
    <div className="flex-1 flex min-h-0 overflow-hidden bg-[#0B0D10]">
      {/* LEFT CONTROL RAIL (Resizable) */}
      <aside
        style={{ width: leftWidth }}
        className="relative shrink-0 bg-[#12151B] border-r border-[#232834] flex flex-col min-h-0"
      >
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize Embeddings configuration panel"
          title="Drag to resize · Double-click to reset"
          onPointerDown={handleStartPanelResize('left')}
          onDoubleClick={() => {
            setLeftWidth(DEFAULT_LEFT_W);
            try {
              window.localStorage.setItem(LEFT_WIDTH_KEY, String(DEFAULT_LEFT_W));
            } catch {
              // ignore
            }
          }}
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

        <div className="flex-1 min-h-0 overflow-y-auto p-3.5 space-y-4 pb-12">
          {/* Header */}
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-[#E8ECF2]">Embeddings Studio</h2>
              <p className="text-[11px] text-[#8B95A5] font-mono tabular-nums mt-0.5">
                {coverageStats.embedded}/{images.length} embedded
                {coverageStats.dims > 0 ? ` · ${coverageStats.dims}d` : ''}
                {coverageStats.stale > 0 ? ` · ${coverageStats.stale} stale` : ''}
              </p>
            </div>
            {coverageStats.embedded > 0 && (
              <button
                type="button"
                onClick={() => void handleClearActiveSpace()}
                title="Clear cached vectors for active model"
                className="p-1.5 rounded text-[#8B95A5] hover:text-[#EF4444] hover:bg-[#181C24] transition-colors"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          {/* Provider Selection */}
          <div className="space-y-2 pt-3 border-t border-[#232834]">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-[#8B95A5]">Embedding Provider</span>
              <span
                className={`font-mono ${
                  activeProviderInfo.configured ? 'text-[#22C55E]' : 'text-[#F59E0B]'
                }`}
              >
                {activeProviderInfo.configured ? 'Ready' : 'Key missing'}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-1 p-0.5 rounded bg-[#0B0D10] border border-[#232834] text-[11px]">
              {(['gemini', 'nanogpt', 'openrouter'] as EmbeddingProviderId[]).map((pid) => {
                const info = providers.find((p) => p.id === pid);
                return (
                  <button
                    key={pid}
                    type="button"
                    onClick={() => handleSelectProvider(pid)}
                    className={`py-1.5 px-1 rounded font-medium transition-colors whitespace-nowrap ${
                      provider === pid
                        ? 'bg-[#181C24] text-[#38BDF8]'
                        : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                    }`}
                  >
                    {pid === 'gemini' ? 'Gemini' : pid === 'nanogpt' ? 'NanoGPT' : 'OpenRouter'}
                    {info && !info.configured ? ' *' : ''}
                  </button>
                );
              })}
            </div>

            {!activeProviderInfo.configured && (
              <p className="text-[11px] text-[#F59E0B] leading-relaxed">
                Configure{' '}
                <span className="font-mono">{activeProviderInfo.requiredEnvVars.join(', ')}</span>{' '}
                in Settings &gt; Secrets to call {activeProviderInfo.name}.
              </p>
            )}

            {/* Model Selector + Fetch Live */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <label className="text-[11px] font-medium text-[#8B95A5]">Model</label>
                <button
                  type="button"
                  onClick={() => void handleFetchLiveModels()}
                  disabled={fetchingModels}
                  className="inline-flex items-center gap-1 text-[11px] text-[#38BDF8] hover:underline disabled:opacity-40 whitespace-nowrap"
                >
                  {fetchingModels ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <RefreshCw className="w-3 h-3" />
                  )}
                  <span>Fetch Live Models</span>
                </button>
              </div>

              <select
                value={model}
                onChange={(e) => handleSelectModel(e.target.value)}
                aria-label="Embedding model"
                className="w-full px-2.5 py-1.5 rounded bg-[#0B0D10] border border-[#232834] focus:border-[#38BDF8] text-xs text-[#E8ECF2] outline-none"
              >
                {availableModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} {m.supportsImage ? '(Image + Text)' : '(Text)'}
                  </option>
                ))}
              </select>

              <input
                type="text"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder="Or enter exact model slug..."
                aria-label="Custom embedding model slug"
                className="w-full px-2.5 py-1 rounded bg-[#0B0D10] border border-[#232834] focus:border-[#38BDF8] text-[11px] font-mono text-[#CBD5E1] placeholder:text-[#5B6577] outline-none"
              />

              <div className="text-[11px] text-[#8B95A5] flex items-center justify-between gap-2">
                <span>{modelSupportsImage ? 'Supports Image + Text' : 'Text embeddings only'}</span>
                <select
                  value={dimensions ?? ''}
                  onChange={(e) =>
                    setDimensions(e.target.value ? Number(e.target.value) : undefined)
                  }
                  aria-label="Output vector dimensions"
                  className="bg-[#0B0D10] border border-[#232834] rounded px-1.5 py-0.5 text-[11px] font-mono text-[#CBD5E1] outline-none"
                >
                  <option value="">Dims: Auto</option>
                  <option value="256">256d</option>
                  <option value="512">512d</option>
                  <option value="768">768d</option>
                  <option value="1536">1536d</option>
                </select>
              </div>
            </div>

            {/* Modality Switcher */}
            <div className="space-y-1.5 pt-1">
              <label className="text-[11px] font-medium text-[#8B95A5]">Input Modality</label>
              <div className="grid grid-cols-3 gap-1 p-0.5 rounded bg-[#0B0D10] border border-[#232834] text-[11px]">
                {(
                  [
                    { id: 'multimodal', label: 'Multimodal' },
                    { id: 'image', label: 'Image' },
                    { id: 'text', label: 'Text' },
                  ] as Array<{ id: EmbeddingModality; label: string }>
                ).map((item) => {
                  const disabledByModel = !modelSupportsImage && item.id !== 'text';
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setModality(item.id)}
                      title={
                        disabledByModel
                          ? 'This model is listed as text-only; image payloads may be rejected unless it supports vision embeddings.'
                          : undefined
                      }
                      className={`py-1 rounded font-medium transition-colors whitespace-nowrap ${
                        modality === item.id
                          ? 'bg-[#181C24] text-[#E8ECF2]'
                          : disabledByModel
                            ? 'text-[#5B6577] hover:text-[#8B95A5]'
                            : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                      }`}
                    >
                      {item.label}
                    </button>
                  );
                })}
              </div>

              {!modelSupportsImage && modality !== 'text' && (
                <div className="text-[11px] text-[#F59E0B] leading-relaxed">
                  Selected model is text-only.{' '}
                  <button
                    type="button"
                    onClick={() => setModality('text')}
                    className="underline text-[#38BDF8] hover:text-white"
                  >
                    Switch to Text
                  </button>{' '}
                  or use{' '}
                  <button
                    type="button"
                    onClick={() => handleSelectProvider('gemini')}
                    className="underline text-[#38BDF8] hover:text-white"
                  >
                    Gemini Embedding 2
                  </button>
                  .
                </div>
              )}

              {modality === 'text' && coverageStats.uncaptioned > 0 && (
                <div className="text-[11px] text-[#8B95A5] leading-relaxed">
                  {coverageStats.uncaptioned} image{coverageStats.uncaptioned === 1 ? '' : 's'} have
                  no caption (will embed tags, labels, or filename).{' '}
                  <button
                    type="button"
                    onClick={onGoToCaptionStudio}
                    className="text-[#38BDF8] hover:underline"
                  >
                    Open Caption Studio
                  </button>
                </div>
              )}
            </div>

            {/* Generate / Cancel Action */}
            <div className="pt-1 space-y-2">
              {generating ? (
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-[11px] font-mono text-[#CBD5E1] tabular-nums">
                    <span className="flex items-center gap-1.5">
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-[#38BDF8]" />
                      <span>Embedding...</span>
                    </span>
                    <span>
                      {progress?.done ?? 0}/{progress?.total ?? 0}
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-[#0B0D10] overflow-hidden">
                    <div
                      className="h-full bg-[#38BDF8] transition-all"
                      style={{
                        width: `${((progress?.done ?? 0) / Math.max(1, progress?.total ?? 1)) * 100}%`,
                      }}
                    />
                  </div>
                  <button
                    type="button"
                    onClick={handleStopGenerating}
                    className="w-full py-1.5 px-3 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#EF4444]/40 text-xs font-medium text-[#FCA5A5] flex items-center justify-center gap-1.5"
                  >
                    <Square className="w-3 h-3 fill-current" />
                    <span>Stop</span>
                  </button>
                </div>
              ) : (
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={images.length === 0}
                    onClick={() => void handleGenerateEmbeddings(false)}
                    className="flex-1 py-2 px-3 rounded-md bg-[#38BDF8] hover:bg-[#56C8FA] disabled:opacity-40 text-[#07090C] text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors whitespace-nowrap"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>
                      {coverageStats.embedded === 0
                        ? `Generate (${images.length})`
                        : coverageStats.missing + coverageStats.stale > 0
                          ? `Update (${coverageStats.missing + coverageStats.stale})`
                          : 'Up to Date'}
                    </span>
                  </button>
                  {coverageStats.embedded > 0 && (
                    <button
                      type="button"
                      onClick={() => void handleGenerateEmbeddings(true)}
                      title="Recompute embeddings for all images"
                      className="py-2 px-2.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs text-[#CBD5E1] hover:text-white transition-colors"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              )}

              {embedError && (
                <div className="p-2.5 rounded bg-[#EF4444]/10 border border-[#EF4444]/30 text-[11px] text-[#FCA5A5] leading-relaxed flex items-start gap-2">
                  <AlertTriangle className="w-3.5 h-3.5 text-[#EF4444] shrink-0 mt-0.5" />
                  <span className="flex-1">{embedError}</span>
                  <button
                    type="button"
                    onClick={() => setEmbedError(null)}
                    className="text-[#FCA5A5] hover:text-white"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              )}
            </div>

            {/* Cached Embedding Spaces Quick Switcher */}
            {cachedSpaces.length > 1 && (
              <div className="pt-2 space-y-1">
                <span className="text-[11px] font-medium text-[#8B95A5]">Cached Spaces</span>
                <div className="space-y-1">
                  {cachedSpaces.map((sp) => {
                    const isCurrent =
                      sp.provider === provider && sp.model === model && sp.modality === modality;
                    return (
                      <button
                        key={`${sp.provider}:${sp.model}:${sp.modality}`}
                        type="button"
                        onClick={() => {
                          setProvider(sp.provider);
                          setModel(sp.model);
                          setModality(sp.modality);
                          setSearchScores(null);
                          setActiveSearchLabel(null);
                        }}
                        className={`w-full text-left px-2 py-1.5 rounded text-[11px] border transition-colors ${
                          isCurrent
                            ? 'bg-[#181C24] border-[#38BDF8]/60 text-[#E8ECF2]'
                            : 'bg-[#0B0D10] border-[#232834] text-[#8B95A5] hover:text-[#E8ECF2]'
                        }`}
                      >
                        <div className="font-mono truncate">{sp.model}</div>
                        <div className="text-[10px] text-[#8B95A5] tabular-nums">
                          {sp.provider} · {sp.modality} · {sp.count} imgs · {sp.dimensions}d
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* 2D Projection Controls */}
          <div className="space-y-2.5 pt-3 border-t border-[#232834]">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-[#8B95A5]">2D Projection</span>
              {projection === 'pca' && projectionResult.explainedVariance && (
                <span className="font-mono text-[#CBD5E1] tabular-nums">
                  PC1 {projectionResult.explainedVariance[0]}% · PC2{' '}
                  {projectionResult.explainedVariance[1]}%
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-1 p-0.5 rounded bg-[#0B0D10] border border-[#232834] text-[11px]">
              <button
                type="button"
                onClick={() => setProjection('umap')}
                className={`py-1 rounded font-medium transition-colors ${
                  projection === 'umap'
                    ? 'bg-[#181C24] text-[#38BDF8]'
                    : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                }`}
              >
                UMAP
              </button>
              <button
                type="button"
                onClick={() => setProjection('pca')}
                className={`py-1 rounded font-medium transition-colors ${
                  projection === 'pca'
                    ? 'bg-[#181C24] text-[#38BDF8]'
                    : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                }`}
              >
                PCA
              </button>
            </div>

            {projection === 'umap' && (
              <div className="space-y-2 text-[11px]">
                <div>
                  <div className="flex justify-between text-[#8B95A5] mb-1 tabular-nums">
                    <span>Neighbors</span>
                    <span className="font-mono text-[#CBD5E1]">{umapNeighbors}</span>
                  </div>
                  <input
                    type="range"
                    min={2}
                    max={Math.max(3, Math.min(25, Math.max(3, vectorItems.length - 1)))}
                    value={Math.min(umapNeighbors, Math.max(3, vectorItems.length - 1))}
                    onChange={(e) => setUmapNeighbors(Number(e.target.value))}
                    className="w-full accent-[#38BDF8]"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-[#8B95A5] mb-1 tabular-nums">
                    <span>Min Distance</span>
                    <span className="font-mono text-[#CBD5E1]">{umapMinDist.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={0.8}
                    step={0.05}
                    value={umapMinDist}
                    onChange={(e) => setUmapMinDist(Number(e.target.value))}
                    className="w-full accent-[#38BDF8]"
                  />
                </div>
              </div>
            )}
          </div>

          {/* Color By & Interactive Legend */}
          <div className="space-y-2.5 pt-3 border-t border-[#232834]">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-[#8B95A5]">Color By</span>
              {isolatedGroup && (
                <button
                  type="button"
                  onClick={() => setIsolatedGroup(null)}
                  className="text-[#38BDF8] hover:underline"
                >
                  Show all
                </button>
              )}
            </div>

            <div className="grid grid-cols-3 gap-1 p-0.5 rounded bg-[#0B0D10] border border-[#232834] text-[11px]">
              {(
                [
                  { id: 'cluster', label: 'Clusters' },
                  { id: 'class', label: 'Class' },
                  { id: 'folder', label: 'Folder' },
                  { id: 'split', label: 'Split' },
                  { id: 'status', label: 'Status' },
                ] as Array<{ id: ColorByMode; label: string }>
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setColorBy(m.id)}
                  className={`py-1 rounded font-medium transition-colors whitespace-nowrap ${
                    colorBy === m.id
                      ? 'bg-[#181C24] text-[#38BDF8]'
                      : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {colorBy === 'cluster' && (
              <div className="text-[11px]">
                <div className="flex justify-between text-[#8B95A5] mb-1 tabular-nums">
                  <span>K-Means Clusters</span>
                  <span className="font-mono text-[#CBD5E1]">{clusterK}</span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={12}
                  value={clusterK}
                  onChange={(e) => setClusterK(Number(e.target.value))}
                  className="w-full accent-[#38BDF8]"
                />
              </div>
            )}

            {colorModel.legend.length > 0 && (
              <div className="space-y-1 max-h-40 overflow-y-auto pr-0.5">
                {colorModel.legend.map((entry) => {
                  const isIso = isolatedGroup === entry.label;
                  const dimmed = isolatedGroup !== null && !isIso;
                  return (
                    <button
                      key={entry.label}
                      type="button"
                      onClick={() => setIsolatedGroup(isIso ? null : entry.label)}
                      className={`w-full flex items-center justify-between gap-2 px-2 py-1 rounded text-xs transition-colors ${
                        isIso
                          ? 'bg-[#181C24] text-white'
                          : dimmed
                            ? 'text-[#5B6577] hover:bg-[#181C24]/50'
                            : 'text-[#CBD5E1] hover:bg-[#181C24]/70'
                      }`}
                    >
                      <span className="flex items-center gap-2 min-w-0">
                        <span
                          className="w-2.5 h-2.5 rounded-xs shrink-0"
                          style={{ backgroundColor: entry.color }}
                        />
                        <span className="truncate">{entry.label}</span>
                      </span>
                      <span className="font-mono text-[11px] text-[#8B95A5] tabular-nums shrink-0">
                        {entry.count}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Export Vectors (.npy, NumPy Bundle ZIP, JSON, CSV) */}
          <div className="space-y-2 pt-3 border-t border-[#232834]">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-[#8B95A5]">Export Vectors</span>
              <span className="font-mono text-[#64748B]">float32</span>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={vectorItems.length === 0}
                onClick={handleExportNpy}
                title="NumPy binary matrix (N x D float32) for np.load('embeddings.npy')"
                className="flex items-center justify-center gap-1.5 py-1.5 px-2 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 border border-[#232834] text-[11px] font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
              >
                <Download className="w-3 h-3 text-[#38BDF8]" />
                <span>embeddings.npy</span>
              </button>
              <button
                type="button"
                disabled={vectorItems.length === 0 || exportingBundle}
                onClick={() => void handleExportNumpyBundle()}
                title="ZIP with embeddings.npy, coords_2d.npy, and row-aligned metadata.json"
                className="flex items-center justify-center gap-1.5 py-1.5 px-2 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 border border-[#232834] text-[11px] font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
              >
                {exportingBundle ? (
                  <Loader2 className="w-3 h-3 animate-spin text-[#38BDF8]" />
                ) : (
                  <Archive className="w-3 h-3 text-[#38BDF8]" />
                )}
                <span>NumPy .zip</span>
              </button>
              <button
                type="button"
                disabled={vectorItems.length === 0}
                onClick={handleExportJson}
                className="flex items-center justify-center gap-1.5 py-1.5 px-2 rounded bg-[#0B0D10] hover:bg-[#181C24] disabled:opacity-40 border border-[#232834] text-[11px] font-medium text-[#CBD5E1] transition-colors whitespace-nowrap"
              >
                <FileJson className="w-3 h-3 text-[#8B95A5]" />
                <span>JSON</span>
              </button>
              <button
                type="button"
                disabled={vectorItems.length === 0}
                onClick={handleExportCsv}
                className="flex items-center justify-center gap-1.5 py-1.5 px-2 rounded bg-[#0B0D10] hover:bg-[#181C24] disabled:opacity-40 border border-[#232834] text-[11px] font-medium text-[#CBD5E1] transition-colors whitespace-nowrap"
              >
                <FileSpreadsheet className="w-3 h-3 text-[#8B95A5]" />
                <span>CSV</span>
              </button>
            </div>
          </div>
        </div>
      </aside>

      {/* CENTER 2D INTERACTIVE SCATTER VIEWPORT */}
      <main className="flex-1 flex flex-col min-w-0 min-h-0 relative overflow-hidden bg-[#0B0D10]">
        {/* Top Floating Controls Bar */}
        <div className="shrink-0 px-3 py-2 border-b border-[#232834] bg-[#0F1218] flex items-center justify-between gap-3 flex-wrap z-20">
          {/* Semantic Search Form */}
          <form
            onSubmit={(e) => void handleSemanticSearch(e)}
            className="flex items-center gap-1.5 flex-1 min-w-[220px] max-w-md"
          >
            <div className="relative flex-1 min-w-0">
              <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                disabled={vectorItems.length === 0}
                placeholder="Semantic search (e.g. night street, red jacket)..."
                className="w-full h-8 pl-8 pr-7 rounded bg-[#0B0D10] border border-[#232834] focus:border-[#38BDF8] disabled:opacity-40 text-xs text-[#E8ECF2] placeholder:text-[#5B6577] outline-none"
              />
              {(searchQuery || searchScores) && (
                <button
                  type="button"
                  onClick={() => {
                    setSearchQuery('');
                    setSearchScores(null);
                    setActiveSearchLabel(null);
                  }}
                  aria-label="Clear semantic search"
                  className="absolute right-2 top-1/2 -translate-y-1/2 text-[#8B95A5] hover:text-white"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
            <button
              type="submit"
              disabled={!searchQuery.trim() || vectorItems.length === 0 || searching}
              className="h-8 px-3 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 border border-[#232834] text-xs font-medium text-[#E8ECF2] flex items-center gap-1.5 whitespace-nowrap shrink-0"
            >
              {searching ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[#38BDF8]" />
              ) : (
                <span>Search</span>
              )}
            </button>
          </form>

          {/* Cursor Mode, Render Mode & Zoom Controls */}
          <div className="flex items-center gap-2 shrink-0">
            <div className="flex items-center p-0.5 rounded bg-[#0B0D10] border border-[#232834] text-[11px]">
              <button
                type="button"
                onClick={() => setCursorMode('pan')}
                title="Pan & inspect (drag to pan)"
                className={`flex items-center gap-1 px-2 py-1 rounded transition-colors whitespace-nowrap ${
                  cursorMode === 'pan'
                    ? 'bg-[#181C24] text-[#38BDF8] font-medium'
                    : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                }`}
              >
                <Hand className="w-3 h-3" />
                <span>Pan</span>
              </button>
              <button
                type="button"
                onClick={() => setCursorMode('lasso')}
                title="Lasso select cluster (drag polygon around points)"
                className={`flex items-center gap-1 px-2 py-1 rounded transition-colors whitespace-nowrap ${
                  cursorMode === 'lasso'
                    ? 'bg-[#181C24] text-[#38BDF8] font-medium'
                    : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                }`}
              >
                <Lasso className="w-3 h-3" />
                <span>Lasso</span>
              </button>
            </div>

            <div className="flex items-center p-0.5 rounded bg-[#0B0D10] border border-[#232834] text-[11px]">
              <button
                type="button"
                onClick={() => setRenderMode('thumbnails')}
                className={`flex items-center gap-1 px-2 py-1 rounded transition-colors whitespace-nowrap ${
                  renderMode === 'thumbnails'
                    ? 'bg-[#181C24] text-[#E8ECF2] font-medium'
                    : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                }`}
              >
                <ImageIcon className="w-3 h-3" />
                <span>Thumbs</span>
              </button>
              <button
                type="button"
                onClick={() => setRenderMode('dots')}
                className={`flex items-center gap-1 px-2 py-1 rounded transition-colors whitespace-nowrap ${
                  renderMode === 'dots'
                    ? 'bg-[#181C24] text-[#E8ECF2] font-medium'
                    : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                }`}
              >
                <Circle className="w-3 h-3" />
                <span>Dots</span>
              </button>
            </div>

            {renderMode === 'thumbnails' && (
              <input
                type="range"
                min={28}
                max={80}
                value={thumbSize}
                onChange={(e) => setThumbSize(Number(e.target.value))}
                title={`Thumbnail size: ${thumbSize}px`}
                aria-label="Thumbnail size"
                className="w-16 accent-[#38BDF8] hidden xl:block"
              />
            )}

            <div className="flex items-center gap-0.5 bg-[#0B0D10] border border-[#232834] rounded px-1 py-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setZoom((z) => clamp(z / 1.25, 0.35, 10))}
                className="p-1 text-[#8B95A5] hover:text-white"
                title="Zoom out"
              >
                <ZoomOut className="w-3.5 h-3.5" />
              </button>
              <span className="font-mono text-[#CBD5E1] tabular-nums w-10 text-center">
                {Math.round(zoom * 100)}%
              </span>
              <button
                type="button"
                onClick={() => setZoom((z) => clamp(z * 1.25, 0.35, 10))}
                className="p-1 text-[#8B95A5] hover:text-white"
                title="Zoom in"
              >
                <ZoomIn className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={handleFitView}
                className="p-1 text-[#8B95A5] hover:text-white"
                title="Fit view"
              >
                <Maximize2 className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>

        {/* Interactive 2D Embedding Canvas */}
        <div
          ref={viewportRef}
          onWheel={handleWheel}
          onPointerDown={handleViewportPointerDown}
          onPointerMove={handleViewportPointerMove}
          onPointerUp={handleViewportPointerUp}
          className={`flex-1 relative min-h-0 overflow-hidden select-none ${
            cursorMode === 'lasso' && !spacePressed
              ? 'cursor-crosshair'
              : isPanning
                ? 'cursor-grabbing'
                : 'cursor-grab'
          }`}
        >
          {/* Empty / Zero State */}
          {!loadingCache && vectorItems.length === 0 ? (
            <div className="absolute inset-0 flex items-center justify-center p-6">
              <div className="max-w-md w-full rounded-lg bg-[#12151B] border border-[#232834] p-6 text-center space-y-4">
                <div className="w-10 h-10 rounded-lg bg-[#181C24] border border-[#232834] mx-auto flex items-center justify-center">
                  <Sparkles className="w-5 h-5 text-[#38BDF8]" />
                </div>
                <div className="space-y-1.5">
                  <h3 className="text-base font-semibold text-[#E8ECF2]">
                    Create &amp; Visualize Dataset Embeddings
                  </h3>
                  <p className="text-xs text-[#8B95A5] leading-relaxed">
                    Generate vector embeddings for your {images.length} project image
                    {images.length === 1 ? '' : 's'} using{' '}
                    <span className="text-[#CBD5E1] font-medium">{activeProviderInfo.name}</span> (
                    <span className="font-mono text-[#CBD5E1]">{model}</span>) in{' '}
                    <span className="text-[#CBD5E1]">{modality}</span> mode, then explore clusters
                    in 2D UMAP/PCA, find near-duplicates, run semantic search, or export{' '}
                    <span className="font-mono text-[#CBD5E1]">embeddings.npy</span>.
                  </p>
                </div>
                <div className="flex items-center justify-center gap-2 pt-1">
                  <button
                    type="button"
                    disabled={images.length === 0 || generating}
                    onClick={() => void handleGenerateEmbeddings(false)}
                    className="px-4 py-2 rounded-md bg-[#38BDF8] hover:bg-[#56C8FA] disabled:opacity-40 text-[#07090C] text-xs font-semibold transition-colors"
                  >
                    Generate Embeddings ({images.length})
                  </button>
                  {cachedSpaces.length > 0 && (
                    <button
                      type="button"
                      onClick={() => {
                        const first = cachedSpaces[0];
                        setProvider(first.provider);
                        setModel(first.model);
                        setModality(first.modality);
                      }}
                      className="px-3 py-2 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2]"
                    >
                      Open Cached ({cachedSpaces[0].count})
                    </button>
                  )}
                </div>
              </div>
            </div>
          ) : loadingCache ? (
            <div className="absolute inset-0 flex items-center justify-center text-xs text-[#8B95A5] gap-2">
              <Loader2 className="w-4 h-4 animate-spin text-[#38BDF8]" />
              <span>Loading cached embeddings...</span>
            </div>
          ) : (
            <>
              {/* Crisp 1:1 Screen-Space SVG Layer (Grid, Neighbor Links, Highlight Pair, Lasso) */}
              <svg
                width={viewportSize.width}
                height={viewportSize.height}
                className="absolute inset-0 pointer-events-none"
              >
                {/* Origin Crosshair Axes */}
                <line
                  x1={0}
                  y1={viewportSize.height / 2 + pan.y}
                  x2={viewportSize.width}
                  y2={viewportSize.height / 2 + pan.y}
                  stroke="#181C24"
                  strokeWidth={1}
                />
                <line
                  x1={viewportSize.width / 2 + pan.x}
                  y1={0}
                  x2={viewportSize.width / 2 + pan.x}
                  y2={viewportSize.height}
                  stroke="#181C24"
                  strokeWidth={1}
                />

                {/* Nearest-neighbor links for focused node */}
                {focusedId &&
                  projectionResult.coords[focusedId] &&
                  focusedNeighbors.map((nb) => {
                    const p1 = worldToScreen(projectionResult.coords[focusedId]);
                    const p2Pt = projectionResult.coords[nb.imageId];
                    if (!p2Pt) return null;
                    const p2 = worldToScreen(p2Pt);
                    return (
                      <line
                        key={nb.imageId}
                        x1={p1.x}
                        y1={p1.y}
                        x2={p2.x}
                        y2={p2.y}
                        stroke="#38BDF8"
                        strokeOpacity={0.45}
                        strokeWidth={1.25}
                        strokeDasharray="4 3"
                      />
                    );
                  })}

                {/* Highlighted duplicate pair link */}
                {highlightedPair &&
                  projectionResult.coords[highlightedPair[0]] &&
                  projectionResult.coords[highlightedPair[1]] && (() => {
                    const a = worldToScreen(projectionResult.coords[highlightedPair[0]]);
                    const b = worldToScreen(projectionResult.coords[highlightedPair[1]]);
                    return (
                      <line
                        x1={a.x}
                        y1={a.y}
                        x2={b.x}
                        y2={b.y}
                        stroke="#F59E0B"
                        strokeWidth={2}
                      />
                    );
                  })()}

                {/* Live Freehand Lasso Polygon */}
                {lassoPoints && lassoPoints.length >= 2 && (
                  <polygon
                    points={lassoPoints.map((p) => `${p.x},${p.y}`).join(' ')}
                    fill="rgba(56, 189, 248, 0.14)"
                    stroke="#38BDF8"
                    strokeWidth={1.5}
                    strokeDasharray="5 3"
                  />
                )}
              </svg>

              {/* Crisp 1:1 Screen-Space Nodes (Thumbnails or Dots) */}
              {vectorItems.map((item) => {
                const img = imageById.get(item.id);
                const pt = projectionResult.coords[item.id];
                if (!img || !pt) return null;

                const scr = worldToScreen(pt);
                const margin = thumbSize + 24;
                if (
                  scr.x < -margin ||
                  scr.x > viewportSize.width + margin ||
                  scr.y < -margin ||
                  scr.y > viewportSize.height + margin
                ) {
                  return null;
                }

                const groupLabel = colorModel.labelByImageId.get(img.id) ?? 'Other';
                const groupColor = colorModel.colorByGroup.get(groupLabel) ?? '#38BDF8';
                const isSelected = selectedSet.has(img.id);
                const isFocused = focusedId === img.id;
                const isPairTarget =
                  highlightedPair !== null &&
                  (highlightedPair[0] === img.id || highlightedPair[1] === img.id);

                const searchSim = searchScores?.get(img.id);
                const isTopSearchHit =
                  searchSim !== undefined && searchSim >= Math.max(0.25, maxSearchScore - 0.14);

                const dimmedByIsolation = isolatedGroup !== null && groupLabel !== isolatedGroup;
                const dimmedBySearch = searchScores !== null && !isTopSearchHit && !isFocused;
                const opacity = dimmedByIsolation || dimmedBySearch ? 0.22 : 1;

                const src = imageUrls[img.id] || img.seedUrl;
                const zIndex = isFocused || isPairTarget ? 25 : isSelected || isTopSearchHit ? 15 : 5;

                if (renderMode === 'dots') {
                  const dotDiam = isFocused || isPairTarget ? 14 : isSelected ? 12 : 10;
                  return (
                    <button
                      key={img.id}
                      type="button"
                      onPointerDown={(e) => e.stopPropagation()}
                      onMouseEnter={() => setHoveredId(img.id)}
                      onMouseLeave={() => setHoveredId((h) => (h === img.id ? null : h))}
                      onClick={(e) => {
                        e.stopPropagation();
                        setFocusedId(img.id);
                        setHighlightedPair(null);
                        if (e.shiftKey || e.metaKey || e.ctrlKey) {
                          onChangeSelectedIds(
                            isSelected
                              ? selectedIds.filter((id) => id !== img.id)
                              : [...selectedIds, img.id]
                          );
                        }
                      }}
                      onDoubleClick={() => onOpenImage(img.id)}
                      style={{
                        left: Math.round(scr.x - dotDiam / 2),
                        top: Math.round(scr.y - dotDiam / 2),
                        width: dotDiam,
                        height: dotDiam,
                        backgroundColor: groupColor,
                        opacity,
                        zIndex,
                      }}
                      className={`absolute rounded-full transition-opacity ${
                        isFocused
                          ? 'ring-2 ring-white shadow-lg'
                          : isSelected
                            ? 'ring-2 ring-[#38BDF8]'
                            : isPairTarget
                              ? 'ring-2 ring-[#F59E0B]'
                              : 'hover:ring-2 hover:ring-white/80'
                      }`}
                      aria-label={img.fileName}
                    />
                  );
                }

                const size = isTopSearchHit ? Math.round(thumbSize * 1.12) : thumbSize;
                return (
                  <button
                    key={img.id}
                    type="button"
                    onPointerDown={(e) => e.stopPropagation()}
                    onMouseEnter={() => setHoveredId(img.id)}
                    onMouseLeave={() => setHoveredId((h) => (h === img.id ? null : h))}
                    onClick={(e) => {
                      e.stopPropagation();
                      setFocusedId(img.id);
                      setHighlightedPair(null);
                      if (e.shiftKey || e.metaKey || e.ctrlKey) {
                        onChangeSelectedIds(
                          isSelected
                            ? selectedIds.filter((id) => id !== img.id)
                            : [...selectedIds, img.id]
                        );
                      }
                    }}
                    onDoubleClick={() => onOpenImage(img.id)}
                    style={{
                      left: Math.round(scr.x - size / 2),
                      top: Math.round(scr.y - size / 2),
                      width: size,
                      height: size,
                      borderColor: isFocused
                        ? '#FFFFFF'
                        : isPairTarget
                          ? '#F59E0B'
                          : isSelected
                            ? '#38BDF8'
                            : groupColor,
                      opacity,
                      zIndex,
                    }}
                    className={`absolute rounded-md overflow-hidden bg-[#12151B] border-2 shadow-md transition-opacity ${
                      isFocused || isSelected ? 'ring-2 ring-[#38BDF8]/60 shadow-xl' : ''
                    }`}
                  >
                    {src ? (
                      <img
                        src={src}
                        alt={img.fileName}
                        referrerPolicy="no-referrer"
                        draggable={false}
                        className="w-full h-full object-cover"
                      />
                    ) : (
                      <div className="w-full h-full flex items-center justify-center text-[9px] text-[#64748B]">
                        {img.fileName.slice(0, 4)}
                      </div>
                    )}
                    {searchSim !== undefined && isTopSearchHit && (
                      <span className="absolute bottom-0 inset-x-0 bg-[#07090C]/85 text-[9px] font-mono tabular-nums text-[#38BDF8] text-center leading-tight py-0.5">
                        {searchSim.toFixed(2)}
                      </span>
                    )}
                  </button>
                );
              })}

              {/* Bottom-Left Subtle Map Readout / Hover Preview Card */}
              {hoveredImage ? (
                <div className="absolute bottom-3 left-3 z-30 pointer-events-none max-w-xs rounded-md bg-[#12151B]/95 border border-[#232834] shadow-2xl p-2.5 flex items-start gap-2.5">
                  <div className="w-12 h-12 rounded bg-[#0B0D10] overflow-hidden shrink-0 border border-[#232834]">
                    {(imageUrls[hoveredImage.id] || hoveredImage.seedUrl) && (
                      <img
                        src={imageUrls[hoveredImage.id] || hoveredImage.seedUrl}
                        alt={hoveredImage.fileName}
                        className="w-full h-full object-cover"
                      />
                    )}
                  </div>
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="text-xs font-medium text-[#E8ECF2] truncate">
                      {hoveredImage.fileName}
                    </div>
                    <div className="text-[11px] font-mono text-[#8B95A5] truncate tabular-nums">
                      {colorModel.labelByImageId.get(hoveredImage.id)} · {hoveredImage.split} ·{' '}
                      {hoveredImage.folder || 'unassigned'}
                    </div>
                    {searchScores?.has(hoveredImage.id) && (
                      <div className="text-[11px] font-mono text-[#38BDF8] tabular-nums">
                        Search similarity: {(searchScores.get(hoveredImage.id) ?? 0).toFixed(3)}
                      </div>
                    )}
                    {hoveredImage.caption && (
                      <p className="text-[11px] text-[#CBD5E1] line-clamp-2 leading-snug">
                        {hoveredImage.caption}
                      </p>
                    )}
                  </div>
                </div>
              ) : (
                <div className="absolute bottom-3 left-3 z-20 pointer-events-none px-2.5 py-1 rounded bg-[#0F1218]/90 border border-[#232834] text-[11px] font-mono text-[#8B95A5] tabular-nums">
                  {projection.toUpperCase()} · {vectorItems.length} pts ·{' '}
                  {cursorMode === 'lasso'
                    ? 'Drag polygon to lasso cluster · Hold Space to pan'
                    : 'Drag to pan · Scroll to zoom · Click to inspect · Double-click to annotate'}
                </div>
              )}

              {/* Floating Lasso / Multi-Select Bulk Curation Action Bar */}
              {selectedEmbeddedIds.length > 0 && (
                <div
                  onPointerDown={(e) => e.stopPropagation()}
                  className="absolute bottom-3 right-3 z-30 max-w-[min(96%,720px)] rounded-lg bg-[#12151B]/95 border border-[#38BDF8]/50 shadow-2xl px-3 py-2 flex items-center gap-2.5 flex-wrap"
                >
                  <span className="text-xs font-semibold text-[#38BDF8] font-mono tabular-nums whitespace-nowrap">
                    {selectedEmbeddedIds.length} selected
                  </span>

                  <div className="h-4 w-px bg-[#232834]" />

                  {/* Bulk Folder */}
                  <div className="flex items-center gap-1">
                    <FolderOpen className="w-3.5 h-3.5 text-[#8B95A5]" />
                    <input
                      type="text"
                      list="reticle-embed-folders"
                      value={bulkFolder}
                      onChange={(e) => setBulkFolder(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') handleBulkAssignFolder();
                      }}
                      placeholder="Folder..."
                      className="w-24 px-2 py-1 rounded bg-[#0B0D10] border border-[#232834] text-[11px] text-[#E8ECF2] placeholder:text-[#5B6577] outline-none focus:border-[#38BDF8]"
                    />
                    <datalist id="reticle-embed-folders">
                      {projectFolders.map((f) => (
                        <option key={f} value={f} />
                      ))}
                    </datalist>
                    <button
                      type="button"
                      disabled={!bulkFolder.trim()}
                      onClick={handleBulkAssignFolder}
                      className="px-2 py-1 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 text-[11px] text-[#E8ECF2]"
                    >
                      Move
                    </button>
                  </div>

                  {/* Bulk Split */}
                  <div className="flex items-center gap-0.5 bg-[#0B0D10] p-0.5 rounded border border-[#232834] text-[10px]">
                    {(['train', 'val', 'test'] as SplitType[]).map((sp) => (
                      <button
                        key={sp}
                        type="button"
                        onClick={() => void onBulkUpdateSplit(selectedEmbeddedIds, sp)}
                        className="px-1.5 py-0.5 rounded uppercase text-[#8B95A5] hover:text-white hover:bg-[#181C24]"
                      >
                        {sp}
                      </button>
                    ))}
                  </div>

                  {/* Bulk Tags */}
                  <div className="flex items-center gap-1">
                    <Tag className="w-3.5 h-3.5 text-[#8B95A5]" />
                    <input
                      type="text"
                      value={bulkTagInput}
                      onChange={(e) => setBulkTagInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') handleBulkAddTags();
                      }}
                      placeholder="Add tags..."
                      className="w-24 px-2 py-1 rounded bg-[#0B0D10] border border-[#232834] text-[11px] text-[#E8ECF2] placeholder:text-[#5B6577] outline-none focus:border-[#38BDF8]"
                    />
                    <button
                      type="button"
                      disabled={!bulkTagInput.trim()}
                      onClick={handleBulkAddTags}
                      className="px-2 py-1 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 text-[11px] text-[#E8ECF2]"
                    >
                      Tag
                    </button>
                  </div>

                  {/* Bulk Class */}
                  {project.classes.length > 0 && (
                    <select
                      value={bulkClassId}
                      onChange={(e) => handleBulkAssignClass(e.target.value)}
                      aria-label="Bulk assign image class"
                      className="px-2 py-1 rounded bg-[#0B0D10] border border-[#232834] text-[11px] text-[#CBD5E1] outline-none"
                    >
                      <option value="">Set Class...</option>
                      {project.classes.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.name}
                        </option>
                      ))}
                    </select>
                  )}

                  <button
                    type="button"
                    onClick={onGoToDataset}
                    className="px-2 py-1 rounded bg-[#181C24] hover:bg-[#232834] text-[11px] text-[#CBD5E1] hover:text-white whitespace-nowrap"
                  >
                    In Dataset
                  </button>
                  <button
                    type="button"
                    onClick={() => onOpenImage(selectedEmbeddedIds[0])}
                    className="px-2 py-1 rounded bg-[#38BDF8] hover:bg-[#56C8FA] text-[#07090C] text-[11px] font-semibold whitespace-nowrap"
                  >
                    Annotate
                  </button>
                  <button
                    type="button"
                    onClick={() => onChangeSelectedIds([])}
                    aria-label="Clear selection"
                    className="p-1 text-[#8B95A5] hover:text-white"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}
            </>
          )}
        </div>
      </main>

      {/* RIGHT INSPECTOR & DIAGNOSTICS PANEL (Resizable) */}
      <aside
        style={{ width: rightWidth }}
        className="relative shrink-0 bg-[#12151B] border-l border-[#232834] flex flex-col min-h-0"
      >
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize Embeddings inspector panel"
          title="Drag to resize · Double-click to reset"
          onPointerDown={handleStartPanelResize('right')}
          onDoubleClick={() => {
            setRightWidth(DEFAULT_RIGHT_W);
            try {
              window.localStorage.setItem(RIGHT_WIDTH_KEY, String(DEFAULT_RIGHT_W));
            } catch {
              // ignore
            }
          }}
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

        {/* Inspector Tabs */}
        <div className="px-3 py-2 border-b border-[#232834] shrink-0">
          <div className="grid grid-cols-3 gap-1 p-0.5 rounded bg-[#0B0D10] border border-[#232834] text-[11px]">
            <button
              type="button"
              onClick={() => setInspectorTab('inspect')}
              className={`py-1 rounded font-medium transition-colors whitespace-nowrap ${
                inspectorTab === 'inspect'
                  ? 'bg-[#181C24] text-white'
                  : 'text-[#8B95A5] hover:text-[#E8ECF2]'
              }`}
            >
              Inspect
            </button>
            <button
              type="button"
              onClick={() => setInspectorTab('duplicates')}
              className={`py-1 rounded font-medium transition-colors whitespace-nowrap tabular-nums ${
                inspectorTab === 'duplicates'
                  ? 'bg-[#181C24] text-white'
                  : 'text-[#8B95A5] hover:text-[#E8ECF2]'
              }`}
            >
              Dupes ({duplicatePairs.length})
            </button>
            <button
              type="button"
              onClick={() => setInspectorTab('outliers')}
              className={`py-1 rounded font-medium transition-colors whitespace-nowrap ${
                inspectorTab === 'outliers'
                  ? 'bg-[#181C24] text-white'
                  : 'text-[#8B95A5] hover:text-[#E8ECF2]'
              }`}
            >
              Outliers
            </button>
          </div>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto p-3.5 space-y-4 pb-12">
          {/* TAB 1: INSPECT & SEMANTIC SEARCH RESULTS */}
          {inspectorTab === 'inspect' && (
            <>
              {activeSearchLabel && rankedSearchMatches.length > 0 && (
                <div className="space-y-2 pb-3 border-b border-[#232834]">
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="font-medium text-[#38BDF8] truncate">
                      Search: &ldquo;{activeSearchLabel}&rdquo;
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setSearchScores(null);
                        setActiveSearchLabel(null);
                      }}
                      className="text-[#8B95A5] hover:text-white shrink-0"
                    >
                      Clear
                    </button>
                  </div>
                  <div className="space-y-1">
                    {rankedSearchMatches.map((m) => {
                      const img = imageById.get(m.imageId);
                      if (!img) return null;
                      const src = imageUrls[img.id] || img.seedUrl;
                      return (
                        <button
                          key={img.id}
                          type="button"
                          onClick={() => {
                            setFocusedId(img.id);
                            focusImagesOnMap([img.id]);
                          }}
                          className={`w-full flex items-center gap-2 p-1.5 rounded text-left transition-colors border ${
                            focusedId === img.id
                              ? 'bg-[#181C24] border-[#38BDF8]/60'
                              : 'bg-[#0B0D10] border-transparent hover:border-[#232834]'
                          }`}
                        >
                          <div className="w-8 h-8 rounded overflow-hidden bg-[#12151B] shrink-0">
                            {src && (
                              <img src={src} alt={img.fileName} className="w-full h-full object-cover" />
                            )}
                          </div>
                          <div className="flex-1 min-w-0">
                            <div className="text-xs text-[#E8ECF2] truncate">{img.fileName}</div>
                            <div className="text-[10px] text-[#8B95A5] truncate">
                              {img.caption || img.folder || 'unassigned'}
                            </div>
                          </div>
                          <span className="font-mono text-[11px] text-[#38BDF8] tabular-nums shrink-0">
                            {m.similarity.toFixed(3)}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {focusedImage ? (
                <div className="space-y-3">
                  <div className="rounded-md overflow-hidden border border-[#232834] bg-[#0B0D10] aspect-[16/10] flex items-center justify-center">
                    {(imageUrls[focusedImage.id] || focusedImage.seedUrl) && (
                      <img
                        src={imageUrls[focusedImage.id] || focusedImage.seedUrl}
                        alt={focusedImage.fileName}
                        className="max-w-full max-h-full object-contain"
                      />
                    )}
                  </div>

                  <div className="space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="text-xs font-semibold text-[#E8ECF2] truncate">
                        {focusedImage.fileName}
                      </h3>
                      <button
                        type="button"
                        onClick={() => focusImagesOnMap([focusedImage.id])}
                        title="Center on map"
                        className="p-1 rounded text-[#8B95A5] hover:text-white hover:bg-[#181C24]"
                      >
                        <Crosshair className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    <p className="text-[11px] font-mono text-[#8B95A5] tabular-nums">
                      {focusedImage.width}×{focusedImage.height} · {focusedImage.split} ·{' '}
                      {focusedImage.folder || 'unassigned'} ·{' '}
                      {colorModel.labelByImageId.get(focusedImage.id)}
                    </p>
                  </div>

                  {focusedImage.caption && (
                    <p className="text-xs text-[#CBD5E1] leading-relaxed bg-[#0B0D10] border border-[#232834] rounded p-2.5">
                      {focusedImage.caption}
                    </p>
                  )}

                  {focusedImage.tags.length > 0 && (
                    <div className="text-[11px] font-mono text-[#8B95A5] leading-relaxed">
                      Tags: {focusedImage.tags.join(' · ')}
                    </div>
                  )}

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => onOpenImage(focusedImage.id, 'geometry')}
                      className="flex-1 py-1.5 px-2.5 rounded bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] flex items-center justify-center gap-1.5"
                    >
                      <ExternalLink className="w-3.5 h-3.5 text-[#38BDF8]" />
                      <span>Open in Annotate</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onOpenImage(focusedImage.id, 'caption')}
                      className="py-1.5 px-2.5 rounded bg-[#0B0D10] hover:bg-[#181C24] border border-[#232834] text-xs text-[#CBD5E1]"
                    >
                      Caption
                    </button>
                  </div>

                  {/* Nearest Neighbors */}
                  {focusedNeighbors.length > 0 && (
                    <div className="space-y-2 pt-3 border-t border-[#232834]">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-medium text-[#8B95A5]">Nearest Neighbors</span>
                        <span className="font-mono text-[#64748B]">cosine</span>
                      </div>
                      <div className="space-y-1">
                        {focusedNeighbors.map((nb) => {
                          const nbImg = imageById.get(nb.imageId);
                          if (!nbImg) return null;
                          const src = imageUrls[nbImg.id] || nbImg.seedUrl;
                          return (
                            <button
                              key={nbImg.id}
                              type="button"
                              onClick={() => {
                                setFocusedId(nbImg.id);
                                focusImagesOnMap([nbImg.id]);
                              }}
                              className="w-full flex items-center gap-2 p-1.5 rounded bg-[#0B0D10] hover:bg-[#181C24] border border-[#232834]/60 text-left transition-colors"
                            >
                              <div className="w-8 h-8 rounded overflow-hidden bg-[#12151B] shrink-0">
                                {src && (
                                  <img
                                    src={src}
                                    alt={nbImg.fileName}
                                    className="w-full h-full object-cover"
                                  />
                                )}
                              </div>
                              <div className="flex-1 min-w-0">
                                <div className="text-xs text-[#E8ECF2] truncate">
                                  {nbImg.fileName}
                                </div>
                                <div className="text-[10px] font-mono text-[#8B95A5] truncate">
                                  {nbImg.folder || 'unassigned'} · {nbImg.split}
                                </div>
                              </div>
                              <span className="font-mono text-[11px] text-[#38BDF8] tabular-nums shrink-0">
                                {nb.similarity.toFixed(3)}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="py-10 text-center space-y-2">
                  <Layers className="w-6 h-6 text-[#5B6577] mx-auto" />
                  <p className="text-xs text-[#8B95A5]">
                    {vectorItems.length === 0
                      ? 'Generate embeddings to inspect nearest neighbors, near-duplicates, and outliers.'
                      : 'Click any image on the 2D map to inspect its metadata and nearest cosine neighbors.'}
                  </p>
                </div>
              )}
            </>
          )}

          {/* TAB 2: NEAR-DUPLICATES */}
          {inspectorTab === 'duplicates' && (
            <div className="space-y-3">
              <div className="space-y-1.5 pb-3 border-b border-[#232834]">
                <div className="flex items-center justify-between text-[11px] tabular-nums">
                  <span className="font-medium text-[#8B95A5]">Cosine Similarity Threshold</span>
                  <span className="font-mono text-[#38BDF8]">{dupThreshold.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.75}
                  max={0.99}
                  step={0.01}
                  value={dupThreshold}
                  onChange={(e) => setDupThreshold(Number(e.target.value))}
                  className="w-full accent-[#38BDF8]"
                />
                <p className="text-[11px] text-[#8B95A5]">
                  Pairs above this threshold are visually or semantically near-identical and may
                  cause overfitting.
                </p>
              </div>

              {duplicatePairs.length === 0 ? (
                <div className="py-8 text-center space-y-1.5">
                  <Copy className="w-5 h-5 text-[#5B6577] mx-auto" />
                  <p className="text-xs text-[#8B95A5]">
                    No pairs above {dupThreshold.toFixed(2)} cosine similarity.
                  </p>
                </div>
              ) : (
                <div className="space-y-2.5">
                  {duplicatePairs.map((pair) => {
                    const imgA = imageById.get(pair.imageAId);
                    const imgB = imageById.get(pair.imageBId);
                    if (!imgA || !imgB) return null;
                    const srcA = imageUrls[imgA.id] || imgA.seedUrl;
                    const srcB = imageUrls[imgB.id] || imgB.seedUrl;
                    return (
                      <div
                        key={`${pair.imageAId}:${pair.imageBId}`}
                        className="p-2.5 rounded-md bg-[#0B0D10] border border-[#232834] space-y-2"
                      >
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="font-mono text-[#F59E0B] tabular-nums font-medium">
                            Cosine {pair.similarity.toFixed(3)}
                          </span>
                          <button
                            type="button"
                            onClick={() => {
                              setHighlightedPair([imgA.id, imgB.id]);
                              setFocusedId(imgA.id);
                              focusImagesOnMap([imgA.id, imgB.id]);
                            }}
                            className="text-[#38BDF8] hover:underline"
                          >
                            Focus pair
                          </button>
                        </div>

                        <div className="grid grid-cols-2 gap-2">
                          {[
                            { img: imgA, src: srcA },
                            { img: imgB, src: srcB },
                          ].map(({ img, src }) => (
                            <div key={img.id} className="space-y-1 min-w-0">
                              <button
                                type="button"
                                onClick={() => onOpenImage(img.id)}
                                className="w-full aspect-[4/3] rounded overflow-hidden bg-[#12151B] border border-[#232834] block"
                              >
                                {src && (
                                  <img
                                    src={src}
                                    alt={img.fileName}
                                    className="w-full h-full object-cover"
                                  />
                                )}
                              </button>
                              <div className="flex items-center justify-between gap-1">
                                <span className="text-[10px] text-[#CBD5E1] truncate">
                                  {img.fileName}
                                </span>
                                <button
                                  type="button"
                                  onClick={() => void onDeleteImage(img.id)}
                                  title={`Delete ${img.fileName}`}
                                  className="text-[#8B95A5] hover:text-[#EF4444] shrink-0"
                                >
                                  <Trash2 className="w-3 h-3" />
                                </button>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* TAB 3: OUTLIERS */}
          {inspectorTab === 'outliers' && (
            <div className="space-y-3">
              <p className="text-[11px] text-[#8B95A5] leading-relaxed pb-2 border-b border-[#232834]">
                Ranked by largest mean cosine distance to the 5 nearest neighbors. Useful for
                spotting off-topic images, lighting anomalies, or mislabeled samples.
              </p>

              {outlierScores.length <= 1 ? (
                <p className="py-8 text-center text-xs text-[#8B95A5]">
                  Embed at least 2 images to rank outliers.
                </p>
              ) : (
                <div className="space-y-1.5">
                  {outlierScores.slice(0, 30).map((row, idx) => {
                    const img = imageById.get(row.imageId);
                    if (!img) return null;
                    const src = imageUrls[img.id] || img.seedUrl;
                    return (
                      <div
                        key={img.id}
                        className="flex items-center gap-2 p-2 rounded bg-[#0B0D10] border border-[#232834] hover:border-[#323949] transition-colors"
                      >
                        <span className="font-mono text-[10px] text-[#64748B] w-4 tabular-nums shrink-0">
                          {idx + 1}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            setFocusedId(img.id);
                            setHighlightedPair(null);
                            focusImagesOnMap([img.id]);
                          }}
                          className="w-9 h-9 rounded overflow-hidden bg-[#12151B] shrink-0 border border-[#232834]"
                        >
                          {src && (
                            <img src={src} alt={img.fileName} className="w-full h-full object-cover" />
                          )}
                        </button>
                        <div className="flex-1 min-w-0">
                          <button
                            type="button"
                            onClick={() => {
                              setFocusedId(img.id);
                              focusImagesOnMap([img.id]);
                            }}
                            className="text-xs font-medium text-[#E8ECF2] hover:text-[#38BDF8] truncate block max-w-full text-left"
                          >
                            {img.fileName}
                          </button>
                          <div className="text-[10px] font-mono text-[#8B95A5] tabular-nums">
                            dist {row.meanNeighborDistance.toFixed(3)} · nearest{' '}
                            {row.nearestSimilarity.toFixed(2)}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => onOpenImage(img.id)}
                          title="Open in Annotate"
                          className="p-1 rounded text-[#8B95A5] hover:text-white hover:bg-[#181C24] shrink-0"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
