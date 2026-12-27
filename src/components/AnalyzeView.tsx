import { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  FolderPlus,
  Image as ImageIcon,
  Layers,
  Loader2,
  Plus,
  RefreshCw,
  ScanSearch,
  SlidersHorizontal,
  Sparkles,
  Tag,
  X,
} from 'lucide-react';
import type {
  AIProviderSelection,
  CollectionAnalysisReport,
  DatasetImage,
  DatasetTargetFormat,
  FormatRecommendation,
  GapChecklistItem,
  Project,
  ViewTab,
} from '../types/annotation';
import { prepareImageForAI } from '../utils/geometry';
import {
  formatBytesCompact,
  inspectCollection,
  sampleRepresentativeImages,
} from '../utils/inspection';
import { AI_PROVIDER_LABELS } from './AIProviderModal';

interface AnalyzeViewProps {
  project: Project;
  images: DatasetImage[];
  imageUrls: Record<string, string>;
  aiSelection: AIProviderSelection;
  onSaveAnalysis: (report: CollectionAnalysisReport, gapChecklist: GapChecklistItem[]) => void;
  onChooseFormat: (format: DatasetTargetFormat) => void;
  onUpdateProject: (patch: Partial<Project>) => void;
  onAddClassFromSubject: (name: string) => void;
  onOpenAIProvider: () => void;
  onNavigateTab: (tab: ViewTab, qualityFilter?: 'all' | 'flagged' | 'duplicates' | 'low_res') => void;
  onNotify: (text: string, tone?: 'info' | 'success' | 'error') => void;
}

const FORMAT_META: Record<
  DatasetTargetFormat,
  { subtitle: string; icon: typeof Sparkles }
> = {
  lora: {
    subtitle: 'Diffusion / SDXL / Flux style & subject fine-tuning',
    icon: Sparkles,
  },
  classification: {
    subtitle: 'Folder-structured supervised image classification',
    icon: Layers,
  },
  detection: {
    subtitle: 'YOLO / COCO bounding box & polygon object detection',
    icon: ScanSearch,
  },
};

function formatStatusTone(status: FormatRecommendation['status']) {
  if (status === 'ready') {
    return { text: 'Ready', className: 'text-[#22C55E]', barClass: 'bg-[#22C55E]' };
  }
  if (status === 'promising') {
    return { text: 'Promising', className: 'text-[#F59E0B]', barClass: 'bg-[#38BDF8]' };
  }
  return { text: 'Needs work', className: 'text-[#FB7185]', barClass: 'bg-[#F59E0B]' };
}

function formatRelativeTime(timestamp: number): string {
  const diffSec = Math.max(0, Math.floor((Date.now() - timestamp) / 1000));
  if (diffSec < 60) return 'just now';
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  return new Date(timestamp).toLocaleDateString();
}

export default function AnalyzeView({
  project,
  images,
  imageUrls,
  aiSelection,
  onSaveAnalysis,
  onChooseFormat,
  onUpdateProject,
  onAddClassFromSubject,
  onOpenAIProvider,
  onNavigateTab,
  onNotify,
}: AnalyzeViewProps) {
  const [analyzing, setAnalyzing] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [triggerDraft, setTriggerDraft] = useState(
    project.triggerWord ?? project.analysisReport?.suggestedTriggerWord ?? ''
  );
  const abortRef = useRef<AbortController | null>(null);

  const stats = useMemo(() => inspectCollection(images), [images]);
  const report = project.analysisReport ?? null;
  const checklist = project.gapChecklist ?? [];
  const completedChecklistCount = checklist.filter((item) => item.completed).length;

  const existingClassNamesLower = useMemo(
    () => new Set(project.classes.map((c) => c.name.trim().toLowerCase())),
    [project.classes]
  );

  const existingFoldersSet = useMemo(() => {
    const set = new Set<string>(['unassigned']);
    for (const f of project.folders ?? []) set.add(f.toLowerCase());
    for (const img of images) {
      if (img.folder) set.add(img.folder.toLowerCase());
    }
    return set;
  }, [project.folders, images]);

  const handleCancel = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setAnalyzing(false);
    setStatusMessage(null);
  };

  const handleRunAnalysis = async () => {
    if (images.length === 0) {
      onNotify('Import at least one image before analyzing the collection.', 'error');
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setAnalyzing(true);
    setError(null);
    setStatusMessage('Sampling representative images...');

    try {
      const sampled = sampleRepresentativeImages(images, 10);
      const preparedSamples: Array<{ fileName: string; imageBase64: string; mimeType: string }> = [];

      for (let i = 0; i < sampled.length; i++) {
        if (controller.signal.aborted) throw new DOMException('Cancelled', 'AbortError');
        const img = sampled[i];
        const src = imageUrls[img.id] || img.seedUrl;
        if (!src) continue;
        setStatusMessage(`Preparing thumbnail ${i + 1} of ${sampled.length}...`);
        const encoded = await prepareImageForAI(src, 512);
        preparedSamples.push({
          fileName: img.fileName,
          imageBase64: encoded.imageBase64,
          mimeType: encoded.mimeType,
        });
      }

      if (preparedSamples.length === 0) {
        throw new Error('Could not load any image data for visual analysis.');
      }

      setStatusMessage(`Evaluating dataset with ${AI_PROVIDER_LABELS[aiSelection.provider]}...`);

      const captionedCount = images.filter((i) => i.caption.trim().length > 0).length;
      const annotatedCount = images.filter((i) =>
        i.annotations.some((a) => a.source !== 'ai_suggestion')
      ).length;

      const res = await fetch('/api/ai/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          projectName: project.name,
          stats: {
            totalImages: stats.totalImages,
            totalBytes: stats.totalBytes,
            meanWidth: stats.meanWidth,
            meanHeight: stats.meanHeight,
            minWidth: stats.minWidth,
            minHeight: stats.minHeight,
            orientations: stats.orientations,
            duplicateCount: stats.duplicateIds.size,
            lowResCount: stats.lowResIds.size,
            extremeAspectCount: stats.extremeAspectIds.size,
            captionedCount,
            annotatedCount,
          },
          existingClasses: project.classes.map((c) => c.name),
          existingFolders: project.folders ?? [],
          samples: preparedSamples,
          provider: aiSelection.provider,
          model: aiSelection.model,
          systemPrompt: aiSelection.systemPrompt,
        }),
        signal: controller.signal,
      });

      const raw = await res.text();
      let data: {
        summary?: string;
        suggestedTriggerWord?: string;
        detectedSubjects?: string[];
        suggestedFolders?: string[];
        recommendations?: FormatRecommendation[];
        gapChecklist?: GapChecklistItem[];
        provider?: AIProviderSelection['provider'];
        model?: string;
        error?: string;
      };

      try {
        data = JSON.parse(raw);
      } catch {
        throw new Error(`Analysis endpoint returned invalid JSON (HTTP ${res.status}).`);
      }

      if (!res.ok) {
        throw new Error(data.error || `Collection analysis failed (HTTP ${res.status}).`);
      }

      const nextReport: CollectionAnalysisReport = {
        summary: data.summary ?? '',
        suggestedTriggerWord: data.suggestedTriggerWord ?? '',
        detectedSubjects: data.detectedSubjects ?? [],
        suggestedFolders: data.suggestedFolders ?? [],
        recommendations: data.recommendations ?? [],
        provider: data.provider ?? aiSelection.provider,
        model: data.model ?? aiSelection.model,
        analyzedAt: Date.now(),
        sampleCount: preparedSamples.length,
      };

      const nextChecklist = Array.isArray(data.gapChecklist) ? data.gapChecklist : [];
      onSaveAnalysis(nextReport, nextChecklist);
      if (!project.triggerWord && nextReport.suggestedTriggerWord) {
        setTriggerDraft(nextReport.suggestedTriggerWord);
      }
      onNotify(
        `Analyzed ${preparedSamples.length} sample image${preparedSamples.length === 1 ? '' : 's'} and updated format recommendations.`,
        'success'
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        if (abortRef.current === controller) {
          setError('Collection analysis was cancelled.');
        }
      } else {
        setError(err instanceof Error ? err.message : 'Collection analysis failed.');
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setAnalyzing(false);
        setStatusMessage(null);
      }
    }
  };

  const handleApplyTriggerWord = () => {
    const clean = triggerDraft.trim();
    onUpdateProject({ triggerWord: clean });
    onNotify(clean ? `Saved LoRA trigger word "${clean}".` : 'Cleared LoRA trigger word.', 'success');
  };

  const handleSeedSuggestedFolders = () => {
    if (!report || report.suggestedFolders.length === 0) return;
    const current = project.folders ?? [];
    const merged = Array.from(
      new Set([
        ...current,
        ...report.suggestedFolders
          .map((f) =>
            f
              .trim()
              .toLowerCase()
              .replace(/[^a-z0-9_-]+/g, '-')
              .replace(/^-+|-+$/g, '')
          )
          .filter((f) => f && f !== 'unassigned'),
      ])
    );
    onUpdateProject({ folders: merged });
    onNotify(`Added suggested folders to Organize (${merged.length} total).`, 'success');
  };

  const orientTotal = Math.max(
    1,
    stats.orientations.landscape + stats.orientations.portrait + stats.orientations.square
  );

  const orderedRecommendations = useMemo(() => {
    if (!report) return [];
    const order: DatasetTargetFormat[] = ['lora', 'classification', 'detection'];
    return order
      .map((fmt) => report.recommendations.find((r) => r.format === fmt))
      .filter((r): r is FormatRecommendation => Boolean(r));
  }, [report]);

  return (
    <div className="flex-1 min-h-0 overflow-y-auto bg-[#0B0D10]">
      <div className="max-w-7xl mx-auto px-6 py-6 space-y-6 pb-16">
        {/* Header Row */}
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="text-lg font-semibold text-[#E8ECF2] tracking-tight">
              Collection Analysis
            </h1>
            <p className="text-xs text-[#8B95A5] mt-1">
              Inspect image quality metrics and run multimodal AI assessment across LoRA, Classification, and Object Detection targets.
            </p>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              onClick={onOpenAIProvider}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#12151B] hover:bg-[#181C24] border border-[#232834] text-xs text-[#8B95A5] hover:text-[#E8ECF2] transition-colors whitespace-nowrap"
              title="Configure AI provider, model, or custom system prompt"
            >
              <SlidersHorizontal className="w-3.5 h-3.5 text-[#38BDF8]" />
              <span>{AI_PROVIDER_LABELS[aiSelection.provider]}</span>
            </button>

            {analyzing ? (
              <button
                onClick={handleCancel}
                className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#323949] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
              >
                <X className="w-3.5 h-3.5 text-[#FB7185]" />
                <span>Cancel</span>
              </button>
            ) : (
              <button
                onClick={() => void handleRunAnalysis()}
                disabled={images.length === 0}
                className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-[#38BDF8] hover:bg-[#56CCF9] disabled:opacity-40 text-[#0B0D10] text-xs font-semibold transition-colors whitespace-nowrap"
              >
                {report ? (
                  <RefreshCw className="w-3.5 h-3.5" />
                ) : (
                  <Sparkles className="w-3.5 h-3.5" />
                )}
                <span>{report ? 'Re-Analyze Collection' : 'Analyze Collection'}</span>
              </button>
            )}
          </div>
        </div>

        {/* Live Progress / Error Strip */}
        {analyzing && statusMessage && (
          <div className="flex items-center gap-2.5 px-4 py-2.5 rounded-md bg-[#12151B] border border-[#38BDF8]/30 text-xs text-[#E8ECF2]">
            <Loader2 className="w-4 h-4 animate-spin text-[#38BDF8] shrink-0" />
            <span>{statusMessage}</span>
          </div>
        )}

        {error && (
          <div className="flex items-center justify-between gap-3 px-4 py-2.5 rounded-md bg-[#EF4444]/10 border border-[#EF4444]/30 text-xs text-[#FCA5A5]">
            <div className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 text-[#EF4444]" />
              <span>{error}</span>
            </div>
            <button
              onClick={() => setError(null)}
              className="text-[#FCA5A5] hover:text-white p-0.5"
              aria-label="Dismiss error"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* 4-Column Collection Summary Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <div className="p-4 rounded-lg bg-[#12151B] border border-[#232834]">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#8B95A5]">
              Collection Size
            </div>
            <div className="mt-1.5 flex items-baseline gap-2">
              <span className="text-2xl font-semibold text-[#E8ECF2] tabular-nums">
                {stats.totalImages}
              </span>
              <span className="text-xs text-[#8B95A5]">
                image{stats.totalImages === 1 ? '' : 's'}
              </span>
            </div>
            <div className="mt-1 text-[11px] text-[#8B95A5] font-mono tabular-nums">
              {stats.totalBytes > 0 ? `${formatBytesCompact(stats.totalBytes)} indexed` : 'Calculating size...'}
            </div>
          </div>

          <div className="p-4 rounded-lg bg-[#12151B] border border-[#232834]">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#8B95A5]">
              Mean Dimensions
            </div>
            <div className="mt-1.5 text-2xl font-semibold text-[#E8ECF2] font-mono tabular-nums">
              {stats.totalImages > 0 ? `${stats.meanWidth}×${stats.meanHeight}` : '—'}
            </div>
            <div className="mt-1 text-[11px] text-[#8B95A5] font-mono tabular-nums">
              {stats.totalImages > 0 ? `min ${stats.minWidth}×${stats.minHeight} px` : 'No images'}
            </div>
          </div>

          <div className="p-4 rounded-lg bg-[#12151B] border border-[#232834]">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#8B95A5]">
              Orientation Split
            </div>
            <div className="mt-2 flex items-center gap-3 text-xs text-[#E8ECF2] font-mono tabular-nums">
              <span>{stats.orientations.landscape}L</span>
              <span className="text-[#323949]">·</span>
              <span>{stats.orientations.portrait}P</span>
              <span className="text-[#323949]">·</span>
              <span>{stats.orientations.square}S</span>
            </div>
            <div className="mt-2.5 h-1.5 w-full rounded-full overflow-hidden bg-[#181C24] flex">
              <div
                className="bg-[#38BDF8] h-full"
                style={{ width: `${(stats.orientations.landscape / orientTotal) * 100}%` }}
                title={`Landscape: ${stats.orientations.landscape}`}
              />
              <div
                className="bg-[#A78BFA] h-full"
                style={{ width: `${(stats.orientations.portrait / orientTotal) * 100}%` }}
                title={`Portrait: ${stats.orientations.portrait}`}
              />
              <div
                className="bg-[#34D399] h-full"
                style={{ width: `${(stats.orientations.square / orientTotal) * 100}%` }}
                title={`Square: ${stats.orientations.square}`}
              />
            </div>
          </div>

          <div className="p-4 rounded-lg bg-[#12151B] border border-[#232834]">
            <div className="flex items-center justify-between">
              <div className="text-[11px] font-medium uppercase tracking-wider text-[#8B95A5]">
                Quality Flags
              </div>
              {stats.flaggedIds.size > 0 && (
                <button
                  onClick={() => onNavigateTab('dataset', 'flagged')}
                  className="text-[11px] text-[#38BDF8] hover:underline"
                >
                  Inspect ↗
                </button>
              )}
            </div>
            <div className="mt-1.5 flex items-baseline gap-2">
              <span
                className={`text-2xl font-semibold tabular-nums ${
                  stats.flaggedIds.size > 0 ? 'text-[#F59E0B]' : 'text-[#22C55E]'
                }`}
              >
                {stats.flaggedIds.size}
              </span>
              <span className="text-xs text-[#8B95A5]">flagged</span>
            </div>
            <div className="mt-1 text-[11px] text-[#8B95A5] tabular-nums">
              {stats.duplicateIds.size} duplicate · {stats.lowResIds.size} low-res (&lt;512px)
            </div>
          </div>
        </div>

        {/* Empty State or Report */}
        {!report ? (
          <div className="rounded-lg bg-[#12151B] border border-[#232834] p-8 flex flex-col items-center text-center max-w-2xl mx-auto">
            <div className="w-11 h-11 rounded-lg bg-[#181C24] border border-[#232834] flex items-center justify-center mb-4">
              <Sparkles className="w-5 h-5 text-[#38BDF8]" />
            </div>
            <h2 className="text-sm font-semibold text-[#E8ECF2]">
              Evaluate your dataset before organizing or exporting
            </h2>
            <p className="text-xs text-[#8B95A5] mt-2 leading-relaxed max-w-lg">
              Reticle samples up to 10 representative thumbnails alongside your resolution, orientation, and duplicate metrics to score readiness for LoRA Fine-Tuning, Image Classification, and YOLO Object Detection—and generates a tailored curation checklist.
            </p>
            <div className="mt-5 flex items-center gap-3">
              <button
                onClick={() => void handleRunAnalysis()}
                disabled={analyzing || images.length === 0}
                className="flex items-center gap-2 px-4 py-2 rounded-md bg-[#38BDF8] hover:bg-[#56CCF9] disabled:opacity-40 text-[#0B0D10] text-xs font-semibold transition-colors"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>Run Collection Analysis</span>
              </button>
              <button
                onClick={() => onNavigateTab('organize')}
                className="flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs text-[#E8ECF2] transition-colors"
              >
                <span>Skip to Organize</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-6">
            {/* Collection Assessment Panel */}
            <div className="rounded-lg bg-[#12151B] border border-[#232834] p-5 space-y-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1.5 max-w-3xl">
                  <div className="flex items-center gap-2">
                    <h2 className="text-sm font-semibold text-[#E8ECF2]">Collection Assessment</h2>
                    <span className="text-[11px] text-[#8B95A5]">
                      {AI_PROVIDER_LABELS[report.provider]} · {report.model} · {report.sampleCount} samples · {formatRelativeTime(report.analyzedAt)}
                    </span>
                  </div>
                  <p className="text-xs text-[#CBD5E1] leading-relaxed">{report.summary}</p>
                </div>

                {checklist.length > 0 && (
                  <button
                    onClick={() => onNavigateTab('organize')}
                    className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs text-[#E8ECF2] transition-colors shrink-0"
                  >
                    <CheckCircle2 className="w-3.5 h-3.5 text-[#38BDF8]" />
                    <span className="tabular-nums">
                      Curation Checklist ({completedChecklistCount}/{checklist.length})
                    </span>
                    <ArrowRight className="w-3 h-3 text-[#8B95A5]" />
                  </button>
                )}
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 pt-4 border-t border-[#232834]">
                {/* Suggested Trigger Word */}
                <div className="space-y-2">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-[#8B95A5]">
                    Suggested LoRA Trigger Word
                  </div>
                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      value={triggerDraft}
                      onChange={(e) => setTriggerDraft(e.target.value)}
                      placeholder={report.suggestedTriggerWord || 'e.g. sks_subject'}
                      className="flex-1 min-w-0 px-2.5 py-1.5 rounded bg-[#0B0D10] border border-[#232834] text-xs font-mono text-[#E8ECF2] focus:outline-none focus:border-[#38BDF8]"
                    />
                    <button
                      onClick={handleApplyTriggerWord}
                      className="px-2.5 py-1.5 rounded bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                    >
                      Save
                    </button>
                  </div>
                  {project.triggerWord && (
                    <div className="text-[11px] text-[#8B95A5]">
                      Active trigger: <span className="font-mono text-[#38BDF8]">{project.triggerWord}</span>
                    </div>
                  )}
                </div>

                {/* Detected Subjects -> Seed Classes */}
                <div className="space-y-2">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-[#8B95A5]">
                    Detected Subjects (Click to add Class)
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {report.detectedSubjects.length === 0 ? (
                      <span className="text-xs text-[#8B95A5]">No subjects listed.</span>
                    ) : (
                      report.detectedSubjects.map((subject) => {
                        const alreadyExists = existingClassNamesLower.has(subject.toLowerCase());
                        return (
                          <button
                            key={subject}
                            onClick={() => {
                              if (!alreadyExists) onAddClassFromSubject(subject);
                            }}
                            disabled={alreadyExists}
                            className={`inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] border transition-colors ${
                              alreadyExists
                                ? 'bg-[#181C24]/50 border-[#232834] text-[#8B95A5] cursor-default'
                                : 'bg-[#181C24] hover:bg-[#232834] border-[#232834] text-[#E8ECF2]'
                            }`}
                          >
                            {alreadyExists ? (
                              <Check className="w-3 h-3 text-[#22C55E]" />
                            ) : (
                              <Plus className="w-3 h-3 text-[#38BDF8]" />
                            )}
                            <span>{subject}</span>
                          </button>
                        );
                      })
                    )}
                  </div>
                </div>

                {/* Suggested Folders */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-medium uppercase tracking-wider text-[#8B95A5]">
                      Suggested Folders
                    </span>
                    {report.suggestedFolders.length > 0 && (
                      <button
                        onClick={handleSeedSuggestedFolders}
                        className="inline-flex items-center gap-1 text-[11px] text-[#38BDF8] hover:underline"
                      >
                        <FolderPlus className="w-3 h-3" />
                        <span>Seed all in Organize</span>
                      </button>
                    )}
                  </div>
                  <div className="flex flex-wrap gap-1.5 text-xs text-[#CBD5E1] font-mono">
                    {report.suggestedFolders.length === 0 ? (
                      <span className="text-[#8B95A5] font-sans">No folder suggestions.</span>
                    ) : (
                      report.suggestedFolders.map((folder) => {
                        const added = existingFoldersSet.has(folder.toLowerCase());
                        return (
                          <span
                            key={folder}
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#0B0D10] border border-[#232834] text-[11px] ${
                              added ? 'text-[#22C55E]' : 'text-[#CBD5E1]'
                            }`}
                          >
                            <Tag className="w-2.5 h-2.5 opacity-60" />
                            {folder}
                          </span>
                        );
                      })
                    )}
                  </div>
                </div>
              </div>
            </div>

            {/* 3-Column Format Recommendations */}
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[#E8ECF2]">
                  Recommended Training Formats
                </h2>
                {project.targetFormat && (
                  <span className="text-xs text-[#8B95A5]">
                    Active target:{' '}
                    <span className="text-[#38BDF8] font-medium uppercase">
                      {project.targetFormat}
                    </span>
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                {orderedRecommendations.map((rec) => {
                  const meta = FORMAT_META[rec.format];
                  const Icon = meta.icon;
                  const tone = formatStatusTone(rec.status);
                  const isActive = project.targetFormat === rec.format;

                  return (
                    <div
                      key={rec.format}
                      className={`rounded-lg bg-[#12151B] border p-5 flex flex-col justify-between gap-4 transition-colors ${
                        isActive ? 'border-[#38BDF8]' : 'border-[#232834]'
                      }`}
                    >
                      <div className="space-y-3.5">
                        <div className="flex items-start justify-between gap-3">
                          <div className="flex items-start gap-2.5 min-w-0">
                            <div className="w-8 h-8 rounded-md bg-[#181C24] border border-[#232834] flex items-center justify-center shrink-0">
                              <Icon className="w-4 h-4 text-[#38BDF8]" />
                            </div>
                            <div className="min-w-0">
                              <div className="flex items-center gap-2">
                                <h3 className="text-sm font-semibold text-[#E8ECF2] truncate">
                                  {rec.title}
                                </h3>
                              </div>
                              <p className="text-[11px] text-[#8B95A5] mt-0.5">{meta.subtitle}</p>
                            </div>
                          </div>
                          <div className="text-right shrink-0">
                            <div className="text-lg font-semibold text-[#E8ECF2] font-mono tabular-nums leading-none">
                              {rec.score}
                            </div>
                            <div className={`text-[10px] font-medium mt-1 ${tone.className}`}>
                              {tone.text}
                            </div>
                          </div>
                        </div>

                        <div className="h-1.5 w-full rounded-full bg-[#181C24] overflow-hidden">
                          <div
                            className={`h-full rounded-full ${tone.barClass}`}
                            style={{ width: `${Math.max(4, Math.min(100, rec.score))}%` }}
                          />
                        </div>

                        <p className="text-xs text-[#CBD5E1] leading-relaxed">{rec.rationale}</p>

                        {rec.strengths.length > 0 && (
                          <div className="space-y-1">
                            <div className="text-[10px] font-medium uppercase tracking-wider text-[#8B95A5]">
                              Strengths
                            </div>
                            <ul className="space-y-1">
                              {rec.strengths.map((s, idx) => (
                                <li key={idx} className="text-xs text-[#CBD5E1] flex items-start gap-1.5">
                                  <span className="text-[#22C55E] font-mono shrink-0">+</span>
                                  <span>{s}</span>
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {rec.watchOuts.length > 0 && (
                          <div className="space-y-1">
                            <div className="text-[10px] font-medium uppercase tracking-wider text-[#8B95A5]">
                              Watch out for
                            </div>
                            <ul className="space-y-1">
                              {rec.watchOuts.map((w, idx) => (
                                <li key={idx} className="text-xs text-[#CBD5E1] flex items-start gap-1.5">
                                  <span className="text-[#F59E0B] font-mono shrink-0">–</span>
                                  <span>{w}</span>
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </div>

                      <div className="pt-3 border-t border-[#232834] space-y-3">
                        <div className="text-[11px] text-[#8B95A5]">
                          <span className="text-[#E8ECF2] font-medium">Next step:</span>{' '}
                          {rec.nextStep}
                        </div>

                        <button
                          onClick={() => onChooseFormat(rec.format)}
                          className={`w-full flex items-center justify-center gap-1.5 py-2 px-3 rounded-md text-xs font-semibold transition-colors ${
                            isActive
                              ? 'bg-[#38BDF8] text-[#0B0D10] hover:bg-[#56CCF9]'
                              : 'bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-[#E8ECF2]'
                          }`}
                        >
                          <span>{isActive ? 'Continue in Organize' : 'Use this format'}</span>
                          <ArrowRight className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {images.length === 0 && (
          <div className="text-center py-8 text-xs text-[#8B95A5] flex items-center justify-center gap-2">
            <ImageIcon className="w-4 h-4" />
            <span>Upload images in the Dataset tab to unlock collection metrics and AI analysis.</span>
          </div>
        )}
      </div>
    </div>
  );
}
