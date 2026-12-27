import { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckSquare,
  Folder,
  FolderPlus,
  Loader2,
  Plus,
  Search,
  Sparkles,
  Square,
  Tag,
  Trash2,
  X,
} from 'lucide-react';
import type {
  AIProviderSelection,
  AnnotateMode,
  DatasetImage,
  DatasetTargetFormat,
  GapChecklistItem,
  LabelClass,
  Project,
  SplitType,
} from '../types/annotation';
import { CLASS_PALETTE, deriveObjectColor, generateId, prepareImageForAI } from '../utils/geometry';
import { inspectCollection } from '../utils/inspection';

interface OrganizeViewProps {
  project: Project;
  images: DatasetImage[];
  imageUrls: Record<string, string>;
  selectedIds: string[];
  aiSelection: AIProviderSelection;
  onChangeSelectedIds: (ids: string[]) => void;
  onUpdateProject: (patch: Partial<Project>) => void;
  onUpdateClasses: (classes: LabelClass[]) => void;
  onUpdateImagesBulk: (
    patches: Array<{ imageId: string; patch: Partial<DatasetImage> }>,
    summary?: string
  ) => Promise<void> | void;
  onAutoSplit: (trainPct: number, valPct: number, testPct: number) => void;
  onOpenImage: (imageId: string, mode?: AnnotateMode) => void;
  onGoToAnnotate: () => void;
  onNotify: (text: string, tone?: 'info' | 'success' | 'error') => void;
}

type QualityFilter = 'all' | 'flagged' | 'duplicates' | 'low_res';

function slugifyFolder(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

export default function OrganizeView({
  project,
  images,
  imageUrls,
  selectedIds,
  aiSelection,
  onChangeSelectedIds,
  onUpdateProject,
  onUpdateClasses,
  onUpdateImagesBulk,
  onAutoSplit,
  onOpenImage,
  onGoToAnnotate,
  onNotify,
}: OrganizeViewProps) {
  const [activeFolderFilter, setActiveFolderFilter] = useState<string>('__all__');
  const [activeClassFilter, setActiveClassFilter] = useState<string | null>(null);
  const [qualityFilter, setQualityFilter] = useState<QualityFilter>('all');
  const [searchQuery, setSearchQuery] = useState('');

  const [newFolderName, setNewFolderName] = useState('');
  const [newClassName, setNewClassName] = useState('');
  const [newTaskTitle, setNewTaskTitle] = useState('');

  const [dragOverTarget, setDragOverTarget] = useState<string | null>(null);
  const lastClickedIndexRef = useRef<number | null>(null);

  // Split controls
  const [trainPct, setTrainPct] = useState(80);
  const [valPct, setValPct] = useState(10);
  const [testPct, setTestPct] = useState(10);

  // AI Auto-Organize state
  const [autoOrganizing, setAutoOrganizing] = useState(false);
  const [organizeProgress, setOrganizeProgress] = useState<{ done: number; total: number } | null>(
    null
  );
  const organizeAbortRef = useRef<AbortController | null>(null);

  const inspection = useMemo(() => inspectCollection(images), [images]);
  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const classById = useMemo(
    () => new Map(project.classes.map((c) => [c.id, c])),
    [project.classes]
  );

  // Compute all folders (project.folders + any folder present on images)
  const folders = useMemo(() => {
    const set = new Set<string>();
    for (const f of project.folders ?? []) {
      const slug = slugifyFolder(f);
      if (slug && slug !== 'unassigned') set.add(slug);
    }
    for (const img of images) {
      const slug = slugifyFolder(img.folder ?? '');
      if (slug && slug !== 'unassigned') set.add(slug);
    }
    return Array.from(set).sort();
  }, [project.folders, images]);

  const folderCounts = useMemo(() => {
    const map = new Map<string, number>();
    let unassigned = 0;
    for (const img of images) {
      const f = slugifyFolder(img.folder ?? '');
      if (!f || f === 'unassigned') unassigned += 1;
      else map.set(f, (map.get(f) ?? 0) + 1);
    }
    return { map, unassigned };
  }, [images]);

  const classCounts = useMemo(() => {
    const map = new Map<string, number>();
    for (const img of images) {
      if (img.imageClassId) {
        map.set(img.imageClassId, (map.get(img.imageClassId) ?? 0) + 1);
      }
    }
    return map;
  }, [images]);

  const filteredImages = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return images.filter((img) => {
      const folderSlug = slugifyFolder(img.folder ?? '') || 'unassigned';
      if (activeFolderFilter === 'unassigned' && folderSlug !== 'unassigned') return false;
      if (
        activeFolderFilter !== '__all__' &&
        activeFolderFilter !== 'unassigned' &&
        folderSlug !== activeFolderFilter
      ) {
        return false;
      }
      if (activeClassFilter && img.imageClassId !== activeClassFilter) return false;

      if (qualityFilter === 'flagged' && !inspection.flaggedIds.has(img.id)) return false;
      if (qualityFilter === 'duplicates' && !inspection.duplicateIds.has(img.id)) return false;
      if (qualityFilter === 'low_res' && !inspection.lowResIds.has(img.id)) return false;

      if (q) {
        const clsName = img.imageClassId ? classById.get(img.imageClassId)?.name ?? '' : '';
        const haystack = `${img.fileName} ${folderSlug} ${img.caption} ${img.tags.join(' ')} ${clsName}`.toLowerCase();
        if (!haystack.includes(q)) return false;
      }
      return true;
    });
  }, [
    images,
    activeFolderFilter,
    activeClassFilter,
    qualityFilter,
    searchQuery,
    inspection,
    classById,
  ]);

  // Per-folder split distribution for right rail
  const folderSplitStats = useMemo(() => {
    const rows: Array<{
      folder: string;
      train: number;
      val: number;
      test: number;
      total: number;
    }> = [];
    const groups = new Map<string, { train: number; val: number; test: number }>();

    for (const img of images) {
      const key = slugifyFolder(img.folder ?? '') || 'unassigned';
      const entry = groups.get(key) ?? { train: 0, val: 0, test: 0 };
      entry[img.split] += 1;
      groups.set(key, entry);
    }

    for (const [folder, counts] of Array.from(groups.entries()).sort((a, b) =>
      a[0].localeCompare(b[0])
    )) {
      rows.push({
        folder,
        ...counts,
        total: counts.train + counts.val + counts.test,
      });
    }
    return rows;
  }, [images]);

  const checklist = project.gapChecklist ?? [];
  const completedTasks = checklist.filter((c) => c.completed).length;

  const handleToggleSelect = (imageId: string, index: number, shiftKey: boolean) => {
    if (shiftKey && lastClickedIndexRef.current !== null) {
      const start = Math.min(lastClickedIndexRef.current, index);
      const end = Math.max(lastClickedIndexRef.current, index);
      const rangeIds = filteredImages.slice(start, end + 1).map((i) => i.id);
      const merged = Array.from(new Set([...selectedIds, ...rangeIds]));
      onChangeSelectedIds(merged);
    } else {
      if (selectedSet.has(imageId)) {
        onChangeSelectedIds(selectedIds.filter((id) => id !== imageId));
      } else {
        onChangeSelectedIds([...selectedIds, imageId]);
      }
      lastClickedIndexRef.current = index;
    }
  };

  const handleSelectAllVisible = () => {
    const visibleIds = filteredImages.map((i) => i.id);
    const allSelected = visibleIds.length > 0 && visibleIds.every((id) => selectedSet.has(id));
    if (allSelected) {
      const visibleSet = new Set(visibleIds);
      onChangeSelectedIds(selectedIds.filter((id) => !visibleSet.has(id)));
    } else {
      onChangeSelectedIds(Array.from(new Set([...selectedIds, ...visibleIds])));
    }
  };

  const handleCreateFolder = () => {
    const slug = slugifyFolder(newFolderName);
    if (!slug || slug === 'unassigned') return;
    if (!folders.includes(slug)) {
      onUpdateProject({ folders: [...folders, slug] });
      onNotify(`Created folder "${slug}".`, 'success');
    }
    setNewFolderName('');
  };

  const handleDeleteFolder = (folderSlug: string) => {
    const nextFolders = folders.filter((f) => f !== folderSlug);
    onUpdateProject({ folders: nextFolders });
    const affected = images
      .filter((i) => slugifyFolder(i.folder ?? '') === folderSlug)
      .map((i) => ({ imageId: i.id, patch: { folder: 'unassigned' } }));
    if (affected.length > 0) {
      void onUpdateImagesBulk(
        affected,
        `Deleted folder "${folderSlug}" and moved ${affected.length} image${affected.length === 1 ? '' : 's'} to unassigned.`
      );
    } else {
      onNotify(`Removed empty folder "${folderSlug}".`, 'info');
    }
    if (activeFolderFilter === folderSlug) setActiveFolderFilter('__all__');
  };

  const handleCreateClass = () => {
    const name = newClassName.trim();
    if (!name) return;
    const exists = project.classes.some((c) => c.name.toLowerCase() === name.toLowerCase());
    if (exists) {
      onNotify(`Class "${name}" already exists.`, 'info');
      setNewClassName('');
      return;
    }
    const color = CLASS_PALETTE[project.classes.length % CLASS_PALETTE.length];
    const classId = generateId('cls');
    const newClass: LabelClass = {
      id: classId,
      name,
      color,
      visible: true,
      objects: [
        {
          id: generateId('obj'),
          classId,
          name: 'Default',
          color: deriveObjectColor(color, 0),
          visible: true,
        },
      ],
    };
    onUpdateClasses([...project.classes, newClass]);
    setNewClassName('');
    onNotify(`Added class "${name}".`, 'success');
  };

  const handleMoveToFolder = (targetIds: string[], folderSlug: string) => {
    if (targetIds.length === 0) return;
    if (folderSlug !== 'unassigned' && !folders.includes(folderSlug)) {
      onUpdateProject({ folders: [...folders, folderSlug] });
    }
    void onUpdateImagesBulk(
      targetIds.map((imageId) => ({ imageId, patch: { folder: folderSlug } })),
      `Moved ${targetIds.length} image${targetIds.length === 1 ? '' : 's'} to "${folderSlug}".`
    );
  };

  const handleAssignClass = (targetIds: string[], classId: string | null) => {
    if (targetIds.length === 0) return;
    const clsName = classId ? classById.get(classId)?.name ?? 'class' : 'unassigned';
    void onUpdateImagesBulk(
      targetIds.map((imageId) => ({ imageId, patch: { imageClassId: classId } })),
      classId
        ? `Assigned ${targetIds.length} image${targetIds.length === 1 ? '' : 's'} to class "${clsName}".`
        : `Cleared class assignment on ${targetIds.length} image${targetIds.length === 1 ? '' : 's'}.`
    );
  };

  const handleAssignSplit = (targetIds: string[], split: SplitType) => {
    if (targetIds.length === 0) return;
    void onUpdateImagesBulk(
      targetIds.map((imageId) => ({ imageId, patch: { split } })),
      `Assigned ${targetIds.length} image${targetIds.length === 1 ? '' : 's'} to ${split}.`
    );
  };

  // HTML5 Drag & Drop helpers
  const handleCardDragStart = (e: React.DragEvent, imageId: string) => {
    const dragIds = selectedSet.has(imageId) && selectedIds.length > 0 ? selectedIds : [imageId];
    e.dataTransfer.setData('application/x-reticle-image-ids', JSON.stringify(dragIds));
    e.dataTransfer.effectAllowed = 'move';
  };

  const extractDraggedIds = (e: React.DragEvent): string[] => {
    try {
      const raw = e.dataTransfer.getData('application/x-reticle-image-ids');
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.map(String) : [];
    } catch {
      return [];
    }
  };

  // AI Auto-Organize (batched up to 8 images per request)
  const handleCancelAutoOrganize = () => {
    organizeAbortRef.current?.abort();
    organizeAbortRef.current = null;
    setAutoOrganizing(false);
    setOrganizeProgress(null);
  };

  const handleRunAutoOrganize = async () => {
    const targets = selectedIds.length > 0
      ? images.filter((i) => selectedSet.has(i.id))
      : images;

    if (targets.length === 0) {
      onNotify('No images available to organize.', 'error');
      return;
    }

    organizeAbortRef.current?.abort();
    const controller = new AbortController();
    organizeAbortRef.current = controller;

    setAutoOrganizing(true);
    setOrganizeProgress({ done: 0, total: targets.length });

    try {
      const BATCH_SIZE = 8;
      const allAssignments: Array<{ imageId: string; folder: string; className?: string }> = [];
      let knownFolders = [...folders];
      const classesDraft: LabelClass[] = project.classes.map((c) => ({
        ...c,
        objects: [...c.objects],
      }));
      let classesMutated = false;

      for (let offset = 0; offset < targets.length; offset += BATCH_SIZE) {
        if (controller.signal.aborted) throw new DOMException('Cancelled', 'AbortError');
        const chunk = targets.slice(offset, offset + BATCH_SIZE);
        const items: Array<{
          imageId: string;
          fileName: string;
          caption?: string;
          imageBase64: string;
          mimeType: string;
        }> = [];

        for (const img of chunk) {
          const src = imageUrls[img.id] || img.seedUrl;
          if (!src) continue;
          const encoded = await prepareImageForAI(src, 448);
          items.push({
            imageId: img.id,
            fileName: img.fileName,
            caption: img.caption,
            imageBase64: encoded.imageBase64,
            mimeType: encoded.mimeType,
          });
        }

        if (items.length === 0) continue;

        const res = await fetch('/api/ai/organize', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            targetFormat: project.targetFormat ?? 'general',
            existingFolders: knownFolders,
            existingClasses: classesDraft.map((c) => c.name),
            items,
            provider: aiSelection.provider,
            model: aiSelection.model,
            systemPrompt: aiSelection.systemPrompt,
          }),
          signal: controller.signal,
        });

        const raw = await res.text();
        const data = JSON.parse(raw) as {
          assignments?: Array<{ imageId: string; folder: string; className?: string }>;
          error?: string;
        };

        if (!res.ok) {
          throw new Error(data.error || `Auto-organize failed (HTTP ${res.status}).`);
        }

        for (const asgn of data.assignments ?? []) {
          allAssignments.push(asgn);
          if (asgn.folder && asgn.folder !== 'unassigned' && !knownFolders.includes(asgn.folder)) {
            knownFolders = [...knownFolders, asgn.folder];
          }
        }

        setOrganizeProgress({
          done: Math.min(targets.length, offset + chunk.length),
          total: targets.length,
        });
      }

      if (allAssignments.length === 0) {
        onNotify('AI did not return any folder assignments.', 'info');
        return;
      }

      const patches: Array<{ imageId: string; patch: Partial<DatasetImage> }> = [];
      for (const asgn of allAssignments) {
        const patch: Partial<DatasetImage> = { folder: asgn.folder };
        if (asgn.className && project.targetFormat === 'classification') {
          let cls = classesDraft.find(
            (c) => c.name.toLowerCase() === asgn.className!.toLowerCase()
          );
          if (!cls) {
            const color = CLASS_PALETTE[classesDraft.length % CLASS_PALETTE.length];
            const classId = generateId('cls');
            cls = {
              id: classId,
              name: asgn.className,
              color,
              visible: true,
              objects: [
                {
                  id: generateId('obj'),
                  classId,
                  name: 'Default',
                  color: deriveObjectColor(color, 0),
                  visible: true,
                },
              ],
            };
            classesDraft.push(cls);
            classesMutated = true;
          }
          patch.imageClassId = cls.id;
        }
        patches.push({ imageId: asgn.imageId, patch });
      }

      if (classesMutated) {
        onUpdateClasses(classesDraft);
      }
      onUpdateProject({ folders: knownFolders });
      await onUpdateImagesBulk(
        patches,
        `AI organized ${patches.length} image${patches.length === 1 ? '' : 's'} into ${knownFolders.length} folder${knownFolders.length === 1 ? '' : 's'}.`
      );
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        onNotify(err instanceof Error ? err.message : 'Auto-organize failed.', 'error');
      }
    } finally {
      if (organizeAbortRef.current === controller) {
        organizeAbortRef.current = null;
        setAutoOrganizing(false);
        setOrganizeProgress(null);
      }
    }
  };

  // Checklist interactions
  const handleToggleChecklistItem = (id: string) => {
    const next = checklist.map((item) =>
      item.id === id ? { ...item, completed: !item.completed } : item
    );
    onUpdateProject({ gapChecklist: next });
  };

  const handleAddChecklistItem = () => {
    const title = newTaskTitle.trim();
    if (!title) return;
    const item: GapChecklistItem = {
      id: generateId('gap'),
      title,
      description: 'Custom curation task',
      priority: 'medium',
      target: 'Manual',
      completed: false,
    };
    onUpdateProject({ gapChecklist: [...checklist, item] });
    setNewTaskTitle('');
  };

  const handleDeleteChecklistItem = (id: string) => {
    onUpdateProject({ gapChecklist: checklist.filter((item) => item.id !== id) });
  };

  const handleApplySplitNumbers = () => {
    const t = Math.max(0, Math.min(100, Math.round(trainPct)));
    const v = Math.max(0, Math.min(100 - t, Math.round(valPct)));
    const te = Math.max(0, 100 - t - v);
    setTrainPct(t);
    setValPct(v);
    setTestPct(te);
    onAutoSplit(t, v, te);
  };

  return (
    <div className="flex-1 flex flex-col min-h-0 overflow-hidden bg-[#0B0D10]">
      {/* Subheader Bar */}
      <div className="shrink-0 px-5 py-2.5 border-b border-[#232834] bg-[#12151B] flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <h1 className="text-sm font-semibold text-[#E8ECF2] whitespace-nowrap">
            Organize &amp; Curate
          </h1>
          <div className="h-4 w-px bg-[#232834]" />
          <div className="flex items-center gap-1 text-[11px]">
            <span className="text-[#8B95A5] mr-1">Target:</span>
            {([
              { id: null, label: 'General' },
              { id: 'lora', label: 'LoRA' },
              { id: 'classification', label: 'Classification' },
              { id: 'detection', label: 'Detection' },
            ] as Array<{ id: DatasetTargetFormat | null; label: string }>).map((opt) => {
              const active = (project.targetFormat ?? null) === opt.id;
              return (
                <button
                  key={opt.label}
                  onClick={() => onUpdateProject({ targetFormat: opt.id })}
                  className={`px-2 py-1 rounded text-[11px] font-medium transition-colors whitespace-nowrap ${
                    active
                      ? 'bg-[#38BDF8]/15 text-[#38BDF8]'
                      : 'text-[#8B95A5] hover:text-[#E8ECF2] hover:bg-[#181C24]'
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {autoOrganizing ? (
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-[#181C24] border border-[#38BDF8]/30 text-xs text-[#E8ECF2]">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[#38BDF8]" />
              <span className="tabular-nums">
                Organizing {organizeProgress?.done ?? 0}/{organizeProgress?.total ?? 0}...
              </span>
              <button
                onClick={handleCancelAutoOrganize}
                className="text-[#FB7185] hover:underline ml-1"
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              onClick={() => void handleRunAutoOrganize()}
              disabled={images.length === 0}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] disabled:opacity-40 text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
            >
              <Sparkles className="w-3.5 h-3.5 text-[#38BDF8]" />
              <span>
                {selectedIds.length > 0
                  ? `Auto-Organize (${selectedIds.length})`
                  : 'Auto-Organize with AI'}
              </span>
            </button>
          )}

          <button
            onClick={onGoToAnnotate}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#38BDF8] hover:bg-[#56CCF9] text-[#0B0D10] text-xs font-semibold transition-colors whitespace-nowrap"
          >
            <span>Annotate &amp; Caption</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* 3-Column Body */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Left Rail: Folders & Image Classes */}
        <aside className="w-60 shrink-0 border-r border-[#232834] bg-[#12151B] flex flex-col overflow-y-auto">
          {/* Folders Section */}
          <div className="p-3 space-y-2 border-b border-[#232834]">
            <div className="flex items-center justify-between px-1">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#8B95A5]">
                Folders
              </span>
              <span className="text-[10px] text-[#8B95A5]">Drop to move</span>
            </div>

            <div className="space-y-0.5">
              <button
                onClick={() => {
                  setActiveFolderFilter('__all__');
                  setActiveClassFilter(null);
                }}
                className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded text-xs transition-colors ${
                  activeFolderFilter === '__all__' && !activeClassFilter
                    ? 'bg-[#38BDF8]/15 text-[#38BDF8] font-medium'
                    : 'text-[#CBD5E1] hover:bg-[#181C24]'
                }`}
              >
                <span className="flex items-center gap-2 truncate">
                  <Folder className="w-3.5 h-3.5 shrink-0 opacity-75" />
                  <span className="truncate">All images</span>
                </span>
                <span className="text-[11px] font-mono tabular-nums opacity-75">
                  {images.length}
                </span>
              </button>

              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOverTarget('folder:unassigned');
                }}
                onDragLeave={() => setDragOverTarget(null)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOverTarget(null);
                  handleMoveToFolder(extractDraggedIds(e), 'unassigned');
                }}
                className={`rounded transition-colors ${
                  dragOverTarget === 'folder:unassigned'
                    ? 'ring-1 ring-[#38BDF8] bg-[#38BDF8]/10'
                    : ''
                }`}
              >
                <button
                  onClick={() => {
                    setActiveFolderFilter('unassigned');
                    setActiveClassFilter(null);
                  }}
                  className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded text-xs transition-colors ${
                    activeFolderFilter === 'unassigned'
                      ? 'bg-[#38BDF8]/15 text-[#38BDF8] font-medium'
                      : 'text-[#8B95A5] hover:text-[#E8ECF2] hover:bg-[#181C24]'
                  }`}
                >
                  <span className="flex items-center gap-2 truncate">
                    <Folder className="w-3.5 h-3.5 shrink-0 opacity-60" />
                    <span className="truncate">unassigned</span>
                  </span>
                  <span className="text-[11px] font-mono tabular-nums opacity-75">
                    {folderCounts.unassigned}
                  </span>
                </button>
              </div>

              {folders.map((folder) => {
                const count = folderCounts.map.get(folder) ?? 0;
                const isActive = activeFolderFilter === folder;
                const isDragOver = dragOverTarget === `folder:${folder}`;
                return (
                  <div
                    key={folder}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDragOverTarget(`folder:${folder}`);
                    }}
                    onDragLeave={() => setDragOverTarget(null)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDragOverTarget(null);
                      handleMoveToFolder(extractDraggedIds(e), folder);
                    }}
                    className={`group flex items-center gap-1 rounded transition-colors ${
                      isDragOver ? 'ring-1 ring-[#38BDF8] bg-[#38BDF8]/10' : ''
                    }`}
                  >
                    <button
                      onClick={() => {
                        setActiveFolderFilter(folder);
                        setActiveClassFilter(null);
                      }}
                      className={`flex-1 min-w-0 flex items-center justify-between px-2.5 py-1.5 rounded text-xs transition-colors ${
                        isActive
                          ? 'bg-[#38BDF8]/15 text-[#38BDF8] font-medium'
                          : 'text-[#CBD5E1] hover:bg-[#181C24]'
                      }`}
                    >
                      <span className="flex items-center gap-2 truncate">
                        <Folder className="w-3.5 h-3.5 shrink-0 text-[#38BDF8]/70" />
                        <span className="truncate font-mono text-[11px]">{folder}</span>
                      </span>
                      <span className="text-[11px] font-mono tabular-nums opacity-75">{count}</span>
                    </button>
                    <button
                      onClick={() => handleDeleteFolder(folder)}
                      title={`Delete folder ${folder}`}
                      className="opacity-0 group-hover:opacity-100 p-1 text-[#8B95A5] hover:text-[#EF4444] transition-opacity"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                );
              })}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleCreateFolder();
              }}
              className="flex items-center gap-1.5 pt-1"
            >
              <input
                type="text"
                value={newFolderName}
                onChange={(e) => setNewFolderName(e.target.value)}
                placeholder="New folder..."
                className="flex-1 min-w-0 px-2 py-1 rounded bg-[#0B0D10] border border-[#232834] text-xs text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
              />
              <button
                type="submit"
                disabled={!newFolderName.trim()}
                className="p-1.5 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 border border-[#232834] text-[#E8ECF2]"
                title="Create folder"
              >
                <FolderPlus className="w-3.5 h-3.5" />
              </button>
            </form>
          </div>

          {/* Image-Level Classes Section */}
          <div className="p-3 space-y-2">
            <div className="flex items-center justify-between px-1">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#8B95A5]">
                Image Classes
              </span>
              <span className="text-[10px] text-[#8B95A5]">Drop to assign</span>
            </div>

            <div className="space-y-0.5">
              {project.classes.map((cls) => {
                const count = classCounts.get(cls.id) ?? 0;
                const isActive = activeClassFilter === cls.id;
                const isDragOver = dragOverTarget === `class:${cls.id}`;
                return (
                  <div
                    key={cls.id}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDragOverTarget(`class:${cls.id}`);
                    }}
                    onDragLeave={() => setDragOverTarget(null)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDragOverTarget(null);
                      handleAssignClass(extractDraggedIds(e), cls.id);
                    }}
                    className={`rounded transition-colors ${
                      isDragOver ? 'ring-1 ring-[#38BDF8] bg-[#38BDF8]/10' : ''
                    }`}
                  >
                    <button
                      onClick={() =>
                        setActiveClassFilter((prev) => (prev === cls.id ? null : cls.id))
                      }
                      className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded text-xs transition-colors ${
                        isActive
                          ? 'bg-[#38BDF8]/15 text-[#38BDF8] font-medium'
                          : 'text-[#CBD5E1] hover:bg-[#181C24]'
                      }`}
                    >
                      <span className="flex items-center gap-2 truncate">
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{ backgroundColor: cls.color }}
                        />
                        <span className="truncate">{cls.name}</span>
                      </span>
                      <span className="text-[11px] font-mono tabular-nums opacity-75">{count}</span>
                    </button>
                  </div>
                );
              })}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleCreateClass();
              }}
              className="flex items-center gap-1.5 pt-1"
            >
              <input
                type="text"
                value={newClassName}
                onChange={(e) => setNewClassName(e.target.value)}
                placeholder="New class..."
                className="flex-1 min-w-0 px-2 py-1 rounded bg-[#0B0D10] border border-[#232834] text-xs text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
              />
              <button
                type="submit"
                disabled={!newClassName.trim()}
                className="p-1.5 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 border border-[#232834] text-[#E8ECF2]"
                title="Create class"
              >
                <Plus className="w-3.5 h-3.5" />
              </button>
            </form>
          </div>
        </aside>

        {/* Center Contact Sheet */}
        <section className="flex-1 flex flex-col min-w-0 overflow-hidden">
          {/* Filter & Search Toolbar */}
          <div className="shrink-0 px-4 py-2.5 border-b border-[#232834] bg-[#0F1218] flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 flex-1 min-w-[200px]">
              <div className="relative flex-1 max-w-xs">
                <Search className="w-3.5 h-3.5 text-[#8B95A5] absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Filter filename, folder, caption..."
                  className="w-full pl-8 pr-2.5 py-1.5 rounded bg-[#0B0D10] border border-[#232834] text-xs text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
                />
              </div>

              <div className="flex items-center rounded bg-[#0B0D10] border border-[#232834] p-0.5 text-[11px]">
                {([
                  { id: 'all', label: 'All', count: images.length },
                  { id: 'flagged', label: 'Flagged', count: inspection.flaggedIds.size },
                  { id: 'duplicates', label: 'Dup', count: inspection.duplicateIds.size },
                  { id: 'low_res', label: 'Low Res', count: inspection.lowResIds.size },
                ] as Array<{ id: QualityFilter; label: string; count: number }>).map((f) => (
                  <button
                    key={f.id}
                    onClick={() => setQualityFilter(f.id)}
                    className={`px-2 py-1 rounded transition-colors whitespace-nowrap tabular-nums ${
                      qualityFilter === f.id
                        ? 'bg-[#181C24] text-[#E8ECF2] font-medium'
                        : 'text-[#8B95A5] hover:text-[#E8ECF2]'
                    }`}
                  >
                    {f.label} {f.count > 0 && f.id !== 'all' ? `(${f.count})` : ''}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex items-center gap-2 text-xs">
              <span className="text-[#8B95A5] tabular-nums">
                {filteredImages.length} shown
              </span>
              <button
                onClick={handleSelectAllVisible}
                disabled={filteredImages.length === 0}
                className="px-2.5 py-1 rounded bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-[11px] text-[#E8ECF2] disabled:opacity-40"
              >
                {filteredImages.length > 0 &&
                filteredImages.every((i) => selectedSet.has(i.id))
                  ? 'Deselect visible'
                  : 'Select visible'}
              </button>
            </div>
          </div>

          {/* Bulk Action Bar */}
          {selectedIds.length > 0 && (
            <div className="shrink-0 px-4 py-2 border-b border-[#38BDF8]/30 bg-[#38BDF8]/10 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-[#38BDF8] tabular-nums">
                  {selectedIds.length} selected
                </span>
                <span className="text-[11px] text-[#8B95A5]">
                  (drag any selected card onto a folder or class, or use bulk controls)
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <select
                  defaultValue=""
                  onChange={(e) => {
                    if (e.target.value) {
                      handleMoveToFolder(selectedIds, e.target.value);
                      e.target.value = '';
                    }
                  }}
                  className="px-2 py-1 rounded bg-[#12151B] border border-[#232834] text-[11px] text-[#E8ECF2] focus:outline-none focus:border-[#38BDF8]"
                >
                  <option value="">Move to folder...</option>
                  <option value="unassigned">unassigned</option>
                  {folders.map((f) => (
                    <option key={f} value={f}>
                      {f}
                    </option>
                  ))}
                </select>

                <select
                  defaultValue=""
                  onChange={(e) => {
                    if (e.target.value === '__clear__') {
                      handleAssignClass(selectedIds, null);
                      e.target.value = '';
                    } else if (e.target.value) {
                      handleAssignClass(selectedIds, e.target.value);
                      e.target.value = '';
                    }
                  }}
                  className="px-2 py-1 rounded bg-[#12151B] border border-[#232834] text-[11px] text-[#E8ECF2] focus:outline-none focus:border-[#38BDF8]"
                >
                  <option value="">Assign class...</option>
                  <option value="__clear__">(Clear class)</option>
                  {project.classes.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>

                <div className="flex items-center rounded bg-[#12151B] border border-[#232834] p-0.5 text-[11px]">
                  {(['train', 'val', 'test'] as SplitType[]).map((sp) => (
                    <button
                      key={sp}
                      onClick={() => handleAssignSplit(selectedIds, sp)}
                      className="px-2 py-0.5 rounded hover:bg-[#181C24] text-[#CBD5E1] capitalize"
                    >
                      {sp}
                    </button>
                  ))}
                </div>

                <button
                  onClick={() => onChangeSelectedIds([])}
                  className="p-1 rounded hover:bg-[#181C24] text-[#8B95A5] hover:text-[#E8ECF2]"
                  title="Clear selection"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          )}

          {/* Contact Sheet Grid */}
          <div className="flex-1 overflow-y-auto p-4 pb-16">
            {filteredImages.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-center text-xs text-[#8B95A5] gap-2">
                <p>No images match the current folder or quality filter.</p>
                <button
                  onClick={() => {
                    setActiveFolderFilter('__all__');
                    setActiveClassFilter(null);
                    setQualityFilter('all');
                    setSearchQuery('');
                  }}
                  className="text-[#38BDF8] hover:underline"
                >
                  Reset filters
                </button>
              </div>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-4 2xl:grid-cols-5 gap-3">
                {filteredImages.map((img, idx) => {
                  const src = imageUrls[img.id] || img.seedUrl;
                  const isSelected = selectedSet.has(img.id);
                  const flags = inspection.flagsByImageId.get(img.id);
                  const folderName = slugifyFolder(img.folder ?? '') || 'unassigned';
                  const assignedClass = img.imageClassId
                    ? classById.get(img.imageClassId)
                    : undefined;

                  return (
                    <div
                      key={img.id}
                      draggable
                      onDragStart={(e) => handleCardDragStart(e, img.id)}
                      onClick={(e) => handleToggleSelect(img.id, idx, e.shiftKey)}
                      onDoubleClick={() =>
                        onOpenImage(
                          img.id,
                          project.targetFormat === 'lora' ? 'caption' : 'geometry'
                        )
                      }
                      className={`group rounded-lg bg-[#12151B] border overflow-hidden cursor-pointer select-none transition-colors ${
                        isSelected
                          ? 'border-[#38BDF8] ring-1 ring-[#38BDF8]/40'
                          : 'border-[#232834] hover:border-[#323949]'
                      }`}
                    >
                      <div className="relative aspect-[4/3] bg-[#0B0D10] overflow-hidden">
                        {src ? (
                          <img
                            src={src}
                            alt={img.fileName}
                            loading="lazy"
                            className="w-full h-full object-cover"
                          />
                        ) : (
                          <div className="w-full h-full flex items-center justify-center text-[11px] text-[#5B6577]">
                            No preview
                          </div>
                        )}

                        {/* Selection Checkbox */}
                        <div className="absolute top-2 left-2">
                          <div
                            className={`w-5 h-5 rounded flex items-center justify-center transition-colors ${
                              isSelected
                                ? 'bg-[#38BDF8] text-[#0B0D10]'
                                : 'bg-[#0B0D10]/70 text-[#8B95A5] opacity-75 group-hover:opacity-100'
                            }`}
                          >
                            {isSelected ? (
                              <Check className="w-3.5 h-3.5 stroke-[2.5]" />
                            ) : (
                              <Square className="w-3.5 h-3.5" />
                            )}
                          </div>
                        </div>

                        {/* Quick Open button on hover */}
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onOpenImage(
                              img.id,
                              project.targetFormat === 'lora' ? 'caption' : 'geometry'
                            );
                          }}
                          className="absolute top-2 right-2 px-2 py-0.5 rounded bg-[#0B0D10]/80 hover:bg-[#38BDF8] text-[#E8ECF2] hover:text-[#0B0D10] text-[10px] font-medium opacity-0 group-hover:opacity-100 transition-opacity"
                        >
                          Open
                        </button>
                      </div>

                      <div className="p-2.5 space-y-1">
                        <div className="flex items-center justify-between gap-1.5">
                          <span
                            className="text-xs font-medium text-[#E8ECF2] truncate"
                            title={img.fileName}
                          >
                            {img.fileName}
                          </span>
                          {flags?.isFlagged && (
                            <span
                              className="shrink-0 inline-flex"
                              title={[
                                flags.isDuplicate ? 'Exact duplicate' : '',
                                flags.isLowRes ? 'Low resolution (<512px)' : '',
                                flags.isExtremeAspect ? 'Extreme aspect ratio' : '',
                              ]
                                .filter(Boolean)
                                .join(' · ')}
                            >
                              <AlertTriangle className="w-3.5 h-3.5 text-[#F59E0B]" />
                            </span>
                          )}
                        </div>

                        <div className="text-[11px] text-[#8B95A5] truncate font-mono tabular-nums">
                          {folderName} · {img.split} · {img.width}×{img.height}
                        </div>

                        {(assignedClass || flags?.isDuplicate || flags?.isLowRes) && (
                          <div className="flex items-center justify-between gap-2 text-[10px] pt-0.5">
                            {assignedClass ? (
                              <span className="inline-flex items-center gap-1 text-[#CBD5E1] truncate">
                                <span
                                  className="w-1.5 h-1.5 rounded-full shrink-0"
                                  style={{ backgroundColor: assignedClass.color }}
                                />
                                <span className="truncate">{assignedClass.name}</span>
                              </span>
                            ) : (
                              <span />
                            )}
                            <span className="text-[#F59E0B] shrink-0">
                              {[
                                flags?.isDuplicate ? 'Dup' : '',
                                flags?.isLowRes ? 'Low-res' : '',
                              ]
                                .filter(Boolean)
                                .join(' · ')}
                            </span>
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </section>

        {/* Right Rail: Split Balancing & Curation Checklist */}
        <aside className="w-72 shrink-0 border-l border-[#232834] bg-[#12151B] flex flex-col overflow-y-auto pb-16">
          {/* Split Balancing */}
          <div className="p-4 space-y-3 border-b border-[#232834]">
            <div className="flex items-center justify-between">
              <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[#8B95A5]">
                Split Balancing
              </h2>
              <span className="text-[10px] text-[#8B95A5] font-mono tabular-nums">
                {images.length} total
              </span>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              {[
                { label: '80/10/10', t: 80, v: 10, te: 10 },
                { label: '70/20/10', t: 70, v: 20, te: 10 },
                { label: '90/10/0', t: 90, v: 10, te: 0 },
              ].map((preset) => (
                <button
                  key={preset.label}
                  onClick={() => {
                    setTrainPct(preset.t);
                    setValPct(preset.v);
                    setTestPct(preset.te);
                    onAutoSplit(preset.t, preset.v, preset.te);
                  }}
                  className="py-1 px-2 rounded bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-[11px] font-mono text-[#CBD5E1] transition-colors"
                >
                  {preset.label}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-3 gap-2">
              <label className="space-y-1">
                <span className="text-[10px] text-[#38BDF8] font-medium">Train %</span>
                <input
                  type="number"
                  min={0}
                  max={100}
                  value={trainPct}
                  onChange={(e) => setTrainPct(Number(e.target.value))}
                  className="w-full px-2 py-1 rounded bg-[#0B0D10] border border-[#232834] text-xs font-mono text-[#E8ECF2] tabular-nums focus:outline-none focus:border-[#38BDF8]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-[#F59E0B] font-medium">Val %</span>
                <input
                  type="number"
                  min={0}
                  max={100}
                  value={valPct}
                  onChange={(e) => setValPct(Number(e.target.value))}
                  className="w-full px-2 py-1 rounded bg-[#0B0D10] border border-[#232834] text-xs font-mono text-[#E8ECF2] tabular-nums focus:outline-none focus:border-[#38BDF8]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-[#A78BFA] font-medium">Test %</span>
                <input
                  type="number"
                  min={0}
                  max={100}
                  value={testPct}
                  onChange={(e) => setTestPct(Number(e.target.value))}
                  className="w-full px-2 py-1 rounded bg-[#0B0D10] border border-[#232834] text-xs font-mono text-[#E8ECF2] tabular-nums focus:outline-none focus:border-[#38BDF8]"
                />
              </label>
            </div>

            <button
              onClick={handleApplySplitNumbers}
              disabled={images.length === 0}
              className="w-full py-1.5 rounded bg-[#181C24] hover:bg-[#232834] border border-[#232834] disabled:opacity-40 text-xs font-medium text-[#E8ECF2] transition-colors"
            >
              Apply Splits
            </button>

            {/* Per-folder split breakdown */}
            {folderSplitStats.length > 0 && (
              <div className="space-y-2 pt-2 border-t border-[#232834]">
                {folderSplitStats.map((row) => {
                  const total = Math.max(1, row.total);
                  return (
                    <div key={row.folder} className="space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-mono text-[#CBD5E1] truncate">{row.folder}</span>
                        <span className="font-mono text-[#8B95A5] tabular-nums shrink-0">
                          {row.train}/{row.val}/{row.test}
                        </span>
                      </div>
                      <div className="h-1.5 rounded-full bg-[#0B0D10] overflow-hidden flex">
                        <div
                          className="bg-[#38BDF8] h-full"
                          style={{ width: `${(row.train / total) * 100}%` }}
                        />
                        <div
                          className="bg-[#F59E0B] h-full"
                          style={{ width: `${(row.val / total) * 100}%` }}
                        />
                        <div
                          className="bg-[#A78BFA] h-full"
                          style={{ width: `${(row.test / total) * 100}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Curation / AI Gap Checklist */}
          <div className="p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[#8B95A5]">
                Curation Checklist
              </h2>
              <span className="text-[11px] font-mono text-[#8B95A5] tabular-nums">
                {completedTasks}/{checklist.length}
              </span>
            </div>

            {checklist.length === 0 ? (
              <p className="text-xs text-[#8B95A5] leading-relaxed">
                Run Collection Analysis to auto-generate gap tasks, or add manual curation tasks below.
              </p>
            ) : (
              <div className="space-y-2">
                {checklist.map((item) => (
                  <div
                    key={item.id}
                    className={`group p-2.5 rounded-md border transition-colors ${
                      item.completed
                        ? 'bg-[#0B0D10]/60 border-[#232834]/60 opacity-70'
                        : 'bg-[#0B0D10] border-[#232834]'
                    }`}
                  >
                    <div className="flex items-start gap-2">
                      <button
                        onClick={() => handleToggleChecklistItem(item.id)}
                        className="mt-0.5 text-[#38BDF8] shrink-0"
                        aria-label="Toggle task completion"
                      >
                        {item.completed ? (
                          <CheckSquare className="w-3.5 h-3.5 text-[#22C55E]" />
                        ) : (
                          <Square className="w-3.5 h-3.5 text-[#8B95A5]" />
                        )}
                      </button>
                      <div className="flex-1 min-w-0">
                        <div
                          className={`text-xs font-medium ${
                            item.completed ? 'line-through text-[#8B95A5]' : 'text-[#E8ECF2]'
                          }`}
                        >
                          {item.title}
                        </div>
                        {item.description && (
                          <p className="text-[11px] text-[#8B95A5] mt-0.5 leading-snug">
                            {item.description}
                          </p>
                        )}
                        <div className="mt-1.5 flex items-center gap-2 text-[10px] font-mono text-[#8B95A5]">
                          <span
                            className={
                              item.priority === 'high'
                                ? 'text-[#FB7185]'
                                : item.priority === 'medium'
                                  ? 'text-[#F59E0B]'
                                  : 'text-[#8B95A5]'
                            }
                          >
                            {item.priority}
                          </span>
                          <span>·</span>
                          <span className="inline-flex items-center gap-1 truncate">
                            <Tag className="w-2.5 h-2.5" />
                            {item.target}
                          </span>
                        </div>
                      </div>
                      <button
                        onClick={() => handleDeleteChecklistItem(item.id)}
                        className="opacity-0 group-hover:opacity-100 p-0.5 text-[#8B95A5] hover:text-[#EF4444]"
                        title="Remove task"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleAddChecklistItem();
              }}
              className="flex items-center gap-1.5 pt-1"
            >
              <input
                type="text"
                value={newTaskTitle}
                onChange={(e) => setNewTaskTitle(e.target.value)}
                placeholder="Add curation task..."
                className="flex-1 min-w-0 px-2 py-1.5 rounded bg-[#0B0D10] border border-[#232834] text-xs text-[#E8ECF2] placeholder:text-[#5B6577] focus:outline-none focus:border-[#38BDF8]"
              />
              <button
                type="submit"
                disabled={!newTaskTitle.trim()}
                className="p-1.5 rounded bg-[#181C24] hover:bg-[#232834] disabled:opacity-40 border border-[#232834] text-[#E8ECF2]"
                title="Add task"
              >
                <Plus className="w-3.5 h-3.5" />
              </button>
            </form>
          </div>
        </aside>
      </div>
    </div>
  );
}
