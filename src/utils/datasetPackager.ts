import JSZip from 'jszip';
import type {
  AnnotateMode,
  DatasetImage,
  DatasetTargetFormat,
  Project,
  SplitType,
  ViewTab,
} from '../types/annotation';
import { getImageBlob } from './db';
import { computePointsBBox, resolveTaxonomy } from './geometry';
import { inspectCollection } from './inspection';
import type { ExportOptions } from './exporters';
import { filterImagesForExport } from './exporters';

export type PreFlightSeverity = 'pass' | 'warning' | 'error';

export interface PreFlightFixTarget {
  tab: ViewTab;
  annotateMode?: AnnotateMode;
  qualityFilter?: 'all' | 'flagged' | 'duplicates' | 'low_res';
  imageId?: string;
}

export interface PreFlightCheck {
  id: string;
  label: string;
  detail: string;
  severity: PreFlightSeverity;
  affectedCount: number;
  fixTarget?: PreFlightFixTarget;
}

export interface PreFlightReport {
  checks: PreFlightCheck[];
  errorCount: number;
  warningCount: number;
  passCount: number;
  readyScore: number;
}

function slugify(raw: string, fallback = 'item'): string {
  const s = raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return s || fallback;
}

function fileExtension(fileName: string, mimeType: string): string {
  const m = /\.([a-zA-Z0-9]+)$/.exec(fileName);
  if (m) return m[1].toLowerCase();
  if (mimeType === 'image/png') return 'png';
  if (mimeType === 'image/webp') return 'webp';
  return 'jpg';
}

function stripExt(fileName: string): string {
  return fileName.replace(/\.[^/.]+$/, '');
}

/**
 * Runs deterministic pre-flight health checks across images, captions, classes, boxes,
 * duplicates, resolution, and split distribution.
 */
export function runPreFlightChecks(
  project: Project,
  images: DatasetImage[],
  focusFormat?: DatasetTargetFormat | null
): PreFlightReport {
  const checks: PreFlightCheck[] = [];
  const inspection = inspectCollection(images);
  const mode = focusFormat ?? project.targetFormat ?? null;

  if (images.length === 0) {
    checks.push({
      id: 'empty_dataset',
      label: 'Dataset has no images',
      detail: 'Import local photos, a folder, or Google Drive files before packaging.',
      severity: 'error',
      affectedCount: 0,
      fixTarget: { tab: 'dataset' },
    });
    return { checks, errorCount: 1, warningCount: 0, passCount: 0, readyScore: 0 };
  }

  // 1. Caption coverage
  const missingCaptions = images.filter((i) => !i.caption.trim());
  const shortCaptions = images.filter(
    (i) => i.caption.trim().length > 0 && i.caption.trim().length < 18
  );
  if (missingCaptions.length > 0) {
    checks.push({
      id: 'missing_captions',
      label: `${missingCaptions.length} image${missingCaptions.length === 1 ? '' : 's'} missing caption`,
      detail:
        mode === 'lora'
          ? 'LoRA fine-tuning expects a paired .txt caption for every training image.'
          : 'Adding captions improves multimodal JSONL and LoRA readiness.',
      severity: mode === 'lora' ? 'error' : 'warning',
      affectedCount: missingCaptions.length,
      fixTarget: { tab: 'annotate', annotateMode: 'caption', imageId: missingCaptions[0].id },
    });
  } else if (shortCaptions.length > 0) {
    checks.push({
      id: 'short_captions',
      label: `${shortCaptions.length} very short caption${shortCaptions.length === 1 ? '' : 's'} (<18 chars)`,
      detail: 'Short captions may under-specify lighting, framing, or background details.',
      severity: 'warning',
      affectedCount: shortCaptions.length,
      fixTarget: { tab: 'annotate', annotateMode: 'caption', imageId: shortCaptions[0].id },
    });
  } else {
    checks.push({
      id: 'captions_ok',
      label: 'All images captioned',
      detail: `${images.length}/${images.length} images have non-empty training captions.`,
      severity: 'pass',
      affectedCount: 0,
    });
  }

  // 2. Trigger word coverage (if set or LoRA mode)
  const trigger = (project.triggerWord ?? '').trim();
  if (trigger) {
    const missingTrigger = images.filter(
      (i) => i.caption.trim().length > 0 && !i.caption.toLowerCase().includes(trigger.toLowerCase())
    );
    if (missingTrigger.length > 0) {
      checks.push({
        id: 'missing_trigger',
        label: `${missingTrigger.length} caption${missingTrigger.length === 1 ? '' : 's'} missing trigger "${trigger}"`,
        detail: 'Use Prefix All in Caption Studio to consistently prepend your LoRA trigger word.',
        severity: mode === 'lora' ? 'warning' : 'warning',
        affectedCount: missingTrigger.length,
        fixTarget: { tab: 'annotate', annotateMode: 'caption', imageId: missingTrigger[0].id },
      });
    } else {
      checks.push({
        id: 'trigger_ok',
        label: `Trigger word "${trigger}" consistent`,
        detail: 'Every captioned image includes the configured LoRA trigger token.',
        severity: 'pass',
        affectedCount: 0,
      });
    }
  }

  // 3. Object annotations / Classification labels depending on target mode
  const unannotated = images.filter(
    (i) => !i.annotations.some((a) => a.source !== 'ai_suggestion')
  );
  const unclassified = images.filter((i) => !i.imageClassId && (!i.folder || i.folder === 'unassigned'));

  if (mode === 'classification') {
    if (unclassified.length > 0) {
      checks.push({
        id: 'unclassified_images',
        label: `${unclassified.length} image${unclassified.length === 1 ? '' : 's'} without class or folder`,
        detail: 'Assign an image class or move into a folder in Organize for clean train/val/test class folders.',
        severity: 'error',
        affectedCount: unclassified.length,
        fixTarget: { tab: 'organize' },
      });
    } else {
      checks.push({
        id: 'classification_ok',
        label: 'All images assigned to a class or folder',
        detail: 'Ready for structured classification ZIP packaging.',
        severity: 'pass',
        affectedCount: 0,
      });
    }
  } else if (mode === 'detection') {
    if (unannotated.length > 0) {
      checks.push({
        id: 'unannotated_detection',
        label: `${unannotated.length} image${unannotated.length === 1 ? '' : 's'} have zero confirmed boxes/polygons`,
        detail: 'YOLO exports will write empty .txt label files (background samples) for unlabeled frames.',
        severity: unannotated.length === images.length ? 'error' : 'warning',
        affectedCount: unannotated.length,
        fixTarget: { tab: 'annotate', annotateMode: 'geometry', imageId: unannotated[0].id },
      });
    } else {
      checks.push({
        id: 'detection_ok',
        label: 'All images contain confirmed object labels',
        detail: `${images.length}/${images.length} images have bounding box or polygon labels.`,
        severity: 'pass',
        affectedCount: 0,
      });
    }
  } else {
    // General mode: surface unannotated gently if partial
    if (unannotated.length > 0 && unannotated.length < images.length) {
      checks.push({
        id: 'partial_annotations',
        label: `${unannotated.length} image${unannotated.length === 1 ? '' : 's'} have no geometry labels`,
        detail: 'Fine for LoRA captioning, or open Annotate to finish labeling for COCO/YOLO.',
        severity: 'warning',
        affectedCount: unannotated.length,
        fixTarget: { tab: 'annotate', annotateMode: 'geometry', imageId: unannotated[0].id },
      });
    }
  }

  // 4. Duplicate image detection
  if (inspection.duplicateIds.size > 0) {
    checks.push({
      id: 'duplicates',
      label: `${inspection.duplicateIds.size} duplicate image${inspection.duplicateIds.size === 1 ? '' : 's'} (${inspection.duplicateGroupCount} group${inspection.duplicateGroupCount === 1 ? '' : 's'})`,
      detail: 'Exact duplicates can cause train/val data leakage or LoRA overfitting.',
      severity: 'warning',
      affectedCount: inspection.duplicateIds.size,
      fixTarget: { tab: 'dataset', qualityFilter: 'duplicates' },
    });
  } else {
    checks.push({
      id: 'duplicates_ok',
      label: 'No exact duplicate files detected',
      detail: 'All hashed images have unique byte fingerprints.',
      severity: 'pass',
      affectedCount: 0,
    });
  }

  // 5. Low-resolution check (<512px short edge)
  if (inspection.lowResIds.size > 0) {
    checks.push({
      id: 'low_resolution',
      label: `${inspection.lowResIds.size} low-resolution image${inspection.lowResIds.size === 1 ? '' : 's'} (<512px)`,
      detail: 'Images smaller than 512px on the shortest edge may introduce upscaling artifacts.',
      severity: 'warning',
      affectedCount: inspection.lowResIds.size,
      fixTarget: { tab: 'dataset', qualityFilter: 'low_res' },
    });
  } else {
    checks.push({
      id: 'resolution_ok',
      label: `Resolution healthy (min ${inspection.minWidth}×${inspection.minHeight})`,
      detail: 'Every image meets the 512px minimum short-edge recommendation.',
      severity: 'pass',
      affectedCount: 0,
    });
  }

  // 6. Split balance check
  const splitCounts: Record<SplitType, number> = { train: 0, val: 0, test: 0 };
  for (const img of images) splitCounts[img.split] += 1;

  if (images.length >= 5 && splitCounts.val === 0 && mode !== 'lora') {
    checks.push({
      id: 'missing_val_split',
      label: 'Validation split is empty (0 val images)',
      detail: 'Use Organize -> Split Balancing (e.g. 80/10/10) to hold out evaluation images.',
      severity: 'warning',
      affectedCount: images.length,
      fixTarget: { tab: 'organize' },
    });
  } else if (splitCounts.train === 0) {
    checks.push({
      id: 'missing_train_split',
      label: 'Training split is empty (0 train images)',
      detail: 'Assign at least a majority of images to train before exporting.',
      severity: 'error',
      affectedCount: images.length,
      fixTarget: { tab: 'organize' },
    });
  } else {
    checks.push({
      id: 'splits_ok',
      label: `Splits configured (${splitCounts.train} train · ${splitCounts.val} val · ${splitCounts.test} test)`,
      detail: 'Images are distributed across active dataset splits.',
      severity: 'pass',
      affectedCount: 0,
    });
  }

  const errorCount = checks.filter((c) => c.severity === 'error').length;
  const warningCount = checks.filter((c) => c.severity === 'warning').length;
  const passCount = checks.filter((c) => c.severity === 'pass').length;
  const readyScore = Math.max(
    0,
    Math.min(100, Math.round(100 - errorCount * 28 - warningCount * 10))
  );

  return { checks, errorCount, warningCount, passCount, readyScore };
}

export interface VirtualTreeEntry {
  path: string;
  kind: 'image' | 'text';
  note?: string;
}

export interface SampleOutputFile {
  id: string;
  fileName: string;
  content: string;
}

export interface TrainingPackagePreview {
  format: DatasetTargetFormat;
  rootFolderName: string;
  totalFiles: number;
  imageCount: number;
  treeLines: string[];
  samples: SampleOutputFile[];
}

export interface LoRAExportConfig {
  triggerWord: string;
  repeats: number;
  resolution: number;
  prefixTriggerIfMissing: boolean;
}

export interface TrainingZipProgress {
  phase: 'collecting' | 'compressing';
  processed: number;
  total: number;
  currentFile?: string;
}

function resolveClassificationLabel(project: Project, img: DatasetImage): string {
  if (img.imageClassId) {
    const cls = project.classes.find((c) => c.id === img.imageClassId);
    if (cls) return cls.name;
  }
  if (img.folder && img.folder !== 'unassigned') {
    return img.folder;
  }
  const firstAnn = img.annotations.find((a) => a.source !== 'ai_suggestion');
  if (firstAnn) {
    const tax = resolveTaxonomy(project.classes, firstAnn.classId, firstAnn.objectId);
    return tax.className;
  }
  return 'unassigned';
}

function buildYoloCategoryList(project: Project): Array<{
  key: string;
  index: number;
  name: string;
}> {
  const list: Array<{ key: string; index: number; name: string }> = [];
  let idx = 0;
  for (const cls of project.classes) {
    for (const obj of cls.objects) {
      const label =
        cls.objects.length === 1 && obj.name.toLowerCase() === 'default'
          ? cls.name
          : `${cls.name}_${obj.name}`;
      list.push({
        key: `${cls.id}::${obj.id}`,
        index: idx++,
        name: slugify(label, `class_${idx}`),
      });
    }
  }
  return list;
}

function formatYoloLinesForImage(
  project: Project,
  img: DatasetImage,
  catMap: Map<string, number>,
  includeAiSuggestions: boolean
): string {
  const anns = img.annotations.filter((a) => includeAiSuggestions || a.source !== 'ai_suggestion');
  const lines: string[] = [];
  const w = Math.max(1, img.width);
  const h = Math.max(1, img.height);

  for (const ann of anns) {
    const catIdx = catMap.get(`${ann.classId}::${ann.objectId}`);
    if (catIdx === undefined) continue;

    let bx = 0;
    let by = 0;
    let bw = 0;
    let bh = 0;

    if (ann.type === 'bbox') {
      bx = ann.x;
      by = ann.y;
      bw = ann.width;
      bh = ann.height;
    } else if (ann.type === 'polygon' || ann.type === 'polyline') {
      const box = computePointsBBox(ann.points);
      bx = box.x;
      by = box.y;
      bw = box.width;
      bh = box.height;
    } else {
      continue;
    }

    if (bw <= 0 || bh <= 0) continue;
    const cx = Math.min(1, Math.max(0, (bx + bw / 2) / w));
    const cy = Math.min(1, Math.max(0, (by + bh / 2) / h));
    const nw = Math.min(1, Math.max(0, bw / w));
    const nh = Math.min(1, Math.max(0, bh / h));

    lines.push(
      `${catIdx} ${cx.toFixed(6)} ${cy.toFixed(6)} ${nw.toFixed(6)} ${nh.toFixed(6)}`
    );
  }
  return lines.join('\n');
}

function buildEffectiveCaption(img: DatasetImage, loraCfg: LoRAExportConfig): string {
  const base = img.caption.trim() || img.shortCaption.trim() || img.tags.join(', ');
  const trigger = loraCfg.triggerWord.trim();
  if (!trigger || !loraCfg.prefixTriggerIfMissing) return base;
  if (!base) return trigger;
  if (base.toLowerCase().includes(trigger.toLowerCase())) return base;
  return `${trigger}, ${base}`;
}

function csvCell(val: string | number): string {
  const s = String(val);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/**
 * Computes the deterministic virtual export tree and sample generated files
 * for LoRA, Image Classification, or YOLO Object Detection ZIP packages.
 */
export function buildTrainingPackagePreview(
  format: DatasetTargetFormat,
  project: Project,
  allImages: DatasetImage[],
  exportOptions: ExportOptions,
  loraConfig: LoRAExportConfig
): TrainingPackagePreview {
  const images = filterImagesForExport(allImages, exportOptions);
  const slug = slugify(project.name, 'reticle_dataset');

  if (format === 'lora') {
    const repeats = Math.max(1, Math.min(100, Math.round(loraConfig.repeats || 10)));
    const triggerSlug = slugify(loraConfig.triggerWord || slug, 'subject');
    const datasetSubdir = `dataset/${repeats}_${triggerSlug}`;

    const treeLines: string[] = [
      `${slug}_lora/`,
      `├── ${datasetSubdir}/ (${images.length} images + ${images.length} .txt captions)`,
    ];

    const previewItems = images.slice(0, 4);
    previewItems.forEach((img, i) => {
      const num = String(i + 1).padStart(4, '0');
      const stem = `${num}_${slugify(stripExt(img.fileName), `img_${num}`)}`;
      const ext = fileExtension(img.fileName, img.mimeType);
      treeLines.push(`│   ├── ${stem}.${ext}`);
      treeLines.push(`│   ├── ${stem}.txt`);
    });
    if (images.length > previewItems.length) {
      treeLines.push(`│   └── ... (+${(images.length - previewItems.length) * 2} more files)`);
    }
    treeLines.push('├── lora_config.toml');
    treeLines.push('├── metadata.jsonl');
    treeLines.push('└── README.md');

    const firstImg = images[0];
    const sampleCaption = firstImg
      ? buildEffectiveCaption(firstImg, loraConfig)
      : `${loraConfig.triggerWord || 'subject'}, high quality studio photo`;

    const toml = [
      `# Reticle Studio — kohya_ss / sd-scripts LoRA Dataset Config`,
      `[general]`,
      `enable_bucket = true`,
      `shuffle_caption = false`,
      `caption_extension = ".txt"`,
      `keep_tokens = ${loraConfig.triggerWord.trim() ? 1 : 0}`,
      ``,
      `[[datasets]]`,
      `resolution = ${loraConfig.resolution || 1024}`,
      `batch_size = 1`,
      ``,
      `  [[datasets.subsets]]`,
      `  image_dir = "./${datasetSubdir}"`,
      `  num_repeats = ${repeats}`,
      `  class_tokens = "${loraConfig.triggerWord.trim() || triggerSlug}"`,
    ].join('\n');

    const jsonlLines = images.slice(0, 8).map((img, i) => {
      const num = String(i + 1).padStart(4, '0');
      const stem = `${num}_${slugify(stripExt(img.fileName), `img_${num}`)}`;
      const ext = fileExtension(img.fileName, img.mimeType);
      return JSON.stringify({
        file_name: `${datasetSubdir}/${stem}.${ext}`,
        text: buildEffectiveCaption(img, loraConfig),
        tags: img.tags,
        folder: img.folder || 'unassigned',
        width: img.width,
        height: img.height,
      });
    });

    const readme = [
      `# ${project.name} — LoRA Fine-Tuning Dataset`,
      ``,
      `- **Images**: ${images.length}`,
      `- **Trigger Word**: \`${loraConfig.triggerWord.trim() || '(none)'}\``,
      `- **Target Resolution**: ${loraConfig.resolution || 1024}px`,
      `- **Folder Repeats**: ${repeats}`,
      `- **Exported**: ${new Date().toISOString()}`,
      ``,
      `## Usage`,
      `Extract this archive and point kohya_ss, sd-scripts, OneTrainer, or ai-toolkit to \`lora_config.toml\` or \`${datasetSubdir}/\`.`,
    ].join('\n');

    return {
      format,
      rootFolderName: `${slug}_lora`,
      totalFiles: images.length * 2 + 3,
      imageCount: images.length,
      treeLines,
      samples: [
        {
          id: 'caption_txt',
          fileName: firstImg
            ? `0001_${slugify(stripExt(firstImg.fileName), 'img_0001')}.txt`
            : '0001_sample.txt',
          content: sampleCaption || '(empty caption)',
        },
        { id: 'lora_config', fileName: 'lora_config.toml', content: toml },
        {
          id: 'metadata_jsonl',
          fileName: 'metadata.jsonl',
          content: jsonlLines.join('\n') || '{}',
        },
        { id: 'readme', fileName: 'README.md', content: readme },
      ],
    };
  }

  if (format === 'classification') {
    const classCounts = new Map<string, Record<SplitType, number>>();
    for (const img of images) {
      const label = slugify(resolveClassificationLabel(project, img), 'unassigned');
      const entry = classCounts.get(label) ?? { train: 0, val: 0, test: 0 };
      entry[img.split] += 1;
      classCounts.set(label, entry);
    }

    const treeLines: string[] = [`${slug}_classification/`];
    for (const split of exportOptions.splits) {
      const splitImgs = images.filter((i) => i.split === split);
      treeLines.push(`├── ${split}/ (${splitImgs.length} images)`);
      const labelsInSplit = Array.from(classCounts.entries()).filter(([, c]) => c[split] > 0);
      labelsInSplit.slice(0, 5).forEach(([clsSlug, counts], idx) => {
        const branch = idx === Math.min(labelsInSplit.length, 5) - 1 ? '└──' : '├──';
        treeLines.push(`│   ${branch} ${clsSlug}/ (${counts[split]} files)`);
      });
      if (labelsInSplit.length > 5) {
        treeLines.push(`│   └── ... (+${labelsInSplit.length - 5} more class folders)`);
      }
    }
    treeLines.push('├── labels.csv');
    treeLines.push('├── metadata.json');
    treeLines.push('└── README.md');

    const csvHeader = 'file_path,file_name,class_label,split,width,height,caption';
    const csvRows = images.slice(0, 12).map((img, i) => {
      const clsSlug = slugify(resolveClassificationLabel(project, img), 'unassigned');
      const ext = fileExtension(img.fileName, img.mimeType);
      const fname = `${String(i + 1).padStart(4, '0')}_${slugify(stripExt(img.fileName), 'img')}.${ext}`;
      return [
        `${img.split}/${clsSlug}/${fname}`,
        fname,
        clsSlug,
        img.split,
        img.width,
        img.height,
        img.caption,
      ]
        .map(csvCell)
        .join(',');
    });

    const metaJson = JSON.stringify(
      {
        dataset: project.name,
        task: 'image_classification',
        exported_at: new Date().toISOString(),
        total_images: images.length,
        classes: Array.from(classCounts.entries()).map(([name, splits]) => ({
          name,
          total: splits.train + splits.val + splits.test,
          splits,
        })),
      },
      null,
      2
    );

    const readme = [
      `# ${project.name} — Image Classification Dataset`,
      ``,
      `- **Images**: ${images.length}`,
      `- **Classes**: ${classCounts.size}`,
      `- **Splits**: ${exportOptions.splits.join(', ')}`,
      ``,
      `Compatible with PyTorch \`ImageFolder\`, timm, Hugging Face \`imagefolder\`, and Keras \`image_dataset_from_directory\`.`,
    ].join('\n');

    return {
      format,
      rootFolderName: `${slug}_classification`,
      totalFiles: images.length + 3,
      imageCount: images.length,
      treeLines,
      samples: [
        {
          id: 'labels_csv',
          fileName: 'labels.csv',
          content: [csvHeader, ...csvRows].join('\n'),
        },
        { id: 'metadata_json', fileName: 'metadata.json', content: metaJson },
        { id: 'readme', fileName: 'README.md', content: readme },
      ],
    };
  }

  // YOLO Object Detection
  const yoloCats = buildYoloCategoryList(project);
  const catMap = new Map(yoloCats.map((c) => [c.key, c.index]));

  const treeLines: string[] = [`${slug}_yolo/`];
  treeLines.push('├── images/');
  for (const sp of exportOptions.splits) {
    const cnt = images.filter((i) => i.split === sp).length;
    treeLines.push(`│   ├── ${sp}/ (${cnt} images)`);
  }
  treeLines.push('├── labels/');
  for (const sp of exportOptions.splits) {
    const cnt = images.filter((i) => i.split === sp).length;
    treeLines.push(`│   ├── ${sp}/ (${cnt} .txt label files)`);
  }
  treeLines.push('├── data.yaml');
  treeLines.push('└── README.md');

  const yamlLines = [
    `# Reticle Studio — Ultralytics YOLO Dataset Configuration`,
    `path: .`,
    `train: images/train`,
    `val: images/val`,
    ...(exportOptions.splits.includes('test') ? [`test: images/test`] : []),
    ``,
    `nc: ${yoloCats.length}`,
    `names:`,
    ...yoloCats.map((c) => `  ${c.index}: ${c.name}`),
  ];

  const sampleImg =
    images.find((i) => i.annotations.some((a) => a.source !== 'ai_suggestion')) ?? images[0];
  const sampleLabelTxt = sampleImg
    ? formatYoloLinesForImage(project, sampleImg, catMap, exportOptions.includeAiSuggestions) ||
      '# (no bounding boxes or polygons on this image)'
    : '# class_id x_center y_center width height';

  const readme = [
    `# ${project.name} — YOLO Object Detection Dataset`,
    ``,
    `- **Images**: ${images.length}`,
    `- **Classes (${yoloCats.length})**: ${yoloCats.map((c) => c.name).join(', ')}`,
    `- **Coordinate Format**: Normalized \`class_id x_center y_center width height\` (polygons converted to tight bounding boxes).`,
    ``,
    `## Train with Ultralytics`,
    `\`\`\`bash`,
    `yolo detect train data=data.yaml model=yolo11n.pt epochs=100 imgsz=640`,
    `\`\`\``,
  ].join('\n');

  return {
    format,
    rootFolderName: `${slug}_yolo`,
    totalFiles: images.length * 2 + 2,
    imageCount: images.length,
    treeLines,
    samples: [
      { id: 'data_yaml', fileName: 'data.yaml', content: yamlLines.join('\n') },
      {
        id: 'sample_label',
        fileName: sampleImg
          ? `labels/${sampleImg.split}/${slugify(stripExt(sampleImg.fileName), 'img')}.txt`
          : 'labels/train/sample.txt',
        content: sampleLabelTxt,
      },
      { id: 'readme', fileName: 'README.md', content: readme },
    ],
  };
}

async function resolveImageBlob(
  img: DatasetImage,
  imageUrls: Record<string, string>
): Promise<Blob | null> {
  const stored = await getImageBlob(img.id);
  if (stored) return stored;
  const src = imageUrls[img.id] || img.seedUrl;
  if (!src) return null;
  const resp = await fetch(src);
  if (!resp.ok) return null;
  return resp.blob();
}

/**
 * Generates a complete training-ready ZIP Blob for LoRA, Classification, or YOLO formats.
 */
export async function generateTrainingPackageZip(params: {
  format: DatasetTargetFormat;
  project: Project;
  allImages: DatasetImage[];
  imageUrls: Record<string, string>;
  exportOptions: ExportOptions;
  loraConfig: LoRAExportConfig;
  onProgress?: (progress: TrainingZipProgress) => void;
  signal?: AbortSignal;
}): Promise<{ blob: Blob; fileName: string; fileCount: number; skippedImages: number }> {
  const {
    format,
    project,
    allImages,
    imageUrls,
    exportOptions,
    loraConfig,
    onProgress,
    signal,
  } = params;

  const images = filterImagesForExport(allImages, exportOptions);
  const preview = buildTrainingPackagePreview(
    format,
    project,
    allImages,
    exportOptions,
    loraConfig
  );
  const zip = new JSZip();
  const root = zip.folder(preview.rootFolderName) ?? zip;

  let fileCount = 0;
  let skippedImages = 0;

  if (format === 'lora') {
    const repeats = Math.max(1, Math.min(100, Math.round(loraConfig.repeats || 10)));
    const triggerSlug = slugify(
      loraConfig.triggerWord || slugify(project.name, 'subject'),
      'subject'
    );
    const datasetSubdir = `dataset/${repeats}_${triggerSlug}`;
    const jsonlRows: string[] = [];

    for (let i = 0; i < images.length; i++) {
      if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');
      const img = images[i];
      onProgress?.({
        phase: 'collecting',
        processed: i + 1,
        total: images.length,
        currentFile: img.fileName,
      });

      const blob = await resolveImageBlob(img, imageUrls);
      if (!blob) {
        skippedImages += 1;
        continue;
      }

      const num = String(i + 1).padStart(4, '0');
      const stem = `${num}_${slugify(stripExt(img.fileName), `img_${num}`)}`;
      const ext = fileExtension(img.fileName, img.mimeType);
      const caption = buildEffectiveCaption(img, loraConfig);

      root.file(`${datasetSubdir}/${stem}.${ext}`, blob);
      root.file(`${datasetSubdir}/${stem}.txt`, caption);
      fileCount += 2;

      jsonlRows.push(
        JSON.stringify({
          file_name: `${datasetSubdir}/${stem}.${ext}`,
          text: caption,
          tags: img.tags,
          folder: img.folder || 'unassigned',
          width: img.width,
          height: img.height,
        })
      );
    }

    const tomlSample = preview.samples.find((s) => s.id === 'lora_config')?.content ?? '';
    const readmeSample = preview.samples.find((s) => s.id === 'readme')?.content ?? '';
    root.file('lora_config.toml', tomlSample);
    root.file('metadata.jsonl', jsonlRows.join('\n'));
    root.file('README.md', readmeSample);
    fileCount += 3;
  } else if (format === 'classification') {
    const csvRows: string[] = ['file_path,file_name,class_label,split,width,height,caption'];

    for (let i = 0; i < images.length; i++) {
      if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');
      const img = images[i];
      onProgress?.({
        phase: 'collecting',
        processed: i + 1,
        total: images.length,
        currentFile: img.fileName,
      });

      const blob = await resolveImageBlob(img, imageUrls);
      if (!blob) {
        skippedImages += 1;
        continue;
      }

      const clsSlug = slugify(resolveClassificationLabel(project, img), 'unassigned');
      const ext = fileExtension(img.fileName, img.mimeType);
      const fname = `${String(i + 1).padStart(4, '0')}_${slugify(stripExt(img.fileName), 'img')}.${ext}`;
      const relPath = `${img.split}/${clsSlug}/${fname}`;

      root.file(relPath, blob);
      fileCount += 1;
      csvRows.push(
        [relPath, fname, clsSlug, img.split, img.width, img.height, img.caption]
          .map(csvCell)
          .join(',')
      );
    }

    const metaSample = preview.samples.find((s) => s.id === 'metadata_json')?.content ?? '{}';
    const readmeSample = preview.samples.find((s) => s.id === 'readme')?.content ?? '';
    root.file('labels.csv', csvRows.join('\n'));
    root.file('metadata.json', metaSample);
    root.file('README.md', readmeSample);
    fileCount += 3;
  } else {
    // YOLO Object Detection
    const yoloCats = buildYoloCategoryList(project);
    const catMap = new Map(yoloCats.map((c) => [c.key, c.index]));

    for (let i = 0; i < images.length; i++) {
      if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');
      const img = images[i];
      onProgress?.({
        phase: 'collecting',
        processed: i + 1,
        total: images.length,
        currentFile: img.fileName,
      });

      const blob = await resolveImageBlob(img, imageUrls);
      if (!blob) {
        skippedImages += 1;
        continue;
      }

      const num = String(i + 1).padStart(4, '0');
      const stem = `${num}_${slugify(stripExt(img.fileName), `img_${num}`)}`;
      const ext = fileExtension(img.fileName, img.mimeType);
      const labelTxt = formatYoloLinesForImage(
        project,
        img,
        catMap,
        exportOptions.includeAiSuggestions
      );

      root.file(`images/${img.split}/${stem}.${ext}`, blob);
      root.file(`labels/${img.split}/${stem}.txt`, labelTxt);
      fileCount += 2;
    }

    const yamlSample = preview.samples.find((s) => s.id === 'data_yaml')?.content ?? '';
    const readmeSample = preview.samples.find((s) => s.id === 'readme')?.content ?? '';
    root.file('data.yaml', yamlSample);
    root.file('README.md', readmeSample);
    fileCount += 2;
  }

  onProgress?.({ phase: 'compressing', processed: images.length, total: images.length });
  const zipBlob = await zip.generateAsync({ type: 'blob', compression: 'DEFLATE' });

  return {
    blob: zipBlob,
    fileName: `${preview.rootFolderName}.zip`,
    fileCount,
    skippedImages,
  };
}
