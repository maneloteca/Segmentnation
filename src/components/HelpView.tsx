import { useMemo, useState } from 'react';
import {
  Search,
  X,
  ArrowRight,
  MousePointer2,
  Square,
  Pentagon,
  Waypoints,
  Plus,
  Hand,
  Crop,
  Undo2,
  Maximize2,
  Crosshair,
  Tag,
  SlidersHorizontal,
  Keyboard,
  HelpCircle,
  Cpu,
  HardDrive,
  Upload,
  FolderOpen,
  Settings2,
  Sparkles,
  Eye,
  Layers,
  Shuffle,
  Archive,
  BarChart3,
  FileJson,
  Scissors,
  BookOpen,
  GitBranch,
  ScanSearch,
  FolderKanban,
  MessageSquare,
  ShieldCheck,
  Type,
  CheckCircle2,
  AlertTriangle,
  Code2,
  Wand2,
  Compass,
  type LucideIcon,
} from 'lucide-react';
import type { ViewTab } from '../types/annotation';

interface HelpViewProps {
  onNavigateTab: (tab: ViewTab) => void;
  onOpenAIProvider: () => void;
  onOpenDrive: () => void;
  onOpenShortcuts: () => void;
}

interface ControlDocItem {
  name: string;
  location: string;
  hotkey?: string;
  icon?: LucideIcon;
  description: string;
}

interface WorkflowStep {
  number: string;
  title: string;
  summary: string;
  steps: string[];
  actionLabel?: string;
  actionType?:
    | 'annotate'
    | 'dataset'
    | 'analyze'
    | 'organize'
    | 'analytics'
    | 'embeddings'
    | 'export'
    | 'ai'
    | 'drive';
}

interface DatasetTypeGuide {
  id: string;
  title: string;
  badge: string;
  goal: string;
  useCases: string;
  reticleWorkflow: string;
  exportFormat: string;
}

interface BestPracticeCard {
  id: string;
  title: string;
  subtitle: string;
  bullets: string[];
  codeBlocks?: Array<{
    label: string;
    tone?: 'good' | 'avoid' | 'neutral';
    code: string;
  }>;
  callout?: string;
}

interface HelpSectionMeta {
  id: string;
  label: string;
  category: 'Flows' | 'Playbook' | 'Studios' | 'Controls' | 'Modules' | 'Reference';
}

const SECTIONS: HelpSectionMeta[] = [
  { id: 'workflows', label: 'End-to-End Workflows', category: 'Flows' },
  { id: 'dataset-types', label: 'Choosing a Dataset Type', category: 'Playbook' },
  { id: 'best-practices', label: 'VLM, JSON & Augmentation', category: 'Playbook' },
  { id: 'analyze-organize', label: 'Analyze & Organize', category: 'Studios' },
  { id: 'caption-chat', label: 'Caption Studio & Chat', category: 'Studios' },
  { id: 'embeddings-studio', label: 'Embeddings Studio', category: 'Studios' },
  { id: 'topbar', label: 'Top Navigation Bar', category: 'Controls' },
  { id: 'toolrail', label: 'Tool Rail & Canvas', category: 'Controls' },
  { id: 'queue-inspector', label: 'Queue & Inspector', category: 'Controls' },
  { id: 'dataset-batch', label: 'Dataset & Batch Studio', category: 'Modules' },
  { id: 'crop-studio', label: 'Crop Studio', category: 'Modules' },
  { id: 'ai-providers', label: 'AI Vision Providers', category: 'Modules' },
  { id: 'analytics-export', label: 'Analytics, Export & Drive', category: 'Modules' },
  { id: 'shortcuts', label: 'Keyboard Shortcuts', category: 'Reference' },
];

const WORKFLOWS: WorkflowStep[] = [
  {
    number: '01',
    title: 'Project Setup, Folder Upload & Drive Ingestion',
    summary:
      'Create an isolated project with a starter or custom Class / Object taxonomy and ingest local files, nested folders, or Google Drive directories into offline IndexedDB storage.',
    steps: [
      'Open the Project Switcher in the top bar and select New Project (or Manage to rename or delete an existing project).',
      'Upload images via Import Images, drag-and-drop onto the Annotate canvas or Dataset gallery, use Select Folder in Dataset to preserve subfolder names automatically, or pull images and COCO JSON from Connect Drive.',
      'Reticle automatically computes dimensions, file sizes, and SHA-256 content hashes in the background to flag exact duplicates, low-resolution images (<512 px), and extreme aspect ratios.',
    ],
    actionLabel: 'Open Dataset Gallery',
    actionType: 'dataset',
  },
  {
    number: '02',
    title: 'Collection Analysis & Format Recommendation',
    summary:
      'Audit raw dataset quality and run multimodal AI analysis to decide whether your images are best suited for LoRA fine-tuning, Image Classification, or Object Detection.',
    steps: [
      'Open the Analyze tab to inspect the 4-column summary strip (Total Images, Resolution & Orientation, Flagged Quality Issues, and Caption/Label Coverage).',
      'Click Run AI Analysis to sample up to 12 representative thumbnails and score your collection across LoRA / Fine-Tuning, Image Classification, and Object Detection.',
      'Edit the suggested LoRA trigger word, click detected subjects to add them straight to your taxonomy, or click Use this format on any recommendation card to seed folders and jump to Organize.',
    ],
    actionLabel: 'Open Analyze Tab',
    actionType: 'analyze',
  },
  {
    number: '03',
    title: 'Curation, Folder Organization & Split Balancing',
    summary:
      'Group images into folders or image-level classes, balance Train / Val / Test splits, and track missing coverage using the AI Gap Checklist.',
    steps: [
      'Open the Organize tab to drag images into folders or image-level classes in the left rails, or multi-select cards to move, assign classes, or set splits in bulk.',
      'Click Auto-Organize with AI to classify unassigned or selected images in batches of 8 with a live progress indicator and Cancel control.',
      'Use Split Presets (80/20, 70/20/10, 90/10, or 100% Train) to balance splits and check off items in the interactive AI Gap Checklist as you fill dataset gaps.',
    ],
    actionLabel: 'Open Organize Tab',
    actionType: 'organize',
  },
  {
    number: '04',
    title: 'Geometry Labeling & Caption Studio',
    summary:
      'Switch seamlessly inside Annotate between pixel-accurate Geometry labeling and high-throughput Caption Studio for LoRA, VQA, and structured VLM datasets.',
    steps: [
      'In Geometry mode, pick a Class / Object (or keys 1–9), choose Box (B), Polygon (P), Polyline (L), or Keypoint (K), and edit vertices in Select mode (V) with razor-sharp 1:1 screen-space rendering at any zoom.',
      'Switch to Caption Studio in the Annotate mode bar to work through All / Todo / Done queues, assign image-level classes with keys 1–9, draft single or batch AI captions (Descriptive, LoRA Tags, Concise, or Technical), and watch live quality warnings.',
      'Use the Trigger Word Prefixer (Prefix All) and collapsible Bulk Find & Replace bar to keep captions and tokens consistent across the entire project.',
    ],
    actionLabel: 'Open Annotate Workspace',
    actionType: 'annotate',
  },
  {
    number: '05',
    title: 'AI Vision Providers, Custom Prompts & Dataset Chat',
    summary:
      'Route detection, captioning, analysis, organization, and multimodal chat through Gemini, OpenRouter, NanoGPT, or a custom HTTPS endpoint—with live model discovery and one-click chat edits.',
    steps: [
      'Click the AI Provider button in the top bar to select Gemini (Built-in), OpenRouter, NanoGPT, or Custom AI, click Fetch Live Models to search available vision models, and run Test Connection.',
      'Optionally enter a Custom System Prompt in the AI Provider modal (stored locally in your browser) to enforce domain terminology or JSON/YAML structured output schemas consistently.',
      'Open the bottom-anchored Dataset Chat dock from any tab, choose Selected (N) or Entire Dataset scope, ask questions about lighting/framing/balance, and click structured Apply buttons to update captions, tags, folders, or classes in one click.',
    ],
    actionLabel: 'Configure AI Provider',
    actionType: 'ai',
  },
  {
    number: '06',
    title: 'Pre-Flight Health Checks, Training ZIPs & Drive Sync',
    summary:
      'Catch dataset issues before training, preview exact output folder trees, download ready-to-train archives, or upload packages directly to Google Drive.',
    steps: [
      'Open Analytics to inspect Dataset Summary KPIs, Taxonomy Balance, Geometry Breakdown, and Review Pipeline, then switch to Export.',
      'Review the Pre-Flight Health Checks card (unassigned folders, missing captions, missing trigger words, duplicates, low-res images, empty splits) and click any Fix link to jump straight to the right view.',
      'Inspect the interactive Export Tree & Sample Output preview, then download LoRA / Fine-Tuning ZIP, Image Classification ZIP, YOLO Detection ZIP, COCO JSON, JSONL, CSV, Cropped Object Masks ZIP, or Reticle Backup—or upload directly to Google Drive.',
    ],
    actionLabel: 'Open Export View',
    actionType: 'export',
  },
];

const DATASET_TYPES: DatasetTypeGuide[] = [
  {
    id: 'lora',
    title: 'LoRA / Diffusion Fine-Tuning',
    badge: 'Captions + Trigger Word',
    goal: 'Teach a generative image model a consistent style, character, product, or visual domain using paired images and clean captions.',
    useCases:
      'Brand product styles, character consistency, architectural aesthetics, studio lighting styles, and domain-specific synthetic generation.',
    reticleWorkflow:
      'Analyze -> set Trigger Word -> Annotate (Caption Studio) -> draft Descriptive or LoRA Tags captions -> Prefix All -> verify Pre-Flight checks.',
    exportFormat: 'LoRA / Fine-Tuning ZIP (paired images + .txt sidecars + metadata.jsonl + README)',
  },
  {
    id: 'classification',
    title: 'Image Classification',
    badge: 'Image-Level Class',
    goal: 'Assign one primary category label to each whole image for supervised image recognition or filtering models.',
    useCases:
      'Defect vs. pass inspection, scene categorization, product taxonomy sorting, and visual content moderation.',
    reticleWorkflow:
      'Organize -> assign image-level classes via drag-and-drop, Auto-Organize AI, or keys 1–9 in Caption Studio -> balance Train/Val/Test splits.',
    exportFormat: 'Image Classification ZIP (train/val/test/<class>/ folders + classes.txt + labels.csv)',
  },
  {
    id: 'detection-grounding',
    title: 'Object Detection & Phrase Grounding',
    badge: 'Bounding Boxes & Polygons',
    goal: 'Locate specific objects or described regions in an image and return spatial coordinates (boxes, polygons, polylines, keypoints).',
    useCases:
      'Defect localization, retail shelf inventory ("damaged package in the corner"), autonomous traffic scenes, medical regions, and AR overlays.',
    reticleWorkflow:
      'Annotate (Geometry mode) -> Suggest Boxes with AI or draw BBox/Polygon/Polyline/Keypoint -> refine vertices -> run Crop Studio or Batch Resize.',
    exportFormat: 'YOLO Object Detection ZIP (data.yaml + normalized .txt labels), COCO JSON, or Cropped Object Masks ZIP',
  },
  {
    id: 'vqa-cot',
    title: 'Visual Question Answering (VQA) & CoT',
    badge: 'Natural Language Q&A',
    goal: 'Answer natural-language questions about an image, optionally teaching step-by-step Chain-of-Thought reasoning before the final answer.',
    useCases:
      '"Is there a crack in this tile?", "How many pallets are visible?", "What color is the warning label?", and multi-step diagnostic inspection.',
    reticleWorkflow:
      'Annotate (Caption Studio or Inspector Captions) -> store Q&A or <think>...</think><answer>...</answer> pairs -> configure Custom System Prompt -> export.',
    exportFormat: 'VLM JSONL (per-image caption, shortCaption, tags, and structured metadata)',
  },
  {
    id: 'structured-extraction',
    title: 'Structured Data Extraction (Freeform)',
    badge: 'JSON / YAML / XML / CSV',
    goal: 'Train a VLM to emit consistent, machine-readable structured payloads instead of conversational prose for automated pipelines and databases.',
    useCases:
      'Forms, labels, receipts, inspection checklists, manufacturing quality reports, database ingestion, and visual-to-code generation.',
    reticleWorkflow:
      'Set exact schema rules in AI Provider -> Custom System Prompt -> write or draft pure JSON/YAML captions with zero surrounding prose -> export VLM JSONL.',
    exportFormat: 'VLM JSONL or CSV Table (preserving exact structured caption strings)',
  },
];

const BEST_PRACTICE_CARDS: BestPracticeCard[] = [
  {
    id: 'quality-vs-quantity',
    title: 'Annotation Quality vs. Quantity',
    subtitle: 'Fifty accurate, specific annotations consistently outperform 500 noisy or inconsistent ones.',
    bullets: [
      'Be specific: "box" gives a VLM almost nothing to learn. "the small red box on the top shelf" teaches color, size, position, and spatial relationships.',
      'Be consistent: Labeling the same defect as "scratch" in half your images and "surface damage" in the rest forces the model to learn competing concepts. Pick one canonical term in Taxonomy and stick to it.',
      'Avoid trigger-word drift in LoRA datasets: Use Caption Studio’s Trigger Word Prefixer and Bulk Find & Replace to guarantee identical formatting across every image.',
      'Pre-Training Spot Check: Before exporting, review a random sample of 20–30 images in Dataset Gallery or Caption Studio (and clear all Export Pre-Flight warnings) to catch formatting errors early.',
    ],
  },
  {
    id: 'structured-extraction-guide',
    title: 'Structured Data Extraction Playbook',
    subtitle: 'Reliable machine-readable VLM output requires pure-format annotations plus matching training and inference prompts.',
    bullets: [
      'Keep training and inference system prompts identical: Define your target schema once in AI Vision Provider -> Custom System Prompt and reuse that exact instruction at inference time.',
      'Start with 50–100 annotated images covering positive cases, negative cases, and edge severities—never mix JSON and YAML in the same training run.',
      'Store only the raw structured payload in the caption field with no conversational preamble, and keep field names and casing uniform ("low", never mixing "Low").',
      'At inference time, use deterministic decoding (temperature: 0.0 and do_sample: False) to maximize schema adherence.',
    ],
    codeBlocks: [
      {
        label: 'Good (Pure JSON)',
        tone: 'good',
        code: '{"defect_found": true, "defect_type": "scratch", "location": "top edge", "severity": "low"}',
      },
      {
        label: 'Good (Pure YAML)',
        tone: 'good',
        code: 'defect_found: true\ndefect_type: scratch\nlocation: top edge\nseverity: low',
      },
      {
        label: 'Avoid (Prose Around Payload)',
        tone: 'avoid',
        code: 'The image shows a scratch. Here is the result: {"defect_found": true, ...}',
      },
    ],
    callout:
      'Important: If your inference system prompt differs from the prompt used during training, the model may produce malformed or inconsistent fields.',
  },
  {
    id: 'cot-reasoning',
    title: 'Chain-of-Thought (CoT) Reasoning for VQA',
    subtitle: 'Teach VLMs to inspect visual evidence step-by-step before outputting a final conclusion.',
    bullets: [
      'For complex counting, spatial comparison, or defect diagnosis, prepend explicit <think>...</think> reasoning before the <answer>...</answer> block in your caption/response text.',
      'Keep the reasoning grounded strictly in visible details (counts, positions, edges, colors) so the model learns verifiable visual deduction.',
      'Your downstream parser can split <think> and <answer> into separate audit trail and final-output fields at inference time.',
    ],
    codeBlocks: [
      {
        label: 'Example VQA CoT Annotation',
        tone: 'neutral',
        code: '<think>Three pallets sit in the foreground row and two behind them; the top-left corner strap is intact.</think>\n<answer>5 pallets</answer>',
      },
    ],
  },
  {
    id: 'image-augmentation',
    title: 'Post-Export Image Augmentation (Albumentations)',
    subtitle: 'Multiply training variety for small datasets (<10,000 images) without breaking bounding box or mask alignment.',
    bullets: [
      'After exporting Reticle’s COCO JSON, YOLO Detection ZIP, or Cropped Object Masks ZIP, use Albumentations during training for 70+ fast geometric, color, erasing, and mixing transforms.',
      'Preserve box visibility during crops: Set min_visibility=0.3 in BboxParams so boxes pushed mostly out of frame are automatically dropped instead of teaching misleading partial labels.',
      'Synchronize segmentation masks: Always pass image and mask together in the same transform call so pixel masks stay aligned with every rotation, flip, or crop.',
      'Match transforms to deployment reality (e.g., avoid vertical flips on street traffic scenes). Start simple, watch validation metrics, and add transforms only when accuracy improves.',
    ],
    codeBlocks: [
      {
        label: 'Python (Albumentations — Synced Boxes & Masks)',
        tone: 'neutral',
        code: `import albumentations as A

transform = A.Compose(
    [A.HorizontalFlip(p=0.5), A.RandomResizedCrop(size=(640, 640), scale=(0.8, 1.0))],
    bbox_params=A.BboxParams(format="yolo", min_visibility=0.3, label_fields=["class_labels"]),
)
augmented = transform(image=image, mask=segmentation_mask, bboxes=bboxes, class_labels=labels)`,
      },
    ],
  },
];

const ANALYZE_ORGANIZE_CONTROLS: ControlDocItem[] = [
  {
    name: 'Collection Telemetry Strip',
    location: 'Analyze View · Top',
    icon: ScanSearch,
    description:
      'Automatically inspects all project images offline for total count, total file size, mean dimensions, orientation mix (landscape / portrait / square), exact SHA-256 duplicates, low-resolution files (<512 px), extreme aspect ratios, and caption/label completion.',
  },
  {
    name: 'Multimodal AI Collection Analysis',
    location: 'Analyze View · Main',
    icon: Sparkles,
    description:
      'Samples up to 12 representative images across folders and runs multimodal vision evaluation to produce a candid summary, suggested LoRA trigger word, detected subjects, suggested folder slugs, format scores, and an actionable Gap Checklist.',
  },
  {
    name: 'Trigger Word & Detected Subject Chips',
    location: 'Analyze View · Report',
    icon: Tag,
    description:
      'Edit and save the project’s LoRA trigger word inline, click any detected subject chip to add it directly to your project Taxonomy as a new Class, or inspect suggested folder slugs.',
  },
  {
    name: 'Format Suitability Cards (Use this format)',
    location: 'Analyze View · Bottom',
    icon: Compass,
    description:
      'Compares readiness scores (0–100), strengths, watch-outs, and concrete next steps for LoRA / Fine-Tuning, Image Classification, and Object Detection. Clicking Use this format locks the project’s target mode, seeds suggested folders if none exist, and opens Organize.',
  },
  {
    name: 'Folder & Image-Class Drag-and-Drop Rails',
    location: 'Organize View · Left Sidebar',
    icon: FolderKanban,
    description:
      'Create, rename, or delete folders and image-level classes. Drag single or multi-selected image cards from the center contact sheet directly onto any folder or class row to reassign them instantly.',
  },
  {
    name: 'Batched Auto-Organize with AI',
    location: 'Organize View · Toolbar',
    icon: Wand2,
    description:
      'Sends unassigned (or selected) images in batches of 8 to your active AI provider to propose consistent folder slugs and optional image-level classes, with live progress and a Cancel button.',
  },
  {
    name: 'Split Balancing & Per-Folder Bars',
    location: 'Organize View · Right Panel',
    icon: Shuffle,
    description:
      'One-click Train / Val / Test split presets (80/20, 70/20/10, 90/10, 100% Train) alongside live stacked split bars for the overall project and every individual folder.',
  },
  {
    name: 'Interactive AI Gap Checklist',
    location: 'Organize View · Right Panel',
    icon: CheckCircle2,
    description:
      'Persists prioritized curation tasks generated by Analyze (e.g., missing angles, lighting diversity, caption coverage) with checkboxes and a completion counter.',
  },
];

const CAPTION_CHAT_CONTROLS: ControlDocItem[] = [
  {
    name: 'Geometry | Caption Studio Mode Bar',
    location: 'Annotate · Sub-Header',
    icon: Type,
    description:
      'Switches Annotate cleanly between the full vector Geometry editor and the focused 3-pane Caption Studio while displaying live project caption coverage, trigger word, and target format.',
  },
  {
    name: 'Caption Queue & Progress Filter (All / Todo / Done)',
    location: 'Caption Studio · Left Pane',
    icon: Layers,
    description:
      'Filters images by caption status so you can burn through uncaptioned Todo items sequentially with keyboard navigation (Prev / Next) and live progress counters.',
  },
  {
    name: 'Quick Classification Bar (Keys 1–9)',
    location: 'Caption Studio · Center Stage',
    icon: Tag,
    description:
      'Assigns or toggles an image-level class directly beneath the active image preview by clicking a class button or pressing keys 1–9 whenever no text box is focused.',
  },
  {
    name: 'AI Caption Drafting & Live Quality Warnings',
    location: 'Caption Studio · Right Pane',
    icon: Sparkles,
    description:
      'Generates captions in Descriptive, LoRA Tags (comma-separated phrases), Concise, or Technical style for the active image or all uncaptioned images in batch (with Cancel support). Flags missing trigger words, overly short captions, or excessive length in real time.',
  },
  {
    name: 'Trigger Word Prefixer & Bulk Find / Replace',
    location: 'Caption Studio · Right Pane',
    icon: Wand2,
    description:
      'Idempotently prepends the project trigger word to every captioned image with Prefix All (never duplicating existing prefixes), and includes a collapsible Bulk Find & Replace bar for rapid vocabulary cleanup.',
  },
  {
    name: 'Persistent Dataset Chat Dock',
    location: 'Bottom Center · All Tabs',
    icon: MessageSquare,
    description:
      'Opens as a centered bottom-anchored panel without crushing sidebars or resetting canvas zoom. Toggle between Selected (N) images (up to 6 thumbnails) and Entire Dataset context, click quick prompts, or type multi-turn questions.',
  },
  {
    name: 'One-Click AI Apply Actions',
    location: 'Dataset Chat · Assistant Replies',
    icon: CheckCircle2,
    description:
      'When Dataset Chat proposes edits—setting captions, adding tags, moving images to a folder, or assigning an image class—each action appears as a clickable Apply button that updates IndexedDB immediately and marks itself Applied.',
  },
];

const EMBEDDINGS_STUDIO_CONTROLS: ControlDocItem[] = [
  {
    name: 'Multi-Provider Embeddings & Live Model Discovery',
    location: 'Embeddings · Left Rail',
    icon: Cpu,
    description:
      'Generate normalized embedding vectors using Gemini (default gemini-embedding-2 for native Image + Text), NanoGPT, or OpenRouter. Click Fetch Live Models to query each provider catalog in real time, choose output dimensions (256d–1536d or Auto), or enter any custom model slug. Vectors cache locally in IndexedDB per project, model, and modality.',
  },
  {
    name: 'Switchable Input Modality (Multimodal · Image · Text)',
    location: 'Embeddings · Left Rail',
    icon: Layers,
    description:
      'Switch between Multimodal (combined image + caption/tags/labels), Image-only, or Text-only embeddings. Text-only models are automatically flagged with quick switching to Text mode or Gemini Embedding 2 for visual vectors, and cached embedding spaces can be switched with one click.',
  },
  {
    name: '2D UMAP / PCA Map & Color-By Auto-Clusters',
    location: 'Embeddings · Map Canvas',
    icon: Compass,
    description:
      'Project high-dimensional vectors into an interactive 2D thumbnail or dot scatter map using deterministic UMAP or exact PCA (with explained variance %). Color points by Class, Folder, Split, Review Status, or K-Means Auto-Clusters (K = 2–12), and click any legend group to isolate it.',
  },
  {
    name: 'Semantic Text Search',
    location: 'Embeddings · Top Bar',
    icon: Search,
    description:
      'Type any natural-language query to embed it with the active provider/model and rank every image by cosine similarity. Matching thumbnails highlight on the map and list in order of similarity score.',
  },
  {
    name: 'Freehand Lasso Select & Bulk Curation',
    location: 'Embeddings · Map Toolbar',
    icon: MousePointer2,
    description:
      'Switch from Pan to Lasso mode and draw around any visual cluster to select images. Use the floating curation bar to move selected images to a Folder, assign a Train/Val/Test Split, add Tags, set Image Class, or jump directly to Dataset Gallery.',
  },
  {
    name: 'Near-Duplicate & Outlier Detection',
    location: 'Embeddings · Right Inspector',
    icon: AlertTriangle,
    description:
      'Use the Duplicates tab with an adjustable cosine similarity slider (0.80–0.99) to compare near-duplicate pairs side-by-side and delete redundant shots. Use the Outliers tab to inspect images ranked by largest mean cosine distance to their 5 nearest neighbors.',
  },
  {
    name: 'Native NumPy (.npy), Bundle ZIP, JSON & CSV Export',
    location: 'Embeddings · Left Rail',
    icon: Archive,
    description:
      'Export the active embedding space directly as a standard NumPy v1.0 binary matrix (embeddings.npy, float32 shape (N, D) loadable via numpy.load()), a complete NumPy Bundle ZIP (embeddings.npy + coords_2d.npy + row-aligned metadata.json), structured JSON, or flat CSV.',
  },
];

const TOPBAR_CONTROLS: ControlDocItem[] = [
  {
    name: 'Reticle Wordmark',
    location: 'Top Bar · Left',
    description: 'Returns immediately to the primary Annotate workspace from any view.',
  },
  {
    name: 'Project Switcher Dropdown',
    location: 'Top Bar · Left',
    icon: FolderOpen,
    description:
      'Lists all locally stored IndexedDB projects with class counts. Click any project to switch workspaces cleanly.',
  },
  {
    name: 'Manage / New Project',
    location: 'Project Switcher Menu',
    icon: Settings2,
    description:
      'Manage edits the active project name/description or deletes the project. New Project creates a new dataset with a starter taxonomy preset (Fashion, Street/Autonomous, Retail, or Blank).',
  },
  {
    name: 'Workspace Tabs (Dataset · Analyze · Organize · Annotate · Analytics · Embeddings · Export · Help)',
    location: 'Top Bar · Center',
    description:
      'Switches between the multi-select image gallery, AI collection analysis, folder/split curation, Geometry/Caption annotation, dataset analytics, Embeddings Studio vector visualization, pre-flight export builder, and this Help guide.',
  },
  {
    name: 'AI Provider Button',
    location: 'Top Bar · Right',
    icon: Cpu,
    description:
      'Displays the active vision provider (Gemini, OpenRouter, NanoGPT, or Custom AI). Opens the AI Vision Provider modal to pick models, fetch live catalogs, set a Custom System Prompt, and test connectivity.',
  },
  {
    name: 'Connect Drive / Google Drive',
    location: 'Top Bar · Right',
    icon: HardDrive,
    description:
      'Opens the Google Drive integration modal to sign in with Google, browse folders, import images or COCO JSON into your project, or upload training ZIPs and annotation exports.',
  },
  {
    name: 'Import Images',
    location: 'Top Bar · Right',
    icon: Upload,
    description:
      'Opens your system file picker to import one or multiple local image files (JPEG, PNG, WebP, etc.) directly into the active project with automatic SHA-256 hashing.',
  },
];

const TOOLRAIL_CONTROLS: ControlDocItem[] = [
  {
    name: 'Select & Edit',
    location: 'Tool Rail · Drawing',
    hotkey: 'V',
    icon: MousePointer2,
    description:
      'Select annotations on the canvas, drag shapes to reposition them, drag bounding-box corners or polygon vertices, click dashed edge midpoints to insert vertices, or Right-click / Alt+Click vertices to delete them. Shapes and label tags render in crisp 1:1 screen-space coordinates at any zoom level.',
  },
  {
    name: 'Bounding Box',
    location: 'Tool Rail · Drawing',
    hotkey: 'B',
    icon: Square,
    description:
      'Click and drag diagonally across an object to create an axis-aligned rectangular bounding box tagged with the active Class / Object.',
  },
  {
    name: 'Polygon Segmentation',
    location: 'Tool Rail · Drawing',
    hotkey: 'P',
    icon: Pentagon,
    description:
      'Click to place polygon vertices around irregular contours. Click the starting vertex, double-click, or press Enter to close the shape. Press Backspace to step back one vertex or Esc to cancel.',
  },
  {
    name: 'Polyline / Line',
    location: 'Tool Rail · Drawing',
    hotkey: 'L',
    icon: Waypoints,
    description:
      'Click to trace open multi-segment paths (lanes, seams, wires, edges). Double-click or press Enter to finish the line.',
  },
  {
    name: 'Keypoint Marker',
    location: 'Tool Rail · Drawing',
    hotkey: 'K',
    icon: Plus,
    description:
      'Single-click to drop a precise (x, y) landmark point for pose joints, corners, or alignment anchors.',
  },
  {
    name: 'Pan Viewport',
    location: 'Tool Rail · Navigation',
    hotkey: 'H / Space+Drag',
    icon: Hand,
    description:
      'Drag anywhere on the canvas to pan the image. Use your mouse scroll wheel to zoom smoothly toward the cursor without losing vector sharpness.',
  },
  {
    name: 'Crop Image Studio',
    location: 'Tool Rail · Transform',
    hotkey: 'X',
    icon: Crop,
    description:
      'Opens the interactive Crop Studio modal for the current image with aspect presets, snap-to-labels, automatic annotation remapping, and output resizing.',
  },
  {
    name: 'Undo / Redo',
    location: 'Tool Rail · History',
    hotkey: 'Ctrl+Z / Ctrl+Shift+Z',
    icon: Undo2,
    description:
      'Steps backward or forward through per-image annotation edits (creation, vertex tweaks, deletions, and AI suggestion commits).',
  },
  {
    name: 'Fit Image to Viewport',
    location: 'Tool Rail · History',
    hotkey: 'F',
    icon: Maximize2,
    description: 'Resets camera zoom and centers the active image neatly inside the canvas frame.',
  },
  {
    name: 'Toggle Crosshair Guides',
    location: 'Tool Rail · Preferences',
    hotkey: 'C',
    icon: Crosshair,
    description:
      'Shows or hides full-canvas horizontal and vertical alignment crosshairs that follow your pointer for pixel-accurate box edges.',
  },
  {
    name: 'Toggle Canvas Labels',
    location: 'Tool Rail · Preferences',
    hotkey: 'T',
    icon: Tag,
    description:
      'Shows or hides crisp floating Class / Object text tags anchored to each annotation on the canvas.',
  },
  {
    name: 'Display Calibration Popover',
    location: 'Tool Rail · Preferences',
    icon: SlidersHorizontal,
    description:
      'Adjusts non-destructive viewport Brightness (50–200%), Contrast (50–200%), Saturation (0–200%), Mask Fill Opacity (5–65%), and Label Display (Full Path "Class / Object" vs Object Only), with a one-click Reset.',
  },
  {
    name: 'Keyboard Shortcuts & Help Guide',
    location: 'Tool Rail · Bottom',
    hotkey: '?',
    icon: Keyboard,
    description:
      'Opens the quick Keyboard Shortcuts overlay (?) or jumps straight to this complete Help documentation view.',
  },
];

const QUEUE_INSPECTOR_CONTROLS: ControlDocItem[] = [
  {
    name: 'Image Queue Panel (Left Sidebar)',
    location: 'Annotate · Left',
    icon: Layers,
    description:
      'Browse thumbnails with review status icons (Unlabeled, In Progress, Labeled, Verified), annotation counts, and caption indicators. Filter by filename/caption or review status, collapse the rail for maximum canvas width, upload images, or launch Batch Studio.',
  },
  {
    name: 'Canvas Floating Action Bar & AI Review Strip',
    location: 'Annotate · Canvas Overlay',
    icon: Sparkles,
    description:
      'Navigate Prev / Next images (A / D or Arrow keys), see live zoom percentage and cursor pixel coordinates, and review staged AI suggestions with Accept All, Accept Selected, or Dismiss All.',
  },
  {
    name: 'Active Label Selector & AI Assist Buttons',
    location: 'Inspector · Labels Tab',
    icon: Sparkles,
    description:
      'Choose the active Class / Object before drawing. Run Suggest Boxes to detect objects with AI, Auto-Caption to draft an image caption, or click Switch to change AI providers.',
  },
  {
    name: 'Selected Annotation Editor',
    location: 'Inspector · Labels Tab',
    icon: Settings2,
    description:
      'Appears when a shape is selected. Reassign its Class / Object, toggle ML attributes (Occluded, Truncated, Crowd), attach an annotation note, accept an AI suggestion, or delete the shape.',
  },
  {
    name: 'Multi-Select Layer List & Per-Row Controls',
    location: 'Inspector · Labels Tab',
    icon: Eye,
    description:
      'Use checkboxes beside annotations to select multiple shapes and bulk hide/show, lock/unlock, reassign taxonomy, or delete. Individual rows also provide Visibility (Eye), Lock (prevents accidental dragging), and Delete buttons.',
  },
  {
    name: 'Captions, Metadata & Review Status',
    location: 'Inspector · Captions Tab',
    icon: FileJson,
    description:
      'Set Review Status (Unlabeled, In Progress, Labeled, Verified) and Dataset Split (Train, Val, Test). Generate AI Caption drafts in Descriptive, LoRA Tags, Concise, or Technical style, then edit Full Caption, Short Caption, and comma-separated Tags.',
  },
  {
    name: 'Taxonomy Manager',
    location: 'Inspector · Taxonomy Tab',
    icon: Tag,
    description:
      'Create, rename, and recolor top-level Classes and child Objects, assign 1–9 keyboard hotkeys, toggle class visibility on the canvas, and safely delete classes with automatic annotation reassignment or removal.',
  },
];

const DATASET_BATCH_CONTROLS: ControlDocItem[] = [
  {
    name: 'Select Folder Upload & Quality Filters',
    location: 'Dataset View · Toolbar',
    icon: AlertTriangle,
    description:
      'Upload an entire nested directory with Select Folder (automatically populating each image’s folder path), and filter the gallery by All, Flagged, Exact Duplicates (SHA-256), or Low Res (<512 px) alongside Split, Review Status, and Annotated Class.',
  },
  {
    name: 'Auto-Split Tool',
    location: 'Dataset View · Toolbar',
    icon: Shuffle,
    description:
      'Randomly partitions all project images into Train %, Val %, and Test % splits in one click (default 70 / 20 / 10).',
  },
  {
    name: 'Multi-Select & Shared Chat Context',
    location: 'Dataset View · Cards',
    icon: Layers,
    description:
      'Click card checkboxes (or Shift+Click a range) to bulk-assign splits, bulk-delete images, launch Batch Studio, or immediately target those same selected images inside Dataset Chat.',
  },
  {
    name: 'Batch Studio — Batch Crop',
    location: 'Batch Studio · Crop Tab',
    icon: Crop,
    description:
      'Crop selected, filtered, or all images by Aspect Ratio + Anchor, Fit to Labels (with padding %), or Percentage Edge Inset. Remaps or clips annotations automatically and supports Save as New Copy or Overwrite.',
  },
  {
    name: 'Batch Studio — Batch Resize',
    location: 'Batch Studio · Resize Tab',
    icon: Maximize2,
    description:
      'Resize datasets to standard ML targets (224, 384, 512, 640, 768, 1024, or custom W×H) using Fit Inside, Fill & Center Crop, Stretch, or Letterbox Pad (Black, YOLO Gray, or White) with accurate annotation coordinate scaling.',
  },
  {
    name: 'Batch Studio — Batch Tags',
    location: 'Batch Studio · Tags Tab',
    icon: Tag,
    description:
      'Add tags, remove specific tags, replace all tags, or auto-generate tags directly from each image’s confirmed Class and Object labels.',
  },
  {
    name: 'Batch Studio — Batch Captions',
    location: 'Batch Studio · Captions Tab',
    icon: Sparkles,
    description:
      'Apply caption templates with dynamic tokens ({objects}, {classes}, {labels}, {tags}, {filename}, {count}), run bulk Find & Replace, clear captions, or run sequential AI Auto-Caption (Descriptive, LoRA Tags, Concise, Technical) using your active AI provider.',
  },
];

const CROP_STUDIO_CONTROLS: ControlDocItem[] = [
  {
    name: 'Interactive Crop Frame & Drag Handles',
    location: 'Crop Studio · Canvas',
    icon: Crop,
    description:
      'Drag the crop box interior to reposition or drag any of the 8 edge/corner handles to resize. Toggle Rule-of-Thirds, Center Crosshair, or Off grid guides and overlay label visibility.',
  },
  {
    name: 'Aspect Ratio Presets & Swap',
    location: 'Crop Studio · Sidebar',
    icon: Square,
    description:
      'Choose Free, 1:1, 4:3, 3:4, 16:9, 9:16, 3:2, or 2:3 aspect lock, swap orientation, or type exact pixel X, Y, Width, and Height coordinates.',
  },
  {
    name: 'Snap to Labels',
    location: 'Crop Studio · Sidebar',
    icon: Crosshair,
    description:
      'Automatically frames the crop rectangle around all annotations (or the currently selected annotation) with configurable percentage padding.',
  },
  {
    name: 'Annotation Remapping & Output Options',
    location: 'Crop Studio · Sidebar',
    icon: Settings2,
    description:
      'Choose Clip to Crop (with optional auto-flagging of Truncated attributes), Keep Only Fully Inside, or Drop Annotations. Pick output resize preset, JPEG/PNG/WebP format, quality %, Save as New Image vs Overwrite Original, or Download Cropped File directly.',
  },
];

const AI_PROVIDER_CONTROLS: ControlDocItem[] = [
  {
    name: 'Gemini (Built-in) + Live Google AI Model Catalog',
    location: 'AI Vision Provider Modal',
    icon: Sparkles,
    description:
      'Defaults to gemini-helium with quick presets (gemini-3.5-flash-lite, gemini-4-hydrogen) plus Fetch Live Models to browse and search every generative Google AI Gemini & Gemma model accessible to your GEMINI_API_KEY.',
  },
  {
    name: 'OpenRouter & NanoGPT Presets',
    location: 'AI Vision Provider Modal',
    icon: Cpu,
    description:
      'Connects to OpenRouter (https://openrouter.ai/api/v1) or NanoGPT (https://nano-gpt.com/api/v1) using server-side Secrets (OPENROUTER_API_KEY or NANOGPT_API_KEY) with recommended vision chips and live /models search.',
  },
  {
    name: 'Custom OpenAI-Compatible Endpoint',
    location: 'AI Vision Provider Modal',
    icon: Settings2,
    description:
      'Routes requests to your own HTTPS OpenAI-compatible endpoint configured in server Secrets via OPENAI_COMPATIBLE_BASE_URL, OPENAI_COMPATIBLE_API_KEY, and optional OPENAI_COMPATIBLE_MODEL.',
  },
  {
    name: 'Custom System Prompt (Optional)',
    location: 'AI Vision Provider Modal',
    icon: Code2,
    description:
      'Appends up to 4,000 characters of custom studio instructions (domain terminology, lighting conventions, or strict JSON/YAML extraction schemas) across Analysis, Auto-Organize, Captioning, Detection, and Dataset Chat. Saved locally in your browser with one-click Reset.',
  },
  {
    name: 'Test Connection & Server-Side Secret Security',
    location: 'AI Vision Provider Modal',
    icon: ShieldCheck,
    description:
      'Tests the exact selected provider and model slug with latency reporting (ms) before saving. All API keys live strictly in Settings -> Secrets on the server and never enter the browser.',
  },
];

const ANALYTICS_EXPORT_CONTROLS: ControlDocItem[] = [
  {
    name: 'Pre-Flight Health Checks (with Fix Links)',
    location: 'Export View · Top Card',
    icon: ShieldCheck,
    description:
      'Audits the active project against the chosen export format (e.g., missing captions or trigger words for LoRA, unassigned classes for Classification, missing boxes for YOLO, exact duplicates, low-res images, or missing validation splits) with clickable Fix buttons that jump straight to the relevant tab.',
  },
  {
    name: 'Training Package ZIPs (LoRA · Classification · YOLO)',
    location: 'Export View · Training Packages',
    icon: Archive,
    description:
      'Builds complete, training-ready .zip archives: LoRA / Fine-Tuning (images + .txt sidecars + metadata.jsonl + kohya-style README, with configurable repeat prefix, trigger-word enforcement, and folder grouping), Image Classification (train/val/test/<class>/ + classes.txt + labels.csv), and YOLO Object Detection (data.yaml + normalized class cx cy w h .txt labels).',
  },
  {
    name: 'Interactive Export Tree & Sample Output Preview',
    location: 'Export View · Preview Pane',
    icon: FileJson,
    description:
      'Inspect the exact generated directory tree and switch between live sample files (metadata.jsonl, data.yaml, .txt labels, classes.txt, README.md) before downloading.',
  },
  {
    name: 'Standard Exports (COCO JSON · VLM JSONL · CSV · Backup)',
    location: 'Export View · Annotation Formats',
    icon: FileJson,
    description:
      'Filter by Train/Val/Test split, Verified Only, and AI Suggestions toggle. Inspect the live payload preview, Copy to clipboard, Download locally, or Save to Drive.',
  },
  {
    name: 'Cropped Object Masks (ZIP)',
    location: 'Export View · Masks ZIP',
    icon: Archive,
    description:
      'Generates a downloadable .zip archive with individual cropped PNGs for every polygon and bounding box: Binary Masks (white silhouette on black), Transparent RGBA Cutouts, or Paired RGB Crop + Mask, with crop padding (0–32 px), folder layout, live crop preview, and manifest.json.',
  },
  {
    name: 'Import COCO JSON or Backup',
    location: 'Export View · Left Panel',
    icon: Upload,
    description:
      'Upload a local COCO JSON or Reticle Backup file (or pick one from Google Drive) to reconstruct Class / Object taxonomies and merge annotations and captions onto matching filenames.',
  },
  {
    name: 'Analytics & Google Drive Sync',
    location: 'Analytics View · Google Drive Modal',
    icon: BarChart3,
    description:
      'Audit Dataset Summary KPIs, Taxonomy Balance (By Class or By Object), Geometry Breakdown, and Review Pipeline. In Google Drive, sign in with Google to import images/COCO JSON or upload COCO, JSONL, CSV, Backup, LoRA ZIP, Classification ZIP, and YOLO ZIP exports.',
  },
];

const SHORTCUT_GROUPS: Array<{ title: string; items: Array<[string, string]> }> = [
  {
    title: 'Geometry Annotation Tools',
    items: [
      ['V', 'Select, move & edit vertices'],
      ['B', 'Bounding Box tool'],
      ['P', 'Polygon segmentation tool'],
      ['L', 'Polyline / line tool'],
      ['K', 'Keypoint marker tool'],
      ['H / Space + Drag', 'Pan viewport'],
      ['X', 'Open Crop Studio for active image'],
    ],
  },
  {
    title: 'Drawing & Geometry Editing',
    items: [
      ['Enter / Double-click', 'Close polygon or finish polyline'],
      ['Backspace', 'Undo last placed vertex while drawing'],
      ['Esc', 'Cancel active draft or deselect shape'],
      ['Delete / Backspace', 'Delete selected annotation (in Select mode)'],
      ['Right-click / Alt+Click', 'Remove vertex from selected polygon/polyline'],
      ['Click dashed midpoint', 'Insert a new vertex along an edge'],
    ],
  },
  {
    title: 'Navigation, Caption Studio & Display',
    items: [
      ['1 – 9', 'Switch active Class (Geometry) or assign image class (Caption Studio)'],
      ['A / Left Arrow', 'Previous image in queue'],
      ['D / Right Arrow', 'Next image in queue'],
      ['Ctrl/Cmd + Z', 'Undo annotation change'],
      ['Ctrl/Cmd + Shift + Z', 'Redo annotation change'],
      ['F', 'Fit image to viewport'],
      ['C', 'Toggle crosshair alignment guides'],
      ['T', 'Toggle canvas labels'],
      ['?', 'Toggle Keyboard Shortcuts overlay'],
    ],
  },
];

export default function HelpView({
  onNavigateTab,
  onOpenAIProvider,
  onOpenDrive,
  onOpenShortcuts,
}: HelpViewProps) {
  const [query, setQuery] = useState('');
  const [activeSection, setActiveSection] = useState<string>('workflows');

  const q = query.trim().toLowerCase();

  const matchesText = (...fields: Array<string | undefined>) => {
    if (!q) return true;
    return fields.some((f) => f && f.toLowerCase().includes(q));
  };

  const filteredWorkflows = useMemo(
    () => WORKFLOWS.filter((w) => matchesText(w.title, w.summary, ...w.steps)),
    [q]
  );

  const filteredDatasetTypes = useMemo(
    () =>
      DATASET_TYPES.filter((d) =>
        matchesText(d.title, d.badge, d.goal, d.useCases, d.reticleWorkflow, d.exportFormat)
      ),
    [q]
  );

  const filteredBestPractices = useMemo(
    () =>
      BEST_PRACTICE_CARDS.filter((b) =>
        matchesText(
          b.title,
          b.subtitle,
          b.callout,
          ...b.bullets,
          ...(b.codeBlocks?.flatMap((cb) => [cb.label, cb.code]) ?? [])
        )
      ),
    [q]
  );

  const filteredAnalyzeOrganize = useMemo(
    () =>
      ANALYZE_ORGANIZE_CONTROLS.filter((c) =>
        matchesText(c.name, c.location, c.hotkey, c.description)
      ),
    [q]
  );

  const filteredCaptionChat = useMemo(
    () =>
      CAPTION_CHAT_CONTROLS.filter((c) =>
        matchesText(c.name, c.location, c.hotkey, c.description)
      ),
    [q]
  );

  const filteredEmbeddingsStudio = useMemo(
    () =>
      EMBEDDINGS_STUDIO_CONTROLS.filter((c) =>
        matchesText(c.name, c.location, c.hotkey, c.description)
      ),
    [q]
  );

  const filteredTopbar = useMemo(
    () =>
      TOPBAR_CONTROLS.filter((c) => matchesText(c.name, c.location, c.hotkey, c.description)),
    [q]
  );

  const filteredToolRail = useMemo(
    () =>
      TOOLRAIL_CONTROLS.filter((c) => matchesText(c.name, c.location, c.hotkey, c.description)),
    [q]
  );

  const filteredQueueInspector = useMemo(
    () =>
      QUEUE_INSPECTOR_CONTROLS.filter((c) =>
        matchesText(c.name, c.location, c.hotkey, c.description)
      ),
    [q]
  );

  const filteredDatasetBatch = useMemo(
    () =>
      DATASET_BATCH_CONTROLS.filter((c) =>
        matchesText(c.name, c.location, c.hotkey, c.description)
      ),
    [q]
  );

  const filteredCropStudio = useMemo(
    () =>
      CROP_STUDIO_CONTROLS.filter((c) =>
        matchesText(c.name, c.location, c.hotkey, c.description)
      ),
    [q]
  );

  const filteredAIProviders = useMemo(
    () =>
      AI_PROVIDER_CONTROLS.filter((c) =>
        matchesText(c.name, c.location, c.hotkey, c.description)
      ),
    [q]
  );

  const filteredAnalyticsExport = useMemo(
    () =>
      ANALYTICS_EXPORT_CONTROLS.filter((c) =>
        matchesText(c.name, c.location, c.hotkey, c.description)
      ),
    [q]
  );

  const filteredShortcuts = useMemo(
    () =>
      SHORTCUT_GROUPS.map((g) => ({
        ...g,
        items: g.items.filter(([k, d]) => matchesText(g.title, k, d)),
      })).filter((g) => g.items.length > 0),
    [q]
  );

  const totalMatches =
    filteredWorkflows.length +
    filteredDatasetTypes.length +
    filteredBestPractices.length +
    filteredAnalyzeOrganize.length +
    filteredCaptionChat.length +
    filteredEmbeddingsStudio.length +
    filteredTopbar.length +
    filteredToolRail.length +
    filteredQueueInspector.length +
    filteredDatasetBatch.length +
    filteredCropStudio.length +
    filteredAIProviders.length +
    filteredAnalyticsExport.length +
    filteredShortcuts.reduce((acc, g) => acc + g.items.length, 0);

  const scrollToSection = (sectionId: string) => {
    setActiveSection(sectionId);
    const el = document.getElementById(`help-sec-${sectionId}`);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  const handleWorkflowAction = (actionType?: WorkflowStep['actionType']) => {
    if (!actionType) return;
    if (actionType === 'ai') {
      onOpenAIProvider();
    } else if (actionType === 'drive') {
      onOpenDrive();
    } else {
      onNavigateTab(actionType);
    }
  };

  const renderControlTable = (items: ControlDocItem[]) => (
    <div className="bg-[#12151B] border border-[#232834] rounded-lg divide-y divide-[#232834]">
      {items.map((item) => {
        const Icon = item.icon;
        return (
          <div
            key={item.name}
            className="p-4 flex flex-col sm:flex-row sm:items-start gap-3 sm:gap-5 hover:bg-[#181C24]/50 transition-colors"
          >
            <div className="sm:w-64 shrink-0 space-y-1">
              <div className="flex items-center gap-2">
                {Icon && <Icon className="w-4 h-4 text-[#38BDF8] shrink-0" strokeWidth={1.75} />}
                <span className="text-[13px] font-semibold text-[#E8ECF2]">{item.name}</span>
              </div>
              <div className="flex items-center gap-2 text-[11px] text-[#8B95A5]">
                <span>{item.location}</span>
                {item.hotkey && (
                  <>
                    <span aria-hidden="true">·</span>
                    <kbd className="px-1.5 py-0.5 rounded bg-[#07090C] border border-[#232834] font-mono text-[10px] text-[#CBD5E1] whitespace-nowrap">
                      {item.hotkey}
                    </kbd>
                  </>
                )}
              </div>
            </div>
            <p className="text-xs text-[#CBD5E1] leading-relaxed flex-1">{item.description}</p>
          </div>
        );
      })}
    </div>
  );

  return (
    <div className="flex-1 flex min-h-0 overflow-hidden bg-[#0B0D10]">
      {/* Left Sticky Documentation Navigation Sidebar */}
      <aside className="hidden md:flex w-[248px] shrink-0 bg-[#12151B] border-r border-[#232834] flex-col min-h-0">
        <div className="px-4 py-3.5 border-b border-[#232834]">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#E8ECF2]">
            <BookOpen className="w-4 h-4 text-[#38BDF8]" />
            <span>Studio Guide</span>
          </div>
          <p className="text-[11px] text-[#8B95A5] mt-1">
            Flows, VLM playbook &amp; controls
          </p>
        </div>

        <nav className="flex-1 overflow-y-auto p-2.5 space-y-4" aria-label="Help sections">
          {(['Flows', 'Playbook', 'Studios', 'Controls', 'Modules', 'Reference'] as const).map(
            (cat) => (
              <div key={cat} className="space-y-0.5">
                <div className="px-2.5 py-1 text-[11px] font-medium text-[#64748B]">{cat}</div>
                {SECTIONS.filter((s) => s.category === cat).map((sec) => {
                  const isActive = activeSection === sec.id;
                  return (
                    <button
                      key={sec.id}
                      type="button"
                      onClick={() => scrollToSection(sec.id)}
                      className={`w-full text-left px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap truncate ${
                        isActive
                          ? 'bg-[#181C24] text-[#38BDF8]'
                          : 'text-[#8B95A5] hover:text-[#E8ECF2] hover:bg-[#181C24]/60'
                      }`}
                    >
                      {sec.label}
                    </button>
                  );
                })}
              </div>
            )
          )}
        </nav>

        <div className="p-3 border-t border-[#232834] space-y-1.5">
          <button
            type="button"
            onClick={onOpenShortcuts}
            className="w-full flex items-center justify-between px-3 py-2 rounded-md bg-[#0B0D10] hover:bg-[#181C24] border border-[#232834] text-xs font-medium text-[#CBD5E1] hover:text-white transition-colors"
          >
            <span className="flex items-center gap-2">
              <Keyboard className="w-3.5 h-3.5 text-[#38BDF8]" />
              <span>Shortcut Overlay</span>
            </span>
            <kbd className="px-1.5 py-0.5 rounded bg-[#12151B] border border-[#232834] font-mono text-[10px] text-[#8B95A5]">
              ?
            </kbd>
          </button>
          <button
            type="button"
            onClick={() => onNavigateTab('annotate')}
            className="w-full flex items-center justify-center gap-1.5 px-3 py-2 rounded-md bg-[#38BDF8] hover:bg-[#56C8FA] text-[#07090C] text-xs font-semibold transition-colors"
          >
            <span>Return to Annotate</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </aside>

      {/* Main Scrollable Help Content */}
      <main className="flex-1 overflow-y-auto p-6 lg:p-8">
        <div className="max-w-[960px] mx-auto space-y-10 pb-12">
          {/* Header & Live Search */}
          <div className="border-b border-[#232834] pb-6 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
              <div>
                <h1 className="text-xl font-semibold text-[#E8ECF2] tracking-tight">
                  Reticle Studio Help &amp; ML Dataset Playbook
                </h1>
                <p className="text-xs text-[#8B95A5] mt-1 max-w-2xl leading-relaxed">
                  Complete reference for every studio workflow, VLM &amp; CV dataset strategy
                  (LoRA, Classification, Detection, VQA, Structured Extraction, Augmentation),
                  AI providers, Dataset Chat, and training-ready exports.
                </p>
              </div>
              <div className="flex items-center gap-2 text-[11px] font-mono tabular-nums text-[#8B95A5] shrink-0">
                <span>6 Core Flows</span>
                <span aria-hidden="true">·</span>
                <span>{SECTIONS.length} Sections</span>
              </div>
            </div>

            <div className="relative max-w-xl">
              <Search className="w-4 h-4 text-[#64748B] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search tools, workflows, LoRA, YOLO, JSON/YAML, CoT, Albumentations, Drive..."
                aria-label="Search help documentation"
                className="w-full bg-[#12151B] border border-[#232834] focus:border-[#38BDF8] rounded-md pl-9 pr-9 py-2 text-xs text-[#E8ECF2] placeholder:text-[#64748B] outline-none transition-colors"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery('')}
                  aria-label="Clear help search"
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 rounded text-[#8B95A5] hover:text-white"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>

            {q && (
              <div className="text-[11px] text-[#8B95A5] font-mono tabular-nums">
                Showing {totalMatches} matching {totalMatches === 1 ? 'entry' : 'entries'} for “{query}”
              </div>
            )}
          </div>

          {/* Empty Search State */}
          {totalMatches === 0 && (
            <div className="p-10 rounded-lg bg-[#12151B] border border-[#232834] text-center space-y-3">
              <p className="text-sm font-medium text-[#E8ECF2]">
                No documentation entries match “{query}”.
              </p>
              <p className="text-xs text-[#8B95A5]">
                Try searching for “LoRA”, “YOLO”, “Caption Studio”, “Dataset Chat”, “JSON”, “CoT”, “Albumentations”, “polygon”, or “Drive”.
              </p>
              <button
                type="button"
                onClick={() => setQuery('')}
                className="px-3.5 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors"
              >
                Clear Search Filter
              </button>
            </div>
          )}

          {/* 1. Core End-to-End Workflows */}
          {filteredWorkflows.length > 0 && (
            <section id="help-sec-workflows" className="scroll-mt-6 space-y-4">
              <div>
                <h2 className="text-sm font-semibold text-[#E8ECF2] flex items-center gap-2">
                  <GitBranch className="w-4 h-4 text-[#38BDF8]" />
                  <span>End-to-End Workflows</span>
                </h2>
                <p className="text-xs text-[#8B95A5] mt-0.5">
                  Six studio pipelines taking raw folders from ingestion and analysis to curated, pre-flight-verified ML exports.
                </p>
              </div>

              <div className="space-y-3">
                {filteredWorkflows.map((flow) => (
                  <article
                    key={flow.number}
                    className="bg-[#12151B] border border-[#232834] rounded-lg p-5 space-y-3"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="space-y-1">
                        <h3 className="text-sm font-semibold text-[#E8ECF2]">
                          <span className="font-mono tabular-nums text-[#38BDF8] mr-2">
                            {flow.number}.
                          </span>
                          {flow.title}
                        </h3>
                        <p className="text-xs text-[#8B95A5] leading-relaxed">{flow.summary}</p>
                      </div>
                      {flow.actionLabel && flow.actionType && (
                        <button
                          type="button"
                          onClick={() => handleWorkflowAction(flow.actionType)}
                          className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap shrink-0"
                        >
                          <span>{flow.actionLabel}</span>
                          <ArrowRight className="w-3 h-3 text-[#38BDF8]" />
                        </button>
                      )}
                    </div>

                    <ol className="space-y-1.5 pt-2 border-t border-[#232834]/70">
                      {flow.steps.map((step, idx) => (
                        <li
                          key={idx}
                          className="flex items-start gap-2.5 text-xs text-[#CBD5E1] leading-relaxed"
                        >
                          <span className="font-mono tabular-nums text-[11px] text-[#64748B] mt-0.5 shrink-0">
                            {idx + 1}.
                          </span>
                          <span>{step}</span>
                        </li>
                      ))}
                    </ol>
                  </article>
                ))}
              </div>
            </section>
          )}

          {/* 2. Choosing a Dataset Type (Playbook) */}
          {filteredDatasetTypes.length > 0 && (
            <section id="help-sec-dataset-types" className="scroll-mt-6 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#E8ECF2] flex items-center gap-2">
                    <Compass className="w-4 h-4 text-[#38BDF8]" />
                    <span>Choosing a Dataset Type</span>
                  </h2>
                  <p className="text-xs text-[#8B95A5] mt-0.5">
                    Start with one question: what does your application need the trained model to return?
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onNavigateTab('analyze')}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                >
                  <ScanSearch className="w-3.5 h-3.5 text-[#38BDF8]" />
                  <span>Analyze My Collection</span>
                </button>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {filteredDatasetTypes.map((dt) => (
                  <article
                    key={dt.id}
                    className="bg-[#12151B] border border-[#232834] rounded-lg p-4 flex flex-col justify-between gap-3"
                  >
                    <div className="space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-[13px] font-semibold text-[#E8ECF2]">{dt.title}</h3>
                        <span className="px-2 py-0.5 rounded bg-[#0B0D10] border border-[#232834] text-[10px] font-mono text-[#38BDF8] whitespace-nowrap">
                          {dt.badge}
                        </span>
                      </div>
                      <p className="text-xs text-[#CBD5E1] leading-relaxed">{dt.goal}</p>
                      <div className="text-[11px] text-[#8B95A5] leading-relaxed">
                        <span className="text-[#CBD5E1] font-medium">Use cases:</span> {dt.useCases}
                      </div>
                    </div>

                    <div className="pt-2.5 border-t border-[#232834]/70 space-y-1.5 text-[11px]">
                      <div className="text-[#8B95A5]">
                        <span className="text-[#CBD5E1] font-medium">In Reticle:</span>{' '}
                        {dt.reticleWorkflow}
                      </div>
                      <div className="text-[#8B95A5]">
                        <span className="text-[#38BDF8] font-medium">Export:</span> {dt.exportFormat}
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            </section>
          )}

          {/* 3. VLM Annotation Best Practices, Structured Extraction & Augmentation */}
          {filteredBestPractices.length > 0 && (
            <section id="help-sec-best-practices" className="scroll-mt-6 space-y-4">
              <div>
                <h2 className="text-sm font-semibold text-[#E8ECF2] flex items-center gap-2">
                  <Code2 className="w-4 h-4 text-[#38BDF8]" />
                  <span>VLM Annotation Best Practices, Structured Output &amp; Augmentation</span>
                </h2>
                <p className="text-xs text-[#8B95A5] mt-0.5">
                  Practical training-signal guidelines for caption consistency, JSON/YAML extraction, Chain-of-Thought reasoning, and post-export Albumentations pipelines.
                </p>
              </div>

              <div className="space-y-3">
                {filteredBestPractices.map((card) => (
                  <article
                    key={card.id}
                    className="bg-[#12151B] border border-[#232834] rounded-lg p-5 space-y-3.5"
                  >
                    <div>
                      <h3 className="text-sm font-semibold text-[#E8ECF2]">{card.title}</h3>
                      <p className="text-xs text-[#8B95A5] mt-0.5 leading-relaxed">
                        {card.subtitle}
                      </p>
                    </div>

                    <ul className="space-y-1.5">
                      {card.bullets.map((b, idx) => (
                        <li
                          key={idx}
                          className="flex items-start gap-2.5 text-xs text-[#CBD5E1] leading-relaxed"
                        >
                          <span className="w-1.5 h-1.5 rounded-full bg-[#38BDF8] mt-1.5 shrink-0" />
                          <span>{b}</span>
                        </li>
                      ))}
                    </ul>

                    {card.codeBlocks && card.codeBlocks.length > 0 && (
                      <div className="grid grid-cols-1 gap-2 pt-1">
                        {card.codeBlocks.map((cb) => (
                          <div
                            key={cb.label}
                            className={`rounded-md border overflow-hidden ${
                              cb.tone === 'good'
                                ? 'border-[#22C55E]/35 bg-[#07090C]'
                                : cb.tone === 'avoid'
                                  ? 'border-[#EF4444]/35 bg-[#07090C]'
                                  : 'border-[#232834] bg-[#07090C]'
                            }`}
                          >
                            <div
                              className={`px-3 py-1 text-[10px] font-mono border-b ${
                                cb.tone === 'good'
                                  ? 'text-[#22C55E] border-[#22C55E]/20 bg-[#22C55E]/5'
                                  : cb.tone === 'avoid'
                                    ? 'text-[#FCA5A5] border-[#EF4444]/20 bg-[#EF4444]/5'
                                    : 'text-[#8B95A5] border-[#232834] bg-[#0F1218]'
                              }`}
                            >
                              {cb.label}
                            </div>
                            <pre className="p-3 text-[11px] font-mono text-[#E8ECF2] overflow-x-auto leading-relaxed">
                              <code>{cb.code}</code>
                            </pre>
                          </div>
                        ))}
                      </div>
                    )}

                    {card.callout && (
                      <div className="px-3.5 py-2.5 rounded-md bg-[#38BDF8]/10 border border-[#38BDF8]/25 text-xs text-[#E8ECF2] leading-relaxed">
                        {card.callout}
                      </div>
                    )}
                  </article>
                ))}
              </div>
            </section>
          )}

          {/* 4. Analyze & Organize Studios */}
          {filteredAnalyzeOrganize.length > 0 && (
            <section id="help-sec-analyze-organize" className="scroll-mt-6 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#E8ECF2] flex items-center gap-2">
                    <FolderKanban className="w-4 h-4 text-[#38BDF8]" />
                    <span>Analyze &amp; Organize Studios</span>
                  </h2>
                  <p className="text-xs text-[#8B95A5] mt-0.5">
                    Inspect collection health, run multimodal readiness scoring, drag-and-drop folders/classes, and balance Train/Val/Test splits.
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onNavigateTab('analyze')}
                    className="px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                  >
                    Analyze
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigateTab('organize')}
                    className="px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                  >
                    Organize
                  </button>
                </div>
              </div>
              {renderControlTable(filteredAnalyzeOrganize)}
            </section>
          )}

          {/* 5. Caption Studio & Dataset Chat */}
          {filteredCaptionChat.length > 0 && (
            <section id="help-sec-caption-chat" className="scroll-mt-6 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#E8ECF2] flex items-center gap-2">
                    <MessageSquare className="w-4 h-4 text-[#38BDF8]" />
                    <span>Caption Studio &amp; Integrated Dataset Chat</span>
                  </h2>
                  <p className="text-xs text-[#8B95A5] mt-0.5">
                    High-speed LoRA/VLM captioning inside Annotate paired with a persistent multimodal chat dock across every workspace tab.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onNavigateTab('annotate')}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                >
                  <span>Open Annotate</span>
                  <ArrowRight className="w-3 h-3 text-[#38BDF8]" />
                </button>
              </div>
              {renderControlTable(filteredCaptionChat)}
            </section>
          )}

          {/* 5b. Embeddings Studio */}
          {filteredEmbeddingsStudio.length > 0 && (
            <section id="help-sec-embeddings-studio" className="scroll-mt-6 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#E8ECF2] flex items-center gap-2">
                    <Compass className="w-4 h-4 text-[#38BDF8]" />
                    <span>Embeddings Studio &amp; Vector Export</span>
                  </h2>
                  <p className="text-xs text-[#8B95A5] mt-0.5">
                    Generate Gemini, NanoGPT, or OpenRouter embeddings, explore 2D UMAP/PCA clusters, lasso-curate datasets, and export native NumPy .npy files.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onNavigateTab('embeddings')}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                >
                  <span>Open Embeddings</span>
                  <ArrowRight className="w-3 h-3 text-[#38BDF8]" />
                </button>
              </div>
              {renderControlTable(filteredEmbeddingsStudio)}
            </section>
          )}

          {/* 6. Top Navigation Bar */}
          {filteredTopbar.length > 0 && (
            <section id="help-sec-topbar" className="scroll-mt-6 space-y-3">
              <div>
                <h2 className="text-sm font-semibold text-[#E8ECF2]">Top Navigation Bar</h2>
                <p className="text-xs text-[#8B95A5] mt-0.5">
                  Global project switching, view tabs, AI endpoint selection, Google Drive access, and image import.
                </p>
              </div>
              {renderControlTable(filteredTopbar)}
            </section>
          )}

          {/* 7. Tool Rail & Canvas Controls */}
          {filteredToolRail.length > 0 && (
            <section id="help-sec-toolrail" className="scroll-mt-6 space-y-3">
              <div>
                <h2 className="text-sm font-semibold text-[#E8ECF2]">
                  Tool Rail &amp; Canvas Controls
                </h2>
                <p className="text-xs text-[#8B95A5] mt-0.5">
                  Every drawing, editing, cropping, history, and display calibration button on the left vertical rail in Geometry mode.
                </p>
              </div>
              {renderControlTable(filteredToolRail)}
            </section>
          )}

          {/* 8. Image Queue & Inspector Panel */}
          {filteredQueueInspector.length > 0 && (
            <section id="help-sec-queue-inspector" className="scroll-mt-6 space-y-3">
              <div>
                <h2 className="text-sm font-semibold text-[#E8ECF2]">
                  Image Queue &amp; Right Inspector Panel
                </h2>
                <p className="text-xs text-[#8B95A5] mt-0.5">
                  Image navigation, layer multi-select, AI suggestion review, caption drafting, and hierarchical Class / Object management.
                </p>
              </div>
              {renderControlTable(filteredQueueInspector)}
            </section>
          )}

          {/* 9. Dataset Gallery & Batch Studio */}
          {filteredDatasetBatch.length > 0 && (
            <section id="help-sec-dataset-batch" className="scroll-mt-6 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#E8ECF2]">
                    Dataset Gallery &amp; Batch Operations Studio
                  </h2>
                  <p className="text-xs text-[#8B95A5] mt-0.5">
                    Import nested folders, filter duplicates or low-res files, split, multi-select, and transform entire subsets at once.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onNavigateTab('dataset')}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                >
                  <span>Open Dataset</span>
                  <ArrowRight className="w-3 h-3 text-[#38BDF8]" />
                </button>
              </div>
              {renderControlTable(filteredDatasetBatch)}
            </section>
          )}

          {/* 10. Crop Studio */}
          {filteredCropStudio.length > 0 && (
            <section id="help-sec-crop-studio" className="scroll-mt-6 space-y-3">
              <div>
                <h2 className="text-sm font-semibold text-[#E8ECF2] flex items-center gap-2">
                  <Scissors className="w-4 h-4 text-[#38BDF8]" />
                  <span>Crop Image Studio</span>
                </h2>
                <p className="text-xs text-[#8B95A5] mt-0.5">
                  Non-destructive or in-place cropping with automatic bounding-box, polygon, polyline, and keypoint coordinate remapping.
                </p>
              </div>
              {renderControlTable(filteredCropStudio)}
            </section>
          )}

          {/* 11. AI Vision Providers */}
          {filteredAIProviders.length > 0 && (
            <section id="help-sec-ai-providers" className="scroll-mt-6 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#E8ECF2]">
                    AI Vision Providers, Custom System Prompt &amp; Server Secrets
                  </h2>
                  <p className="text-xs text-[#8B95A5] mt-0.5">
                    Fetch live Google AI, OpenRouter, NanoGPT, or custom models while keeping all API keys strictly on the server.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={onOpenAIProvider}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                >
                  <Cpu className="w-3.5 h-3.5 text-[#38BDF8]" />
                  <span>Open AI Provider Settings</span>
                </button>
              </div>
              {renderControlTable(filteredAIProviders)}
            </section>
          )}

          {/* 12. Analytics, Export & Google Drive */}
          {filteredAnalyticsExport.length > 0 && (
            <section id="help-sec-analytics-export" className="scroll-mt-6 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#E8ECF2]">
                    Pre-Flight Checks, Training ZIPs, Masks &amp; Google Drive
                  </h2>
                  <p className="text-xs text-[#8B95A5] mt-0.5">
                    Validate readiness, preview output trees, export LoRA / Classification / YOLO / COCO / JSONL / CSV / Masks ZIPs, and sync with Drive.
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onNavigateTab('analytics')}
                    className="px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                  >
                    Analytics
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigateTab('export')}
                    className="px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                  >
                    Export
                  </button>
                  <button
                    type="button"
                    onClick={onOpenDrive}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#181C24] hover:bg-[#232834] border border-[#232834] text-xs font-medium text-[#E8ECF2] transition-colors whitespace-nowrap"
                  >
                    <HardDrive className="w-3.5 h-3.5 text-[#38BDF8]" />
                    <span>Google Drive</span>
                  </button>
                </div>
              </div>
              {renderControlTable(filteredAnalyticsExport)}
            </section>
          )}

          {/* 13. Keyboard Shortcuts Reference */}
          {filteredShortcuts.length > 0 && (
            <section id="help-sec-shortcuts" className="scroll-mt-6 space-y-3">
              <div>
                <h2 className="text-sm font-semibold text-[#E8ECF2] flex items-center gap-2">
                  <Keyboard className="w-4 h-4 text-[#38BDF8]" />
                  <span>Keyboard Shortcuts</span>
                </h2>
                <p className="text-xs text-[#8B95A5] mt-0.5">
                  Active in Annotate whenever no text input or modal dialog is focused.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {filteredShortcuts.map((group) => (
                  <div
                    key={group.title}
                    className="bg-[#12151B] border border-[#232834] rounded-lg p-4 space-y-2.5"
                  >
                    <h3 className="text-xs font-semibold text-[#38BDF8]">{group.title}</h3>
                    <div className="divide-y divide-[#232834]/60">
                      {group.items.map(([key, desc]) => (
                        <div
                          key={key}
                          className="py-1.5 flex items-center justify-between gap-2 text-xs"
                        >
                          <span className="text-[#CBD5E1]">{desc}</span>
                          <kbd className="px-1.5 py-0.5 rounded bg-[#07090C] border border-[#232834] font-mono text-[10px] text-[#E8ECF2] whitespace-nowrap shrink-0">
                            {key}
                          </kbd>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Footer Quick Note */}
          <footer className="pt-4 border-t border-[#232834] flex flex-wrap items-center justify-between gap-3 text-[11px] text-[#64748B]">
            <span className="flex items-center gap-1.5">
              <HelpCircle className="w-3.5 h-3.5 text-[#8B95A5]" />
              <span>
                All projects, images, captions, folders, and annotations are stored locally in your
                browser’s IndexedDB and persist automatically across reloads.
              </span>
            </span>
            <button
              type="button"
              onClick={onOpenShortcuts}
              className="text-[#8B95A5] hover:text-[#E8ECF2] transition-colors"
            >
              Open Shortcut Overlay (?)
            </button>
          </footer>
        </div>
      </main>
    </div>
  );
}
