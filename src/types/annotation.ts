export type AnnotationType = 'bbox' | 'polygon' | 'polyline' | 'keypoint';

export type ToolMode = 'select' | 'bbox' | 'polygon' | 'polyline' | 'keypoint' | 'pan';

export type SplitType = 'train' | 'val' | 'test';

export type ReviewStatus = 'unlabeled' | 'in_progress' | 'labeled' | 'verified';

export type ViewTab =
  | 'annotate'
  | 'dataset'
  | 'analyze'
  | 'organize'
  | 'analytics'
  | 'embeddings'
  | 'export'
  | 'help';

export type AnnotateMode = 'geometry' | 'caption';

export type CaptionStyle = 'descriptive' | 'tags' | 'concise' | 'technical';

export type DatasetTargetFormat = 'lora' | 'classification' | 'detection';

export interface FormatRecommendation {
  format: DatasetTargetFormat;
  title: string;
  score: number; // 0..100
  status: 'promising' | 'needs_work' | 'ready';
  rationale: string;
  strengths: string[];
  watchOuts: string[];
  nextStep: string;
}

export interface GapChecklistItem {
  id: string;
  title: string;
  description: string;
  priority: 'high' | 'medium' | 'low';
  target: string;
  completed: boolean;
}

export interface CollectionAnalysisReport {
  summary: string;
  suggestedTriggerWord: string;
  detectedSubjects: string[];
  suggestedFolders: string[];
  recommendations: FormatRecommendation[];
  provider: AIProviderId;
  model: string;
  analyzedAt: number;
  sampleCount: number;
}

export type DatasetChatAction =
  | {
      id: string;
      type: 'set_caption';
      imageIds: string[];
      caption: string;
      shortCaption?: string;
      label: string;
    }
  | {
      id: string;
      type: 'add_tags';
      imageIds: string[];
      tags: string[];
      label: string;
    }
  | {
      id: string;
      type: 'set_folder';
      imageIds: string[];
      folder: string;
      label: string;
    }
  | {
      id: string;
      type: 'set_class';
      imageIds: string[];
      className: string;
      label: string;
    };

export interface DatasetChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  scope: 'selected' | 'dataset';
  imageCount: number;
  createdAt: number;
  actions?: DatasetChatAction[];
  appliedActionIds?: string[];
}

export interface Point {
  x: number;
  y: number;
}

export interface LabelObject {
  id: string;
  classId: string;
  name: string;
  color: string;
  hotkey?: string; // '1'..'9'
  visible: boolean;
}

export interface LabelClass {
  id: string;
  name: string;
  color: string;
  visible: boolean;
  objects: LabelObject[];
}

export interface AnnotationAttributes {
  occluded: boolean;
  truncated: boolean;
  crowd: boolean;
}

interface BaseAnnotation {
  id: string;
  type: AnnotationType;
  classId: string;
  objectId: string;
  visible: boolean;
  locked: boolean;
  attributes: AnnotationAttributes;
  note?: string;
  source?: 'manual' | 'ai_suggestion';
  confidence?: number;
}

export interface BBoxAnnotation extends BaseAnnotation {
  type: 'bbox';
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface PolygonAnnotation extends BaseAnnotation {
  type: 'polygon';
  points: Point[];
}

export interface PolylineAnnotation extends BaseAnnotation {
  type: 'polyline';
  points: Point[];
}

export interface KeypointAnnotation extends BaseAnnotation {
  type: 'keypoint';
  x: number;
  y: number;
}

export type Annotation =
  | BBoxAnnotation
  | PolygonAnnotation
  | PolylineAnnotation
  | KeypointAnnotation;

export interface DatasetImage {
  id: string;
  projectId: string;
  fileName: string;
  mimeType: string;
  width: number;
  height: number;
  split: SplitType;
  status: ReviewStatus;
  caption: string;
  shortCaption: string;
  tags: string[];
  annotations: Annotation[];
  /** Curation folder name (defaults to 'unassigned') */
  folder?: string;
  /** Image-level class ID for classification datasets */
  imageClassId?: string | null;
  /** File byte size captured on ingest or hydrated lazily */
  fileSizeBytes?: number;
  /** Content fingerprint (SHA-256 hex) for exact duplicate detection */
  contentHash?: string;
  /** Fallback static path for pre-seeded assets if blob not yet persisted */
  seedUrl?: string;
  createdAt: number;
  updatedAt: number;
}

export interface Project {
  id: string;
  name: string;
  description: string;
  classes: LabelClass[];
  activeImageId: string | null;
  /** Target dataset format chosen from Analyze or manually */
  targetFormat?: DatasetTargetFormat | null;
  /** User-created or AI-suggested curation folders */
  folders?: string[];
  /** Active LoRA trigger word prefix */
  triggerWord?: string;
  /** Last AI collection analysis report */
  analysisReport?: CollectionAnalysisReport | null;
  /** Interactive curation gap checklist */
  gapChecklist?: GapChecklistItem[];
  createdAt: number;
  updatedAt: number;
}

export interface ImageDisplaySettings {
  brightness: number; // 50..200 (%)
  contrast: number; // 50..200 (%)
  saturation: number; // 0..200 (%)
  maskOpacity: number; // 0.05..0.65
  showLabels: boolean;
  showClassPrefix: boolean; // true => "Clothes / Dress", false => "Dress"
  showCrosshair: boolean;
}

export interface AIDetectionResult {
  className: string;
  objectName: string;
  box_2d: [number, number, number, number]; // [ymin, xmin, ymax, xmax] 0..1000
  confidence: number;
}

export interface AICaptionResult {
  caption: string;
  shortCaption: string;
  tags: string[];
}

export interface ToastMessage {
  id: string;
  text: string;
  tone: 'info' | 'success' | 'error';
}

export type AIProviderId = 'gemini' | 'openrouter' | 'nanogpt' | 'custom';

export interface AIProviderSelection {
  provider: AIProviderId;
  model: string;
  systemPrompt?: string;
}

export interface AIProviderInfo {
  id: AIProviderId;
  name: string;
  endpointDisplay: string;
  configured: boolean;
  requiredEnvVars: string[];
  defaultModel: string;
  recommendedModels: Array<{ id: string; label: string }>;
}

export type EmbeddingProviderId = 'gemini' | 'nanogpt' | 'openrouter';

export type EmbeddingModality = 'multimodal' | 'image' | 'text';

export interface EmbeddingModelInfo {
  id: string;
  name: string;
  supportsImage: boolean;
  supportsText: boolean;
  defaultDimensions?: number;
}

export interface EmbeddingProviderInfo {
  id: EmbeddingProviderId;
  name: string;
  endpointDisplay: string;
  configured: boolean;
  requiredEnvVars: string[];
  defaultModel: string;
  recommendedModels: EmbeddingModelInfo[];
}

export interface ImageEmbeddingRecord {
  /** Composite key: `${projectId}::${provider}::${model}::${modality}::${imageId}` */
  key: string;
  projectId: string;
  imageId: string;
  provider: EmbeddingProviderId;
  model: string;
  modality: EmbeddingModality;
  dimensions: number;
  /** L2-normalized embedding vector */
  vector: number[];
  /** Content + metadata signature to detect stale embeddings */
  inputSignature: string;
  createdAt: number;
}



