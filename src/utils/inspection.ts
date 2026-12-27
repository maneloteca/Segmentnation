import type { DatasetImage } from '../types/annotation';

export type ImageOrientation = 'landscape' | 'portrait' | 'square';

export const LOW_RES_THRESHOLD_PX = 512;
export const EXTREME_ASPECT_THRESHOLD = 2.6;

export interface ImageQualityFlags {
  orientation: ImageOrientation;
  aspectRatio: number;
  isLowRes: boolean;
  isDuplicate: boolean;
  isExtremeAspect: boolean;
  isFlagged: boolean;
}

export interface CollectionInspectionStats {
  totalImages: number;
  totalBytes: number;
  meanWidth: number;
  meanHeight: number;
  minWidth: number;
  minHeight: number;
  orientations: Record<ImageOrientation, number>;
  duplicateIds: Set<string>;
  duplicateGroupCount: number;
  lowResIds: Set<string>;
  extremeAspectIds: Set<string>;
  flaggedIds: Set<string>;
  flagsByImageId: Map<string, ImageQualityFlags>;
}

/**
 * Computes a fast SHA-256 hex digest of a Blob for exact duplicate detection.
 * Falls back to a deterministic FNV-1a fingerprint if WebCrypto is unavailable.
 */
export async function computeBlobContentHash(blob: Blob): Promise<string> {
  const buf = await blob.arrayBuffer();
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const hashBuf = await crypto.subtle.digest('SHA-256', buf);
    const bytes = new Uint8Array(hashBuf);
    let hex = '';
    for (let i = 0; i < bytes.length; i++) {
      hex += bytes[i].toString(16).padStart(2, '0');
    }
    return hex;
  }

  // Fallback FNV-1a 32-bit + byte length
  const bytes = new Uint8Array(buf);
  let h = 2166136261;
  const step = Math.max(1, Math.floor(bytes.length / 4096));
  for (let i = 0; i < bytes.length; i += step) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619);
  }
  return `fnv-${bytes.length}-${(h >>> 0).toString(16)}`;
}

export function getImageOrientation(width: number, height: number): ImageOrientation {
  if (!width || !height) return 'square';
  const ratio = width / height;
  if (ratio > 1.06) return 'landscape';
  if (ratio < 0.94) return 'portrait';
  return 'square';
}

export function isLowResolution(width: number, height: number): boolean {
  if (!width || !height) return false;
  return Math.min(width, height) < LOW_RES_THRESHOLD_PX;
}

export function isExtremeAspectRatio(width: number, height: number): boolean {
  if (!width || !height) return false;
  const ratio = Math.max(width / height, height / width);
  return ratio >= EXTREME_ASPECT_THRESHOLD;
}

export function formatBytesCompact(bytes: number): string {
  if (!bytes || bytes <= 0) return '0 B';
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

/**
 * Aggregates collection-level quality, resolution, orientation, and duplicate metrics.
 */
export function inspectCollection(images: DatasetImage[]): CollectionInspectionStats {
  const orientations: Record<ImageOrientation, number> = {
    landscape: 0,
    portrait: 0,
    square: 0,
  };
  const hashCounts = new Map<string, string[]>();
  const lowResIds = new Set<string>();
  const extremeAspectIds = new Set<string>();

  let totalBytes = 0;
  let sumW = 0;
  let sumH = 0;
  let minWidth = images.length > 0 ? Number.POSITIVE_INFINITY : 0;
  let minHeight = images.length > 0 ? Number.POSITIVE_INFINITY : 0;

  for (const img of images) {
    totalBytes += img.fileSizeBytes ?? 0;
    sumW += img.width || 0;
    sumH += img.height || 0;
    if (img.width > 0 && img.width < minWidth) minWidth = img.width;
    if (img.height > 0 && img.height < minHeight) minHeight = img.height;

    const orient = getImageOrientation(img.width, img.height);
    orientations[orient] += 1;

    if (isLowResolution(img.width, img.height)) {
      lowResIds.add(img.id);
    }
    if (isExtremeAspectRatio(img.width, img.height)) {
      extremeAspectIds.add(img.id);
    }

    if (img.contentHash) {
      const list = hashCounts.get(img.contentHash);
      if (list) list.push(img.id);
      else hashCounts.set(img.contentHash, [img.id]);
    }
  }

  const duplicateIds = new Set<string>();
  let duplicateGroupCount = 0;
  for (const ids of hashCounts.values()) {
    if (ids.length > 1) {
      duplicateGroupCount += 1;
      for (const id of ids) duplicateIds.add(id);
    }
  }

  const flaggedIds = new Set<string>();
  const flagsByImageId = new Map<string, ImageQualityFlags>();

  for (const img of images) {
    const orientation = getImageOrientation(img.width, img.height);
    const aspectRatio = img.height > 0 ? img.width / img.height : 1;
    const lowRes = lowResIds.has(img.id);
    const dup = duplicateIds.has(img.id);
    const extreme = extremeAspectIds.has(img.id);
    const flagged = lowRes || dup || extreme;
    if (flagged) flaggedIds.add(img.id);

    flagsByImageId.set(img.id, {
      orientation,
      aspectRatio,
      isLowRes: lowRes,
      isDuplicate: dup,
      isExtremeAspect: extreme,
      isFlagged: flagged,
    });
  }

  return {
    totalImages: images.length,
    totalBytes,
    meanWidth: images.length > 0 ? Math.round(sumW / images.length) : 0,
    meanHeight: images.length > 0 ? Math.round(sumH / images.length) : 0,
    minWidth: Number.isFinite(minWidth) ? minWidth : 0,
    minHeight: Number.isFinite(minHeight) ? minHeight : 0,
    orientations,
    duplicateIds,
    duplicateGroupCount,
    lowResIds,
    extremeAspectIds,
    flaggedIds,
    flagsByImageId,
  };
}

/**
 * Evenly samples up to `maxCount` images from a collection for AI visual analysis.
 */
export function sampleRepresentativeImages(
  images: DatasetImage[],
  maxCount = 10
): DatasetImage[] {
  if (images.length <= maxCount) return images;
  const result: DatasetImage[] = [];
  const step = (images.length - 1) / (maxCount - 1);
  for (let i = 0; i < maxCount; i++) {
    const idx = Math.round(i * step);
    const item = images[idx];
    if (item && !result.some((r) => r.id === item.id)) {
      result.push(item);
    }
  }
  return result;
}
