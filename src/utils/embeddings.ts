import JSZip from 'jszip';
import type {
  DatasetImage,
  EmbeddingModality,
  EmbeddingProviderId,
  ImageEmbeddingRecord,
  LabelClass,
  Project,
} from '../types/annotation';
import { resolveTaxonomy } from './geometry';

export function buildEmbeddingKey(
  projectId: string,
  provider: EmbeddingProviderId,
  model: string,
  modality: EmbeddingModality,
  imageId: string
): string {
  return `${projectId}::${provider}::${model}::${modality}::${imageId}`;
}

export function buildEmbeddingTextForImage(image: DatasetImage, classes: LabelClass[]): string {
  const parts: string[] = [];
  if (image.caption.trim()) {
    parts.push(`Caption: ${image.caption.trim()}`);
  }
  if (image.shortCaption.trim()) {
    parts.push(`Summary: ${image.shortCaption.trim()}`);
  }
  if (image.tags.length > 0) {
    parts.push(`Tags: ${image.tags.join(', ')}`);
  }
  if (image.imageClassId) {
    const cls = classes.find((c) => c.id === image.imageClassId);
    if (cls) parts.push(`Class: ${cls.name}`);
  }
  const labels = Array.from(
    new Set(
      image.annotations
        .filter((a) => a.source !== 'ai_suggestion')
        .map((a) => resolveTaxonomy(classes, a.classId, a.objectId).fullLabel)
    )
  );
  if (labels.length > 0) {
    parts.push(`Objects: ${labels.join(', ')}`);
  }
  if (image.folder && image.folder !== 'unassigned') {
    parts.push(`Folder: ${image.folder}`);
  }
  if (parts.length === 0) {
    parts.push(`Filename: ${image.fileName}`);
  }
  return parts.join('\n');
}

function fastStringHash(input: string): string {
  let h = 2166136261;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

export function computeEmbeddingSignature(
  image: DatasetImage,
  classes: LabelClass[],
  modality: EmbeddingModality,
  dimensions?: number
): string {
  const imgSig = image.contentHash || `${image.fileName}:${image.width}x${image.height}:${image.fileSizeBytes ?? 0}`;
  const textSig = fastStringHash(buildEmbeddingTextForImage(image, classes));
  const dimTag = dimensions ? `d${dimensions}` : 'dauto';
  if (modality === 'image') return `img:${imgSig}:${dimTag}`;
  if (modality === 'text') return `txt:${textSig}:${dimTag}`;
  return `mm:${imgSig}:${textSig}:${dimTag}`;
}

export function l2Normalize(vec: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq);
  if (!Number.isFinite(norm) || norm <= 1e-12) return vec.slice();
  return vec.map((v) => v / norm);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA * normB);
  if (denom <= 1e-12) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

function createSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface Point2D {
  x: number;
  y: number;
}

export interface ProjectionResult {
  coords: Record<string, Point2D>;
  explainedVariance?: [number, number];
}

function normalizeCoordsToUnitBox(points: Array<{ id: string; x: number; y: number }>): Record<string, Point2D> {
  if (points.length === 0) return {};
  if (points.length === 1) return { [points[0].id]: { x: 0, y: 0 } };

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of points) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const scale = Math.max(spanX, spanY, 1e-6);
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;

  const out: Record<string, Point2D> = {};
  for (const p of points) {
    out[p.id] = {
      x: ((p.x - cx) / scale) * 1.8,
      y: ((p.y - cy) / scale) * 1.8,
    };
  }
  return out;
}

/**
 * Exact 2D PCA using centered Gram matrix power iteration with deflation (fast for N << D).
 * Returns normalized 2D coordinates in [-0.9, 0.9] and explained variance percentages [pc1%, pc2%].
 */
export function computePCA2D(
  items: Array<{ id: string; vector: number[] }>
): ProjectionResult {
  const n = items.length;
  if (n === 0) return { coords: {}, explainedVariance: [0, 0] };
  if (n === 1) return { coords: { [items[0].id]: { x: 0, y: 0 } }, explainedVariance: [100, 0] };

  const d = items[0].vector.length;
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) {
    const v = items[i].vector;
    for (let j = 0; j < d; j++) mean[j] += v[j];
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  // Centered matrix X (n x d)
  const centered: Float64Array[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Float64Array(d);
    const v = items[i].vector;
    for (let j = 0; j < d; j++) row[j] = v[j] - mean[j];
    centered[i] = row;
  }

  // Gram matrix G = X * X^T (n x n), symmetric PSD
  const gram = new Float64Array(n * n);
  let totalTrace = 0;
  for (let i = 0; i < n; i++) {
    const xi = centered[i];
    for (let j = i; j < n; j++) {
      const xj = centered[j];
      let dot = 0;
      for (let k = 0; k < d; k++) dot += xi[k] * xj[k];
      gram[i * n + j] = dot;
      gram[j * n + i] = dot;
      if (i === j) totalTrace += dot;
    }
  }

  const rng = createSeededRng(1337);
  const powerIter = (
    deflateVec?: Float64Array,
    deflateVal?: number
  ): { vec: Float64Array; val: number } => {
    const v = new Float64Array(n);
    for (let i = 0; i < n; i++) v[i] = rng() - 0.5;
    let norm = Math.sqrt(v.reduce((acc, x) => acc + x * x, 0)) || 1;
    for (let i = 0; i < n; i++) v[i] /= norm;

    let eigVal = 0;
    const next = new Float64Array(n);
    for (let iter = 0; iter < 80; iter++) {
      for (let i = 0; i < n; i++) {
        let s = 0;
        const rowOff = i * n;
        for (let j = 0; j < n; j++) s += gram[rowOff + j] * v[j];
        next[i] = s;
      }
      if (deflateVec && deflateVal && deflateVal > 0) {
        let proj = 0;
        for (let i = 0; i < n; i++) proj += deflateVec[i] * v[i];
        for (let i = 0; i < n; i++) next[i] -= deflateVal * proj * deflateVec[i];
      }
      // Enforce orthogonality against deflateVec
      if (deflateVec) {
        let proj = 0;
        for (let i = 0; i < n; i++) proj += deflateVec[i] * next[i];
        for (let i = 0; i < n; i++) next[i] -= proj * deflateVec[i];
      }

      let nrm = 0;
      for (let i = 0; i < n; i++) nrm += next[i] * next[i];
      nrm = Math.sqrt(nrm);
      if (nrm <= 1e-12) return { vec: v, val: 0 };

      let diff = 0;
      for (let i = 0; i < n; i++) {
        const nv = next[i] / nrm;
        diff += Math.abs(nv - v[i]);
        v[i] = nv;
      }
      eigVal = nrm;
      if (diff < 1e-7) break;
    }
    return { vec: v, val: Math.max(0, eigVal) };
  };

  const pc1 = powerIter();
  const pc2 = n > 2 ? powerIter(pc1.vec, pc1.val) : { vec: new Float64Array(n), val: 0 };

  const s1 = Math.sqrt(pc1.val);
  const s2 = Math.sqrt(pc2.val);

  const rawPoints = items.map((item, i) => ({
    id: item.id,
    x: pc1.vec[i] * s1,
    y: n === 2 ? 0 : pc2.vec[i] * s2,
  }));

  const safeTrace = totalTrace > 1e-12 ? totalTrace : 1;
  const pct1 = Math.min(100, Math.round((pc1.val / safeTrace) * 1000) / 10);
  const pct2 = Math.min(100 - pct1, Math.round((pc2.val / safeTrace) * 1000) / 10);

  return {
    coords: normalizeCoordsToUnitBox(rawPoints),
    explainedVariance: [pct1, pct2],
  };
}

/**
 * Deterministic 2D UMAP layout built on cosine k-NN fuzzy simplicial set + PCA initialization.
 */
export function computeUMAP2D(
  items: Array<{ id: string; vector: number[] }>,
  options: { nNeighbors?: number; minDist?: number; epochs?: number } = {}
): ProjectionResult {
  const n = items.length;
  if (n <= 3) return computePCA2D(items);

  const k = Math.max(2, Math.min(n - 1, Math.round(options.nNeighbors ?? Math.min(10, n - 1))));
  const minDist = Math.max(0.05, Math.min(0.95, options.minDist ?? 0.25));
  const epochs = options.epochs ?? (n <= 80 ? 220 : n <= 250 ? 160 : 120);

  // 1. Pairwise cosine distance matrix
  const distMatrix = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const sim = cosineSimilarity(items[i].vector, items[j].vector);
      const dist = Math.max(0, 1 - sim);
      distMatrix[i * n + j] = dist;
      distMatrix[j * n + i] = dist;
    }
  }

  // 2. Smooth k-NN fuzzy membership strengths (UMAP smooth_knn_dist)
  const target = Math.log2(k);
  const directedEdges = new Map<string, number>();

  for (let i = 0; i < n; i++) {
    const neighbors: Array<{ j: number; d: number }> = [];
    for (let j = 0; j < n; j++) {
      if (i !== j) neighbors.push({ j, d: distMatrix[i * n + j] });
    }
    neighbors.sort((a, b) => a.d - b.d);
    const knn = neighbors.slice(0, k);
    const rho = knn[0]?.d ?? 0;

    // Binary search sigma so sum(exp(-(d - rho)/sigma)) == log2(k)
    let lo = 1e-4;
    let hi = 100;
    let sigma = 1.0;
    for (let step = 0; step < 32; step++) {
      sigma = (lo + hi) / 2;
      let sum = 0;
      for (const nb of knn) {
        const diff = Math.max(0, nb.d - rho);
        sum += Math.exp(-diff / sigma);
      }
      if (Math.abs(sum - target) < 1e-4) break;
      if (sum > target) hi = sigma;
      else lo = sigma;
    }

    for (const nb of knn) {
      const diff = Math.max(0, nb.d - rho);
      const w = diff <= 0 ? 1.0 : Math.exp(-diff / Math.max(1e-5, sigma));
      directedEdges.set(`${i}:${nb.j}`, w);
    }
  }

  // 3. Fuzzy set union symmetrization: w_sym = w_ij + w_ji - w_ij * w_ji
  const edges: Array<{ i: number; j: number; w: number }> = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const wij = directedEdges.get(`${i}:${j}`) ?? 0;
      const wji = directedEdges.get(`${j}:${i}`) ?? 0;
      const w = wij + wji - wij * wji;
      if (w > 1e-3) {
        edges.push({ i, j, w });
      }
    }
  }

  // 4. Initialize layout from PCA 2D for global orientation consistency
  const pca = computePCA2D(items);
  const rng = createSeededRng(4242);
  const posX = new Float64Array(n);
  const posY = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const p = pca.coords[items[i].id] ?? { x: 0, y: 0 };
    posX[i] = p.x * 4 + (rng() - 0.5) * 0.05;
    posY[i] = p.y * 4 + (rng() - 0.5) * 0.05;
  }

  // Curve parameters approximated cleanly from minDist
  const a = 1.6 / Math.pow(minDist + 0.25, 0.75);
  const b = 0.85;
  const negSamplesPerEdge = 4;

  // 5. Stochastic layout optimization (attraction along fuzzy edges + negative sampling repulsion)
  for (let epoch = 0; epoch < epochs; epoch++) {
    const alpha = 1.0 * (1 - epoch / epochs);
    for (let eIdx = 0; eIdx < edges.length; eIdx++) {
      const { i, j, w } = edges[eIdx];
      if (rng() > w) continue;

      const dx = posX[i] - posX[j];
      const dy = posY[i] - posY[j];
      const distSq = dx * dx + dy * dy + 1e-4;
      const gradCoef = (-2 * a * b * Math.pow(distSq, b - 1)) / (1 + a * Math.pow(distSq, b));
      const clampedX = Math.max(-4, Math.min(4, gradCoef * dx));
      const clampedY = Math.max(-4, Math.min(4, gradCoef * dy));

      posX[i] += alpha * clampedX * 0.45;
      posY[i] += alpha * clampedY * 0.45;
      posX[j] -= alpha * clampedX * 0.45;
      posY[j] -= alpha * clampedY * 0.45;

      // Repulsive negative samples
      for (let ns = 0; ns < negSamplesPerEdge; ns++) {
        const neg = Math.floor(rng() * n);
        if (neg === i) continue;
        const rdx = posX[i] - posX[neg];
        const rdy = posY[i] - posY[neg];
        const rDistSq = rdx * rdx + rdy * rdy + 1e-3;
        const repCoef = (2 * b) / ((0.01 + rDistSq) * (1 + a * Math.pow(rDistSq, b)));
        const rClampX = Math.max(-4, Math.min(4, repCoef * rdx));
        const rClampY = Math.max(-4, Math.min(4, repCoef * rdy));
        posX[i] += alpha * rClampX * 0.35;
        posY[i] += alpha * rClampY * 0.35;
      }
    }
  }

  const rawPoints = items.map((item, i) => ({
    id: item.id,
    x: posX[i],
    y: posY[i],
  }));

  return { coords: normalizeCoordsToUnitBox(rawPoints) };
}

export interface KMeansResult {
  assignments: Record<string, number>;
  clusterCounts: number[];
}

export function computeKMeans(
  items: Array<{ id: string; vector: number[] }>,
  requestedK: number
): KMeansResult {
  const n = items.length;
  if (n === 0) return { assignments: {}, clusterCounts: [] };
  const k = Math.max(1, Math.min(n, Math.round(requestedK)));
  if (k === 1) {
    const assignments: Record<string, number> = {};
    for (const it of items) assignments[it.id] = 0;
    return { assignments, clusterCounts: [n] };
  }

  const d = items[0].vector.length;
  const rng = createSeededRng(9001 + k * 37);

  // K-Means++ initialization
  const centroids: number[][] = [];
  centroids.push(items[Math.floor(rng() * n)].vector.slice());

  while (centroids.length < k) {
    const dists = items.map((it) => {
      let minDist = Infinity;
      for (const c of centroids) {
        const dist = Math.max(0, 1 - cosineSimilarity(it.vector, c));
        if (dist < minDist) minDist = dist;
      }
      return minDist * minDist;
    });
    const total = dists.reduce((a, b) => a + b, 0);
    if (total <= 1e-12) {
      centroids.push(items[centroids.length % n].vector.slice());
      continue;
    }
    let threshold = rng() * total;
    let chosen = n - 1;
    for (let i = 0; i < n; i++) {
      threshold -= dists[i];
      if (threshold <= 0) {
        chosen = i;
        break;
      }
    }
    centroids.push(items[chosen].vector.slice());
  }

  const assign = new Int32Array(n);
  for (let iter = 0; iter < 30; iter++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      let bestC = 0;
      let bestSim = -Infinity;
      for (let c = 0; c < k; c++) {
        const sim = cosineSimilarity(items[i].vector, centroids[c]);
        if (sim > bestSim) {
          bestSim = sim;
          bestC = c;
        }
      }
      if (assign[i] !== bestC) {
        assign[i] = bestC;
        changed = true;
      }
    }
    if (!changed && iter > 0) break;

    const sums: Float64Array[] = Array.from({ length: k }, () => new Float64Array(d));
    const counts = new Int32Array(k);
    for (let i = 0; i < n; i++) {
      const c = assign[i];
      counts[c] += 1;
      const v = items[i].vector;
      const s = sums[c];
      for (let j = 0; j < d; j++) s[j] += v[j];
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) {
        const raw = Array.from(sums[c], (val) => val / counts[c]);
        centroids[c] = l2Normalize(raw);
      }
    }
  }

  // Remap cluster indices by descending size so Cluster 1 is always largest
  const rawCounts = new Array<number>(k).fill(0);
  for (let i = 0; i < n; i++) rawCounts[assign[i]] += 1;
  const order = rawCounts
    .map((count, idx) => ({ count, idx }))
    .sort((a, b) => b.count - a.count);
  const remap = new Map<number, number>();
  order.forEach((entry, newIdx) => remap.set(entry.idx, newIdx));

  const assignments: Record<string, number> = {};
  const clusterCounts = new Array<number>(k).fill(0);
  for (let i = 0; i < n; i++) {
    const mapped = remap.get(assign[i]) ?? 0;
    assignments[items[i].id] = mapped;
    clusterCounts[mapped] += 1;
  }
  return { assignments, clusterCounts };
}

export interface DuplicatePair {
  imageAId: string;
  imageBId: string;
  similarity: number;
}

export function findNearDuplicates(
  items: Array<{ id: string; vector: number[] }>,
  threshold: number,
  maxPairs = 120
): DuplicatePair[] {
  const pairs: DuplicatePair[] = [];
  const n = items.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const sim = cosineSimilarity(items[i].vector, items[j].vector);
      if (sim >= threshold) {
        pairs.push({ imageAId: items[i].id, imageBId: items[j].id, similarity: sim });
      }
    }
  }
  pairs.sort((a, b) => b.similarity - a.similarity);
  return pairs.slice(0, maxPairs);
}

export interface OutlierScore {
  imageId: string;
  meanNeighborDistance: number;
  nearestNeighborId: string | null;
  nearestSimilarity: number;
}

export function computeOutlierScores(
  items: Array<{ id: string; vector: number[] }>,
  kNeighbors = 5
): OutlierScore[] {
  const n = items.length;
  if (n <= 1) {
    return items.map((it) => ({
      imageId: it.id,
      meanNeighborDistance: 0,
      nearestNeighborId: null,
      nearestSimilarity: 1,
    }));
  }

  const k = Math.min(kNeighbors, n - 1);
  const out: OutlierScore[] = [];

  for (let i = 0; i < n; i++) {
    const sims: Array<{ id: string; sim: number }> = [];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      sims.push({ id: items[j].id, sim: cosineSimilarity(items[i].vector, items[j].vector) });
    }
    sims.sort((a, b) => b.sim - a.sim);
    const topK = sims.slice(0, k);
    const meanDist =
      topK.reduce((acc, s) => acc + Math.max(0, 1 - s.sim), 0) / Math.max(1, topK.length);
    out.push({
      imageId: items[i].id,
      meanNeighborDistance: meanDist,
      nearestNeighborId: topK[0]?.id ?? null,
      nearestSimilarity: topK[0]?.sim ?? 0,
    });
  }

  out.sort((a, b) => b.meanNeighborDistance - a.meanNeighborDistance);
  return out;
}

export function computeNearestNeighbors(
  targetId: string,
  items: Array<{ id: string; vector: number[] }>,
  limit = 6
): Array<{ imageId: string; similarity: number }> {
  const target = items.find((i) => i.id === targetId);
  if (!target) return [];
  const res: Array<{ imageId: string; similarity: number }> = [];
  for (const item of items) {
    if (item.id === targetId) continue;
    res.push({ imageId: item.id, similarity: cosineSimilarity(target.vector, item.vector) });
  }
  res.sort((a, b) => b.similarity - a.similarity);
  return res.slice(0, limit);
}

/**
 * Ray-casting point-in-polygon check for 2D lasso selection.
 */
export function isPointInPolygon(px: number, py: number, polygon: Point2D[]): boolean {
  if (polygon.length < 3) return false;
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x;
    const yi = polygon[i].y;
    const xj = polygon[j].x;
    const yj = polygon[j].y;
    const intersect =
      yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

// ---------------- Native NumPy v1.0 (.npy) Binary Writer & Exporters ----------------

/**
 * Encodes a 2D float matrix (N x D) into a standards-compliant NumPy v1.0 .npy ArrayBuffer
 * (`<f4` little-endian float32, C-contiguous, 64-byte aligned header).
 * Load directly in Python via `np.load("embeddings.npy")`.
 */
export function encodeFloat32Npy(rows: number[][]): Uint8Array {
  const n = rows.length;
  const d = n > 0 ? rows[0].length : 0;
  const shapeStr = d > 0 ? `(${n}, ${d})` : `(${n},)`;
  const baseHeader = `{'descr': '<f4', 'fortran_order': False, 'shape': ${shapeStr}, }`;

  // Magic (6) + version (2) + header_len uint16 (2) = 10 bytes preamble
  // Pad header with spaces + trailing '\n' so (10 + headerLen) is a multiple of 64 bytes
  const preambleLen = 10;
  const unpaddedTotal = preambleLen + baseHeader.length + 1; // +1 for '\n'
  const padLen = (64 - (unpaddedTotal % 64)) % 64;
  const headerStr = baseHeader + ' '.repeat(padLen) + '\n';
  const headerBytes = new TextEncoder().encode(headerStr);
  const headerLen = headerBytes.length;

  const dataByteLen = n * d * 4;
  const buffer = new ArrayBuffer(preambleLen + headerLen + dataByteLen);
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);

  // Magic: \x93NUMPY
  bytes[0] = 0x93;
  bytes[1] = 0x4e; // 'N'
  bytes[2] = 0x55; // 'U'
  bytes[3] = 0x4d; // 'M'
  bytes[4] = 0x50; // 'P'
  bytes[5] = 0x59; // 'Y'
  // Version 1.0
  bytes[6] = 0x01;
  bytes[7] = 0x00;
  // Header length (uint16 little-endian)
  view.setUint16(8, headerLen, true);
  // Header ASCII bytes
  bytes.set(headerBytes, preambleLen);

  // Little-endian float32 payload
  let offset = preambleLen + headerLen;
  for (let i = 0; i < n; i++) {
    const row = rows[i];
    for (let j = 0; j < d; j++) {
      view.setFloat32(offset, row[j] ?? 0, true);
      offset += 4;
    }
  }

  return bytes;
}

export interface EmbeddingExportRow {
  index: number;
  imageId: string;
  fileName: string;
  folder: string;
  split: string;
  status: string;
  className: string | null;
  cluster: number;
  caption: string;
  tags: string[];
  x: number;
  y: number;
  vector: number[];
}

function triggerBlobDownload(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function slugifyFileName(raw: string): string {
  return (
    raw
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .slice(0, 48) || 'reticle_dataset'
  );
}

export function buildExportRows(
  images: DatasetImage[],
  classes: LabelClass[],
  recordsByImageId: Map<string, ImageEmbeddingRecord>,
  coords: Record<string, Point2D>,
  clusters: Record<string, number>
): EmbeddingExportRow[] {
  const rows: EmbeddingExportRow[] = [];
  for (const img of images) {
    const rec = recordsByImageId.get(img.id);
    if (!rec) continue;
    const cls = img.imageClassId ? classes.find((c) => c.id === img.imageClassId) : null;
    const pt = coords[img.id] ?? { x: 0, y: 0 };
    rows.push({
      index: rows.length,
      imageId: img.id,
      fileName: img.fileName,
      folder: img.folder || 'unassigned',
      split: img.split,
      status: img.status,
      className: cls?.name ?? null,
      cluster: clusters[img.id] ?? 0,
      caption: img.caption,
      tags: img.tags,
      x: Number(pt.x.toFixed(6)),
      y: Number(pt.y.toFixed(6)),
      vector: rec.vector,
    });
  }
  return rows;
}

export function exportEmbeddingsNpy(
  project: Project,
  rows: EmbeddingExportRow[]
): void {
  const npyBytes = encodeFloat32Npy(rows.map((r) => r.vector));
  const blob = new Blob([npyBytes.buffer as ArrayBuffer], { type: 'application/octet-stream' });
  triggerBlobDownload(blob, `${slugifyFileName(project.name)}_embeddings.npy`);
}

export async function exportEmbeddingsNumpyBundleZip(
  project: Project,
  meta: {
    provider: EmbeddingProviderId;
    model: string;
    modality: EmbeddingModality;
    projection: 'umap' | 'pca';
    dimensions: number;
  },
  rows: EmbeddingExportRow[]
): Promise<void> {
  const zip = new JSZip();
  const embNpy = encodeFloat32Npy(rows.map((r) => r.vector));
  const coordsNpy = encodeFloat32Npy(rows.map((r) => [r.x, r.y]));

  zip.file('embeddings.npy', embNpy);
  zip.file('coords_2d.npy', coordsNpy);
  zip.file(
    'metadata.json',
    JSON.stringify(
      {
        project: project.name,
        provider: meta.provider,
        model: meta.model,
        modality: meta.modality,
        projection: meta.projection,
        count: rows.length,
        dimensions: meta.dimensions,
        exportedAt: new Date().toISOString(),
        usage: {
          python:
            'import json, numpy as np\nembeddings = np.load("embeddings.npy")\ncoords = np.load("coords_2d.npy")\nmeta = json.load(open("metadata.json"))["items"]',
        },
        items: rows.map(({ vector: _vec, ...rest }) => rest),
      },
      null,
      2
    )
  );

  const blob = await zip.generateAsync({ type: 'blob' });
  triggerBlobDownload(blob, `${slugifyFileName(project.name)}_embeddings_numpy.zip`);
}

export function exportEmbeddingsJson(
  project: Project,
  meta: {
    provider: EmbeddingProviderId;
    model: string;
    modality: EmbeddingModality;
    projection: 'umap' | 'pca';
    dimensions: number;
  },
  rows: EmbeddingExportRow[]
): void {
  const payload = {
    project: project.name,
    provider: meta.provider,
    model: meta.model,
    modality: meta.modality,
    projection: meta.projection,
    count: rows.length,
    dimensions: meta.dimensions,
    exportedAt: new Date().toISOString(),
    items: rows,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  triggerBlobDownload(blob, `${slugifyFileName(project.name)}_embeddings.json`);
}

function escapeCsvCell(val: string): string {
  if (/[",\n\r]/.test(val)) {
    return `"${val.replace(/"/g, '""')}"`;
  }
  return val;
}

export function exportEmbeddingsCsv(
  project: Project,
  rows: EmbeddingExportRow[]
): void {
  const header = [
    'index',
    'image_id',
    'file_name',
    'folder',
    'split',
    'status',
    'class',
    'cluster',
    'x',
    'y',
    'tags',
    'caption',
    'embedding_json',
  ];
  const lines = [header.join(',')];
  for (const r of rows) {
    lines.push(
      [
        String(r.index),
        escapeCsvCell(r.imageId),
        escapeCsvCell(r.fileName),
        escapeCsvCell(r.folder),
        escapeCsvCell(r.split),
        escapeCsvCell(r.status),
        escapeCsvCell(r.className ?? ''),
        String(r.cluster),
        String(r.x),
        String(r.y),
        escapeCsvCell(r.tags.join('; ')),
        escapeCsvCell(r.caption),
        escapeCsvCell(JSON.stringify(r.vector)),
      ].join(',')
    );
  }
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
  triggerBlobDownload(blob, `${slugifyFileName(project.name)}_embeddings.csv`);
}
