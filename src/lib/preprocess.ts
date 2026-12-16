/**
 * Prétraitement des dessins : la grille est aplatie en un vecteur de 0/1
 * puis le dessin est recentré, pour que le réseau reconnaisse un chiffre
 * quelle que soit sa position sur la grille.
 */

export const GRID_SIZE = 8;
export const INPUT_SIZE = GRID_SIZE * GRID_SIZE;

export function emptyPixels(size = GRID_SIZE): number[] {
  return new Array(size * size).fill(0);
}

export function isBlank(pixels: number[]): boolean {
  return pixels.every((p) => p === 0);
}

/** Boîte englobante des pixels allumés, ou null si la grille est vide. */
export function boundingBox(pixels: number[], size = GRID_SIZE) {
  let minRow = size;
  let maxRow = -1;
  let minCol = size;
  let maxCol = -1;
  for (let i = 0; i < pixels.length; i++) {
    if (!pixels[i]) continue;
    const row = Math.floor(i / size);
    const col = i % size;
    minRow = Math.min(minRow, row);
    maxRow = Math.max(maxRow, row);
    minCol = Math.min(minCol, col);
    maxCol = Math.max(maxCol, col);
  }
  return maxRow < 0 ? null : { minRow, maxRow, minCol, maxCol };
}

/** Décale le dessin pour placer sa boîte englobante au centre de la grille. */
export function centerPixels(pixels: number[], size = GRID_SIZE): number[] {
  const box = boundingBox(pixels, size);
  if (!box) return [...pixels];
  const height = box.maxRow - box.minRow + 1;
  const width = box.maxCol - box.minCol + 1;
  const dRow = Math.floor((size - height) / 2) - box.minRow;
  const dCol = Math.floor((size - width) / 2) - box.minCol;
  return shiftPixels(pixels, dRow, dCol, size);
}

/** Décale le dessin ; les pixels sortant de la grille sont perdus. */
export function shiftPixels(pixels: number[], dRow: number, dCol: number, size = GRID_SIZE): number[] {
  const out = emptyPixels(size);
  for (let i = 0; i < pixels.length; i++) {
    if (!pixels[i]) continue;
    const row = Math.floor(i / size) + dRow;
    const col = (i % size) + dCol;
    if (row >= 0 && row < size && col >= 0 && col < size) out[row * size + col] = pixels[i];
  }
  return out;
}

/** Entrée effectivement fournie au réseau. */
export function toNetworkInput(pixels: number[], size = GRID_SIZE): number[] {
  return centerPixels(pixels, size);
}

/** Encodage compact d'un dessin (« 0101… ») pour la sauvegarde. */
export function encodePixels(pixels: number[]): string {
  return pixels.map((p) => (p ? '1' : '0')).join('');
}

export function decodePixels(encoded: string): number[] {
  return Array.from(encoded, (c) => (c === '1' ? 1 : 0));
}
