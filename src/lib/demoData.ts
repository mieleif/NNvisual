import { GRID_SIZE, shiftPixels } from './preprocess';
import type { Rng } from './neuralNetwork';
import type { Example } from './model';

/** Modèles de chiffres 8×8 servant à générer un jeu d'exemples de démonstration. */
const TEMPLATES: string[][] = [
  ['..####..', '.#....#.', '.#....#.', '.#....#.', '.#....#.', '.#....#.', '..####..', '........'],
  ['...##...', '..###...', '...##...', '...##...', '...##...', '...##...', '..####..', '........'],
  ['..####..', '.#....#.', '......#.', '.....#..', '...##...', '..#.....', '.######.', '........'],
  ['.#####..', '......#.', '......#.', '..####..', '......#.', '......#.', '.#####..', '........'],
  ['....##..', '...#.#..', '..#..#..', '.#...#..', '.######.', '.....#..', '.....#..', '........'],
  ['.######.', '.#......', '.#####..', '......#.', '......#.', '.#....#.', '..####..', '........'],
  ['...###..', '..#.....', '.#......', '.#####..', '.#....#.', '.#....#.', '..####..', '........'],
  ['.######.', '......#.', '.....#..', '....#...', '...#....', '...#....', '...#....', '........'],
  ['..####..', '.#....#.', '.#....#.', '..####..', '.#....#.', '.#....#.', '..####..', '........'],
  ['..####..', '.#....#.', '.#....#.', '..#####.', '......#.', '.....#..', '..###...', '........'],
];

function templatePixels(digit: number): number[] {
  return TEMPLATES[digit].join('').split('').map((c) => (c === '#' ? 1 : 0));
}

/** Crée une variante bruitée : traits épaissis, pixels retirés/ajoutés, position décalée. */
function variant(base: number[], rng: Rng): number[] {
  let pixels = [...base];
  const size = GRID_SIZE;

  if (rng() < 0.35) {
    // Trait plus épais (comme un dessin à la souris)
    const thick = shiftPixels(pixels, 0, 1, size);
    pixels = pixels.map((p, i) => (p || thick[i] ? 1 : 0));
  }

  const on = pixels.flatMap((p, i) => (p ? [i] : []));
  const removals = Math.floor(rng() * 3);
  for (let k = 0; k < removals && on.length > 4; k++) {
    const idx = on.splice(Math.floor(rng() * on.length), 1)[0];
    pixels[idx] = 0;
  }

  const additions = Math.floor(rng() * 3);
  for (let k = 0; k < additions; k++) {
    const source = on[Math.floor(rng() * on.length)];
    if (source === undefined) break;
    const row = Math.floor(source / size) + Math.floor(rng() * 3) - 1;
    const col = (source % size) + Math.floor(rng() * 3) - 1;
    if (row >= 0 && row < size && col >= 0 && col < size) pixels[row * size + col] = 1;
  }

  return shiftPixels(pixels, Math.floor(rng() * 3) - 1, Math.floor(rng() * 3) - 1, size);
}

export function generateDemoExamples(classCount: number, perClass: number, rng: Rng): Example[] {
  const examples: Example[] = [];
  for (let n = 0; n < perClass; n++) {
    for (let digit = 0; digit < Math.min(classCount, TEMPLATES.length); digit++) {
      const base = templatePixels(digit);
      examples.push({ pixels: n === 0 ? base : variant(base, rng), target: digit });
    }
  }
  return examples;
}
