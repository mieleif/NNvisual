/**
 * Le « modèle » regroupe le réseau, les exemples appris et l'historique
 * d'apprentissage. Toutes les fonctions sont pures : elles renvoient un
 * nouveau modèle au lieu de modifier celui reçu (pratique avec React).
 */
import { NeuralNetwork, type ForwardPass, type Rng, type SerializedWeights } from './neuralNetwork';
import { GRID_SIZE, INPUT_SIZE, decodePixels, encodePixels, toNetworkInput } from './preprocess';

export interface Example {
  /** Dessin brut tel que saisi (0/1, ligne par ligne). */
  pixels: number[];
  target: number;
}

export interface ModelSettings {
  /** Nombre de chiffres reconnus : 0 à classCount - 1. */
  classCount: number;
  hiddenSize: number;
  learningRate: number;
}

export interface HistoryPoint {
  examples: number;
  accuracy: number;
  loss: number;
}

export interface Model {
  settings: ModelSettings;
  network: NeuralNetwork;
  examples: Example[];
  history: HistoryPoint[];
}

export interface Evaluation {
  accuracy: number;
  loss: number;
  /** Précision par classe (null s'il n'y a aucun exemple de cette classe). */
  perClass: (number | null)[];
  counts: number[];
}

export const DEFAULT_SETTINGS: ModelSettings = { classCount: 4, hiddenSize: 16, learningRate: 0.3 };
export const LIMITS = {
  classCount: { min: 2, max: 10 },
  hiddenSize: { min: 2, max: 32 },
  learningRate: { min: 0.01, max: 1 },
} as const;
export const MAX_EXAMPLES_PER_CLASS = 30;
export const MAX_HISTORY = 300;
/** Répétitions sur le nouvel exemple lors d'une correction. */
const FOCUS_STEPS = 3;
/** Anciens exemples rejoués par classe à chaque apprentissage (évite l'« oubli catastrophique »). */
const REPLAY_PER_CLASS = 8;
/** Époques utilisées pour ré-entraîner un modèle de zéro. */
export const REBUILD_EPOCHS = 60;

const STORAGE_FORMAT = 'nnvisual-model';

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function sanitizeSettings(settings: Partial<ModelSettings>): ModelSettings {
  const s = { ...DEFAULT_SETTINGS, ...settings };
  return {
    classCount: Math.round(clamp(Number(s.classCount) || DEFAULT_SETTINGS.classCount, LIMITS.classCount.min, LIMITS.classCount.max)),
    hiddenSize: Math.round(clamp(Number(s.hiddenSize) || DEFAULT_SETTINGS.hiddenSize, LIMITS.hiddenSize.min, LIMITS.hiddenSize.max)),
    learningRate: clamp(Number(s.learningRate) || DEFAULT_SETTINGS.learningRate, LIMITS.learningRate.min, LIMITS.learningRate.max),
  };
}

function networkFor(settings: ModelSettings, rng: Rng): NeuralNetwork {
  return new NeuralNetwork(
    {
      inputSize: INPUT_SIZE,
      hiddenSize: settings.hiddenSize,
      outputSize: settings.classCount,
      learningRate: settings.learningRate,
    },
    rng,
  );
}

function shuffle<T>(items: T[], rng: Rng): T[] {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

export function predict(network: NeuralNetwork, pixels: number[]): ForwardPass {
  return network.forward(toNetworkInput(pixels));
}

export function evaluate(network: NeuralNetwork, examples: Example[]): Evaluation {
  const classCount = network.config.outputSize;
  const correct = new Array(classCount).fill(0);
  const counts = new Array(classCount).fill(0);
  let loss = 0;
  for (const ex of examples) {
    if (ex.target >= classCount) continue;
    const pass = predict(network, ex.pixels);
    counts[ex.target]++;
    if (pass.label === ex.target) correct[ex.target]++;
    loss += -Math.log(Math.max(pass.probabilities[ex.target], 1e-12));
  }
  const total = counts.reduce((a, b) => a + b, 0);
  return {
    accuracy: total ? correct.reduce((a, b) => a + b, 0) / total : 0,
    loss: total ? loss / total : 0,
    perClass: counts.map((c, i) => (c ? correct[i] / c : null)),
    counts,
  };
}

function withHistory(model: Model): Model {
  if (model.examples.length === 0) return { ...model, history: [] };
  const { accuracy, loss } = evaluate(model.network, model.examples);
  const history = [...model.history, { examples: model.examples.length, accuracy, loss }].slice(-MAX_HISTORY);
  return { ...model, history };
}

/** Ajoute un exemple ; au-delà du quota d'une classe, le plus ancien de cette classe est retiré. */
export function addExample(examples: Example[], example: Example, maxPerClass = MAX_EXAMPLES_PER_CLASS): Example[] {
  const next = [...examples, { pixels: [...example.pixels], target: example.target }];
  const sameClass = next.filter((ex) => ex.target === example.target).length;
  if (sameClass <= maxPerClass) return next;
  const oldest = next.findIndex((ex) => ex.target === example.target);
  return next.filter((_, i) => i !== oldest);
}

/** Applique le quota par classe à une liste (les plus récents sont conservés). */
function capPerClass(examples: Example[], maxPerClass = MAX_EXAMPLES_PER_CLASS): Example[] {
  return examples.reduce<Example[]>((kept, ex) => addExample(kept, ex, maxPerClass), []);
}

function runEpochs(network: NeuralNetwork, examples: Example[], epochs: number, rng: Rng): void {
  const inputs = examples.map((ex) => ({ input: toNetworkInput(ex.pixels), target: ex.target }));
  for (let e = 0; e < epochs; e++) {
    for (const { input, target } of shuffle(inputs, rng)) network.trainStep(input, target);
  }
}

/** Crée un modèle ; s'il reçoit des exemples, il s'entraîne dessus depuis zéro. */
export function createModel(
  settings: Partial<ModelSettings> = DEFAULT_SETTINGS,
  examples: Example[] = [],
  rng: Rng = Math.random,
): Model {
  const clean = sanitizeSettings(settings);
  const kept = capPerClass(examples.filter((ex) => ex.target >= 0 && ex.target < clean.classCount));
  const network = networkFor(clean, rng);
  if (kept.length > 0) runEpochs(network, kept, REBUILD_EPOCHS, rng);
  return withHistory({ settings: clean, network, examples: kept, history: [] });
}

export interface LearnResult {
  model: Model;
  before: ForwardPass;
  after: ForwardPass;
}

/**
 * Apprentissage d'un nouvel exemple étiqueté par l'utilisateur :
 * quelques pas sur l'exemple lui-même, puis un « rappel » d'anciens
 * exemples de chaque classe pour ne pas les oublier.
 */
export function learn(model: Model, pixels: number[], target: number, rng: Rng = Math.random): LearnResult {
  if (!Number.isInteger(target) || target < 0 || target >= model.settings.classCount) {
    throw new Error(`Chiffre invalide : ${target}`);
  }
  const network = model.network.clone();
  const input = toNetworkInput(pixels);
  const before = network.forward(input);

  const examples = addExample(model.examples, { pixels, target });
  for (let k = 0; k < FOCUS_STEPS; k++) network.trainStep(input, target);

  const replay: Example[] = [];
  for (let c = 0; c < model.settings.classCount; c++) {
    replay.push(...shuffle(examples.filter((ex) => ex.target === c), rng).slice(0, REPLAY_PER_CLASS));
  }
  runEpochs(network, replay, 1, rng);
  // Un dernier pas sur l'exemple courant pour qu'il reste bien en mémoire
  network.trainStep(input, target);

  const after = network.forward(input);
  return { model: withHistory({ ...model, network, examples }), before, after };
}

/** Entraîne le réseau plusieurs époques sur tous les exemples mémorisés. */
export function trainEpochs(model: Model, epochs: number, rng: Rng = Math.random): Model {
  if (model.examples.length === 0) return model;
  const network = model.network.clone();
  runEpochs(network, model.examples, epochs, rng);
  return withHistory({ ...model, network });
}

export function removeExample(model: Model, index: number): Model {
  return { ...model, examples: model.examples.filter((_, i) => i !== index) };
}

/** Repart de poids aléatoires en conservant (ou non) les exemples. */
export function resetWeights(model: Model, keepExamples: boolean, rng: Rng = Math.random): Model {
  return {
    settings: model.settings,
    network: networkFor(model.settings, rng),
    examples: keepExamples ? model.examples : [],
    history: [],
  };
}

/** Change l'architecture : un nouveau réseau est créé et ré-entraîné sur les exemples compatibles. */
export function changeSettings(model: Model, settings: Partial<ModelSettings>, rng: Rng = Math.random): Model {
  const next = sanitizeSettings({ ...model.settings, ...settings });
  const sameArchitecture =
    next.classCount === model.settings.classCount && next.hiddenSize === model.settings.hiddenSize;
  if (sameArchitecture) {
    // Seul le taux d'apprentissage change : on garde les poids.
    const network = NeuralNetwork.fromWeights({ ...model.network.config, learningRate: next.learningRate }, model.network.toJSON());
    return { ...model, settings: next, network };
  }
  return createModel(next, model.examples, rng);
}

/* ---------------------------------------------------------------------------
 * Sauvegarde / chargement
 * ------------------------------------------------------------------------- */

interface StoredModel {
  format: typeof STORAGE_FORMAT;
  version: 2;
  gridSize: number;
  settings: ModelSettings;
  weights: SerializedWeights;
  examples: { p: string; t: number }[];
  history: HistoryPoint[];
}

export function serializeModel(model: Model): string {
  const stored: StoredModel = {
    format: STORAGE_FORMAT,
    version: 2,
    gridSize: GRID_SIZE,
    settings: model.settings,
    weights: model.network.toJSON(),
    examples: model.examples.map((ex) => ({ p: encodePixels(ex.pixels), t: ex.target })),
    history: model.history,
  };
  return JSON.stringify(stored);
}

function parseExamples(raw: unknown, classCount: number): Example[] {
  if (!Array.isArray(raw)) return [];
  const examples: Example[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const record = item as Record<string, unknown>;
    // Nouveau format { p: "0101…", t } ou ancien format { input: number[], target }
    const pixels =
      typeof record.p === 'string'
        ? decodePixels(record.p)
        : Array.isArray(record.input)
          ? record.input.map((v) => (Number(v) > 0 ? 1 : 0))
          : null;
    const target = Number(record.t ?? record.target);
    if (pixels && pixels.length === INPUT_SIZE && Number.isInteger(target) && target >= 0 && target < classCount) {
      examples.push({ pixels, target });
    }
  }
  return capPerClass(examples);
}

function parseHistory(raw: unknown): HistoryPoint[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter(
      (h): h is HistoryPoint =>
        !!h && Number.isFinite(h.examples) && Number.isFinite(h.accuracy) && Number.isFinite(h.loss),
    )
    .slice(-MAX_HISTORY);
}

export interface LoadResult {
  model: Model;
  /** Vrai si le fichier provenait de l'ancienne version (réseau ré-entraîné). */
  migrated: boolean;
}

export function deserializeModel(json: string, rng: Rng = Math.random): LoadResult {
  let data: Record<string, unknown>;
  try {
    data = JSON.parse(json);
  } catch {
    throw new Error("Le fichier n'est pas un JSON valide");
  }
  if (!data || typeof data !== 'object') throw new Error('Format de modèle inconnu');

  if (data.format === STORAGE_FORMAT) {
    if (data.gridSize !== GRID_SIZE) throw new Error(`Grille ${String(data.gridSize)} non prise en charge`);
    const settings = sanitizeSettings(data.settings as Partial<ModelSettings>);
    const network = NeuralNetwork.fromWeights(
      { inputSize: INPUT_SIZE, hiddenSize: settings.hiddenSize, outputSize: settings.classCount, learningRate: settings.learningRate },
      data.weights as SerializedWeights,
    );
    return {
      model: { settings, network, examples: parseExamples(data.examples, settings.classCount), history: parseHistory(data.history) },
      migrated: false,
    };
  }

  // Ancien format (v0.1, mathjs) : { inputSize, hiddenSize, outputSize, weights1, …, examples }
  if (data.inputSize === INPUT_SIZE && Number.isFinite(data.outputSize) && Number.isFinite(data.hiddenSize)) {
    const settings = sanitizeSettings({ classCount: Number(data.outputSize), hiddenSize: Number(data.hiddenSize) });
    // Les anciens poids ont été appris sur des dessins non recentrés : on ré-entraîne à partir des exemples.
    return { model: createModel(settings, parseExamples(data.examples, settings.classCount), rng), migrated: true };
  }

  throw new Error('Format de modèle inconnu');
}
