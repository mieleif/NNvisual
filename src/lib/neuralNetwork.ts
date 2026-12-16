/**
 * Réseau de neurones à une couche cachée, écrit en TypeScript pur
 * (aucune dépendance) pour rester lisible dans un contexte pédagogique.
 *
 *   entrée (pixels 0/1) ──W1,b1──▶ couche cachée (sigmoïde) ──W2,b2──▶ sortie (softmax)
 *
 * L'apprentissage se fait par descente de gradient stochastique (un exemple
 * à la fois) en minimisant l'entropie croisée.
 */

export type Rng = () => number;

export interface NetworkConfig {
  inputSize: number;
  hiddenSize: number;
  outputSize: number;
  learningRate: number;
}

/** Résultat complet d'une propagation avant : utile pour la visualisation. */
export interface ForwardPass {
  input: number[];
  /** Activations de la couche cachée (entre 0 et 1). */
  hidden: number[];
  /** Scores bruts de la couche de sortie, avant softmax. */
  logits: number[];
  /** Probabilités par classe (somme = 1). */
  probabilities: number[];
  label: number;
  confidence: number;
}

export interface SerializedWeights {
  /** w1[h][i] : poids de l'entrée i vers le neurone caché h. */
  w1: number[][];
  b1: number[];
  /** w2[o][h] : poids du neurone caché h vers la sortie o. */
  w2: number[][];
  b2: number[];
}

const MAX_EXPONENT = 30;

/** Sigmoïde bornée pour éviter tout débordement numérique. */
export function sigmoid(x: number): number {
  const clamped = Math.max(-MAX_EXPONENT, Math.min(MAX_EXPONENT, x));
  return 1 / (1 + Math.exp(-clamped));
}

/** Softmax numériquement stable (on soustrait le maximum avant l'exponentielle). */
export function softmax(logits: number[]): number[] {
  if (logits.length === 0) return [];
  const max = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - max));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => v / sum);
}

export function argmax(values: number[]): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}

/** Générateur pseudo-aléatoire déterministe (mulberry32), pratique pour les tests. */
export function seededRng(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Initialisation de Xavier/Glorot : adaptée aux activations sigmoïdes. */
function xavierMatrix(rows: number, cols: number, rng: Rng): number[][] {
  const limit = Math.sqrt(6 / (rows + cols));
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => (rng() * 2 - 1) * limit),
  );
}

function isFiniteMatrix(m: unknown, rows: number, cols: number): m is number[][] {
  return (
    Array.isArray(m) &&
    m.length === rows &&
    m.every((row) => Array.isArray(row) && row.length === cols && row.every(Number.isFinite))
  );
}

function isFiniteVector(v: unknown, length: number): v is number[] {
  return Array.isArray(v) && v.length === length && v.every(Number.isFinite);
}

export class NeuralNetwork {
  readonly config: NetworkConfig;
  w1: number[][];
  b1: number[];
  w2: number[][];
  b2: number[];

  constructor(config: NetworkConfig, rng: Rng = Math.random) {
    if (config.inputSize < 1 || config.hiddenSize < 1 || config.outputSize < 2) {
      throw new Error('Configuration de réseau invalide');
    }
    this.config = { ...config };
    this.w1 = xavierMatrix(config.hiddenSize, config.inputSize, rng);
    this.b1 = new Array(config.hiddenSize).fill(0);
    this.w2 = xavierMatrix(config.outputSize, config.hiddenSize, rng);
    this.b2 = new Array(config.outputSize).fill(0);
  }

  /** Crée un réseau à partir de poids existants (après validation des dimensions). */
  static fromWeights(config: NetworkConfig, weights: SerializedWeights): NeuralNetwork {
    const { inputSize, hiddenSize, outputSize } = config;
    if (
      !isFiniteMatrix(weights.w1, hiddenSize, inputSize) ||
      !isFiniteVector(weights.b1, hiddenSize) ||
      !isFiniteMatrix(weights.w2, outputSize, hiddenSize) ||
      !isFiniteVector(weights.b2, outputSize)
    ) {
      throw new Error('Poids incompatibles avec la configuration du réseau');
    }
    const network = new NeuralNetwork(config);
    network.w1 = weights.w1.map((row) => [...row]);
    network.b1 = [...weights.b1];
    network.w2 = weights.w2.map((row) => [...row]);
    network.b2 = [...weights.b2];
    return network;
  }

  clone(): NeuralNetwork {
    return NeuralNetwork.fromWeights(this.config, this.toJSON());
  }

  /** Propagation avant : calcule les activations de chaque couche. */
  forward(input: number[]): ForwardPass {
    if (input.length !== this.config.inputSize) {
      throw new Error(`Entrée de taille ${input.length}, ${this.config.inputSize} attendue`);
    }
    const hidden = this.w1.map((weights, h) => {
      let z = this.b1[h];
      for (let i = 0; i < input.length; i++) z += weights[i] * input[i];
      return sigmoid(z);
    });
    const logits = this.w2.map((weights, o) => {
      let z = this.b2[o];
      for (let h = 0; h < hidden.length; h++) z += weights[h] * hidden[h];
      return z;
    });
    const probabilities = softmax(logits);
    const label = argmax(probabilities);
    return { input, hidden, logits, probabilities, label, confidence: probabilities[label] };
  }

  /**
   * Un pas de rétropropagation sur un seul exemple.
   * Retourne la perte (entropie croisée) calculée AVANT la mise à jour.
   */
  trainStep(input: number[], target: number, learningRate = this.config.learningRate): number {
    if (!Number.isInteger(target) || target < 0 || target >= this.config.outputSize) {
      throw new Error(`Classe cible invalide : ${target}`);
    }
    const { hidden, probabilities } = this.forward(input);

    // Gradient de l'entropie croisée par rapport aux logits : p - y (one-hot)
    const deltaOut = probabilities.map((p, o) => p - (o === target ? 1 : 0));

    // Erreur propagée vers la couche cachée (calculée avant de modifier W2)
    const deltaHidden = hidden.map((a, h) => {
      let sum = 0;
      for (let o = 0; o < deltaOut.length; o++) sum += this.w2[o][h] * deltaOut[o];
      return sum * a * (1 - a); // dérivée de la sigmoïde
    });

    // Mise à jour couche de sortie
    for (let o = 0; o < deltaOut.length; o++) {
      const row = this.w2[o];
      for (let h = 0; h < hidden.length; h++) row[h] -= learningRate * deltaOut[o] * hidden[h];
      this.b2[o] -= learningRate * deltaOut[o];
    }

    // Mise à jour couche cachée (seuls les pixels allumés ont un gradient non nul)
    for (let h = 0; h < deltaHidden.length; h++) {
      const row = this.w1[h];
      const d = deltaHidden[h];
      for (let i = 0; i < input.length; i++) {
        if (input[i] !== 0) row[i] -= learningRate * d * input[i];
      }
      this.b1[h] -= learningRate * d;
    }

    return -Math.log(Math.max(probabilities[target], 1e-12));
  }

  toJSON(): SerializedWeights {
    return {
      w1: this.w1.map((row) => [...row]),
      b1: [...this.b1],
      w2: this.w2.map((row) => [...row]),
      b2: [...this.b2],
    };
  }
}
