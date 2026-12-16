import { describe, expect, it } from 'vitest';
import { NeuralNetwork, seededRng, sigmoid, softmax } from './neuralNetwork';

const config = { inputSize: 6, hiddenSize: 4, outputSize: 3, learningRate: 0.5 };

function lossOf(net: NeuralNetwork, input: number[], target: number) {
  return -Math.log(net.forward(input).probabilities[target]);
}

describe('fonctions d’activation', () => {
  it('softmax donne des probabilités qui somment à 1, même avec de grandes valeurs', () => {
    const p = softmax([1000, 1001, 999]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
    expect(p.every(Number.isFinite)).toBe(true);
  });

  it('sigmoïde reste bornée sans NaN', () => {
    expect(sigmoid(1e9)).toBeLessThanOrEqual(1);
    expect(sigmoid(-1e9)).toBeGreaterThanOrEqual(0);
    expect(sigmoid(0)).toBe(0.5);
  });
});

describe('NeuralNetwork', () => {
  it('est déterministe avec un générateur initialisé', () => {
    const a = new NeuralNetwork(config, seededRng(1));
    const b = new NeuralNetwork(config, seededRng(1));
    expect(a.toJSON()).toEqual(b.toJSON());
  });

  it('rejette une entrée de mauvaise taille et une cible invalide', () => {
    const net = new NeuralNetwork(config, seededRng(1));
    expect(() => net.forward([1, 0])).toThrow();
    expect(() => net.trainStep([1, 0, 1, 0, 1, 0], 3)).toThrow();
  });

  it('calcule le gradient exact (vérification numérique)', () => {
    const input = [1, 0, 1, 1, 0, 1];
    const target = 2;
    const lr = 1e-4;
    const eps = 1e-5;
    const net = new NeuralNetwork(config, seededRng(42));

    const checks: Array<[keyof ReturnType<NeuralNetwork['toJSON']>, number, number]> = [
      ['w1', 1, 2],
      ['w1', 3, 5],
      ['w2', 0, 1],
      ['w2', 2, 3],
    ];
    for (const [name, r, c] of checks) {
      const plus = net.clone();
      (plus[name] as number[][])[r][c] += eps;
      const minus = net.clone();
      (minus[name] as number[][])[r][c] -= eps;
      const numeric = (lossOf(plus, input, target) - lossOf(minus, input, target)) / (2 * eps);

      const trained = net.clone();
      trained.trainStep(input, target, lr);
      const analytic = -((trained[name] as number[][])[r][c] - (net[name] as number[][])[r][c]) / lr;
      expect(analytic).toBeCloseTo(numeric, 5);
    }
  });

  it('apprend un petit problème de classification', () => {
    const data = [
      { input: [1, 1, 0, 0, 0, 0], target: 0 },
      { input: [0, 0, 1, 1, 0, 0], target: 1 },
      { input: [0, 0, 0, 0, 1, 1], target: 2 },
      { input: [1, 0, 0, 0, 0, 1], target: 0 },
    ];
    const net = new NeuralNetwork(config, seededRng(7));
    for (let epoch = 0; epoch < 300; epoch++) for (const d of data) net.trainStep(d.input, d.target);
    for (const d of data) expect(net.forward(d.input).label).toBe(d.target);
  });

  it('refuse des poids aux mauvaises dimensions', () => {
    const net = new NeuralNetwork(config, seededRng(1));
    const weights = net.toJSON();
    weights.w1.pop();
    expect(() => NeuralNetwork.fromWeights(config, weights)).toThrow();
  });
});
