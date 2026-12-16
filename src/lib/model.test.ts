import { describe, expect, it } from 'vitest';
import { seededRng } from './neuralNetwork';
import { generateDemoExamples } from './demoData';
import {
  MAX_EXAMPLES_PER_CLASS,
  addExample,
  changeSettings,
  createModel,
  deserializeModel,
  evaluate,
  learn,
  predict,
  serializeModel,
  trainEpochs,
} from './model';
import { centerPixels, emptyPixels, shiftPixels } from './preprocess';

describe('prétraitement', () => {
  it('recentre un dessin, quelle que soit sa position', () => {
    const pixels = emptyPixels();
    pixels[0] = 1; // coin supérieur gauche
    pixels[1] = 1;
    const centered = centerPixels(pixels);
    expect(centered.reduce((a, b) => a + b, 0)).toBe(2);
    expect(centered).toEqual(centerPixels(shiftPixels(pixels, 5, 4)));
  });

  it('laisse une grille vide inchangée', () => {
    expect(centerPixels(emptyPixels())).toEqual(emptyPixels());
  });
});

describe('modèle', () => {
  it('limite le nombre d’exemples par classe', () => {
    let examples = [] as ReturnType<typeof addExample>;
    for (let i = 0; i < MAX_EXAMPLES_PER_CLASS + 5; i++) {
      examples = addExample(examples, { pixels: emptyPixels(), target: 1 });
    }
    examples = addExample(examples, { pixels: emptyPixels(), target: 0 });
    expect(examples.filter((e) => e.target === 1)).toHaveLength(MAX_EXAMPLES_PER_CLASS);
    expect(examples.filter((e) => e.target === 0)).toHaveLength(1);
  });

  it('apprend le jeu de démonstration (10 chiffres)', () => {
    const rng = seededRng(3);
    const examples = generateDemoExamples(10, 8, rng);
    const model = createModel({ classCount: 10, hiddenSize: 24 }, examples, rng);
    expect(evaluate(model.network, examples).accuracy).toBeGreaterThan(0.9);

    // Généralisation : de nouvelles variantes jamais vues
    const unseen = generateDemoExamples(10, 6, seededRng(99)).filter((_, i) => i >= 10);
    expect(evaluate(model.network, unseen).accuracy).toBeGreaterThan(0.75);
  });

  it('une correction augmente la confiance pour le bon chiffre', () => {
    const rng = seededRng(5);
    const model = createModel({ classCount: 4 }, generateDemoExamples(4, 4, rng), rng);
    const drawing = generateDemoExamples(4, 2, seededRng(11))[6].pixels; // un « 2 »
    const { model: next, before, after } = learn(model, drawing, 2, rng);
    expect(after.probabilities[2]).toBeGreaterThanOrEqual(before.probabilities[2]);
    expect(predict(next.network, drawing).label).toBe(2);
    expect(next.examples).toHaveLength(model.examples.length + 1);
    expect(next.history.length).toBe(model.history.length + 1);
    // Le modèle d'origine n'est pas modifié
    expect(model.network.toJSON()).not.toEqual(next.network.toJSON());
  });

  it('les époques supplémentaires ne dégradent pas la perte', () => {
    const rng = seededRng(8);
    const model = createModel({ classCount: 4 }, generateDemoExamples(4, 5, rng), rng);
    const trained = trainEpochs(model, 20, rng);
    expect(trained.history.at(-1)!.loss).toBeLessThanOrEqual(model.history.at(-1)!.loss + 1e-9);
  });

  it('changer l’architecture conserve les exemples compatibles', () => {
    const rng = seededRng(2);
    const model = createModel({ classCount: 6 }, generateDemoExamples(6, 3, rng), rng);
    const smaller = changeSettings(model, { classCount: 3, hiddenSize: 8 }, rng);
    expect(smaller.network.config.outputSize).toBe(3);
    expect(smaller.network.config.hiddenSize).toBe(8);
    expect(smaller.examples.every((e) => e.target < 3)).toBe(true);
    expect(smaller.examples).toHaveLength(9);

    const lrOnly = changeSettings(model, { learningRate: 0.1 }, rng);
    expect(lrOnly.network.toJSON()).toEqual(model.network.toJSON());
    expect(lrOnly.network.config.learningRate).toBe(0.1);
  });
});

describe('sauvegarde', () => {
  it('conserve exactement le modèle (aller-retour JSON)', () => {
    const rng = seededRng(4);
    const model = createModel({ classCount: 4 }, generateDemoExamples(4, 3, rng), rng);
    const { model: loaded, migrated } = deserializeModel(serializeModel(model));
    expect(migrated).toBe(false);
    expect(loaded.settings).toEqual(model.settings);
    expect(loaded.examples).toEqual(model.examples);
    const drawing = model.examples[0].pixels;
    expect(predict(loaded.network, drawing).probabilities).toEqual(predict(model.network, drawing).probabilities);
  });

  it('migre les modèles de l’ancienne version', () => {
    const examples = generateDemoExamples(4, 3, seededRng(6));
    const legacy = JSON.stringify({
      inputSize: 64,
      hiddenSize: 16,
      outputSize: 4,
      weights1: [[0]],
      bias1: [[0]],
      weights2: [[0]],
      bias2: [[0]],
      examples: examples.map((e) => ({ input: e.pixels, target: e.target })),
    });
    const { model, migrated } = deserializeModel(legacy, seededRng(1));
    expect(migrated).toBe(true);
    expect(model.examples).toHaveLength(examples.length);
    expect(evaluate(model.network, model.examples).accuracy).toBeGreaterThan(0.9);
  });

  it('rejette les fichiers invalides', () => {
    expect(() => deserializeModel('pas du json')).toThrow();
    expect(() => deserializeModel('{"foo": 1}')).toThrow();
    expect(() =>
      deserializeModel(JSON.stringify({ format: 'nnvisual-model', version: 2, gridSize: 8, settings: {}, weights: {} })),
    ).toThrow();
  });
});

describe('quota par classe', () => {
  it('est respecté à la création et à l’import', () => {
    const rng = seededRng(12);
    const many = generateDemoExamples(2, MAX_EXAMPLES_PER_CLASS + 6, rng);
    const model = createModel({ classCount: 2 }, many, rng);
    expect(model.examples.filter((e) => e.target === 0)).toHaveLength(MAX_EXAMPLES_PER_CLASS);
    // Les plus récents sont conservés
    expect(model.examples.at(-1)).toEqual(many.at(-1));

    const oversized = JSON.parse(serializeModel(model));
    oversized.examples = many.map((e) => ({ p: e.pixels.join(''), t: e.target }));
    const { model: loaded } = deserializeModel(JSON.stringify(oversized));
    expect(loaded.examples.filter((e) => e.target === 1)).toHaveLength(MAX_EXAMPLES_PER_CLASS);
  });
});
