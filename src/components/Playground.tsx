'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Eraser, Pencil, Play, RotateCcw, Settings2, Sparkles, Dumbbell } from 'lucide-react';
import DrawingGrid from './DrawingGrid';
import ModelInspector from './ModelInspector';
import NetworkDiagram from './NetworkDiagram';
import ProgressPanel from './ProgressPanel';
import { generateDemoExamples } from '@/lib/demoData';
import {
  changeSettings,
  createModel,
  deserializeModel,
  evaluate,
  learn,
  MAX_HISTORY,
  predict,
  removeExample,
  resetWeights,
  serializeModel,
  trainEpochs,
  type Model,
  type ModelSettings,
} from '@/lib/model';
import { emptyPixels, isBlank } from '@/lib/preprocess';

const STORAGE_KEY = 'nnvisual-model';
/** Clé utilisée par la première version de l'application. */
const LEGACY_STORAGE_KEY = 'neural-network-model';
const STAGE_DELAY_MS = 420;
const EPOCHS_PER_CLICK = 10;
const DEMO_PER_CLASS = 6;

const pct = (v: number) => `${Math.round(v * 100)} %`;

function loadInitialModel(): { model: Model; notice: string | null } {
  let key = STORAGE_KEY;
  let raw: string | null = null;
  try {
    raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return { model: deserializeModel(raw).model, notice: null };
    key = LEGACY_STORAGE_KEY;
    raw = localStorage.getItem(LEGACY_STORAGE_KEY);
    if (raw) {
      const { model } = deserializeModel(raw);
      // L'ancienne clé n'est supprimée qu'une fois la conversion réussie
      localStorage.setItem(STORAGE_KEY, serializeModel(model));
      localStorage.removeItem(LEGACY_STORAGE_KEY);
      return {
        model,
        notice: `Votre modèle de l’ancienne version a été converti : ${model.examples.length} exemples récupérés.`,
      };
    }
  } catch (error) {
    console.error('Modèle enregistré illisible, création d’un nouveau réseau :', error);
    // Copie de secours avant que la sauvegarde automatique ne l'écrase
    if (raw) {
      try {
        localStorage.setItem(`${key}-backup`, raw);
      } catch (backupError) {
        console.error('Copie de secours impossible :', backupError);
      }
    }
    return {
      model: createModel(),
      notice: `Le modèle enregistré était illisible : un nouveau réseau a été créé (copie de secours : « ${key}-backup »).`,
    };
  }
  return { model: createModel(), notice: null };
}

function prefersReducedMotion() {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
}

export default function Playground() {
  const [initial] = useState(loadInitialModel);
  const [model, setModel] = useState<Model>(initial.model);
  const [message, setMessage] = useState<string | null>(initial.notice);
  const [pixels, setPixels] = useState<number[]>(() => emptyPixels());
  const [erasing, setErasing] = useState(false);
  const [live, setLive] = useState(true);
  /** Étape affichée pendant l'animation « Reconnaître » ; null = suivre le mode direct. */
  const [revealStage, setRevealStage] = useState<number | null>(null);
  const [learnedDigit, setLearnedDigit] = useState<{ digit: number; key: number } | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const timers = useRef<number[]>([]);

  const { settings, network } = model;
  const blank = isBlank(pixels);
  const pass = useMemo(() => (blank ? null : predict(network, pixels)), [blank, network, pixels]);
  const evaluation = useMemo(() => evaluate(network, model.examples), [network, model.examples]);
  const stage = revealStage ?? (live ? 3 : 0);
  const answerVisible = pass !== null && stage >= 3;

  // Sauvegarde automatique dans le navigateur
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, serializeModel(model));
    } catch (error) {
      console.error('Impossible d’enregistrer le modèle :', error);
    }
  }, [model]);

  const clearTimers = () => {
    timers.current.forEach((t) => window.clearTimeout(t));
    timers.current = [];
  };
  useEffect(() => clearTimers, []);

  const updatePixels = useCallback(
    (next: number[]) => {
      clearTimers();
      setPixels(next);
      setRevealStage(live ? null : 0);
    },
    [live],
  );

  const clearDrawing = useCallback(() => updatePixels(emptyPixels()), [updatePixels]);

  /** Montre le signal traverser le réseau, couche par couche. */
  const recognize = useCallback(() => {
    if (blank) {
      setMessage('Dessinez d’abord un chiffre sur la grille.');
      return;
    }
    clearTimers();
    if (prefersReducedMotion()) {
      setRevealStage(3);
      return;
    }
    setRevealStage(1);
    timers.current = [
      window.setTimeout(() => setRevealStage(2), STAGE_DELAY_MS),
      window.setTimeout(() => setRevealStage(3), STAGE_DELAY_MS * 2),
    ];
  }, [blank]);

  /** L'utilisateur indique le bon chiffre : le réseau apprend de cet exemple. */
  const teach = useCallback(
    (digit: number) => {
      if (blank) {
        setMessage('Dessinez d’abord un chiffre, puis indiquez lequel c’est.');
        return;
      }
      try {
        const { model: next, before, after } = learn(model, pixels, digit);
        setModel(next);
        const wasRight = before.label === digit;
        setMessage(
          `${wasRight ? 'Confirmé' : 'Corrigé'} : c’était un ${digit}. Confiance pour le ${digit} : ${pct(
            before.probabilities[digit],
          )} avant, ${pct(after.probabilities[digit])} après l’apprentissage.`,
        );
        setLearnedDigit({ digit, key: Date.now() });
        clearDrawing();
      } catch (error) {
        console.error(error);
        setMessage('L’apprentissage a échoué. Effacez le dessin et réessayez.');
      }
    },
    [blank, clearDrawing, model, pixels],
  );

  const trainMore = () => {
    const before = evaluation.accuracy;
    const next = trainEpochs(model, EPOCHS_PER_CLICK);
    setModel(next);
    setMessage(
      `${EPOCHS_PER_CLICK} passages sur les ${next.examples.length} exemples : réussite ${pct(before)} avant, ${pct(
        next.history.at(-1)?.accuracy ?? 0,
      )} après.`,
    );
  };

  const addDemoExamples = () => {
    const demo = generateDemoExamples(settings.classCount, DEMO_PER_CLASS, Math.random);
    const retrained = createModel(settings, [...model.examples, ...demo]);
    // On conserve la courbe existante et on y ajoute le nouveau point
    const next = { ...retrained, history: [...model.history, ...retrained.history].slice(-MAX_HISTORY) };
    setModel(next);
    setMessage(
      `${demo.length} dessins de démonstration ajoutés et réseau ré-entraîné : réussite ${pct(
        next.history.at(-1)?.accuracy ?? 0,
      )}.`,
    );
  };

  const applySettings = (next: ModelSettings) => {
    const updated = changeSettings(model, next);
    setModel(updated);
    clearDrawing();
    setMessage(
      `Réglages appliqués : chiffres de 0 à ${updated.settings.classCount - 1}, ${updated.settings.hiddenSize} neurones cachés, taux ${updated.settings.learningRate.toFixed(2)}.`,
    );
  };

  const exportModel = () => {
    const blob = new Blob([serializeModel(model)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `nnvisual-modele-${new Date().toISOString().slice(0, 10)}.json`;
    link.click();
    URL.revokeObjectURL(url);
    setMessage('Modèle exporté.');
  };

  const importModel = async (file: File) => {
    try {
      const { model: loaded, migrated } = deserializeModel(await file.text());
      setModel(loaded);
      clearDrawing();
      setMessage(
        migrated
          ? `Ancien modèle importé : ${loaded.examples.length} exemples récupérés, réseau ré-entraîné.`
          : `Modèle importé : ${loaded.examples.length} exemples.`,
      );
    } catch (error) {
      setMessage(`Import impossible : ${error instanceof Error ? error.message : 'fichier invalide'}.`);
    }
  };

  const resetModelWeights = () => {
    setModel(resetWeights(model, true));
    setMessage('Poids remis au hasard. Les exemples sont conservés : cliquez sur « Entraîner » pour réapprendre.');
  };

  const clearAll = () => {
    if (!window.confirm('Effacer le réseau et tous les exemples appris ?')) return;
    setModel(resetWeights(model, false));
    clearDrawing();
    setMessage('Tout a été effacé : le réseau repart de zéro.');
  };

  // Raccourcis clavier : chiffres pour enseigner, Entrée pour reconnaître, Échap pour effacer, E pour la gomme
  const shortcuts = useRef({ teach, recognize, clearDrawing });
  useEffect(() => {
    shortcuts.current = { teach, recognize, clearDrawing };
  }, [teach, recognize, clearDrawing]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (inspectorOpen || event.ctrlKey || event.metaKey || event.altKey) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, select, textarea, dialog')) return;
      // Entrée sur un bouton ou un lien garde son comportement natif
      if (event.key === 'Enter' && target?.closest('button, a, summary')) return;
      if (/^[0-9]$/.test(event.key) && Number(event.key) < settings.classCount) {
        event.preventDefault();
        shortcuts.current.teach(Number(event.key));
      } else if (event.key === 'Enter') {
        event.preventDefault();
        shortcuts.current.recognize();
      } else if (event.key === 'Escape' || event.key === 'Backspace' || event.key === 'Delete') {
        event.preventDefault();
        shortcuts.current.clearDrawing();
      } else if (event.key.toLowerCase() === 'e') {
        setErasing((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [inspectorOpen, settings.classCount]);

  const digits = Array.from({ length: settings.classCount }, (_, d) => d);
  const maxDigit = settings.classCount - 1;
  const runnerUp =
    pass && pass.probabilities.length > 1
      ? pass.probabilities.map((p, d) => ({ p, d })).sort((a, b) => b.p - a.p)[1]
      : null;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-[60ch]">
          <h1 className="text-3xl font-extrabold sm:text-4xl">Apprenez à un réseau de neurones à lire vos chiffres</h1>
          <p className="mt-2 text-ink-soft">
            Dessinez un chiffre de 0 à {maxDigit}, regardez le réseau répondre, puis corrigez-le. Il n’a jamais vu de
            chiffre : il apprend uniquement de vous.
          </p>
        </div>
        <button type="button" className="btn" onClick={() => setInspectorOpen(true)}>
          <Settings2 size={16} aria-hidden /> Sous le capot
        </button>
      </header>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,320px)_minmax(0,1fr)]">
        {/* Étape 1 : dessiner */}
        <section className="sheet p-5" aria-labelledby="step-draw">
          <h2 id="step-draw" className="mb-4 text-xl font-bold">
            1. Dessinez un chiffre
          </h2>
          <div className="mx-auto max-w-[280px]">
            <DrawingGrid pixels={pixels} onChange={updatePixels} erasing={erasing} />
          </div>
          <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
            <div className="inline-flex rounded-full border border-rule p-0.5" role="group" aria-label="Outil">
              <button
                type="button"
                aria-pressed={!erasing}
                onClick={() => setErasing(false)}
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-sm font-semibold ${
                  !erasing ? 'bg-ink text-white' : 'text-ink-soft'
                }`}
              >
                <Pencil size={15} aria-hidden /> Crayon
              </button>
              <button
                type="button"
                aria-pressed={erasing}
                onClick={() => setErasing(true)}
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-sm font-semibold ${
                  erasing ? 'bg-ink text-white' : 'text-ink-soft'
                }`}
              >
                <Eraser size={15} aria-hidden /> Gomme
              </button>
            </div>
            <button type="button" className="btn" onClick={clearDrawing} disabled={blank}>
              <RotateCcw size={15} aria-hidden /> Effacer
            </button>
          </div>
          <button
            type="button"
            className="btn btn-primary mt-4 w-full justify-center py-2.5 text-base"
            onClick={recognize}
            disabled={blank}
          >
            <Play size={17} aria-hidden /> Reconnaître
          </button>
          <p className="mt-4 text-xs leading-relaxed text-ink-faint">
            Clic droit pour gommer. Raccourcis : <span className="kbd">Entrée</span> reconnaître,{' '}
            <span className="kbd">0</span>–<span className="kbd">{maxDigit}</span> enseigner,{' '}
            <span className="kbd">Échap</span> effacer, <span className="kbd">E</span> gomme.
          </p>
        </section>

        {/* Étapes 2 et 3 : observer et corriger */}
        <section className="sheet p-5" aria-labelledby="step-watch">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-3">
            <h2 id="step-watch" className="text-xl font-bold">
              2. Le signal traverse le réseau
            </h2>
            <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-ink-soft">
              <input
                type="checkbox"
                className="size-4 accent-signal"
                checked={live}
                onChange={(e) => {
                  setLive(e.target.checked);
                  clearTimers();
                  setRevealStage(e.target.checked ? null : 0);
                }}
              />
              Réponse en direct pendant le dessin
            </label>
          </div>

          <NetworkDiagram network={network} pass={pass} stage={stage} />

          <p className="mt-1 text-xs text-ink-soft">
            <span className="font-semibold text-signal">Bleu</span> : connexion qui excite le neurone suivant.{' '}
            <span className="font-semibold text-inhibit">Magenta</span> : connexion qui l’inhibe. Plus le trait est
            épais, plus le signal transmis est fort.
          </p>

          <div className="mt-5 border-t border-rule pt-5">
            <h2 className="text-xl font-bold">3. Dites-lui la bonne réponse</h2>
            <p className="mt-1 min-h-[3em] text-ink-soft" aria-live="polite">
              {answerVisible && pass ? (
                <>
                  Le réseau pense que c’est un{' '}
                  <strong className="rounded bg-marker px-1.5 font-display text-lg text-ink">{pass.label}</strong>, sûr
                  à {pct(pass.confidence)}
                  {runnerUp && pass.confidence < 0.6 ? `, il hésite avec le ${runnerUp.d}` : ''}. Quel chiffre avez-vous
                  dessiné ?
                </>
              ) : blank ? (
                'Dessinez un chiffre, puis cliquez sur celui que vous avez dessiné pour l’enseigner au réseau.'
              ) : (
                'Cliquez sur « Reconnaître » pour voir sa réponse, ou enseignez-lui directement le bon chiffre.'
              )}
            </p>
            <div className="mt-3 flex flex-wrap gap-2" role="group" aria-label="Chiffre dessiné">
              {digits.map((d) => {
                const predicted = answerVisible && pass?.label === d;
                const flash = learnedDigit?.digit === d;
                return (
                  <button
                    key={flash ? `${d}-${learnedDigit?.key}` : d}
                    type="button"
                    onClick={() => teach(d)}
                    disabled={blank}
                    aria-label={`C’est un ${d}${predicted ? ' (réponse du réseau)' : ''}`}
                    className={`grid size-14 place-items-center rounded-xl border-2 font-display text-2xl font-bold transition-colors disabled:opacity-40 ${
                      predicted ? 'border-ink bg-marker' : 'border-rule bg-sheet hover:border-ink'
                    } ${flash ? 'animate-learned' : ''}`}
                  >
                    {d}
                  </button>
                );
              })}
            </div>
            {message && (
              <p className="mt-4 rounded-lg bg-signal-wash px-3 py-2 text-sm text-ink" role="status">
                {message}
              </p>
            )}
          </div>
        </section>
      </div>

      <section className="sheet p-5" aria-labelledby="progress-title">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <h2 id="progress-title" className="text-xl font-bold">
            Ses progrès{' '}
            <span className="font-body text-base font-normal text-ink-soft">
              {model.examples.length} exemple{model.examples.length > 1 ? 's' : ''} en mémoire
            </span>
          </h2>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn" onClick={addDemoExamples}>
              <Sparkles size={16} aria-hidden /> Ajouter des dessins de démo
            </button>
            <button type="button" className="btn" onClick={trainMore} disabled={model.examples.length === 0}>
              <Dumbbell size={16} aria-hidden /> Entraîner {EPOCHS_PER_CLICK} fois
            </button>
          </div>
        </div>
        <ProgressPanel history={model.history} evaluation={evaluation} />
      </section>

      <details className="sheet group p-5">
        <summary className="cursor-pointer text-xl font-bold font-display">Comment ça marche ?</summary>
        <div className="mt-4 grid max-w-none gap-6 text-[0.95rem] leading-relaxed text-ink-soft md:grid-cols-2">
          <div className="max-w-[65ch] space-y-3">
            <p>
              <strong className="text-ink">Les entrées.</strong> Votre dessin est recentré puis découpé en{' '}
              64 pixels valant 0 (blanc) ou 1 (noir). Chaque pixel est un neurone d’entrée.
            </p>
            <p>
              <strong className="text-ink">Les poids.</strong> Chaque pixel est relié à chaque neurone caché par un
              poids : un nombre qui amplifie (bleu) ou freine (magenta) le signal. Un neurone caché additionne les
              signaux reçus et s’allume plus ou moins (fonction sigmoïde, entre 0 et 1).
            </p>
          </div>
          <div className="max-w-[65ch] space-y-3">
            <p>
              <strong className="text-ink">La réponse.</strong> Les neurones de sortie font de même avec les neurones
              cachés. Une fonction softmax transforme leurs scores en probabilités qui totalisent 100 %.
            </p>
            <p>
              <strong className="text-ink">L’apprentissage.</strong> Quand vous donnez la bonne réponse, l’erreur est
              propagée à l’envers dans le réseau (rétropropagation) et chaque poids est légèrement ajusté pour la
              réduire. Le réseau revoit aussi quelques anciens exemples pour ne pas les oublier.
            </p>
          </div>
        </div>
      </details>

      <ModelInspector
        open={inspectorOpen}
        model={model}
        onClose={() => setInspectorOpen(false)}
        onApplySettings={applySettings}
        onRemoveExample={(index) => {
          setModel(removeExample(model, index));
          setMessage('Exemple retiré. Pensez à ré-entraîner le réseau.');
        }}
        onExport={exportModel}
        onImport={importModel}
        onResetWeights={resetModelWeights}
        onClearAll={clearAll}
      />
    </div>
  );
}
