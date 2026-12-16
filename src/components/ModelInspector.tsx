'use client';

import { useEffect, useRef, useState } from 'react';
import { Download, Trash2, Upload, X } from 'lucide-react';
import { argmax } from '@/lib/neuralNetwork';
import { LIMITS, type Model, type ModelSettings } from '@/lib/model';
import { GRID_SIZE } from '@/lib/preprocess';

interface ModelInspectorProps {
  open: boolean;
  model: Model;
  onClose: () => void;
  onApplySettings: (settings: ModelSettings) => void;
  onRemoveExample: (index: number) => void;
  onExport: () => void;
  onImport: (file: File) => void;
  onResetWeights: () => void;
  onClearAll: () => void;
}

/** Couleur divergente : bleu (poids positif) ↔ gris neutre ↔ magenta (poids négatif). */
function weightColor(w: number, maxAbs: number): string {
  const t = Math.max(-1, Math.min(1, w / maxAbs));
  const neutral = [241, 243, 246];
  const pole = t >= 0 ? [47, 91, 234] : [194, 48, 107];
  const k = Math.abs(t);
  const mix = neutral.map((n, i) => Math.round(n + (pole[i] - n) * k));
  return `rgb(${mix.join(',')})`;
}

function Pixels({ values, color, size = GRID_SIZE }: { values: number[]; color: (v: number) => string; size?: number }) {
  return (
    <div className="grid aspect-square w-full" style={{ gridTemplateColumns: `repeat(${size}, minmax(0, 1fr))` }}>
      {values.map((v, i) => (
        <div key={i} style={{ backgroundColor: color(v) }} />
      ))}
    </div>
  );
}

export default function ModelInspector({
  open,
  model,
  onClose,
  onApplySettings,
  onRemoveExample,
  onExport,
  onImport,
  onResetWeights,
  onClearAll,
}: ModelInspectorProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [draft, setDraft] = useState<ModelSettings>(model.settings);
  const [draftSource, setDraftSource] = useState(model.settings);

  // Réaligne le brouillon des réglages si le modèle change (import, réinitialisation…)
  if (draftSource !== model.settings) {
    setDraftSource(model.settings);
    setDraft(model.settings);
  }

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);

  const { network, examples } = model;
  const maxW1 = Math.max(1e-6, ...network.w1.flat().map(Math.abs));
  const architectureChanged =
    draft.classCount !== model.settings.classCount || draft.hiddenSize !== model.settings.hiddenSize;
  const settingsChanged = architectureChanged || draft.learningRate !== model.settings.learningRate;
  const lostExamples = examples.filter((ex) => ex.target >= draft.classCount).length;

  return (
    <dialog
      ref={dialogRef}
      onClose={onClose}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
      aria-labelledby="inspector-title"
      className="m-auto max-h-[92vh] w-[min(960px,94vw)] rounded-2xl border border-rule bg-sheet p-0 text-ink shadow-2xl backdrop:bg-ink/40"
    >
      <div className="sticky top-0 z-10 flex items-center justify-between border-b border-rule bg-sheet px-6 py-4">
        <h2 id="inspector-title" className="text-2xl font-bold">
          Sous le capot
        </h2>
        <button type="button" onClick={onClose} className="btn" aria-label="Fermer">
          <X size={18} aria-hidden />
        </button>
      </div>

      <div className="space-y-10 px-6 py-6">
        <section>
          <h3 className="text-xl font-semibold">Ce que regarde chaque neurone caché</h3>
          <p className="mt-1 max-w-[68ch] text-sm text-ink-soft">
            Chaque carré montre les {GRID_SIZE * GRID_SIZE} poids qui relient les pixels à un neurone caché. En{' '}
            <span className="font-semibold text-signal">bleu</span>, les pixels qui l’activent ; en{' '}
            <span className="font-semibold text-inhibit">magenta</span>, ceux qui l’éteignent. Au départ, ce n’est que
            du bruit : des motifs apparaissent au fil de l’apprentissage.
          </p>
          <ul className="mt-4 grid grid-cols-4 gap-4 sm:grid-cols-6 lg:grid-cols-8">
            {network.w1.map((weights, h) => {
              const votes = network.w2.map((row) => row[h]);
              const favourite = argmax(votes);
              return (
                <li key={h} className="text-center text-xs text-ink-soft" title={`Neurone caché n°${h + 1}`}>
                  <div className="overflow-hidden rounded-md border border-rule">
                    <Pixels values={weights} color={(w) => weightColor(w, maxW1)} />
                  </div>
                  <div className="mt-1">
                    favorise le <span className="font-bold text-ink">{favourite}</span>
                  </div>
                </li>
              );
            })}
          </ul>
        </section>

        <section>
          <h3 className="text-xl font-semibold">Exemples mémorisés ({examples.length})</h3>
          <p className="mt-1 max-w-[68ch] text-sm text-ink-soft">
            Un dessin mal étiqueté ? Cliquez dessus pour le retirer, puis ré-entraînez le réseau depuis la page
            principale.
          </p>
          {examples.length === 0 ? (
            <p className="mt-4 rounded-[10px] border border-dashed border-rule p-6 text-center text-sm text-ink-soft">
              Aucun exemple pour l’instant. Dessinez un chiffre et indiquez au réseau de quel chiffre il s’agit.
            </p>
          ) : (
            <div className="mt-4 space-y-3">
              {Array.from({ length: model.settings.classCount }, (_, digit) => {
                const items = examples.map((ex, index) => ({ ex, index })).filter(({ ex }) => ex.target === digit);
                if (items.length === 0) return null;
                return (
                  <div key={digit} className="flex items-start gap-3">
                    <div className="w-6 pt-1 font-display text-xl font-bold">{digit}</div>
                    <ul className="flex flex-1 flex-wrap gap-1.5">
                      {items.map(({ ex, index }) => (
                        <li key={index}>
                          <button
                            type="button"
                            onClick={() => onRemoveExample(index)}
                            className="group relative block w-9 overflow-hidden rounded border border-rule hover:border-inhibit"
                            aria-label={`Retirer cet exemple de ${digit}`}
                          >
                            <Pixels
                              values={ex.pixels}
                              color={(v) => (v ? 'var(--color-ink)' : 'var(--color-sheet)')}
                            />
                            <span className="absolute inset-0 hidden place-items-center bg-inhibit/80 text-white group-hover:grid group-focus-visible:grid">
                              <Trash2 size={14} aria-hidden />
                            </span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        <section>
          <h3 className="text-xl font-semibold">Réglages du réseau</h3>
          <p className="mt-1 max-w-[68ch] text-sm text-ink-soft">
            Modifier le nombre de chiffres ou de neurones crée un nouveau réseau, ré-entraîné sur les exemples
            conservés. Comparez la réussite avec 4 ou 32 neurones cachés !
          </p>
          <form
            className="mt-4 grid gap-5 sm:grid-cols-3"
            onSubmit={(e) => {
              e.preventDefault();
              onApplySettings(draft);
            }}
          >
            <label className="flex flex-col gap-1.5 text-sm">
              <span className="font-semibold">Chiffres reconnus</span>
              <select
                className="rounded-lg border border-rule bg-sheet px-3 py-2"
                value={draft.classCount}
                onChange={(e) => setDraft({ ...draft, classCount: Number(e.target.value) })}
              >
                {Array.from({ length: LIMITS.classCount.max - LIMITS.classCount.min + 1 }, (_, i) => {
                  const count = LIMITS.classCount.min + i;
                  return (
                    <option key={count} value={count}>
                      de 0 à {count - 1}
                    </option>
                  );
                })}
              </select>
            </label>
            <label className="flex flex-col gap-1.5 text-sm">
              <span className="font-semibold">Neurones cachés : {draft.hiddenSize}</span>
              <input
                type="range"
                min={LIMITS.hiddenSize.min}
                max={LIMITS.hiddenSize.max}
                value={draft.hiddenSize}
                onChange={(e) => setDraft({ ...draft, hiddenSize: Number(e.target.value) })}
                className="accent-signal"
              />
            </label>
            <label className="flex flex-col gap-1.5 text-sm">
              <span className="font-semibold">Taux d’apprentissage : {draft.learningRate.toFixed(2)}</span>
              <input
                type="range"
                min={LIMITS.learningRate.min}
                max={LIMITS.learningRate.max}
                step={0.01}
                value={draft.learningRate}
                onChange={(e) => setDraft({ ...draft, learningRate: Number(e.target.value) })}
                className="accent-signal"
              />
              <span className="text-xs text-ink-faint">La taille des pas lors de chaque correction.</span>
            </label>
            <div className="flex flex-wrap items-center gap-3 sm:col-span-3">
              <button type="submit" className="btn btn-primary" disabled={!settingsChanged}>
                {architectureChanged ? 'Appliquer et ré-entraîner' : 'Appliquer'}
              </button>
              {settingsChanged && (
                <button type="button" className="btn" onClick={() => setDraft(model.settings)}>
                  Annuler
                </button>
              )}
              {lostExamples > 0 && (
                <span className="text-sm text-inhibit">
                  {lostExamples} exemple{lostExamples > 1 ? 's' : ''} de chiffres plus grands seront supprimés.
                </span>
              )}
            </div>
          </form>
        </section>

        <section>
          <h3 className="text-xl font-semibold">Fichier du modèle</h3>
          <p className="mt-1 max-w-[68ch] text-sm text-ink-soft">
            Le modèle est enregistré automatiquement dans ce navigateur. Exportez-le pour le partager avec un autre
            groupe ou le reprendre sur un autre poste.
          </p>
          <div className="mt-4 flex flex-wrap gap-3">
            <button type="button" className="btn" onClick={onExport}>
              <Download size={16} aria-hidden /> Exporter
            </button>
            <button type="button" className="btn" onClick={() => fileRef.current?.click()}>
              <Upload size={16} aria-hidden /> Importer
            </button>
            <input
              ref={fileRef}
              type="file"
              accept="application/json,.json"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onImport(file);
                e.target.value = '';
              }}
            />
            <button type="button" className="btn" onClick={onResetWeights} disabled={examples.length === 0 && model.history.length === 0}>
              Oublier les poids, garder les exemples
            </button>
            <button type="button" className="btn text-inhibit" onClick={onClearAll}>
              <Trash2 size={16} aria-hidden /> Tout effacer
            </button>
          </div>
        </section>
      </div>
    </dialog>
  );
}
