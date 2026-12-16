'use client';

import { useEffect, useRef, useState } from 'react';
import type { Evaluation, HistoryPoint } from '@/lib/model';
import { MAX_EXAMPLES_PER_CLASS } from '@/lib/model';

interface ProgressPanelProps {
  history: HistoryPoint[];
  evaluation: Evaluation;
}

const H = 180;
const PAD = { top: 14, right: 56, bottom: 26, left: 50 };
const pct = (v: number) => `${Math.round(v * 100)} %`;

/** Courbe de la précision du réseau sur ses exemples, après chaque apprentissage. */
function AccuracyChart({ history }: { history: HistoryPoint[] }) {
  const [hover, setHover] = useState<number | null>(null);
  // Le graphique est dessiné à la largeur réelle du conteneur : le texte garde sa taille sur mobile
  const containerRef = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(520);
  const empty = history.length === 0;
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => setW(Math.max(240, Math.round(entry.contentRect.width))));
    observer.observe(el);
    return () => observer.disconnect();
  }, [empty]); // le conteneur change quand la première donnée arrive
  const innerW = W - PAD.left - PAD.right;
  const innerH = H - PAD.top - PAD.bottom;
  const n = history.length;
  const x = (i: number) => PAD.left + (n <= 1 ? innerW : (i / (n - 1)) * innerW);
  const y = (v: number) => PAD.top + (1 - v) * innerH;

  if (n === 0) {
    return (
      <div ref={containerRef} className="grid h-[180px] place-items-center rounded-[10px] border border-dashed border-rule px-6 text-center text-sm text-ink-soft">
        La courbe apparaîtra dès le premier exemple appris.
      </div>
    );
  }

  const line = history.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p.accuracy).toFixed(1)}`).join(' ');
  const area = `${line} L${x(n - 1).toFixed(1)},${y(0)} L${x(0).toFixed(1)},${y(0)} Z`;
  const last = history[n - 1];
  const shown = hover ?? n - 1;
  const point = history[shown];

  const onMove = (event: React.PointerEvent<SVGRectElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const ratio = (event.clientX - rect.left) / rect.width;
    setHover(Math.min(n - 1, Math.max(0, Math.round(ratio * (n - 1)))));
  };

  return (
    <div ref={containerRef} className="relative">
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="block max-w-full" role="img" aria-label={`Précision actuelle : ${pct(last.accuracy)} après ${n} apprentissages`}>
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} stroke="var(--color-rule)" strokeWidth="1" />
            <text x={PAD.left - 8} y={y(t)} dy="0.35em" textAnchor="end" fontSize="12" className="fill-ink-faint">
              {pct(t)}
            </text>
          </g>
        ))}
        <text x={PAD.left} y={H - 6} fontSize="12" className="fill-ink-faint">
          1er apprentissage
        </text>
        <text x={W - PAD.right} y={H - 6} fontSize="12" textAnchor="end" className="fill-ink-faint">
          {n > 1 ? `${n}e` : ''}
        </text>

        <path d={area} fill="var(--color-signal)" fillOpacity="0.1" />
        <path d={line} fill="none" stroke="var(--color-signal)" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />

        {hover !== null && (
          <line x1={x(shown)} x2={x(shown)} y1={PAD.top} y2={y(0)} stroke="var(--color-ink-faint)" strokeWidth="1" />
        )}
        <circle cx={x(shown)} cy={y(point.accuracy)} r="5" fill="var(--color-signal)" stroke="var(--color-sheet)" strokeWidth="2" />
        {hover === null && (
          <text x={x(n - 1) + 10} y={y(last.accuracy)} dy="0.35em" fontSize="13" fontWeight="700" className="fill-ink">
            {pct(last.accuracy)}
          </text>
        )}

        {/* Zone de survol plus large que la courbe */}
        <rect
          x={PAD.left}
          y={0}
          width={innerW}
          height={H}
          fill="transparent"
          onPointerMove={onMove}
          onPointerLeave={() => setHover(null)}
        />
      </svg>
      {hover !== null && (
        <div
          className="pointer-events-none absolute top-0 rounded-md bg-ink px-2.5 py-1.5 text-xs text-white shadow"
          style={{ left: `${(x(shown) / W) * 100}%`, transform: `translateX(${shown > n / 2 ? '-105%' : '5%'})` }}
        >
          <div className="font-bold">{pct(point.accuracy)} de réussite</div>
          <div>{point.examples} exemples en mémoire</div>
        </div>
      )}
      <table className="sr-only">
        <caption>Historique de la précision</caption>
        <thead>
          <tr>
            <th>Apprentissage</th>
            <th>Exemples</th>
            <th>Précision</th>
          </tr>
        </thead>
        <tbody>
          {history.map((p, i) => (
            <tr key={i}>
              <td>{i + 1}</td>
              <td>{p.examples}</td>
              <td>{pct(p.accuracy)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function ProgressPanel({ history, evaluation }: ProgressPanelProps) {
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 md:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
      <div>
        <h3 className="mb-1 text-lg font-semibold">Réussite sur les exemples appris</h3>
        <p className="mb-3 text-sm text-ink-soft">
          Après chaque correction, le réseau est testé sur tous les dessins qu’il a mémorisés.
        </p>
        <AccuracyChart history={history} />
      </div>

      <div>
        <h3 className="mb-1 text-lg font-semibold">Chiffre par chiffre</h3>
        <p className="mb-3 text-sm text-ink-soft">
          Jusqu’à {MAX_EXAMPLES_PER_CLASS} exemples par chiffre ; au-delà, les plus anciens sont oubliés.
        </p>
        <table className="w-full text-sm" style={{ fontVariantNumeric: 'tabular-nums' }}>
          <thead className="text-left text-ink-soft">
            <tr>
              <th className="pb-1 font-normal">Chiffre</th>
              <th className="pb-1 font-normal">Exemples</th>
              <th className="pb-1 text-right font-normal">Reconnus</th>
            </tr>
          </thead>
          <tbody>
            {evaluation.counts.map((count, digit) => {
              const acc = evaluation.perClass[digit];
              return (
                <tr key={digit} className="border-t border-rule">
                  <td className="py-1.5 font-display text-base font-bold">{digit}</td>
                  <td className="py-1.5">
                    <div className="flex items-center gap-2">
                      <div className="h-2 w-24 rounded-full bg-paper">
                        <div
                          className="h-2 rounded-full bg-ink-faint"
                          style={{ width: `${(count / MAX_EXAMPLES_PER_CLASS) * 100}%` }}
                        />
                      </div>
                      <span>{count}</span>
                    </div>
                  </td>
                  <td className="py-1.5 text-right">
                    {acc === null ? <span className="text-ink-faint">aucun exemple</span> : pct(acc)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
