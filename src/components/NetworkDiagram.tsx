'use client';

import type { ForwardPass, NeuralNetwork } from '@/lib/neuralNetwork';
import { GRID_SIZE } from '@/lib/preprocess';

interface NetworkDiagramProps {
  network: NeuralNetwork;
  /** Propagation avant du dessin courant, ou null si la grille est vide. */
  pass: ForwardPass | null;
  /**
   * Étape de l'animation : 0 = rien, 1 = entrée, 2 = couche cachée, 3 = sortie.
   * Permet de montrer le signal qui traverse le réseau couche par couche.
   */
  stage: number;
}

const WIDTH = 720;
const HEIGHT = 400;
const TOP = 44;
const BOTTOM = HEIGHT - 16;
const CELL = 17;
const INPUT_X = 16;
const INPUT_Y = (TOP + BOTTOM) / 2 - (GRID_SIZE * CELL) / 2;
const HIDDEN_X = 360;
const OUTPUT_X = 548;
const BAR_X = 578;
const BAR_W = 96;

const SIGNAL = 'var(--color-signal)';
const INHIBIT = 'var(--color-inhibit)';

const pct = (v: number) => `${Math.round(v * 100)} %`;

function columnY(index: number, count: number, maxSpacing: number) {
  const spacing = Math.min(maxSpacing, (BOTTOM - TOP) / count);
  const start = (TOP + BOTTOM) / 2 - (spacing * count) / 2;
  return start + spacing * (index + 0.5);
}

export default function NetworkDiagram({ network, pass, stage }: NetworkDiagramProps) {
  const { hiddenSize, outputSize } = network.config;
  const hiddenSpacing = Math.min(40, (BOTTOM - TOP) / hiddenSize);
  const hiddenR = Math.max(4, Math.min(12, hiddenSpacing * 0.36));
  const outputSpacing = Math.min(56, (BOTTOM - TOP) / outputSize);
  const outputR = Math.max(9, Math.min(17, outputSpacing * 0.38));

  const hiddenY = (h: number) => columnY(h, hiddenSize, 40);
  const outputY = (o: number) => columnY(o, outputSize, 56);
  const pixelCenter = (i: number) => ({
    x: INPUT_X + (i % GRID_SIZE) * CELL + CELL / 2,
    y: INPUT_Y + Math.floor(i / GRID_SIZE) * CELL + CELL / 2,
  });

  const active = pass !== null;
  const litPixels = pass ? pass.input.flatMap((v, i) => (v ? [i] : [])) : [];

  // Échelles : on normalise par la plus grande valeur pour garder un contraste lisible
  const maxW1 = Math.max(1e-6, ...litPixels.flatMap((i) => network.w1.map((row) => Math.abs(row[i]))));
  const contributions = pass ? network.w2.map((row) => row.map((w, h) => w * pass.hidden[h])) : [];
  const maxContribution = Math.max(1e-6, ...contributions.flat().map(Math.abs));

  return (
    <svg
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      className="network-diagram h-auto w-full"
      role="img"
      aria-labelledby="diagram-title diagram-desc"
    >
      <title id="diagram-title">Schéma du réseau de neurones</title>
      <desc id="diagram-desc">
        {pass
          ? `Le dessin active ${litPixels.length} pixels d'entrée. Le réseau répond ${pass.label} avec ${pct(pass.confidence)} de confiance.`
          : 'La grille est vide : aucun signal ne traverse le réseau.'}
      </desc>

      {/* En-têtes de colonnes */}
      <g className="diagram-heading fill-ink-soft" fontSize="13">
        <text x={INPUT_X} y={20}>
          Ce que voit le réseau
        </text>
        <text x={HIDDEN_X} y={20} textAnchor="middle">
          Couche cachée ({hiddenSize})
        </text>
        <text x={OUTPUT_X - outputR} y={20}>
          Sortie
        </text>
      </g>

      {/* Connexions au repos : la structure du réseau */}
      {!active && (
        <g stroke="var(--color-rule)" strokeWidth="1">
          {Array.from({ length: hiddenSize }, (_, h) => (
            <line key={`in-${h}`} x1={INPUT_X + GRID_SIZE * CELL} y1={(TOP + BOTTOM) / 2} x2={HIDDEN_X - hiddenR} y2={hiddenY(h)} />
          ))}
          {Array.from({ length: hiddenSize }, (_, h) =>
            Array.from({ length: outputSize }, (_, o) => (
              <line key={`out-${h}-${o}`} x1={HIDDEN_X + hiddenR} y1={hiddenY(h)} x2={OUTPUT_X - outputR} y2={outputY(o)} />
            )),
          )}
        </g>
      )}

      {/* Entrée → couche cachée : seules les cases noircies transmettent un signal */}
      <g style={{ opacity: stage >= 1 ? 1 : 0, transition: 'opacity 350ms ease' }} strokeWidth="1">
        {litPixels.map((i) => {
          const { x, y } = pixelCenter(i);
          return network.w1.map((row, h) => {
            const w = row[i];
            return (
              <line
                key={`${i}-${h}`}
                x1={x}
                y1={y}
                x2={HIDDEN_X - hiddenR}
                y2={hiddenY(h)}
                stroke={w >= 0 ? SIGNAL : INHIBIT}
                strokeOpacity={0.04 + 0.4 * (Math.abs(w) / maxW1)}
              />
            );
          });
        })}
      </g>

      {/* Couche cachée → sortie : épaisseur = signal transmis (poids × activation) */}
      <g style={{ opacity: stage >= 2 ? 1 : 0, transition: 'opacity 350ms ease' }} strokeLinecap="round">
        {contributions.map((row, o) =>
          row.map((c, h) => {
            const strength = Math.abs(c) / maxContribution;
            return (
              <line
                key={`${h}-${o}`}
                x1={HIDDEN_X + hiddenR}
                y1={hiddenY(h)}
                x2={OUTPUT_X - outputR}
                y2={outputY(o)}
                stroke={c >= 0 ? SIGNAL : INHIBIT}
                strokeWidth={0.5 + 3.5 * strength}
                strokeOpacity={0.08 + 0.72 * strength}
              />
            );
          }),
        )}
      </g>

      {/* Entrée : la grille recentrée */}
      <g>
        {Array.from({ length: GRID_SIZE * GRID_SIZE }, (_, i) => {
          const { x, y } = pixelCenter(i);
          const on = pass ? pass.input[i] : 0;
          return (
            <rect
              key={i}
              x={x - CELL / 2}
              y={y - CELL / 2}
              width={CELL}
              height={CELL}
              fill={on ? 'var(--color-ink)' : 'var(--color-sheet)'}
              stroke="var(--color-rule)"
              strokeWidth="1"
              style={{ opacity: !on || stage >= 1 ? 1 : 0.15, transition: 'opacity 250ms' }}
            />
          );
        })}
        <text x={INPUT_X} y={INPUT_Y + GRID_SIZE * CELL + 22} fontSize="12" className="diagram-detail fill-ink-faint">
          {GRID_SIZE * GRID_SIZE} pixels, dessin recentré
        </text>
      </g>

      {/* Neurones cachés */}
      <g>
        {Array.from({ length: hiddenSize }, (_, h) => {
          const a = pass && stage >= 2 ? pass.hidden[h] : 0;
          return (
            <circle
              key={h}
              cx={HIDDEN_X}
              cy={hiddenY(h)}
              r={hiddenR}
              fill={SIGNAL}
              fillOpacity={a}
              stroke={SIGNAL}
              strokeOpacity={0.55}
              strokeWidth="1.5"
              style={{ transition: 'fill-opacity 300ms' }}
            >
              <title>{`Neurone caché ${h + 1}${pass ? ` : activation ${pct(pass.hidden[h])}` : ''}`}</title>
            </circle>
          );
        })}
      </g>

      {/* Neurones de sortie et probabilités */}
      <g>
        {Array.from({ length: outputSize }, (_, o) => {
          const y = outputY(o);
          const p = pass && stage >= 3 ? pass.probabilities[o] : 0;
          const winner = pass !== null && stage >= 3 && pass.label === o;
          return (
            <g key={o}>
              {winner && <circle cx={OUTPUT_X} cy={y} r={outputR + 6} fill="var(--color-marker)" />}
              <circle
                cx={OUTPUT_X}
                cy={y}
                r={outputR}
                fill="var(--color-sheet)"
                stroke="var(--color-ink)"
                strokeWidth="1.5"
              />
              <circle cx={OUTPUT_X} cy={y} r={outputR} fill={SIGNAL} fillOpacity={p} style={{ transition: 'fill-opacity 300ms' }} />
              <text
                x={OUTPUT_X}
                y={y}
                dy="0.35em"
                textAnchor="middle"
                fontSize={Math.round(outputR * 1.05)}
                fontWeight="700"
                fill={p > 0.55 ? '#fff' : 'var(--color-ink)'}
                style={{ fontFamily: 'var(--font-display)' }}
              >
                {o}
              </text>
              <rect x={BAR_X} y={y - 4} width={BAR_W} height={8} rx={4} fill="var(--color-paper)" />
              <rect
                x={BAR_X}
                y={y - 4}
                width={Math.max(0, BAR_W * p)}
                height={8}
                rx={4}
                fill={SIGNAL}
                style={{ transition: 'width 300ms' }}
              />
              <text x={BAR_X + BAR_W + 8} y={y} dy="0.35em" fontSize="13" className="diagram-detail fill-ink-soft" style={{ fontVariantNumeric: 'tabular-nums' }}>
                {pass && stage >= 3 ? pct(p) : ''}
              </text>
              <title>{`Sortie ${o}${pass ? ` : probabilité ${pct(pass.probabilities[o])}` : ''}`}</title>
            </g>
          );
        })}
      </g>
    </svg>
  );
}
