'use client';

import { useCallback, useRef, useState } from 'react';
import { GRID_SIZE } from '@/lib/preprocess';

interface DrawingGridProps {
  pixels: number[];
  onChange: (pixels: number[]) => void;
  /** Gomme active : le clic efface au lieu de dessiner. */
  erasing: boolean;
  disabled?: boolean;
}

/** Cases traversées entre deux cases (algorithme de Bresenham), pour un trait sans trous. */
function cellsBetween(from: number, to: number, size: number): number[] {
  let x0 = from % size;
  let y0 = Math.floor(from / size);
  const x1 = to % size;
  const y1 = Math.floor(to / size);
  const dx = Math.abs(x1 - x0);
  const dy = -Math.abs(y1 - y0);
  const sx = x0 < x1 ? 1 : -1;
  const sy = y0 < y1 ? 1 : -1;
  let err = dx + dy;
  const cells: number[] = [];
  for (;;) {
    cells.push(y0 * size + x0);
    if (x0 === x1 && y0 === y1) break;
    const e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      x0 += sx;
    }
    if (e2 <= dx) {
      err += dx;
      y0 += sy;
    }
  }
  return cells;
}

export default function DrawingGrid({ pixels, onChange, erasing, disabled = false }: DrawingGridProps) {
  const size = GRID_SIZE;
  const gridRef = useRef<HTMLDivElement>(null);
  const stroke = useRef<{ value: number; last: number; pixels: number[] } | null>(null);
  const [cursor, setCursor] = useState(Math.floor(size / 2) * size + Math.floor(size / 2) - 1);
  const [keyboardActive, setKeyboardActive] = useState(false);

  const cellAt = useCallback(
    (clientX: number, clientY: number): number | null => {
      const rect = gridRef.current?.getBoundingClientRect();
      if (!rect) return null;
      const col = Math.floor(((clientX - rect.left) / rect.width) * size);
      const row = Math.floor(((clientY - rect.top) / rect.height) * size);
      if (row < 0 || row >= size || col < 0 || col >= size) return null;
      return row * size + col;
    },
    [size],
  );

  const paint = (cells: number[]) => {
    const current = stroke.current;
    if (!current) return;
    let changed = false;
    for (const cell of cells) {
      if (current.pixels[cell] !== current.value) {
        current.pixels[cell] = current.value;
        changed = true;
      }
    }
    if (changed) onChange([...current.pixels]);
  };

  const handlePointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (disabled || (event.pointerType === 'mouse' && event.button !== 0 && event.button !== 2)) return;
    const cell = cellAt(event.clientX, event.clientY);
    if (cell === null) return;
    event.preventDefault();
    // preventDefault empêche la prise de focus : on la donne explicitement (raccourcis clavier)
    event.currentTarget.focus({ preventScroll: true });
    event.currentTarget.setPointerCapture(event.pointerId);
    setKeyboardActive(false);
    // Clic droit ou gomme : on efface
    const value = erasing || event.button === 2 ? 0 : 1;
    stroke.current = { value, last: cell, pixels: [...pixels] };
    paint([cell]);
  };

  const handlePointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const current = stroke.current;
    if (!current) return;
    const cell = cellAt(event.clientX, event.clientY);
    if (cell === null || cell === current.last) return;
    paint(cellsBetween(current.last, cell, size));
    current.last = cell;
  };

  const endStroke = () => {
    stroke.current = null;
  };

  // Navigation au clavier : flèches pour se déplacer, Espace pour allumer/éteindre une case
  const handleKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const moves: Record<string, [number, number]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    if (event.key in moves) {
      event.preventDefault();
      event.stopPropagation();
      setKeyboardActive(true);
      const [dr, dc] = moves[event.key];
      const row = Math.min(size - 1, Math.max(0, Math.floor(cursor / size) + dr));
      const col = Math.min(size - 1, Math.max(0, (cursor % size) + dc));
      setCursor(row * size + col);
    } else if (event.key === ' ' && !disabled) {
      event.preventDefault();
      event.stopPropagation();
      setKeyboardActive(true);
      const next = [...pixels];
      next[cursor] = next[cursor] ? 0 : 1;
      onChange(next);
    }
  };

  const lit = pixels.filter(Boolean).length;

  return (
    <div
      ref={gridRef}
      role="application"
      tabIndex={0}
      aria-label={`Grille de dessin ${size} par ${size}, ${lit} case${lit > 1 ? 's' : ''} noircie${lit > 1 ? 's' : ''}. Flèches pour se déplacer, Espace pour noircir ou effacer une case.`}
      className={`grid aspect-square w-full touch-none select-none overflow-hidden rounded-[10px] border-2 border-ink bg-sheet ${
        erasing ? 'cursor-cell' : 'cursor-crosshair'
      } ${disabled ? 'opacity-60' : ''}`}
      style={{ gridTemplateColumns: `repeat(${size}, minmax(0, 1fr))` }}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={endStroke}
      onPointerCancel={endStroke}
      onLostPointerCapture={endStroke}
      onContextMenu={(e) => e.preventDefault()}
      onKeyDown={handleKeyDown}
      onBlur={() => setKeyboardActive(false)}
    >
      {pixels.map((on, i) => {
        const row = Math.floor(i / size);
        const col = i % size;
        return (
          <div
            key={i}
            className={`transition-colors duration-75 ${on ? 'bg-ink' : 'bg-sheet'} ${
              col < size - 1 ? 'border-r' : ''
            } ${row < size - 1 ? 'border-b' : ''} border-rule ${
              keyboardActive && cursor === i ? 'outline-3 -outline-offset-3 outline-signal' : ''
            }`}
          />
        );
      })}
    </div>
  );
}
