'use client';

import dynamic from 'next/dynamic';

/**
 * Le terrain de jeu lit le stockage local du navigateur dès son initialisation :
 * il est donc rendu uniquement côté client (pas de pré-rendu serveur).
 */
const Playground = dynamic(() => import('./Playground'), {
  ssr: false,
  loading: () => (
    <div className="sheet grid min-h-[480px] place-items-center text-ink-soft" role="status">
      Préparation du réseau…
    </div>
  ),
});

export default function PlaygroundLoader() {
  return <Playground />;
}
