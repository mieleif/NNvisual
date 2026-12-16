import type { Metadata, Viewport } from 'next';
import { Bricolage_Grotesque, Figtree } from 'next/font/google';
import './globals.css';

// Figtree : sans-serif très lisible, avec un zéro sans barre (on parle de chiffres dessinés !)
const body = Figtree({ subsets: ['latin'], variable: '--font-figtree', display: 'swap' });
const display = Bricolage_Grotesque({ subsets: ['latin'], variable: '--font-bricolage', display: 'swap' });

export const metadata: Metadata = {
  title: 'NNvisual · Apprenez à un réseau de neurones à lire vos chiffres',
  description:
    "Outil pédagogique : dessinez un chiffre, corrigez le réseau et regardez-le apprendre en temps réel. Un vrai réseau de neurones, entièrement dans le navigateur.",
};

export const viewport: Viewport = {
  themeColor: '#f2f4f7',
  width: 'device-width',
  initialScale: 1,
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="fr" className={`${body.variable} ${display.variable}`}>
      <body>{children}</body>
    </html>
  );
}
