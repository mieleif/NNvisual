import type { NextConfig } from 'next';

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Export statique (dossier `out/`) pour l'hébergement Firebase
  output: 'export',
  images: { unoptimized: true },
};

export default nextConfig;
