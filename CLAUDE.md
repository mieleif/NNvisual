# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build/Lint/Test Commands
- Build (static export to `out/`): `npm run build`
- Dev: `npm run dev`
- Lint: `npm run lint` (ESLint 9 flat config, `eslint.config.mjs`)
- Type check: `npm run typecheck`
- Test: `npm test` (Vitest, tests live next to the code as `src/**/*.test.ts`)
- Run a single test: `npm test -- -t "test name"`

## Architecture
- `src/lib/` holds framework-free logic: the neural network (`neuralNetwork.ts`), model/examples/serialization
  (`model.ts`, pure functions returning new models), preprocessing and demo data. Keep it free of React and DOM.
- `src/components/Playground.tsx` owns the app state; it is loaded client-side only (`PlaygroundLoader.tsx`)
  because it reads `localStorage` on init.
- Saved models use the `nnvisual-model` format (v2); `deserializeModel` also migrates the legacy v0.1 format.

## Code Style Guidelines
- Framework: Next.js 16 (App Router) + React 19 with TypeScript
- Formatting: 2 spaces
- Imports: group by type (React, libraries, components, lib, styles)
- Types: TypeScript types for all props, state and function signatures
- Components: functional components with hooks
- Naming: camelCase for variables/functions, PascalCase for components/classes
- Comments: in French, describe complex logic, especially neural network operations
- CSS: Tailwind CSS 4 utility classes; design tokens are defined in `src/app/globals.css` (`@theme`)
- UI copy: French, sentence case, `vous`
- Error handling: graceful fallbacks for math operations and file loading; never crash on a bad saved model
