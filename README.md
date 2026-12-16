# NNvisual : apprenez à un réseau de neurones à lire vos chiffres

Outil pédagogique pour comprendre comment un réseau de neurones apprend. On dessine un chiffre sur une grille
8×8, on regarde le signal traverser le réseau, puis on lui donne la bonne réponse. Le réseau part de zéro :
il apprend uniquement des exemples fournis par l’utilisateur.

Tout tourne dans le navigateur, sans serveur ni service externe.

## Ce que l’on peut faire

- **Dessiner** à la souris, au doigt ou au clavier (flèches + Espace), avec crayon et gomme.
- **Voir le signal passer** : les pixels allumés, les connexions qui excitent (bleu) ou inhibent (magenta),
  l’activation de chaque neurone caché et les probabilités de sortie. En mode « pas à pas », le bouton
  *Reconnaître* anime la propagation couche par couche.
- **Corriger le réseau** en cliquant sur le bon chiffre (ou en tapant ce chiffre au clavier) : on voit sa
  confiance avant et après l’apprentissage.
- **Suivre ses progrès** : courbe de réussite après chaque correction, résultats chiffre par chiffre,
  bouton pour entraîner plusieurs passages sur tous les exemples.
- **Regarder sous le capot** : ce que « regarde » chaque neurone caché (ses 64 poids en carte de chaleur),
  la liste des exemples mémorisés (avec suppression des dessins mal étiquetés), les réglages et le fichier
  du modèle.
- **Expérimenter** : de 2 à 10 chiffres reconnus, de 2 à 32 neurones cachés, taux d’apprentissage réglable.
  Les exemples sont conservés et le réseau est ré-entraîné automatiquement.
- **Démarrer vite en formation** : « Ajouter des dessins de démo » génère quelques exemples par chiffre.
- **Sauvegarde automatique** dans le navigateur, export et import en JSON (les fichiers de l’ancienne
  version sont convertis automatiquement).

### Raccourcis clavier

| Touche | Action |
| --- | --- |
| `Entrée` | Reconnaître le dessin |
| `0` à `9` | Indiquer le chiffre dessiné (le réseau apprend) |
| `Échap`, `Retour arrière` | Effacer la grille |
| `E` | Basculer crayon / gomme |
| Clic droit | Gommer |

## Le réseau

| Couche | Taille | Activation |
| --- | --- | --- |
| Entrée | 64 neurones (grille 8×8, dessin recentré) | 0 ou 1 |
| Cachée | 16 neurones (réglable de 2 à 32) | sigmoïde |
| Sortie | 4 neurones (réglable de 2 à 10) | softmax |

- Initialisation de Xavier/Glorot, perte d’entropie croisée, descente de gradient stochastique
  (taux par défaut : 0,3).
- À chaque correction : quelques pas sur le nouvel exemple, puis un « rappel » d’anciens exemples de chaque
  chiffre pour éviter l’oubli catastrophique.
- Jusqu’à 30 exemples mémorisés par chiffre ; au-delà, les plus anciens sont remplacés.
- Implémentation en TypeScript pur, sans bibliothèque de calcul : voir
  [`src/lib/neuralNetwork.ts`](src/lib/neuralNetwork.ts). Le gradient est vérifié numériquement dans les tests.

## Démarrer

Prérequis : Node.js 20.9 ou plus récent (22 recommandé).

```bash
git clone https://github.com/mieleif/NNvisual.git
cd NNvisual
npm install
npm run dev
```

Puis ouvrir [http://localhost:3000](http://localhost:3000).

### Commandes

| Commande | Rôle |
| --- | --- |
| `npm run dev` | Serveur de développement |
| `npm run build` | Export statique dans `out/` |
| `npm start` | Sert le dossier `out/` localement |
| `npm test` | Tests unitaires (Vitest) |
| `npm run lint` | ESLint |
| `npm run typecheck` | Vérification TypeScript |

### Déploiement (Firebase Hosting)

```bash
npm run build
firebase deploy --only hosting
```

`firebase.json` publie le dossier `out/` produit par l’export statique de Next.js.

## Structure

```
src/
  app/                 page Next.js, mise en page et styles globaux (Tailwind CSS 4)
  components/
    Playground.tsx     orchestration : dessin, apprentissage, sauvegarde, raccourcis
    DrawingGrid.tsx    grille de dessin (pointeur, tactile, clavier)
    NetworkDiagram.tsx schéma SVG du réseau et animation de la propagation
    ProgressPanel.tsx  courbe de réussite et résultats par chiffre
    ModelInspector.tsx « Sous le capot » : poids, exemples, réglages, fichier
  lib/
    neuralNetwork.ts   le réseau (propagation, rétropropagation)
    model.ts           exemples, apprentissage, évaluation, sauvegarde
    preprocess.ts      recentrage et encodage des dessins
    demoData.ts        dessins de démonstration
```

## Technologies

Next.js 16, React 19, TypeScript, Tailwind CSS 4, Vitest, lucide-react.

## Licence

MIT, voir [LICENSE](LICENSE).
