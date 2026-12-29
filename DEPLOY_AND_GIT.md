# APEX COAST — Git & Deployment Guide

This project is initialized as a clean local Git repository on branch `main` and configured for zero-config static SPA deployment on Vercel.

---

## 1. Linking & Pushing to a New GitHub Repository

1. Create an empty repository on GitHub (e.g. `apex-coast`, without initializing a README or `.gitignore`).
2. Run the following commands from the `apex-coast` directory:

```bash
git remote add origin https://github.com/<YOUR_USERNAME>/apex-coast.git
git push -u origin main
```

*(Or using SSH: `git remote add origin git@github.com:<YOUR_USERNAME>/apex-coast.git`)*

---

## 2. Deploying to Vercel

`vercel.json` is already configured for Vite static builds (`npm run build` -> `dist`) with SPA rewrites and immutable asset caching.

### Option A — Vercel CLI (One Command)
```bash
npx vercel --prod
```

### Option B — Automatic GitHub Deployments
1. Push your repository to GitHub using Section 1 above.
2. Go to [vercel.com/new](https://vercel.com/new), import `apex-coast`, and click **Deploy** (Vite settings are auto-detected from `vercel.json`).

---

## 3. Local Development & Production Preview

```bash
npm install
npm run dev       # Local dev server (http://localhost:5173)
npm run build     # Type-check & production bundle into dist/
npm run preview   # Serve production build locally (http://localhost:4173)
```
