# AI Revenue Intelligence System (Next.js + Vercel)

A complete end-to-end **AI Revenue Intelligence** application rebuilt in **Next.js** for easy deployment on **Vercel**.

## What This App Does

- Predicts **customer churn**
- Predicts **future 3-month revenue**
- Compares multiple models with performance metrics
- Provides automated business insights
- Shows interactive analytics dashboards with filters
- Exports prediction report as CSV

## Stack

- Next.js 14 (App Router)
- TypeScript
- Plotly (`react-plotly.js`) for interactive charts
- Server-side API route for synthetic data generation + model training

## Dashboard Sections

- **Overview**
  - KPI cards
  - Revenue trend (interactive)
  - Customer segmentation
  - Churn distribution
- **Predictions**
  - Classification and regression model comparison tables
  - Prediction sample table
  - Downloadable report
- **Insights**
  - Auto-generated insight badges
  - Feature importance chart
  - Correlation heatmap
  - High-risk customer table

## Filters

Sidebar includes:

- Region multi-select
- Contract type multi-select
- Tenure min/max sliders
- Sample size slider

## Local Run

```bash
cd /Users/kavitha/Desktop/libraries_project
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

## Build

```bash
npm run build
npm run start
```

## Deploy to Vercel

1. Push this folder to GitHub.
2. Import repository in Vercel.
3. Framework preset: **Next.js**.
4. Build command: `npm run build`.
5. Output directory: default (`.next`).
6. Deploy.

No additional environment variables are required for this version.

## API Endpoint

- `GET /api/intelligence`

Query params supported:

- `regions` (repeatable)
- `contractTypes` (repeatable)
- `minTenure`
- `maxTenure`
- `sampleSize`

## Notes

- Data is synthetic and generated on request.
- Models are implemented in TypeScript and executed server-side in API routes.
- This architecture is Vercel-friendly and avoids long-running Python app servers.
