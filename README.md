# JOELS v2.0 — Joint Operations Economics Logistics System

> **⚠ PROPRIETARY SOFTWARE — VIEW ONLY. See LICENSE for full terms.**

---

## Overview

JOELS is a full-stack airline operations intelligence platform built for LOT Polish Airlines (WAW). It combines a real-time P&L engine, a multi-department operations dashboard, and an AI analyst powered by Claude (Anthropic) with RAG over live flight data.

Built as a complete 4-layer system — from raw flight economics to executive AI briefings.

---

## Architecture — 4 Layers

```
Layer 1 — P&L Engine        Python engines: fuel hedging, maintenance, EU261, CORSIA, CG optimization, tankering
Layer 2 — API               FastAPI backend, 10+ endpoints, batch processing, what-if scenarios  
Layer 3 — Frontend          Single-file dashboard (joels.html), 7 department profiles, real-time data
Layer 4 — JOELS GPT         Claude Sonnet via Anthropic API, RAG over live data, 7 department prompts
```

---

## Key Features

- **Real P&L Engine** — calculates EBIT, RASK, CASK, load factor, EU261 liability, carbon cost, fuel hedge P&L per flight
- **7 Department Profiles** — Manager, Operations Control, Commercial, Ground Control, Network Control, Customer Service, Meteorology
- **Manager Master Access** — 360-degree AI briefing across all domains simultaneously
- **JOELS GPT** — department-aware AI analyst with real regulatory knowledge (EU261, EASA FTL, ICAO Annex 6, CORSIA, EU-ETS)
- **Real Data** — based on Eurocontrol 2023 WAW flight data, IATA fuel prices, LOT Polish Airlines benchmarks
- **Analysis Popup** — complex responses open in a clean full-screen analysis window with formatted tables
- **What-If Engine** — scenario modeling for fare changes, load factor targets, fuel price shifts

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11, FastAPI, Uvicorn |
| AI | Anthropic Claude Sonnet (claude-sonnet-4-6) |
| Frontend | Vanilla HTML/CSS/JS (single file, ~175KB) |
| Data | Eurocontrol ANS Performance Portal 2023 |
| Fonts | Inter, JetBrains Mono |

---

## Data Sources

- **Flight delays & traffic**: Eurocontrol ANS Performance Portal (ansperformance.eu) — 2023 WAW data
- **Fuel prices**: IATA Jet Fuel Monitor 2023
- **Load factors**: LOT Polish Airlines Annual Report 2023
- **Regulations**: EU 261/2004, EASA ORO.FTL, ICAO Annex 6, CORSIA, EU-ETS

---

## Department Profiles & Regulations

| Profile | Coverage | Key Regulations |
|---------|----------|----------------|
| 👔 Manager | All domains | Full 360° view |
| ✈ Operations Control | Dispatch + Crew | EASA ORO.FTL, ICAO Annex 6, IATA delay codes |
| 💼 Commercial | Finance + Revenue | EU 261/2004, Montreal Convention |
| ⛽ Ground Control | Ground Ops + Fuel | EU-ETS, CORSIA, ICAO Annex 6 fuel policy |
| 🌐 Network Control | Route Strategy | EU Slot Regulation 793/2004 |
| 🎧 Customer Service | IROPS & EU261 | EU 261/2004 full detail |
| 🌩 Meteorology | Weather Ops | ICAO Annex 3, weather exemption case law |

---

## Setup (for reference only)

```bash
# Install dependencies
pip install fastapi uvicorn anthropic python-dotenv httpx

# Add your Anthropic API key
echo "ANTHROPIC_API_KEY=your_key_here" > .env

# Start server
python -m uvicorn api.main:app --port 8001
```

---

## License

**All Rights Reserved. Proprietary Software.**

This repository is publicly visible for portfolio and demonstration purposes only.
Viewing is permitted. Copying, reuse, modification, or distribution is strictly prohibited.
See [LICENSE](LICENSE) for full terms.

---

## Author

Built by Mohib — Aviation operations + AI systems.

---

*JOELS v2.0 — Built on real Eurocontrol data. Powered by Anthropic Claude.*
