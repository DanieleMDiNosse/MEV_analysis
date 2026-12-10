# Presentazione interna CONSOB — MEV nei mercati delle cripto-attività

Presentazione **Reveal.js 100% offline** (nessuna dipendenza da CDN esterni) basata sul Quaderno FinTech CONSOB n. 20 (*Il valore estraibile nei mercati delle cripto-attività: infrastrutture, gestione delle operazioni e strategie di negoziazione*).

- **Durata target**: 20–25 minuti (**15 slide principali** + **3 slide di backup** per Q&A).
- **Pubblico**: economisti e giuristi di un'autorità di vigilanza.
- **Asset locali**: `vendor/reveal/` (Reveal.js 5.1.0), `assets/fonts/` (PT Sans, PT Serif, PT Sans Narrow), `assets/img/` (logo CONSOB e grafici empirici congelati da `paper/figures_st_app/`).

## Avvio in sala (offline)

Aprire direttamente [`index.html`](index.html) in un browser moderno (Chrome, Edge, Firefox), oppure avviare un server locale leggero dalla radice del repository:

```bash
python3 -m http.server 8000 --directory slides/consob_mev
```

e visitare `http://localhost:8000/`.

## Comandi rapidi da tastiera

- `Spazio` / `→` / `↓`: passo o slide successiva
- `←` / `↑`: passo o slide precedente
- `F`: schermo intero
- `O` / `Esc`: vista panoramica delle slide

## Esportazione in PDF (dispensa)

1. Aprire in Chrome/Edge l'indirizzo `index.html?print-pdf` (oppure `http://localhost:8000/?print-pdf`).
2. Premere `Ctrl+P` → Destinazione **Salva come PDF** → Orientamento **Orizzontale**, Margini **Nessuno**, attivare **Grafica in background**.
3. Tutte le animazioni (`fragment`) vengono automaticamente espanse nello stato finale completo (`pdfSeparateFragments: false`).
