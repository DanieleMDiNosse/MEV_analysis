# Inventario grafico della copia FinTech

Tutte le dodici figure numerate attive sono incluse. Il generatore delle dieci figure native è `content/body.tex`; non sono necessari nuovi calcoli empirici. I due PDF esterni sono condivisi con il paper originale, non copie ristilizzate.

| Label stabile | Ingombro | Intervento/stato |
|---|---|---|
| `fig:tokeninsight_2025` | 16,2 cm contenitore | PGFPlots, due pannelli: font 12, valori 11 bold; coordinate e scale identiche |
| `fig:coingecko_2025` | 16,2 cm contenitore | PGFPlots, due assi: dimensione asse 15,2 cm per alloggiare ylabel; dati e scale identici |
| `fig:primer_shared_ledger` | 16,2 cm contenitore | TikZ; font 12; nota separata e spaziatura nodi |
| `fig:primer_amm_trade` | 13,05 cm colonna | TikZ; font 12 e palette CONSOB |
| `fig:primer_transaction_path` | 13,05 cm colonna | TikZ; font 12, due righe senza resizebox, stesso grafo |
| `fig:pbs_schema` | 16,2 cm contenitore | TikZ; font 12, stesso grafo/etichette, icone decorative omesse; altezze maggiori di circa 5 cm da valutare |
| `fig:backrunning_sequence` | 13,05 cm colonna | TikZ; font 12, stesso grafo/etichette |
| `fig:sandwich_sequence` | 13,05 cm colonna | TikZ; font 12, stesso grafo/etichette |
| `fig:jit_sequence` | 13,05 cm colonna | TikZ; font 12, stesso grafo/etichette |
| `fig:mixed_jit_sandwich_sequence` | 13,05 cm colonna | TikZ; font 12, percorso su due righe, stesso grafo/etichette |
| `fig:top_attackers_rank_70pct` | 13,05 cm PDF incluso | PDF originale intatto; renderer non identificato, ristilizzazione PENDENTE |
| `fig:profit_distribution_histograms` | 13,05 cm PDF incluso | PDF originale intatto; renderer non identificato, ristilizzazione PENDENTE |

## Grafici empirici: gate aperto

`../figures_st_app/top_attackers_rank_70pct.pdf` (452 × 251 pt), `../figures_st_app/profit_distribution_histograms.pdf` (454 × 362 pt). La provenienza del renderer non è identificata nel source tree mantenuto; README e REMOVABLE_FILES documentano lo stesso limite. Nessun detector è stato rilanciato, nessun dato è stato inventato o digitizzato. Il filtro back-run del paper non coincide automaticamente con il default corrente: non usare output correnti come sostituti del campione congelato.

Nel PDF finale a larghezza 13,05 cm il rank plot contiene DejaVuSans circa 4,03–6,34 pt PDF; gli istogrammi circa 4,94–7,76 pt PDF. Sono font diversi dai PT e inferiori al target editoriale 12 pt: inclusione reale verificata, conformità grafica NON completata. Gli istogrammi sono alti circa 10,4 cm per preservare le proporzioni, ulteriore scostamento da sottoporre alla redazione.

### Recuperabilità storica verificata

I due renderer sono stati identificati nella storia Git, senza ripristinarli o eseguirli:

- `44dfb45f6cd74353d23d7255b80f1b4de1b208d1:scripts/top_attackers_rank_plot.py`;
- `44dfb45f6cd74353d23d7255b80f1b4de1b208d1:scripts/profit_distribution_histograms.py`.

Sono stati introdotti in `e0f58d0` e rimossi in `3f40bb9`. I PDF attuali, riaggiunti in `1f4e7e5`, NON sono byte-identici ai PDF del commit storico: la sola presenza dei renderer non dimostra identità di snapshot, parametri o coordinate scientifiche. Il gate è quindi la riconciliazione dei renderer storici e degli input congelati con gli asset attuali, non più la ricerca da zero del codice.

Per chiudere: identificare input congelati verificabili e riconciliarli con i PDF attuali, oppure autorizzare un percorso alternativo esplicito. Non si può certificare ristilizzazione da un PDF incluso o da un vecchio manifest.

## Tabelle

- `tab:chain_mev_architectures`: estesa 16,2 cm, celle e ordine integri, Narrow 8 pt, header blu/bande. Righe multilinea oltre 0,5 cm: deroga non approvata.
- `tab:pbs_payoffs`: colonna ordinaria, Narrow 8 pt, righe con strut 0,5 cm, header top-aligned; simboli intatti.
- `tab:onchain_glossary`: colonna ordinaria, longtable con header ripetuto; definizioni e ordine invariati. Righe multilinea oltre 0,5 cm: deroga non approvata.
