# Confronto dei modelli CONSOB 2026

Fonti primarie: `../../norme_redazionali/format_FinTech_2026.docx`, `format_quaderno_finanza_2026.docx`, `Formattazione quaderni_2026.docx`, `Impostazione_grafici_2026.docx`, `Norme redazionali (marzo 2026).doc`, `tavolozza colori.pdf`. Il Markdown editoriale fornito era preparato per i metaordini/Quaderni di finanza: è una guida derivata, non sostituisce il modello FinTech.

## Differenze applicabili

| Elemento | Finanza | FinTech | Decisione nella copia MEV |
|---|---|---|---|
| Nome collana | Quaderni di finanza | Quaderni FinTech | Metadato unico, cover e footer pari del corpo |
| `CorGraRA`, `w:spacing` | line=280, lineRule=exact, after=140 | line=264, lineRule=auto, after=120 | Interlinea proporzionale 1,1, spazio dopo 6 pt; non 14 pt esatti/7 pt |
| Prima riga | 794 twip | 794 twip | Circa 1,4 cm, comune |
| Titoli | Numero multilivello numId=28 | numId=31; terzo livello senza numPr con left=794 | Conservare 1, 1.1; terzo non numerato. Gli ID diversi non sono cambi di contenuto |
| Istituzionale | Presentazione di più collane, Comitato di Redazione | Presentazione FinTech e Comitato editoriale specifico | Testo FinTech fornito, attualità da confermare |
| Crediti | Include Progetto Grafico | Diverso insieme di crediti | Non trasferire crediti assenti dal template FinTech |
| ISSN nel modello | 2281-1915 e 1121-3795 | Non riportati | Nessun ISSN finanza trasferito; non si inferisce assenza di ISSN della collana |
| Recenti pubblicazioni | Elenco misto | Elenco Quaderni FinTech | Contenitore esplicitamente da aggiornare dalla redazione |
| Tavola dimostrativa finale | Doppia a.1 | a.1/a.2 | Refuso dimostrativo; non modifica le nostre tre tabelle |

## Proprietà comuni verificate nell'OOXML

- A4: 11906 × 16838 twip; nove sezioni, top 2268, bottom 1690, left 1361; right 1361 nelle sezioni 1–4 e 9, right 3147 nelle 5–8.
- `mirrorMargins` ed `evenAndOddHeaders` attivi in entrambi.
- PT Sans 11 pt corpo; PT Serif titoli; PT Sans Narrow note/didascalie/bibliografia. Titoli principali e palette non diventano diversi per il solo cambio collana.
- Numerazione visibile 1, 1.1, terzo livello senza numero; rientri numerazione 340/340 e 794/454 twip.
- Corpo FinTech: footer sezione 6 even → `footer10.xml`, default → `footer11.xml`; collana/numero/data sulle pari, titolo/sottotitolo sulle dispari. Le sezioni precedenti contengono footer vuoti o note diverse: non basta trovare una stringa nel DOCX per assegnarla a tutte le pagine.
- I due media corrispondenti JPEG/EMF hanno hash uguali fra i template. Il JPEG è stato identificato visivamente come marchio CONSOB e riusato senza deformazioni; non è una grafica ricreata. L'EMF non è necessario alla nostra cover.
- Differenze di rsid, collegamenti stile e istanze di numerazione sono distinte da differenze visive.

## Traduzione LaTeX e limiti

Il punto Word è il punto PostScript; le misure dei font LaTeX usano il punto TeX. Per esempio 12 pt TeX risultano 11,95517 pt PDF: è la conversione di unità, non una riduzione del grafico.

`264/240` descrive interlinea proporzionale Word, non `11 × 1,1` punti fisici. Lo stile locale applica fattore 1,1 alla baseline singola di article 11 pt (13,6 pt TeX). È un adattamento esplicito; manca un render Word attendibile per certificare equivalenza fisica esatta. Non si dichiara questa misura una prescrizione CONSOB.

Gli spazi dei titoli sono ricondotti alle proprietà FinTech: dopo il livello 1 12 pt, prima/dopo il livello 2 6 pt, prima/dopo il livello 3 14/6 pt. Non si importano gli ingrandimenti delle figure o i margini verticali eccezionali usati in versioni storiche del paper Metaorders.

La bozza conserva struttura e lingua inglese del MEV, con front matter bilingue. Titolo italiano inserito su approvazione dell'autore e sintesi italiana redatta su sua richiesta, senza abbreviazioni successive. Classificazioni e dettagli editoriali ignoti restano espliciti, non dedotti dagli esempi del template.
