# Copia MEV — Quaderni FinTech

Stato: bozza editoriale compilata con figure reali, NON pronta per pubblicazione. Il driver richiesto è `../mev_consob.tex`; il PDF di consegna è `../mev_consob.pdf`. L'originale `../mev_review_humanized_corrected.tex`, la bibliografia, i PDF scientifici e il progetto Metaorders restano intatti.

## Struttura

- `style/`: adattamento locale degli stili Metaorders, corretto per FinTech.
- `metadata.tex`, `frontmatter/`: collana e preliminari; campi sconosciuti espliciti.
- `content/`: abstract inglese, corpo e glossario derivati dal sorgente protetto; sintesi italiana redatta su richiesta dell'autore per lettori non specialisti della finanza decentralizzata.
- `assets/consob-template-logo.jpeg`: marchio estratto dal modello FinTech fornito, non ridisegnato.
- `tests/`: guardie di preservazione e smoke tipografico/bibliografico. I riferimenti sintetici sono soltanto fixture e non entrano nel paper.
- `FORMAT_COMPARISON.md`, `FIGURE_INVENTORY.md`, `CONFORMITY_REPORT.md`: differenze, copertura e limiti attuali.
- `baseline_manifest.json`, `verification_manifest.json`: originali protetti e verifica della consegna.

## Ricompilazione

Dalla root del repository, su un sistema con LuaLaTeX, luaotfload, Biber, font PT Sans/PT Serif/PT Sans Narrow e pacchetti LaTeX richiesti:

```bash
export MEV_BUILD="$(mktemp -d "${TMPDIR:?}/mev-consob-build-XXXXXXXX")"
latexmk -cd -lualatex -interaction=nonstopmode -halt-on-error \
  -outdir="$MEV_BUILD" paper/mev_consob.tex
```

Il PDF è `$MEV_BUILD/mev_consob.pdf`. Non compilare sull'originale e non sovrascrivere il PDF di consegna prima dei controlli.

### Runtime locale usato su questa macchina

Il sistema ha LuaLaTeX e font PT, ma manca luaotfload nel TEXMF di sistema. È disponibile il runtime già usato dai metaordini. L'esecuzione di questa conversione ne ha utilizzato una copia nello scratch, senza cambiare il repository esterno né installare pacchetti di sistema. Per riprodurre su questa stessa macchina, prima del comando latexmk:

```bash
cp -a /home/danielemdn/Documents/repositories/Metaorders_PriceImpact/paper/consob/output/smoke/luatex-runtime/usr/share/texlive/texmf-dist \
  "$MEV_BUILD/luatex-runtime"
export TEXMFHOME="$MEV_BUILD/luatex-runtime"
export TEXMFVAR="$MEV_BUILD/texmf-var"
export OSFONTDIR=/usr/share/fonts//:/usr/local/share/fonts//
texlua "$TEXMFHOME/scripts/luaotfload/luaotfload-tool.lua" --update --force
```

`OSFONTDIR` e l'aggiornamento del database sono necessari: i font risultavano presenti a fontconfig ma non risolti dal database luaotfload appena creato. Su un'installazione TeX completa non serve la copia esterna. Non distribuire questo workaround come una dipendenza scientifica del paper.

## Controlli

Dalla root:

```bash
/home/danielemdn/miniconda3/envs/main/bin/python -I -m unittest discover \
  -s paper/consob/tests -p 'test_*.py' -v
```

Undici test di preservazione, inclusi controlli negativi su numeri, citazioni, celle, formule e schema. Non è una validazione scientifica dei detector; nessun ricalcolo è stato richiesto.

Smoke: dalla cartella `paper/`, con lo stesso ambiente TeX:

```bash
latexmk -lualatex -interaction=nonstopmode -halt-on-error \
  -outdir="$MEV_BUILD" consob/tests/citations_smoke.tex
latexmk -lualatex -interaction=nonstopmode -halt-on-error \
  -outdir="$MEV_BUILD" consob/tests/editorial_smoke.tex
```

## Prima della pubblicazione

Il titolo italiano proposto è stato inserito su approvazione dell'autore, lasciando invariata la sintesi estesa. Servono gli altri metadati approvati e la lettura finale della sintesi italiana da parte degli autori; conferma delle pagine istituzionali/finali e del marchio attuale; approvazione o soluzione delle deroghe sulle righe multilinea e sul corsivo Narrow; verifica Word–LaTeX dell'interlinea; sorgenti/input congelati dei due grafici empirici. Questi ultimi sono realmente inclusi ma non ristilizzati, con font interni troppo piccoli e non PT. Vedere il rapporto: una build riuscita non equivale a piena conformità editoriale.
