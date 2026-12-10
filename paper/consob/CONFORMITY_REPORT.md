# MEV — rapporto della copia Quaderni FinTech

Stato: BOZZA EDITORIALE CON FIGURE REALI, NON PUBBLICABILE. Driver: `paper/mev_consob.tex`; destinazione PDF: `paper/mev_consob.pdf`. La creazione di questa copia non costituisce approvazione editoriale o revisione scientifica del manoscritto.

## 1. Perimetro e fonti

Sorgente effettivo: `paper/mev_review_humanized_corrected.tex`, non il nome `mev_revire_humanized_corrected.tex` citato inizialmente. Sorgente monolitico conservato intatto, bibliografia condivisa `paper/bibliography.bib` intatta. Riferimento di architettura editoriale: `Metaorders_PriceImpact/paper/consob/main.tex` e tre stili locali, letti senza modificarli.

Norme primarie: tutti i sei allegati CONSOB pertinenti presenti in `norme_redazionali/`, compresi entrambi i modelli di collana. Il confronto dettagliato è in `FORMAT_COMPARISON.md`.

## 2. Adeguamento implementato

- Collana Quaderni FinTech, N. 20 e novembre 2026 in metadato, copertina e footer pari del corpo; titolo inglese completo su due righe e sottotitolo abbreviato sulle dispari. Testi PT Serif 6,5/5,5 punti editoriali (#00437A/#737373), numero PT Sans 11 nero allineato in alto e filetto nero di 0,75 cm; i punti editoriali sono implementati in `bp`. Separatore al bordo esterno della colonna e numerazione entro la colonna.
- A4, margini speculari ordinari e geometria larga per preliminari/finale. Contenitori estesi parity-aware con changepage strict e 16,2 cm, senza margini verticali eccezionali importati dai metaordini.
- Corpo PT Sans 11 pt, rientro circa 1,4 cm, spazio dopo 6 pt. Interlinea proporzionale 1,1 secondo l'adattamento LaTeX esplicito sotto; non mantenuta la baseline esatta 14 pt/7 pt del modello finanza.
- Titoli PT Serif, note Narrow 8/10 pt, caption 9/8 pt, titoli e descrizioni generali sopra figure/tabelle, note autentiche sotto. Formule conservate in font matematici compatibili.
- Tabelle Narrow 8 pt, intestazioni e titoli riga blu, alternanza celeste, filetto 0,5 pt; header coerenti, glossario multipagina con intestazioni ripetute.
- Citazioni autore–anno, et al. da due autori, autori completi e iniziali compatte in bibliografia. Esteso lo stile ereditato a `inproceedings`, tipo realmente usato dal MEV. Due contesti dopo “see” usano `textcite` anziché `cite` parentetico; chiavi e contenuto invariati.
- Dieci figure native TikZ/PGFPlots ristilizzate nel nuovo generatore `content/body.tex`: PT 12 pt per etichette/tick, 11 pt bold per valori, palette e griglie CONSOB, nessun resizebox che miniaturizzi gli schemi. Dati, limiti, tick significativi e grafo orientato conservati. Le sole icone decorative dei partecipanti PBS sono omesse, senza rimuovere attori o etichette.
- Front matter bilingue predisposto; informazioni istituzionali dal modello FinTech, marchio JPEG autentico estratto dal modello e identificato visivamente. Nessun logo approssimato e nessun ISSN finanza trasferito.

## 3. Preservazione e prove eseguite

Gli hash del manifest baseline proteggono originale TeX/PDF, bibliografia, i due PDF empirici, documenti normativi e file di riferimento Metaorders. La verifica della copia è separata dall'immutabilità degli originali.

Undici test focalizzati in `tests/test_preservation.py` controllano: abstract verbatim, corpo (prosa, formule e note fuori float), caption complete, celle ordinate del corpo/glossario, label univoche, sequenza delle citazioni, coordinate e scale PGFPlots, testi dei nodi e archi orientati, attori ai quali è ancorata la parentesi PBS, inventario 12 figure/3 tabelle e proprietà FinTech. Controlli negativi rilevano cambi a numero, chiave, cella, formula, attore e direzione di arco. Non è un parser TeX generale né una validazione scientifica dei risultati; la build reale e la lettura del PDF completano il controllo.

Build originale pdflatex/latexmk riuscita nello scratch, 27 pagine; 3 overfull e 16 underfull nella baseline. Build corrente LuaLaTeX/Biber con sintesi italiana riuscita, 47 pagine A4; zero overfull, tre underfull (uno nella sintesi, verificato visivamente come lieve spaziatura del giustificato), nessun glifo mancante, citazione/riferimento irrisolto o label duplicato nel log finale. Rimane un avviso innocuo sul nome del package locale `consob/style/consob` rispetto al nome dichiarato `consob`.

Smoke bibliografico e tipografico compilati realmente. Nel testo estratto dello smoke sono verificati un autore, due autori/et al., tre autori/et al., a/b, multicite, note e macro legacy. I record sintetici rimangono soltanto nello smoke, non nel paper.

Tutti i font usati nel PDF sono incorporati. Misura mediante MuPDF structured text: grafici quantitativi nativi con PT Sans 11,95517 pt PDF (12 pt TeX) e valori PT Sans Bold 10,9589 pt PDF (11 pt TeX). Le formule usano Computer Modern, i due PDF empirici DejaVu/Type3 originali: non sono confusi con sostituzioni del font del corpo.

## 4. Verifica visiva

Per la conversione iniziale sono state rasterizzate e riconciliate tutte le 46 pagine; panoramica completa, approfondimenti a 150 dpi su cover, abstract, grafici quantitativi, tutti gli schemi, tabelle, glossario e grafici empirici. Corrette e ricontrollate collisioni in nota del ledger, frecce degli schemi su due righe, celle Bundles PBS e allineamento header PBS. Dopo l'inserimento della sintesi italiana il PDF ha 47 pagine: controllate le due pagine nuove e le transizioni verso abstract e indice; il testo PDF dal corpo fino alla fine coincide pagina per pagina con la precedente consegna, a parte lo spostamento fisico dovuto alla pagina preliminare aggiunta. Nessun testo risulta fuori dal foglio nel controllo delle bounding box MuPDF sul PDF corrente. La verifica delle figure reali è distinta da quella dei campioni tipografici.

Le coppie di pagine stampate pari/dispari hanno footer e colonne speculari. Le pagine finali di conclusione e bibliografia possono essere poco riempite perché chiudono blocchi prima del successivo: non vi sono righe perse o pagine bianche spurie. Non sono stati ridotti font o contenuti per forzare il page count dell'originale.

## 5. Conformità grafica ancora aperta

Le figure `fig:top_attackers_rank_70pct` e `fig:profit_distribution_histograms` sono realmente incluse dai PDF protetti, ma NON ristilizzate. Renderer/input congelati non sono identificati nel source tree mantenuto, come già documentato dalla README e dall'audit precedente. Non sono stati rilanciati detector o sostituiti dati con risultati attuali; è noto che il filtro back-run descritto nel paper non coincide automaticamente con il default corrente.

L'audit indipendente ha successivamente localizzato i due renderer nella storia Git; verifica diretta confermata in `44dfb45f6cd74353d23d7255b80f1b4de1b208d1:scripts/top_attackers_rank_plot.py` e `scripts/profit_distribution_histograms.py`. Non sono stati ripristinati né eseguiti. Il confronto diretto dei blob PDF storici con quelli attuali restituisce byte diversi per entrambi; gli asset attuali sono stati riaggiunti in `1f4e7e5`. Rimane da dimostrare la corrispondenza di input, parametri e numeri con i PDF attuali prima della rigenerazione. La recuperabilità del codice migliora, ma non chiude la provenienza scientifica esatta.

A larghezza 13,05 cm il rank plot contiene testi DejaVu circa 4,03–6,34 pt PDF, gli istogrammi circa 4,94–7,76 pt PDF. Pertanto non rispettano i font PT/12 pt richiesti e la leggibilità fine resta insufficiente. La figura degli istogrammi conserva proporzioni e altezza circa 10,4 cm. Richiesti renderer/input congelati verificabili o percorso alternativo espressamente approvato. Vedere `FIGURE_INVENTORY.md`.

## 6. Deroghe e limiti da approvare

- Tabella architetture e glossario contengono righe multilinea più alte di 0,5 cm. Il testo è preservato; non si è reinterpretata la norma come “altezza minima”. Deroga NON approvata. Una ristrutturazione in righe più brevi deve mantenere ogni cella/definizione e richiede valutazione editoriale.
- Il normale strut della tabella payoff ha 0,5 cm; intestazioni e contenuto sono stati verificati visivamente. Una misura automatica di ogni banda Word–LaTeX non è una certificazione effettuata.
- Alcuni schemi sono più alti del riferimento “circa 5 cm”; non sono distorti o miniaturizzati. Valutazione editoriale aperta.
- PT Sans Narrow installato non ha corsivo nativo: slant sintetico esplicito ereditato dal riferimento per i casi necessari. Adattamento da valutare, non conformità certificata.
- Word `line=264, lineRule=auto` significa proporzionale 1,1, non 12,1 pt fissi. L'implementazione applica 1,1 alla baseline article 11 pt di 13,6 pt TeX. Non essendo disponibile un render Word attendibile, l'equivalenza fisica esatta resta NON verificata.
- In bibliografia metadati, URL ripetuti o originariamente incorporati in `howpublished` rimangono quelli originali, senza riparazioni inventate. Non sono stati verificati online identificativi o date; l'audit garantisce identità delle citazioni, non la correttezza originaria di tutti i record.
- Il passaggio redazionale è conservativo: non sono state modificate interpretazioni normative né corrette eventuali imprecisioni scientifiche preesistenti per ragioni di stile.

## 7. Campi editoriali pendenti

Classificazioni JEL; keywords; disclaimer/ringraziamenti; attualità di comitato/contatti/marchio; elenco delle pubblicazioni finali. Questi campi restano esplicitamente da confermare, nessun esempio del template è presentato come dato reale. Numero e data sono stati confermati dalla richiesta di Eugenia (N. 20, novembre 2026), che definisce anche contenuto e formato dei piè di pagina. Il sottotitolo corrente è «Architectures, transaction handling, strategy», secondo la correzione dell'autore, senza puntini di sospensione. Il titolo italiano proposto è stato inserito su approvazione dell'autore; la sintesi italiana è conservata integralmente, senza riduzione a una pagina. L'Introduzione e References iniziano già a pagina nuova: confermate rispettivamente pagina numerata 1 (fisica 7) e 33 (fisica 39), senza tentare di riprodurre i numeri del PDF precedente citato nella mail di Eugenia. Nessuna modifica del corpo scientifico.

## 8. Riproducibilità e consegna

L'ambiente di sistema manca di luaotfload. Usata una copia scratch del runtime già disponibile dai metaordini, con database font aggiornato e `OSFONTDIR` esplicito; nessuna installazione di sistema o modifica al repository esterno. Comandi ripetibili in README. Ausiliari e raster nello scratch, non nel sorgente consegnato.

Il manifest `verification_manifest.json` registra build, verifica focalizzata, font, hash e scope della consegna. Nessun commit/push, modifica a dati o ricalcolo empirico. La consegna resta una bozza controllata con limiti espliciti, non una dichiarazione di piena conformità redazionale.

## Revisione indipendente e chiusura del controllo PBS

La revisione indipendente conferma la preservazione scientifica e la collana della bozza, verificando anche originale e bibliografia contro HEAD. Ha segnalato che il guard degli archi semplici non copriva la parentesi composta PBS. Aggiunto un undicesimo test mirato, verificato prima in fallimento e poi in successo, che confronta il nome della parentesi e i suoi attori di riferimento con l’originale; controlli negativi rilevano cambio del nome o del validator. La parentesi grafica è stata riancorata a builders e validator, seguendo esternamente il percorso ripiegato senza attraversare nodi o testi. Build e pagine fisiche 20–22 ricontrollate con esito positivo; nessun ricalcolo scientifico. Il controllo resta mirato al diagramma esistente, non un parser generale dei percorsi TikZ. Le altre osservazioni della revisione (figure empiriche, righe multilinea, interlinea e corsivo) rimangono gate editoriali espliciti.
