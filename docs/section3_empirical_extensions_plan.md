# Piano per le estensioni empiriche della Sezione 3

Questo documento pianifica cinque analisi aggiuntive per rendere la Sezione 3
piu completa e piu robusta empiricamente. La regola operativa e usare prima i
dati gia disponibili nel repository; i dati da RPC vanno usati solo quando sono
facilmente ottenibili e producono un miglioramento chiaro del paper.

## Stato dei dati disponibili

Dataset gia pronti in `mev_out/`:

| File | Righe utili | Uso principale |
| --- | ---: | --- |
| `jit_cycles_tidy_5.csv` | 59 | JIT puro, quota di liquidita osservata, profitto lordo |
| `sandwich_attacks_tidy_5.csv` | 2,505 | Sandwich classici e JIT-sandwich, epsilon, sigma, profitti osservati |
| `sandwich_attacks_tidy_self_funded_5.csv` | 1,209 | Sandwich classici filtrati per auto-finanziamento |
| `reverse_backruns_tidy_5.csv` | 155 | Reverse back-run, profitti osservati e benchmark teorico |

Dataset di supporto:

| File | Uso principale |
| --- | --- |
| `data/processed/univ3_pool_events_with_running_state.csv` | Stato tick-aware pre/post evento: `tick_before`, `tick_after`, `sqrt_before`, `sqrt_after`, `L_before`, `L_after`, `x_before`, `y_before` |
| `data/raw/univ3_0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640_fullgas.csv` | Eventi raw con `gasUsed`, `gasPrice`, `effectiveGasPrice` |
| `mev_out/slippage.csv` | Attualmente vuoto: non va usato come fonte empirica |

Script gia riutilizzabili:

| Script | Uso |
| --- | --- |
| `scripts/mev_pipeline/theory.py` | Funzioni teoriche corrette per JIT, sandwich, mixed JIT-sandwich e back-run |
| `scripts/mev_collect.py` | Logica gia usata per normalizzare profitti, sigma, epsilon e share di liquidita |
| `scripts/add_gas.py` | Arricchimento gas via RPC, se servono campi gas mancanti |
| `scripts/fetch_slippage_from_tx.py` | Decoding batch della slippage tolerance da calldata per SwapRouter v1/v2 e Universal Router |

## Priorita sintetica

| Punto | Analisi | Decisione | Motivo |
| ---: | --- | --- | --- |
| 1 | Theory vs realized profit event-level | Fare subito | Usa quasi solo CSV tidy e funzioni gia presenti |
| 2 | Tick-aware replay | Fare prima come diagnostica, replay completo solo se serve | I dati tick-aware esistono, ma un replay completo e piu costoso |
| 3 | Net profit after gas/bribe | Fare gas-only; droppare bribe dalla v1 | Gas disponibile; bribe non osservabili senza trace aggiuntive |
| 4 | Slippage da calldata | Fare come subsample/coverage analysis | Lo script esiste, ma copre solo router supportati e richiede RPC storico |
| 5 | Distribuzione osservata di `alpha` | Fare subito | La quota LP osservata e gia nei tidy CSV |

## 1. Event-level theory vs realized profit

### Obiettivo

Sostituire il confronto qualitativo tra punti realizzati e curve aggregate con
un confronto evento-per-evento. Per ogni bundle rilevato, usare i parametri
osservati (`sigma`, `epsilon`, `alpha`, direzione, fee tier) dentro le formule
della Sezione 3 e confrontare il risultato con il profitto on-chain lordo gia
calcolato.

Questa e l'analisi piu importante per il paper: chiarisce se le formule sono
solo ceiling strategici o se spiegano anche la variazione cross-section dei
profitti osservati.

### Dati da usare

Per JIT puro:

- `mev_out/jit_cycles_tidy_5.csv`
- colonne principali: `sigma_gross`, `attacker_liq_share`, `profit_total_token0`,
  `profit_total_per_x0`, `x0`, `y0`, `fee_fraction`, `r`, `victim_dir`,
  `origin`, `block_number`

Per sandwich e JIT-sandwich:

- `mev_out/sandwich_attacks_tidy_5.csv`
- `mev_out/sandwich_attacks_tidy_self_funded_5.csv` per il sottoinsieme
  classico auto-finanziato
- colonne principali: `sigma_gross`, `eps_gross`, `attacker_liq_share`,
  `profit_token0`, `profit_per_x0`, `profit_token0_base`,
  `sand_pi_obs_per_x0`, `sand_pi_star`, `br_pi_star_per_x0`, `fee_fraction`,
  `r`, `victim_dir`, `front_tx`, `back_tx`, `victim_txs`

Per reverse back-run:

- `mev_out/reverse_backruns_tidy_5.csv`
- colonne principali: `sigma_gross`, `br_pi_star_per_x0`,
  `profit_obs_token0`, `profit_obs_per_x0`, `viable_sigma`, `near_target`,
  `reverse_label`, `fee_fraction`, `r`

### Metodo

1. Costruire un dataset unico con una riga per evento e colonne standard:
   `strategy`, `block_number`, `origin/searcher`, `sigma_gross`, `eps_gross`,
   `alpha`, `r`, `x0`, `y0`, `realized_profit_token0`,
   `realized_profit_per_x0`.
2. Calcolare `alpha` solo dove esiste `attacker_liq_share`:
   `alpha = attacker_liq_share / (1 - attacker_liq_share)`.
   Scartare righe con share non finita, minore o uguale a zero, o maggiore o
   uguale a uno.
3. Per JIT puro, calcolare il profitto teorico con
   `jit_profit_normalized(alpha, sigma_gross, r)` e confrontarlo con
   `profit_total_per_x0`.
4. Per sandwich classico, calcolare il profitto con
   `sandwich_profit_normalized(eps_gross, sigma_gross, r)` e confrontarlo con
   `sand_pi_obs_per_x0` e `profit_per_x0`.
5. Per JIT-sandwich, calcolare il mixed profit solo se `alpha` e `eps_gross`
   sono disponibili e la condizione self-funded residua e valida. Se il bundle
   non e valido nel modello mixed, classificarlo come "non comparabile" invece
   di forzarlo a profitto zero.
6. Per reverse back-run, confrontare `profit_obs_per_x0` con
   `br_pi_star_per_x0`, distinguendo `viable_sigma`, `near_target` e
   `reverse_label`.
7. Riportare sempre profitto lordo prima del gas; il netto va gestito nel punto
   3 per evitare di mescolare due domande diverse.

### Output attesi

- `mev_out/section3_event_level_theory_vs_realized.csv`
- Figura scatter: profitto realizzato vs profitto teorico event-level, con
  diagonale `y=x` e facet per strategia.
- Figura residui: `realized - theory` contro `sigma_gross`, con colore per
  strategia.
- Tabella riassuntiva per strategia: numero righe comparabili, correlazione,
  mediana errore assoluto, quota di eventi con segno corretto.

### Come entra nel paper

Se la relazione e buona, aggiungere una sottosezione empirica che mostra che le
formule non sono solo curve illustrative. Se la relazione e debole, usarla come
evidenza che le curve restano ceiling diagnostici e che la discrepanza dipende
da tick crossing, gas, slippage specifica e scelte non ottimali del searcher.

## 2. Tick-aware replay

### Obiettivo

Misurare quanto l'approssimazione single-tick della Sezione 3 pesa sui risultati
empirici. Non conviene partire da un replay completo su tutto il campione: prima
serve una diagnostica che dica quanti eventi attraversano tick e quanto questo
spiega gli errori dell'analisi event-level.

### Dati da usare

- `data/processed/univ3_pool_events_with_running_state.csv`
- colonne principali: `eventType`, `blockNumber`, `logIndex`,
  `transactionHash`, `amount0`, `amount1`, `sqrtPriceX96_event`,
  `tick_event`, `liquidityAfter_event`, `tickLower`, `tickUpper`,
  `liquidityDelta`, `L_before`, `sqrt_before`, `tick_before`, `x_before`,
  `y_before`, `L_after`, `sqrt_after`, `tick_after`, `x_after`, `y_after`,
  `affectsActive`, `deltaL_applied`

### Fase A: diagnostica tick-crossing

Questa fase va fatta prima del replay completo.

1. Collegare ogni bundle dei tidy CSV agli eventi raw/running-state tramite
   `front_tx`, `back_tx`, `mint_tx`, `burn_tx` e `victim_txs`.
2. Per ogni swap nel bundle, calcolare:
   - `crosses_tick = tick_before != tick_after`
   - `abs_tick_move = abs(tick_after - tick_before)`
   - `sqrt_move = abs(sqrt_after - sqrt_before) / sqrt_before`
   - `liquidity_change_during_bundle`
3. Classificare i bundle in:
   - single-tick puro: nessuno swap attraversa tick
   - local multi-tick: tick attraversati ma movimento piccolo
   - multi-tick rilevante: attraversamento ampio o cambio di liquidita attiva
4. Incrociare questa classificazione con i residui del punto 1.

### Fase B: replay tick-aware completo

Fare questa fase solo se la diagnostica mostra che i residui sono spiegati in
modo sostanziale dal tick crossing.

1. Ricostruire la sequenza ordinata del bundle con `blockNumber` e `logIndex`.
2. Applicare gli eventi nell'ordine:
   - swap: aggiornano prezzo e attraversano tick secondo lo stato osservato
   - mint/burn: modificano `L` solo quando la posizione e attiva
3. Valutare il profitto teorico usando le riserve virtuali locali per ogni
   tratto di tick, invece di una sola coppia `(x0, y0)`.
4. Eseguire il replay prima su un campione:
   - eventi con errore event-level alto
   - eventi multi-tick rilevanti
   - eventi JIT-sandwich con `attacker_liq_share` disponibile

### Output attesi

- `mev_out/section3_tick_crossing_diagnostics.csv`
- Figura: distribuzione di `abs_tick_move` per strategia.
- Figura: errore event-level del punto 1 per classe tick-crossing.
- Tabella: quota di eventi single-tick vs multi-tick per strategia.

### Decisione

Tenere questa analisi come robustezza. Droppare il replay completo come requisito
per la prima revisione del paper, salvo che la diagnostica mostri che la maggior
parte degli errori nasce proprio dai tick attraversati.

## 3. Net profit after gas/bribe

### Obiettivo

Passare da profitto lordo prima del gas a profitto netto dopo gas. Questa analisi
e utile per capire quali strategie sono economicamente realizzabili, non solo
positive nel modello AMM.

### Dati da usare

Fonti principali:

- `data/raw/univ3_0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640_fullgas.csv`
- colonne gas: `gasUsed`, `gasPrice`, `effectiveGasPrice`,
  `transactionHash`

Fonti secondarie:

- i tidy CSV hanno `gas_used` e `gas_price`, ma spesso sono liste serializzate;
  usarle solo per quick check o se il parsing viene validato.
- se mancano campi gas, usare `scripts/add_gas.py`.

### Metodo gas-only

1. Per ogni bundle, estrarre tutti gli hash delle transazioni controllate dal
   searcher:
   - JIT: `mint_tx`, `burn_tx`
   - sandwich: `front_tx`, `back_tx`
   - JIT-sandwich: `front_tx`, `mint_tx`, `burn_tx`, `back_tx`
   - reverse back-run: `back_tx`
2. Fare join con il raw fullgas su `transactionHash`.
3. Calcolare costo gas in WETH:
   `gas_cost_weth = sum(gasUsed * effectiveGasPrice) / 1e18`.
4. Convertire in token0 usando il prezzo pre-strategia gia usato dal paper:
   `P0 = y0 / x0`, quindi `gas_cost_token0 = gas_cost_weth / P0`.
   Questa conversione assume che token1 sia WETH, coerente con il pool
   USDC-WETH 0.05%.
5. Calcolare:
   - `net_profit_token0 = gross_profit_token0 - gas_cost_token0`
   - `net_profit_per_x0 = net_profit_token0 / x0`
   - `gas_share_of_gross = gas_cost_token0 / abs(gross_profit_token0)`
6. Separare le statistiche per strategia e non fondere i risultati con i bribe.

### Bribe: linea droppata nella v1

Non usare "profit after bribe" come claim principale nella prima versione.
Motivo: i bribe possono passare da coinbase transfers, private orderflow,
bundle payments o meccanismi off-chain. Questi dati non sono presenti nei CSV
attuali e richiedono trace o fonti builder/relay. Includere una stima incompleta
rischia di essere meno corretta del profitto gas-only.

Se in futuro si vuole riaprire la linea bribe, il requisito minimo e ottenere
trace per gli hash dei bundle e cercare trasferimenti diretti o indiretti verso
`block.coinbase`, distinguendoli dal normale priority fee.

### Output attesi

- `mev_out/section3_net_profit_after_gas.csv`
- Tabella per strategia: profitto lordo mediano, costo gas mediano, profitto
  netto mediano, quota di eventi net-positive.
- Figura: gross vs net profit, con linea di zero netto.
- Figura: costo gas come percentuale del profitto lordo.

### Come entra nel paper

Aggiungere una frase o tabella che specifichi quanta parte dei profitti lordi
sopravvive al gas. Non usare "net of bribes" finche non c'e una fonte dati
dedicata.

## 4. Slippage tolerance da calldata

### Obiettivo

Sostituire, quando possibile, la slippage tolerance comune `gamma=1%` con la
tolleranza codificata nel calldata della transazione utente. Questa analisi serve
soprattutto per capire se le curve e i vincoli sandwich sono calibrati su una
gamma realistica.

### Stato attuale

- `mev_out/slippage.csv` e vuoto, quindi non contiene evidenza utilizzabile.
- `scripts/fetch_slippage_from_tx.py` e gia pronto per batch da CSV/Parquet con
  colonne `eventType` e `transactionHash`.
- Lo script supporta Uniswap v3 SwapRouter v1/v2 e Universal Router.
- Lo script non copre aggregatori come 1inch, 0x, Odos o routing custom.

### Metodo

1. Estrarre gli hash delle sole transazioni victim dai tidy CSV.
2. Collegarli al running-state/raw CSV per ottenere `eventType` e costruire un
   input batch con colonne `eventType`, `transactionHash`.
3. Eseguire `scripts/fetch_slippage_from_tx.py` con un RPC Ethereum che supporti
   stato storico:

   ```bash
   conda run -n main python scripts/fetch_slippage_from_tx.py \
     --csv data/interim/section3_victim_swap_hashes.csv \
     --out mev_out/section3_victim_slippage.csv
   ```

4. Misurare la copertura prima di usare i valori:
   - quota hash decodificati
   - quota quote riuscite
   - errori per router non supportato
   - errori per Quoter/RPC storico
5. Per gli eventi coperti, usare `slippage_bps / 10000` come gamma event-level e
   ricalcolare:
   - `eps_max_classic`
   - `eps_max_jit`
   - sandwich ceiling event-level
   - mixed JIT-sandwich feasibility
6. Confrontare i risultati con la baseline `gamma=1%`.

### Soglie decisionali

- Copertura almeno 60% dei victim tx rilevanti: usare come analisi empirica
  principale o robustezza forte.
- Copertura tra 30% e 60%: usare solo come subsample, con caveat esplicito.
- Copertura sotto 30%: riportare solo la coverage analysis e non trarre claim
  quantitativi sulla slippage della popolazione.

### Output attesi

- `mev_out/section3_victim_slippage.csv`
- `mev_out/section3_slippage_coverage_summary.csv`
- Figura: distribuzione di `slippage_bps` per strategia.
- Figura: confronto tra ceiling con `gamma=1%` e ceiling con gamma event-level.

### Decisione

Tenere il punto 4, ma non come analisi full-population. Droppare ogni claim del
tipo "la slippage reale del campione e X" se la copertura router/RPC e bassa.

## 5. Distribuzione osservata di `alpha`

### Obiettivo

Verificare se la calibrazione `alpha_max=1` usata nelle curve teoriche e
empiricamente ragionevole. Nel paper `alpha` e il multiplo di liquidita aggiunta
rispetto alla liquidita attiva preesistente, mentre nei CSV e disponibile la
quota LP osservata dell'attacker.

### Dati da usare

- `mev_out/jit_cycles_tidy_5.csv`
- `mev_out/sandwich_attacks_tidy_5.csv`
- colonna principale: `attacker_liq_share`

Nota: nel campione gia osservato, `attacker_liq_share` e completo per JIT puro
e presente solo per la parte JIT-sandwich del file sandwich. Il file
`sandwich_attacks_tidy_self_funded_5.csv` non e utile per questa analisi perche
riguarda sandwich classici senza LP share.

### Metodo

1. Filtrare righe con `0 < attacker_liq_share < 1`.
2. Calcolare:
   `alpha = attacker_liq_share / (1 - attacker_liq_share)`.
3. Creare variabili diagnostiche:
   - `log10_alpha`
   - `alpha_gt_1`
   - `alpha_gt_10`
   - `alpha_gt_100`
4. Riportare statistiche per strategia:
   - numero eventi
   - media, mediana, p75, p90, p95, p99
   - quota con `alpha > 1`
   - quota con `alpha > 10`
5. Ricalibrare le curve teoriche usando almeno tre scenari:
   - `alpha_max=1` baseline attuale
   - `alpha_max=p90(alpha)`
   - `alpha_max=p95(alpha)`
6. Se i quantili empirici sono molto superiori a 1, esplicitare che
   `alpha_max=1` e una calibrazione conservativa, non una stima empirica del
   limite di capitale.

### Output attesi

- `mev_out/section3_alpha_distribution.csv`
- Figura: istogramma o KDE di `log10(alpha)` per JIT puro e JIT-sandwich.
- Tabella: quantili di `alpha` per strategia.
- Figura opzionale: curve JIT/mixed sotto diversi `alpha_max`.

### Come entra nel paper

Aggiungere una breve calibrazione empirica di `alpha_max`. Questo rafforza la
lettura delle curve teoriche: se molti eventi hanno `alpha > 1`, le curve con
`alpha_max=1` vanno presentate come benchmark conservativo.

## Ordine di implementazione consigliato

1. Implementare il punto 5. E il piu rapido e chiarisce subito la calibrazione
   di `alpha_max`.
2. Implementare il punto 1. E il contributo empirico piu forte e usa quasi solo
   dati gia pronti.
3. Implementare il punto 3 gas-only. Serve per distinguere profitti economici da
   profitti AMM lordi.
4. Implementare la Fase A del punto 2. Usarla per spiegare gli errori del punto
   1.
5. Implementare il punto 4 su subset. Usarlo solo se la copertura e sufficiente.
6. Implementare la Fase B del punto 2 solo se la diagnostica single-tick indica
   che il replay completo cambia materialmente l'interpretazione.

## Criteri di accettazione

- Ogni analisi deve produrre un CSV intermedio in `mev_out/` con una riga per
  evento e colonne diagnostiche esplicite.
- Ogni figura deve avere una versione leggibile per il paper in
  `paper/figures_st_app/` solo dopo validazione dei risultati.
- Le analisi RPC-dependent devono salvare anche un riepilogo degli errori, non
  solo le righe riuscite.
- Le conclusioni del paper devono distinguere chiaramente tra:
  - profitto lordo AMM
  - profitto netto dopo gas
  - profitto netto dopo bribe, che non va dichiarato nella v1
  - ceiling teorici ottimizzati
  - predizioni event-level con parametri osservati

## Linee declassate o droppate

- Droppata dalla v1: stima completa "after bribe". I dati necessari non sono
  disponibili nel repository e una stima parziale sarebbe fuorviante.
- Declassata: slippage full-population. Si fa solo se il decoding copre una
  quota sufficiente dei victim tx; altrimenti resta una coverage analysis.
- Declassata: replay tick-aware completo su tutto il campione. Prima serve la
  diagnostica tick-crossing; il replay completo si giustifica solo se spiega una
  parte sostanziale dei residui.
