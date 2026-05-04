# Revisione matematica della sezione 3

Riferimento: sezione 3, formule (4)-(60), e Figura 9 a p. 22 del paper caricato.

## Valutazione generale

La matematica di base della sezione 3 è **in larga parte corretta** se si accettano le ipotesi dichiarate:

1. Uniswap v3 trattato come AMM constant-product dentro un singolo tick.
2. Nessun attraversamento di tick durante front-run, victim swap, burn e back-run.
3. Fee-on-input con `r = 1 - f`.
4. Profitti valutati in token `X` usando il prezzo iniziale `P0 = y0 / x0`.
5. Gas, bribe, costi di hedging, flash-loan fees e impatto su venue esterne posti a zero.
6. Searcher ottimale, almeno per le curve teoriche ottimizzate.

Detto questo, ci sono alcune criticità matematiche e interpretative importanti. La più rilevante per la Figura 9 è che le curve teoriche non sono predizioni puntuali dei profitti empirici: sono **upper bounds gas-free e single-tick**, spesso ottimizzati su parametri che negli eventi reali non sono quelli osservati.

---

## 1. JIT liquidity: formule sostanzialmente corrette

La parte JIT è coerente. Se il searcher aggiunge una frazione `alpha` della liquidità/reserve virtuali correnti, lo stato passa da

```tex
(x_0,y_0) \mapsto ((1+\alpha)x_0,(1+\alpha)y_0).
```

Dopo un victim swap `X -> Y` di size `S = sigma x0`, con input effettivo `rS`, l’output è

```tex
\Delta y_v =
\frac{y_0(1+\alpha)r\sigma}{1+\alpha+r\sigma},
```

e le riserve virtuali post-swap sono

```tex
x_2=x_0(1+\alpha+r\sigma),
\qquad
y_2=\frac{y_0(1+\alpha)^2}{1+\alpha+r\sigma}.
```

Il burn della quota `alpha/(1+alpha)` dà

```tex
\Delta x_{\text{burn}}-\alpha x_0 =
\frac{\alpha}{1+\alpha}x_0r\sigma,
```

```tex
\Delta y_{\text{burn}}-\alpha y_0 =
-\frac{\alpha y_0 r\sigma}{1+\alpha+r\sigma}.
```

Aggiungendo la fee JIT

```tex
\frac{\alpha}{1+\alpha}f\sigma x_0,
```

e valutando il cambiamento in `Y` al prezzo iniziale `P0 = y0/x0`, si ottiene

```tex
\Pi_{\rm JIT}
=
x_0
\left[
\frac{\alpha}{1+\alpha}\sigma
-
\frac{\alpha r\sigma}{1+\alpha+r\sigma}
\right],
```

cioè

```tex
\pi_{\rm JIT}(\alpha,\sigma)
=
\frac{\alpha\sigma\left((1+\alpha)f+r\sigma\right)}
{(1+\alpha)(1+\alpha+r\sigma)}.
```

Questa formula è corretta.

### Criticità

Il paper dice correttamente che il limite `alpha -> infinity` restituisce

```tex
\lim_{\alpha\to\infty}\pi_{\rm JIT}=\sigma f.
```

Però attenzione: `pi_JIT` **non è sempre monotona in `alpha`** se `sigma` è abbastanza grande. Infatti, ponendo `a = 1 + alpha`, la derivata ha segno governato da

```tex
a^2(f-r^2\sigma)+2ar\sigma+(r\sigma)^2.
```

Quindi:

```tex
\sigma \le \frac{f}{r^2}
\quad\Rightarrow\quad
\pi_{\rm JIT} \text{ cresce con } \alpha,
```

ma per

```tex
\sigma>\frac{f}{r^2}
```

può esistere un massimo interno. Questo è importante perché l’affermazione qualitativa “l’ottimizzatore spinge sempre `alpha -> alpha_max`” non è una proprietà matematica generale della formula JIT. Può essere vera per il dominio numerico scelto, per `alpha_max = 1`, ma non va presentata come risultato generale.

---

## 2. Back-running arbitrage: derivazione corretta

Dopo il victim swap `X -> Y`,

```tex
x_1=x_0(1+r\sigma),
\qquad
y_1=\frac{y_0}{1+r\sigma}.
```

Il prezzo relativo diventa

```tex
\frac{P_1}{P_0}
=
\frac{1}{(1+r\sigma)^2}.
```

Questa formula è corretta.

Il back-run `Y -> X` con input `Delta y_br` produce

```tex
\Delta x_{\rm br}
=
\frac{x_1 r\Delta y_{\rm br}}{y_1+r\Delta y_{\rm br}}.
```

Valutando `Delta y_br` al prezzo esterno `P0`, il profitto è

```tex
\Pi_{\rm br}
=
\Delta x_{\rm br}
-
\frac{\Delta y_{\rm br}}{P_0}.
```

Ottimizzando si ottiene

```tex
\Delta y^*_{\rm br}
=
\frac{y_0}{r}
\left[
\sqrt r-\frac{1}{1+r\sigma}
\right]_+,
```

e la soglia positiva è

```tex
\sigma>
\frac{1/\sqrt r-1}{r}
\simeq \frac f2.
```

Anche il profitto massimo

```tex
\Pi^*_{\rm br}
=
x_0
\frac{
\left[\sqrt r(1+r\sigma)-1\right]^2_+
}
{r(1+r\sigma)}
```

è corretto.

### Criticità

Questa è una formula di **arbitraggio ideale**. Assume che il prezzo esterno resti `P0`, che il searcher possa comprare `Y` fuori dalla pool senza fee, senza slippage e senza inventory risk. È quindi un ceiling, non una previsione empirica.

---

## 3. Classical sandwich: formule principali corrette

Il front-run `X -> Y` di size `s = epsilon x0` dà

```tex
\Delta y_{\rm fr}
=
\frac{y_0 r\epsilon}{1+r\epsilon}.
```

Dopo front-run e victim swap, l’output del victim è

```tex
\Delta y_v
=
\frac{y_0}{1+r\epsilon}
\frac{r\sigma}{1+r\epsilon+r\sigma}.
```

La condizione di slippage

```tex
\Delta y_v\ge (1-\gamma)\Delta y_{\rm base},
\qquad
\Delta y_{\rm base}
=
\frac{y_0r\sigma}{1+r\sigma},
```

porta a

```tex
1+r\epsilon
\le
\frac{
-r\sigma+
\sqrt{r^2\sigma^2+4(1+r\sigma)/(1-\gamma)}
}{2},
```

quindi

```tex
\epsilon_{\max}
=
\frac1r
\left[
\frac{
-r\sigma+
\sqrt{r^2\sigma^2+4(1+r\sigma)/(1-\gamma)}
}{2}
-1
\right].
```

Questa formula è corretta.

Il back-run self-funded usa come input esattamente `Delta y_fr`. L’output

```tex
\Delta x_{\rm br}
=
x_0
\frac{
r^2\epsilon(1+r\epsilon+r\sigma)^2
}
{
(1+r\epsilon)+r^2\epsilon(1+r\epsilon+r\sigma)
}
```

è corretto. Quindi

```tex
\pi_{\rm sand}(\epsilon,\sigma)
=
\frac{
r^2\epsilon(1+r\epsilon+r\sigma)^2
}
{
(1+r\epsilon)+r^2\epsilon(1+r\epsilon+r\sigma)
}
-\epsilon
```

è corretta.

Anche la soglia

```tex
\sigma_{\min}(\epsilon;r)
=
\frac1r
\left[
\frac{
\epsilon+\sqrt{\epsilon^2+4(1+r\epsilon)/r^2}
}{2}
-1-r\epsilon
\right]
```

è corretta, e il limite

```tex
\lim_{\epsilon\to0^+}\sigma_{\min}(\epsilon;r)
=
\frac{1-r}{r^2}
=
\frac f{r^2}
\simeq f
```

è corretto.

### Criticità seria: il confronto JIT vs sandwich è scritto al contrario

Il paper definisce

```tex
F_{\rm JIT,sand}(\sigma)
=
\pi^*_{\rm JIT}(\sigma;\alpha_{\max})
-\phi'
-\pi^*_{\rm sand}(\sigma).
```

Poi dice che, nel caso single-crossing,

```tex
\sigma^*_{\rm sand}
:=
\inf\{\sigma\ge0:F_{\rm JIT,sand}(\sigma)\ge0\},
```

e conclude che JIT vince per

```tex
\sigma\ge\sigma^*_{\rm sand}.
```

Questo non è generalmente corretto.

Con gas nullo, per `sigma` piccolo il sandwich è nullo o quasi nullo, mentre JIT è positivo, quindi tipicamente

```tex
F_{\rm JIT,sand}(\sigma)>0
```

già vicino a zero. Per `sigma` più grande, il sandwich può crescere più rapidamente e superare JIT. In quel caso il crossing rilevante sarebbe del tipo

```tex
F_{\rm JIT,sand}(\sigma)=0
```

con JIT dominante **prima** della soglia e sandwich dominante **dopo**, cioè

```tex
{\rm JIT}\ge{\rm sandwich}
\quad\text{per}\quad
\sigma\le \sigma^*
```

non per `sigma >= sigma*`.

Questa parte va riscritta. La definizione robusta è semplicemente:

```tex
D_{\rm JIT\ge sand}
=
\{\sigma\ge0:F_{\rm JIT,sand}(\sigma)\ge0\}.
```

Se poi numericamente il set è un intervallo iniziale `[0, sigma*]`, allora bisogna dire che JIT vince sotto la soglia. Se invece, per effetto dei gas, `F(0)<0` e poi diventa positivo, il verso può cambiare. Ma non si può fissare il verso senza verificare il profilo di `F`.

---

## 4. Mixed JIT+sandwich: algebra principale corretta, ma interpretazione troppo forte

La sequenza mixed è:

```tex
\text{front-run}
\to
\text{JIT mint}
\to
\text{victim swap}
\to
\text{JIT burn}
\to
\text{back-run}.
```

Dopo il front-run,

```tex
x_1=x_0(1+r\epsilon),
\qquad
y_1=\frac{y_0}{1+r\epsilon}.
```

Dopo il JIT mint proporzionale,

```tex
x_2=x_0(1+r\epsilon)(1+\alpha),
\qquad
y_2=\frac{y_0(1+\alpha)}{1+r\epsilon}.
```

Il victim output

```tex
\Delta y_v
=
\frac{y_0}{1+r\epsilon}
\frac{(1+\alpha)r\sigma}
{(1+r\epsilon)(1+\alpha)+r\sigma}
```

è corretto.

La nuova slippage bound

```tex
\epsilon_{\max}(\sigma,\gamma,r,\alpha)
=
\frac1r
\left[
\frac{
-r\sigma+
\sqrt{
(r\sigma)^2+
4(1+\alpha)^2(1+r\sigma)/(1-\gamma)
}
}
{2(1+\alpha)}
-1
\right]
```

è corretta. Si riduce alla formula classica per `alpha = 0`.

Dopo il burn, il base-pool state è

```tex
x_4
=
x_0
\left[
1+r\epsilon+\frac{r\sigma}{1+\alpha}
\right],
```

```tex
y_4
=
\frac{y_0(1+\alpha)}
{(1+r\epsilon)(1+\alpha)+r\sigma}.
```

Anche questo è corretto.

Il residual self-funded è

```tex
\Delta y_{\rm br}^{\rm self}
=
\Delta y_{\rm fr}
-
\frac{\alpha}{1+\alpha}\Delta y_v,
```

cioè

```tex
\theta_{\rm self}
=
\frac{r}{1+r\epsilon}
\left[
\epsilon
-
\frac{\alpha\sigma}
{(1+r\epsilon)(1+\alpha)+r\sigma}
\right].
```

Questa formula è corretta.

Infine, dato

```tex
D=(1+r\epsilon)(1+\alpha)+r\sigma,
```

l’output del back-run è

```tex
\frac{\Delta x_{\rm br}}{x_0}
=
\frac{
D^2r\theta_{\rm self}
}
{
(1+\alpha)\left[(1+\alpha)+Dr\theta_{\rm self}\right]
},
```

e quindi

```tex
\pi_{\rm sand+jit}
=
\frac{
D^2r\theta_{\rm self}
}
{
(1+\alpha)\left[(1+\alpha)+Dr\theta_{\rm self}\right]
}
-\epsilon
+
\frac{\alpha\sigma}{1+\alpha}.
```

Questa formula è coerente con la convenzione self-funded.

### Criticità

Il mixed model è matematicamente coerente, ma non è il problema più generale. Esclude:

1. back-run non self-funded;
2. hedging esterno;
3. inventory left-over;
4. JIT range che diventa inattivo dopo attraversamento tick;
5. posizioni JIT non perfettamente proporzionali alle reserve virtuali correnti;
6. capital constraint espresso in token effettivi invece che solo in `alpha`.

Quindi anche qui la curva teorica è un ceiling sotto ipotesi molto restrittive.

---

## 5. Problema notazionale

La sezione usa `S` sia per la square-root price, cioè

```tex
S=\sqrt p,
```

sia per la size del victim swap,

```tex
S=\sigma x_0.
```

Questo è matematicamente pericoloso. In una revisione formale chiederei di cambiare notazione, ad esempio:

```tex
q=\sigma x_0
```

per la size del victim swap, e lasciare `S = sqrt(P)` solo per Uniswap v3.

---

## 6. Perché Figura 9 non mostra una sovrapposizione sensata

La ragione principale è che la Figura 9 confronta oggetti diversi.

Le curve teoriche sono:

```tex
\text{profitto teorico}
=
\text{upper bound single-tick, gas-free, ottimizzato}.
```

I punti empirici sono:

```tex
\text{profitto realizzato}
=
\text{strategia effettiva, parametri effettivi, tick effettivi, execution non ideale}.
```

Quindi non c’è motivo di aspettarsi sovrapposizione puntuale. Al massimo ci si aspetta che molti punti stiano **sotto** le curve, e neanche questo è garantito se normalizzazione, token units o classificazione empirica non coincidono con il modello.

Le cause più importanti sono queste.

### 6.1 Le curve sono upper bounds, non fitted predictions

Nel paper stesso si dice che le curve sono gas-free ceilings. Quindi, per costruzione, rappresentano il massimo profitto teorico ottenibile da un searcher ottimale.

Un evento empirico invece usa:

```tex
\epsilon_{\rm obs},
\quad
\alpha_{\rm obs},
\quad
\gamma_{\rm obs},
\quad
L_{\rm path},
\quad
\text{ticks attraversati},
\quad
\text{gas/bribe},
\quad
\text{routing effettivo}.
```

La curva teorica usa invece spesso:

```tex
\epsilon^*(\sigma),
\quad
\alpha^*(\sigma),
\quad
\gamma=1\%,
\quad
\alpha_{\max}=1,
\quad
\text{single tick}.
```

Quindi la sovrapposizione non è il test corretto.

Il test corretto sarebbe evento-per-evento:

```tex
\pi_{\rm theory}^{(i)}
=
\pi\left(
\sigma_i,
\epsilon_i,
\alpha_i,
\gamma_i,
L_i,
\text{tick path}_i
\right),
```

non una curva media in funzione solo di `|sigma|`.

---

### 6.2 La teoria dipende da più variabili, ma il grafico usa solo `|sigma|`

Per sandwich e mixed, il profitto non è funzione solo di `sigma`. È funzione di almeno:

```tex
\pi_{\rm sand}
=
\pi_{\rm sand}(\epsilon,\sigma,r),
```

e nel mixed:

```tex
\pi_{\rm sand+jit}
=
\pi_{\rm sand+jit}(\epsilon,\alpha,\sigma,r).
```

In più, la feasible region dipende da

```tex
\gamma.
```

La Figura 9 proietta tutto su un asse solo, `|sigma|`. Questa proiezione distrugge informazione. Due eventi con stesso `sigma` possono avere profitti molto diversi se hanno front-run size diverse, JIT size diverse, slippage diverse o attraversamenti tick diversi.

Quindi la dispersione verticale non è un’anomalia: è attesa.

---

### 6.3 Il valore `gamma = 1%` probabilmente non coincide con gli eventi reali

La slippage tolerance entra direttamente in

```tex
\epsilon_{\max}.
```

Se nel grafico si usa `gamma = 1%`, ma le transazioni empiriche hanno slippage effettive più basse, allora la curva teorica permette front-run più grandi di quelli realmente fattibili. Questo gonfia il profitto teorico sandwich/mixed.

In particolare, se la slippage effettiva è inferiore a `1%`, allora:

```tex
\epsilon_{\max}^{\rm real}
<
\epsilon_{\max}^{\rm plotted},
```

e quindi

```tex
\pi_{\rm sand}^{\rm real}
<
\pi_{\rm sand}^{\rm plotted}.
```

Questo spiega perché il profitto empirico può partire più tardi o stare sotto la curva.

---

### 6.4 `alpha_max = 1` non rappresenta gli eventi JIT reali

La curva JIT/mixed usa `alpha_max = 1`, cioè il searcher può aggiungere liquidità pari alla liquidità attiva preesistente.

Ma empiricamente ogni evento ha un proprio

```tex
\alpha_i
=
\frac{\Delta L_i}{L_i}.
```

Se molti JIT reali hanno `alpha_i < 1`, allora il profitto empirico sarà inferiore alla curva teorica. Se invece alcuni hanno `alpha_i > 1`, alcuni punti potrebbero stare sopra la curva `alpha_max = 1`, anche se non violano la teoria.

Quindi la curva con `alpha_max = 1` non è un benchmark universale.

---

### 6.5 La single-tick approximation è troppo forte per il pool USDC-WETH 0.05%

Il pool USDC-WETH 0.05% ha tick spacing stretto e liquidità non uniforme. Molti swap non restano dentro un solo tick.

La teoria usa reserve virtuali costanti:

```tex
\tilde x=\frac{L}{S},
\qquad
\tilde y=LS,
```

con `L` fisso durante ogni leg.

Ma nella realtà, se il prezzo attraversa tick boundaries,

```tex
L \to L\pm \Delta L_{\rm tick}.
```

Questo cambia:

1. price impact;
2. output del victim;
3. fee share del JIT;
4. quantità ritirate al burn;
5. back-run optimal size;
6. profitto totale.

Per questo motivo la curva single-tick può essere molto diversa dal replay tick-aware.

Questa è probabilmente una delle cause principali della mancata sovrapposizione.

---

### 6.6 La normalizzazione con `x0` deve usare la reserve virtuale corretta

Nel modello

```tex
\sigma=\frac{S}{x_0},
```

dove `x0` è la reserve virtuale del token di input `X` nel tick corrente.

Nel dato reale, però, bisogna stare molto attenti. Per una direzione USDC -> WETH, `X` è USDC. Per WETH -> USDC, `X` è WETH. Quindi `x0` cambia definizione a seconda della direzione.

Se invece si usa una normalizzazione basata su:

1. TVL totale;
2. reserve ERC20 reali del contratto;
3. liquidità aggregata;
4. reserve sbagliata rispetto alla direzione;
5. prezzo medio invece del prezzo marginale pre-swap;

allora `sigma` non è la `sigma` della teoria.

Questo da solo può distruggere la sovrapposizione.

---

### 6.7 I profitti empirici devono essere valutati nello stesso numeraire della teoria

La teoria valuta tutto in token `X`, usando

```tex
P_0=\frac{y_0}{x_0}.
```

Quindi un cambiamento in `Y` viene convertito in `X` tramite

```tex
\Delta Y/P_0.
```

Se il profitto empirico è invece misurato in USD, USDC, ETH, token output, prezzo finale, prezzo medio, o prezzo CEX, non è lo stesso oggetto.

Per confrontare correttamente, ogni evento dovrebbe essere ricostruito come:

```tex
\pi_i^{\rm emp}
=
\frac{
\Pi_i^{\rm emp}\text{ in token input }X_i
}
{x_{0,i}}.
```

Con `P0_i` preso immediatamente prima del bundle.

---

### 6.8 Gli eventi di arbitraggio sono probabilmente rumorosi

Nel testo si dice che il back-run arbitrage è raccolto con una euristica: swap che riporta il prezzo vicino al target `rP0`, con tolleranza dell’1%.

Ma nel pool 0.05%, `1%` è enorme rispetto alla fee tier:

```tex
1\% = 20 \times 0.05\%.
```

Questa euristica può includere molti swap che non sono veri arbitrage ottimali. Per questo è normale vedere:

1. back-run quasi a profitto zero;
2. back-run sotto soglia teorica;
3. punti che non seguono la curva;
4. profitti negativi o incoerenti.

La curva teorica dell’arbitraggio assume il trade ottimo:

```tex
\Delta y_{\rm br}^*
=
\frac{y_0}{r}
\left[
\sqrt r-\frac{1}{1+r\sigma}
\right]_+.
```

Un back-run empirico qualsiasi non deve stare su quella curva.

---

### 6.9 Profitti negativi nei sandwich: segnale di classificazione o misurazione

Nel modello ottimizzato,

```tex
\pi^*_{\rm sand}(\sigma)\ge0
```

perché `epsilon = 0` è sempre ammissibile.

Quindi se il campione contiene molti sandwich con profitto negativo, almeno una di queste cose sta accadendo:

1. non sono sandwich ottimali;
2. non sono veri sandwich;
3. manca qualche leg nella ricostruzione del bundle;
4. ci sono più victim swap dentro lo stesso bundle;
5. il profitto è calcolato nel numeraire sbagliato;
6. il back-run non è self-funded come nel modello;
7. gas/bribe/coinbase transfer sono inclusi o esclusi in modo incoerente;
8. il bundle attraversa tick e il modello single-tick non vale.

Nel paper si dice che quasi tutti i negativi hanno `sigma < sigma_min`. Questo è coerente con la teoria: sotto soglia il sandwich self-funded non dovrebbe essere profittevole.

---

## 7. Cosa cambierei da reviewer

La sezione 3 può restare, ma la Figura 9 va reinterpretata o rifatta.

### Correzioni matematiche minime

1. Cambiare notazione: non usare `S` sia per `sqrt(P)` sia per swap size.
2. Correggere la discussione del crossing JIT-vs-sandwich: il verso `sigma >= sigma*` non è generale e probabilmente è sbagliato nel caso gas-free.
3. Specificare che `pi*_br`, `pi*_sand`, `pi*_mixed` sono **ceilings**, non profitti previsti.
4. Non affermare in modo generale che `alpha* -> alpha_max`; è un risultato numerico locale, non una proprietà universale.
5. Separare chiaramente:

```tex
\text{profitto ottimizzato teorico}
```

da

```tex
\text{profitto realizzato con parametri osservati}.
```

### Correzioni empiriche per Figura 9

Per ottenere un confronto sensato, bisogna produrre almeno tre grafici diversi.

Primo grafico: **realized vs event-specific theory**. Per ogni evento `i`, calcolare

```tex
\pi_i^{\rm theory}
=
\pi(\sigma_i,\epsilon_i,\alpha_i,\gamma_i)
```

usando i parametri osservati, non quelli ottimali. Poi plottare:

```tex
\pi_i^{\rm emp}
\quad\text{vs}\quad
\pi_i^{\rm theory}.
```

Quello è il vero grafico “empirical vs theoretical”.

Secondo grafico: **empirical points vs theoretical ceilings**. Qui la Figura 9 può rimanere, ma la caption deve dire esplicitamente che le curve sono upper bounds e che non ci si aspetta sovrapposizione.

Terzo grafico: **tick-aware replay**. Per ogni evento, simulare la sequenza reale attraversando i tick Uniswap v3, con `L` aggiornato a ogni boundary. Solo così si può testare se lo scarto deriva dalla single-tick approximation.

---

## Verdetto da reviewer

La maggior parte delle formule della sezione 3 è algebricamente corretta. Il problema non è tanto la derivazione constant-product, ma l’interpretazione empirica.

Il grafico dei profitti empirici vs teorici non mostra una sovrapposizione sensata perché confronta:

```tex
\text{eventi reali, non ottimali, tick-aware, parameter-specific}
```

contro

```tex
\text{curve ottimizzate, gas-free, single-tick, con } \gamma=1\%,\ \alpha_{\max}=1.
```

Quindi la mancata sovrapposizione non falsifica necessariamente la teoria. Mostra piuttosto che la Figura 9, così com’è, non è un test strutturale del modello. Per renderla convincente, serve un confronto evento-per-evento usando `epsilon_i`, `alpha_i`, `gamma_i`, reserve virtuali corrette e replay tick-aware.
