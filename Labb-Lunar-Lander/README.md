# Lunar Lander med Double DQN

![Agenten landar mellan flaggorna](landing.gif)

Jag har tränat en agent att landa i spelet *Lunar Lander* (`LunarLander-v3`, Gymnasium) med en **Double DQN** i PyTorch.

> **Sammanfattning**
> - **Resultat:** 241,9 poäng i snitt (± 34,8) på 100 nya landningar. 94 % gav över 200 poäng, gränsen för en lyckad landning.
> - **Modell:** `lunar_lander_final.pt`, lämnas in på itslearning.
> - **Extra:** jag testade hur målnätverkets uppdateringstakt (τ) påverkar träningen. Högre τ gav ungefär dubbelt så snabb träning, men ingen tydligt bättre modell.

## 1. Så fungerar det

Agenten ser 8 tal (position, hastighet, vinkel, vinkelhastighet, benens markkontakt) och väljer en av 4 handlingar (ingen motor, vänster, huvud, höger). Ett litet nätverk lär sig hur bra varje handling är. Fem delar får det att fungera:

| Del | Vad den gör |
|---|---|
| Replay buffer | Slumpar fram gamla erfarenheter, så träningen inte bara ser likadana steg i följd |
| Target-nätverk | En långsamt följande kopia räknar ut målet, så nätverket inte jagar sin egen svans |
| Double DQN | Ett nätverk väljer handling, det andra värderar den, vilket minskar överskattning |
| Utforskning (ε) | Från 1,0 (bara slump) ned till 0,01 |
| Terminerad ≠ avklippt | Bara krasch eller landning avslutar uträkningen, inte tidsgränsen |

Inställningar: Adam (5e-4), diskontering 0,99, batch 64, buffert 100 000, τ = 0,001, högst 1500 episoder. Nätverk: 8 → 128 → 128 → 4.

## 2. Träning

Träningen räknades som lyckad när snittet över de senaste 100 episoderna nådde **250**, klart över 200. Det skedde i episod 1447.

![Träningskurva](training_curve.png)

Kurvan har tre faser: **långsam start** (utforskning, till ungefär episod 300), **snabbt hopp** (300–500) och **platå** som till sist når målet.

## 3. Val av modell

Modellen från episod 1447 var **inte** den bästa. Träningen stoppade bara för att snittet råkade passera 250. Därför jämförde jag sparade checkpoints på 100 episoder var:

| Checkpoint | Medel | Std | Över 200 |
|---|---|---|---|
| ep 1000 | 224,0 | 60,8 | 76 % |
| ep 1100 | 184,8 | 83,1 | 51 % |
| **ep 1200** | **243,6** | **41,0** | **92 %** |
| ep 1300 | 216,6 | 77,9 | 72 % |
| ep 1400 | 241,4 | 61,4 | 84 % |
| ep 1447 | 203,4 | 87,9 | 69 % |

**Ep 1200 blev min inlämning.** Eftersom jag valde den på just de episoderna mätte jag om den på 100 nya (`--seed 50000`) och fick **241,9 ± 34,8**. Det är nästan samma siffra, så valet verkar inte ha varit tur.

## 4. Experiment: uppdateringstakten τ

**Fråga:** spelar det roll hur snabbt target-nätverket följer med?
**Upplägg:** τ = 0,001 (huvudkörningen) mot τ = 0,016, tre seeds vardera. Måttet är antalet episoder tills snittet når 250.

| Seed | τ = 0,001 | τ = 0,016 |
|---|---|---|
| 0 | 1447 | 539 |
| 1 | 894 | 620 |
| 2 | 910 | 594 |
| **Medel** | **1084** | **584** |

![Jämförelse av tau](tau_comparison.png)

**Svar:** högre τ ger **snabbare inlärning**. Kurvorna följer varandra till ungefär episod 450. Sedan går τ = 0,016 vidare mot målet, medan τ = 0,001 ligger kvar på en platå runt 210–240 i flera hundra episoder. (Kurvorna slutar när träningen stoppas, så längden visar tid till målet och inte kvalitet.)

**Men inte en bättre modell.** En modell från τ = 0,016 (seed 1, ep 600) fick 245,2 ± 42,0 och 88 % över 200 på `--seed 50000`, mot 241,9 ± 34,8 och 94 % för den inlämnade. Skillnaden går inte att skilja från slump, så jag behöll den första modellen.

## 5. Begränsningar

- Huvudmodellen kommer från en enda körning, så jag vet inte hur mycket kvaliteten varierar.
- Tre seeds räcker inte för att visa statistisk signifikans. τ-resultatet är konsekvent men inte bevisat.
- `--seed` styr bara miljöns startlägen, inte nätverkets startvikter, så körningar med samma seed blir inte identiska.
- Jag har inte jämfört mot vanlig DQN eller PPO.

## 6. Reflektion

Det som förvånade mig mest var att modellen träningen stoppade på inte var den bästa. Först när jag utvärderade flera checkpoints på nya episoder såg jag vilken som faktiskt var jämnast, och jag lärde mig skilja på prestanda under träning (med slumpmässig utforskning) och när agenten spelar girigt.

Svårast var att förstå varför man behöver ett target-nätverk. Det blev tydligare när jag själv körde τ-experimentet: att ändra hur snabbt det följer med gjorde träningen ungefär dubbelt så snabb.

## 7. Köra själv

Modellfilen `lunar_lander_final.pt` lämnas in på itslearning och ligger inte i repot. Lägg den i mappen `models/` för att köra utvärderingskommandona nedan.

```bash
pip install "gymnasium[box2d]" torch numpy matplotlib

# träna
python lunar_lander_dqn.py train --episodes 1500

# utvärdera på 100 nya episoder
python lunar_lander_dqn.py eval --model models/lunar_lander_final.pt --episodes 100 --seed 50000

# se agenten spela
python lunar_lander_dqn.py eval --model models/lunar_lander_final.pt --episodes 5 --render
```

För τ-experimentet: lägg till `--tau 0.016 --seed 1 --out models_tau016` på träningskommandot. Jag använde Python 3.11, gymnasium 1.4.0 och PyTorch 2.15.0.

| Fil | Innehåll |
|---|---|
| `lunar_lander_dqn.py` | algoritm, träning och utvärdering |
| `test_env.py` | testar att miljön fungerar |
| `plot_training.py`, `plot_tau.py` | ritar de två diagrammen |
| `make_gif.py` | spelar in landningen |
| `train_rewards.npy` | belöning per episod, i modellmapparna |

## 8. Referenser och AI

**Bibliotek:** Gymnasium (MIT), PyTorch (BSD-liknande), NumPy, matplotlib, Pillow.
**Metoder:** Mnih m.fl. (Nature, 2015; DQN), van Hasselt m.fl. (AAAI, 2016; Double DQN), Lillicrap m.fl. (2016; mjuk uppdatering av target-nätverket).

**AI:** koden och texten i den här README:n har delvis tagits fram med hjälp av **Claude**. Jag har själv skrivit och anpassat delar av koden, kört träningen, utvärderat och jämfört checkpoints, valt modell och tagit fram plottar och GIF. Alla siffror kommer från mina egna körningar.