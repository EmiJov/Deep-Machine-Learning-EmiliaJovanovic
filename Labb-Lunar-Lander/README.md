# Lunar Lander med Double DQN

Labb i Deep Learning: en agent som lär sig landa i spelet *Lunar Lander* (Gymnasium, `LunarLander-v3`) med förstärkningsinlärning. Jag har implementerat och tränat en **Double DQN** i PyTorch.

![Agenten landar](landing.gif)

## Vad du tittar på

| Fil | Innehåll |
|---|---|
| `lunar_lander_dqn.py` | Hela algoritmen: nätverk, replay buffer, träning och utvärdering |
| `training_curve.png` | Träningskurvan (belöning per episod och glidande medel) |
| `landing.gif` | Den tränade agenten som landar |
| `models/train_rewards.npy` | Belöning för varje träningsepisod (underlag för kurvan) |
| `plot_training.py` | Ritar träningskurvan |
| `make_gif.py` | Spelar in en landning som GIF |
| `test_env.py` | Liten test som kontrollerar att miljön fungerar med en slumpmässig agent |

Den tränade modellen är **`lunar_lander_final.pt`** och lämnas in på itslearning. Den ligger inte i repot.

## Resultat

Slutlig utvärdering av den inlämnade modellen, 100 episoder på seeds som inte användes för att välja modell (`--seed 50000`), helt girig policy:

| Medel | Std | Min | Max | Episoder över 200 |
|---|---|---|---|---|
| **241.9** | 34.8 | 87.2 | 301.6 | **94 %** |

Miljön räknas som löst vid ett medel på 200 över 100 episoder. Modellen ligger alltså klart över det.

![Träningskurva](training_curve.png)

## Hur algoritmen fungerar

Spelet har ett tillstånd med 8 tal (position, hastighet, vinkel, vinkelhastighet och om vardera ben har markkontakt) och 4 handlingar (gör inget, vänster motor, huvudmotor, höger motor). Nätverket lär sig en Q-funktion, alltså hur bra varje handling är i ett givet tillstånd.

- **Nätverk:** en MLP med 8 ingångar, två dolda lager med 128 neuroner (ReLU) och 4 utgångar, ett Q-värde per handling.
- **Bellman-mål:** nätverket tränas mot `r + γ · Q_mål(s', a*)` där `a*` är bästa handling i nästa tillstånd.
- **Double DQN:** det vanliga nätverket *väljer* handling `a*` och target-nätverket *värderar* den. Det minskar den överskattning av Q-värden som vanlig DQN lider av, eftersom samma nätverk annars både väljer och värderar.
- **Replay buffer:** övergångar `(s, a, r, s', slut)` sparas och slumpmässiga minibatchar används för träning. Det bryter korrelationen mellan på varandra följande steg.
- **Target-nätverk med mjuk uppdatering:** en långsamt följande kopia av nätverket (`τ = 0.001`) gör målet stabilare än om det flyttade sig vid varje steg.
- **Epsilon-greedy:** agenten utforskar med slumpmässiga handlingar i början (ε = 1.0) och utnyttjar det den lärt sig mer och mer (ε sjunker till 0.01).
- **Terminated vs truncated:** bara `terminated` (krasch eller landning) räknas som ett riktigt sluttillstånd. Vid tidsgräns (`truncated`) fortsätter uppdateringen att bootstrappa, eftersom tillståndet inte är slut på riktigt.
- **Stabilitet:** Huber-förlust (`smooth_l1_loss`) och gradientklippning (norm 10).

### Hyperparametrar

| Parameter | Värde |
|---|---|
| Optimerare | Adam, inlärningshastighet 5e-4 |
| Diskontering γ | 0.99 |
| Batchstorlek | 64 |
| Replay buffer | 100 000 |
| Träningssteg | var 4:e miljösteg |
| Target-uppdatering τ | 0.001 (mjuk) |
| ε | 1.0 → 0.01, multiplicerad med 0.995 efter varje episod |
| Max antal episoder | 1500 |

## Träning och framgångskriterium

Framgång definierade jag som att **snittet över de senaste 100 träningsepisoderna är minst 250**, för att ha marginal över miljöns gräns på 200. Träningen sparar en checkpoint var 100:e episod och stoppas automatiskt när kriteriet nås. Det skedde i **episod 1447** (snitt 250.1).

Kurvan har tre tydliga faser: en långsam start medan agenten mest utforskar (episod 0–300), en snabb förbättring när den lär sig landa (cirka 300–500) och därefter en platå där det glidande medelvärdet huvudsakligen ligger över 200 och så småningom når målet 250. De enskilda episodbelöningarna varierar fortfarande mycket, vilket visar att agenten inte lyckas varje gång trots ett högt genomsnitt.

## Val av modell

Modellen som träningen stoppade på (`solved.pt`, episod 1447) visade sig inte vara den bästa. Att träningen stoppades just där berodde på att snittet då råkade passera 250. Jag utvärderade därför flera sparade checkpoints på 100 episoder var (`--seed 10000`):

| Checkpoint | Medel | Std | Min | Över 200 |
|---|---|---|---|---|
| ep 1000 | 224.0 | 60.8 | 24.9 | 76 % |
| ep 1100 | 184.8 | 83.1 | -12.1 | 51 % |
| **ep 1200** | **243.6** | **41.0** | **94.5** | **92 %** |
| ep 1300 | 216.6 | 77.9 | -241.0 | 72 % |
| ep 1400 | 241.4 | 61.4 | 8.4 | 84 % |
| `solved.pt` (ep 1447) | 203.4 | 87.9 | -38.2 | 69 % |

Checkpointen från episod 1200 hade högst medel, lägst spridning och bäst värsta fall, och valdes därför som slutmodell (lunar_lander_final.pt). Eftersom jag valde den på just de episoderna mätte jag om den på nya seeds (`--seed 50000`), vilket gav resultatet ovan (241.9 ± 34.8). Det ligger nästan exakt på urvalssiffran, så valet verkar inte bara vara tur.

## Köra själv

```bash
pip install "gymnasium[box2d]" torch numpy matplotlib

# träna
python lunar_lander_dqn.py train --episodes 1500

# utvärdera (100 episoder, nya seeds)
python lunar_lander_dqn.py eval --model models/lunar_lander_final.pt --episodes 100 --seed 50000

# titta på agenten
python lunar_lander_dqn.py eval --model models/lunar_lander_final.pt --episodes 5 --render
```

Miljö: Python 3.11, gymnasium 1.4.0, PyTorch 2.15.0.

## Begränsningar

- Träningen gjordes bara en gång, så jag kan inte säga hur mycket resultatet varierar mellan olika träningskörningar.
- Spridningen mellan olika checkpoints är stor (ep 1100 gav 51 % över 200, ep 1200 gav 92 %), vilket visar att DQN-träning svänger mycket även efter att agenten lärt sig landa.
- Jag har inte jämfört mot vanlig DQN eller PPO.


## Användning av AI

Koden i `lunar_lander_dqn.py` och texten i den här README:n har delvis tagits fram med hjälp av **Claude**. Jag har själv skrivit och anpassat delar av koden, kört träningen, utvärderat och jämfört checkpoints, valt modell och tagit fram plottar och GIF. Alla siffror i den här README:n kommer från mina egna körningar.
