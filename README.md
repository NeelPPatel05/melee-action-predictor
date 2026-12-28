# Melee Action Predictor

I play Melee and wanted to see how predictable people really are, so I built a model that guesses what a player will do next. It reads Slippi replay files, finds the moments where a player has to make a choice (DI, recovery, techs, getups, ledge, out of shield), and gives odds for each option.

It only reads saved replays. It doesn't run during a match or touch the game.

## Results

Trained and tested on 974 public replays. **It beats guessing in 9 out of 10 situations.**

| Situation | Tested | Guess | Model | Gain |
|---|---|---|---|---|
| Recovery route | 8,668 | 38.8% | 56.3% | +17.5 |
| DI | 44,978 | 43.2% | 59.2% | +16.0 |
| Recovery move | 11,537 | 48.7% | 64.5% | +15.8 |
| Tech or miss | 18,475 | 56.4% | 68.3% | +11.9 |
| Out of shield | 9,704 | 35.6% | 47.5% | +11.9 |
| Getup | 6,051 | 28.5% | 38.7% | +10.2 |
| Leaving respawn | 2,411 | 59.6% | 62.8% | +3.2 |
| Tech direction | 8,114 | 51.4% | 53.4% | +2.0 |
| Ledge | 14,245 | 48.2% | 49.5% | +1.3 |
| Respawn wait | 2,411 | 94.8% | 94.7% | 0.0 |

"Guess" means always picking that character's most common option, so the model has to do better than just knowing the character. Respawn wait doesn't improve because almost everyone leaves in under a second.

Something I found along the way: when people tech near the ledge, 37% roll toward center and only 9% roll toward the ledge.

## Setup

```
git clone https://github.com/NeelPPatel05/melee-action-predictor.git
cd melee-action-predictor
pip install -r requirements.txt
```

## Commands

### 1. Get replays

Downloads public replays from [this Hugging Face dataset](https://huggingface.co/datasets/erickfm/slippi-public-dataset-v3.7). Skip this if you have your own.

```
python get_replays.py --char FOX --count 1000
```
```
1000 replays, 2.1 GB
Download? [y/n] y
```

### 2. Extract the situations

Goes through every replay and saves each decision to a CSV.

```
python melee_predict.py extract replays --events public.csv
```
```
974 files read, 0 unreadable, 974 games used
  tech              18475
  tech way           8114
  getup              6051
  ledge             14245
  shield             9704
  recovery route     8668
  recovery move     11537
  DI                44978
  respawn wait       2411
  respawn exit       2411
Saved public.csv
```

### 3. Train and test

```
python melee_predict.py train --events public.csv
```
```
974 games in about 478 sets. Every situation is tested once, by a model that never saw its set.

situation        tested   guess   model   gain   95% range       log loss        verdict
tech              18475   56.4%   68.3%  +11.9   +10.8 to +12.9  0.684 > 0.594   beats guessing
tech way           8114   51.4%   53.4%   +2.0   +0.9 to +3.1    1.029 > 0.950   beats guessing
getup              6051   28.5%   38.7%  +10.2   +8.1 to +12.4   1.387 > 1.298   beats guessing
ledge             14245   48.2%   49.5%   +1.3   +0.7 to +2.0    1.548 > 1.457   beats guessing
shield             9704   35.6%   47.5%  +11.9   +10.6 to +13.2  1.600 > 1.394   beats guessing
recovery route     8668   38.8%   56.3%  +17.5   +16.0 to +19.0  1.280 > 0.977   beats guessing
recovery move     11537   48.7%   64.5%  +15.8   +14.5 to +17.0  1.192 > 0.853   beats guessing
DI                44978   43.2%   59.2%  +16.0   +15.2 to +16.9  1.070 > 0.882   beats guessing
respawn wait       2411   94.8%   94.7%   -0.0   -0.1 to +0.0    0.235 > 0.234   no better
respawn exit       2411   59.6%   62.8%   +3.2   +1.1 to +5.4    1.103 > 0.965   beats guessing
```

### 4. Review a game

Goes through one replay and shows what the player did next to the odds the model gave.

```
python melee_predict.py review "replays\FOX\10_48_12 Fox + Sheik (BF).slp"
```
```
0:17.1  Fox        65%  tech           did missed        HIT   missed 75%  teched 25%
0:17.6  Fox        65%  getup          did toward        HIT   toward 55%  stand 17%  attack 16%  away 13%
0:18.2  Fox        78%  DI             did in            HIT   in 61%  neutral 31%  out 8%
0:20.0  Fox        78%  recovery move  did up-B          miss  side-B 48%  up-B 40%  other B 11%  no special 1%  air dodge 0%
0:21.1  Sheik      15%  ledge          did drop to stage HIT   drop to stage 52%  drop other 22%  refresh 12%  roll 6%  stand 4%  jump 2%  attack 2%
0:21.9  Fox        84%  recovery route did low           HIT   low 86%  level 8%  ledge 4%  high 2%
```

This game was part of the training data, so it looks better here than it would on a new one. The results table above is the fair number.

### 5. Look up habits

Shows what players do in a situation, split by percent, position, their last choice and matchup. This one is just counting, it doesn't use the model.

```
python melee_predict.py habits --events public.csv --char Fox --vs Marth --only shield
```
```
SHIELD (623)   mixup score 85%
  grab 10%   jump 39%   roll 9%   spot dodge 4%   drop shield 28%   hold 9%

  percent range      n           grab           jump           roll     spot dodge    drop shield           hold
  0-40             265            10%            39%             9%             5%            26%            11%
  40-80            163             9%            36%            10%             4%            33%             9%
  80-120           123            11%            41%             7%             1%            31%             9%
  120+              72            11%            44%            11%             6%            22%             6%

  position           n           grab           jump           roll     spot dodge    drop shield           hold
  back to ledge    167            12%            46%             8%             2%            22%            10%
  center           242            13%            39%            12%             6%            23%             6%
  opp at ledge      80            10%            54%             5%             2%            15%            14%
  side platform    118             2%            20%             9%             3%            52%            14%
  top platform      16             0%            31%             0%             0%            69%             0%
```

Leave out `--only` for a summary of every situation. To look at one player, extract your own replays and use a connect code:

```
python melee_predict.py extract "C:\path\to\Slippi" --events mine.csv
python melee_predict.py habits --events mine.csv --code ABCD#123
```

### 6. See where people tech

```
python melee_predict.py techs --events public.csv --char Fox
```
```
                     knockdowns   teched   |  techs  in place  toward opp  away opp  to center  to ledge
ground center              4184      46%   |   1906       50%         19%       31%        24%       26%
ground midway              3267      44%   |   1444       52%         22%       26%        26%       22%
ground near ledge          2746      42%   |   1165       55%         31%       14%        36%        9%
side platform              2603      45%   |   1178       50%         27%       23%        31%       19%
top platform                474      41%   |    192       52%         24%       23%        34%       14%
everywhere                13274      44%   |   5885       51%         24%       25%        29%       20%
```

## What it predicts

| Name | Options |
|---|---|
| tech | teched, missed |
| tech way | in place, toward, away |
| getup | stand, attack, toward, away |
| ledge | stand, roll, attack, jump, drop to stage, refresh, drop other |
| shield | grab, jump, roll, spot dodge, drop shield, hold |
| recovery route | high, level, low, ledge |
| recovery move | up-B, side-B, other B, air dodge, no special |
| DI | in, out, neutral |
| respawn wait | under 1s, 1-3s, over 3s |
| respawn exit | fall, jump, attack, special, air dodge |

Toward, away, in and out are all relative to the opponent.

## How it works

1. **Reading replays:** [peppi-py](https://pypi.org/project/peppi-py/) turns each `.slp` file into frame by frame data. The script looks for action states that mean a choice is coming, like a knockdown or a ledge grab.
2. **Game state:** for each one it saves what was going on at that moment, including percent, position, stage, platforms, both characters and what the player picked earlier in the game.
3. **Model:** each situation gets its own gradient boosted tree classifier from scikit-learn. It trains in a couple of minutes with no GPU.
4. **Testing:** it uses 5-fold cross-validation and keeps games from the same set together, so the model never gets tested on a set it trained on. When I shuffled the answers as a check, the gains went away like they should.

## Limits

- The replays are all Fox games, and the ones I checked are from 2019 and 2020. Other characters only show up as Fox's opponent, so I don't know yet how well it works for them.
- A missed tech includes knockdowns where a tech wasn't possible.
- Recovery routes only count when the player makes it back.
- Some of the DI gain might come from players already holding a direction when they get hit.
- Only the lead climber is tracked for Ice Climbers.
- Sets are matched by characters, ports and start times, so a set where someone switches characters can still get split.

## What's next

- Train on more characters
- Predict roll direction on its own, without tech in place
- Test it on newer replays

## Credits

Built with help from Claude. Replays are from the [public Slippi dataset](https://huggingface.co/datasets/erickfm/slippi-public-dataset-v3.7) on Hugging Face.
