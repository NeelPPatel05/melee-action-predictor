"""Predicts what a Melee player does next in common situations, from Slippi replays.

  python melee_predict.py extract REPLAY_FOLDER
  python melee_predict.py habits --code NEEL#123
  python melee_predict.py habits --code NEEL#123 --only ledge
  python melee_predict.py techs
  python melee_predict.py train
  python melee_predict.py review one_game.slp
"""
import argparse
import math
import os
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CHARS = ["Falcon", "DK", "Fox", "G&W", "Kirby", "Bowser", "Link", "Luigi", "Mario",
         "Marth", "Mewtwo", "Ness", "Peach", "Pikachu", "ICs", "Puff", "Samus", "Yoshi",
         "Zelda", "Sheik", "Falco", "Young Link", "Doc", "Roy", "Pichu", "Ganon"]

# stage id: (name, x of the ledge)
STAGES = {2: ("Fountain", 63.35), 3: ("Stadium", 87.75), 8: ("Yoshi's", 56.0),
          28: ("Dream Land", 77.27), 31: ("Battlefield", 68.4), 32: ("FD", 85.57)}

# (inner x, outer x) of the side platforms, then the half width of the top one
PLATFORMS = {"Battlefield": ((20.0, 57.6), 18.8), "Yoshi's": ((28.0, 59.5), 15.75),
             "Dream Land": ((31.7, 62.0), 19.0), "Stadium": ((25.0, 55.0), None),
             "Fountain": ((21.0, 49.5), 14.25)}

# action state ids
DEAD = set(range(0, 11))
REBIRTH, REBIRTH_WAIT = 12, 13
FALLING = set(range(29, 35))
KNEEBEND = 24
AIR_JUMP = {27, 28}
AERIAL = set(range(65, 70))
HURT = set(range(75, 92))
FLYING = set(range(87, 92))
TUMBLE = 38
GUARD = {178, 179, 182}
GUARD_OFF, GUARD_HIT = 180, 181
GRAB = {212, 214}
SHIELD_EXIT = {212: "grab", 214: "grab", 233: "roll", 234: "roll", 235: "spot dodge",
               180: "drop shield", 244: "drop shield"}
AIRDODGE = 236
THROWN = set(range(239, 244))
LEDGE = {252, 253}
LEDGE_EXIT = {254: "stand", 255: "stand", 256: "attack", 257: "attack", 258: "roll", 259: "roll",
              260: "jump", 261: "jump", 262: "jump", 263: "jump"}
TECH = {199: "in place", 200: "F", 201: "B"}
BOUND = {183, 191}
WAIT = {184, 192}
DOWN = set(range(183, 199))
GETUP = {186: "stand", 187: "attack", 188: "F", 189: "B",
         194: "stand", 195: "attack", 196: "F", 197: "B"}
SPECIAL = 341
B_BUTTON = 0x200

SHIELD_WINDOW = 20
LEDGE_WINDOW = 60

PERCENTS = ["0-40", "40-80", "80-120", "120+"]

OPTIONS = {
    "tech": ["teched", "missed"],
    "tech way": ["in place", "toward", "away"],
    "getup": ["stand", "attack", "toward", "away"],
    "ledge": ["stand", "roll", "attack", "jump", "drop to stage", "refresh", "drop other"],
    "shield": ["grab", "jump", "roll", "spot dodge", "drop shield", "hold"],
    "recovery route": ["high", "level", "low", "ledge"],
    "recovery move": ["up-B", "side-B", "other B", "air dodge", "no special"],
    "DI": ["in", "out", "neutral"],
    "respawn wait": ["under 1s", "1-3s", "over 3s"],
    "respawn exit": ["fall", "jump", "attack", "special", "air dodge"],
}

NUM = ["percent", "opp_percent", "stocks", "opp_stocks", "opp_dist", "opp_height",
       "opp_airborne", "opp_closing", "facing_opp", "room_toward", "room_away",
       "surface_toward", "surface_away", "center_is_toward", "opp_on_platform", "height", "drift", "rise", "shield_hp", "jumps_left", "n_before"
       ] + [f"past_{k}" for k in range(7)]
CAT = ["char", "opp_char", "stage", "surface", "state", "opp_state", "opp_last_move", "prev", "prev2"]


def norm_code(code):
    return unicodedata.normalize("NFKC", code or "").strip().upper()


def col(arr, n):
    if arr is None:
        return np.zeros(n)
    return np.nan_to_num(np.asarray(arr.to_numpy(zero_copy_only=False), dtype=float))


def load_player(port, keep, n):
    p, inp = port.leader.post, port.leader.pre
    return {
        "state": col(p.state, n)[keep].astype(int),
        "age": col(p.state_age, n)[keep],
        "x": col(p.position.x, n)[keep],
        "y": col(p.position.y, n)[keep],
        "face": col(p.direction, n)[keep],
        "pct": col(p.percent, n)[keep],
        "shield": col(p.shield, n)[keep],
        "stocks": col(p.stocks, n)[keep],
        "jumps": col(p.jumps, n)[keep],
        "move": col(p.last_attack_landed, n)[keep].astype(int),
        "air": col(p.airborne, n)[keep],
        "has_air": p.airborne is not None,
        "stick_x": col(inp.joystick.x, n)[keep],
        "stick_y": col(inp.joystick.y, n)[keep],
        "buttons": col(inp.buttons, n)[keep].astype(int),
    }


def special(a, i):
    """Name of the special started on frame i, or None."""
    if a["state"][i] < SPECIAL or a["state"][i] == a["state"][i - 1] or not a["buttons"][i] & B_BUTTON:
        return None
    if a["stick_y"][i] > 0.5:
        return "up-B"
    return "side-B" if abs(a["stick_x"][i]) > 0.5 else "other B"


def side_of(a, b, t):
    return 1 if b["x"][t] >= a["x"][t] else -1


def surface_at(stage, edge, x, y):
    """Which surface a spot is on, and the x of its left and right ends."""
    if y > 10 and stage in PLATFORMS:
        (inner, outer), top = PLATFORMS[stage]
        if top and abs(x) <= top + 1 and y > 35:
            return "top platform", -top, top
        if inner - 1 <= abs(x) <= outer + 1:
            return "side platform", *((inner, outer) if x > 0 else (-outer, -inner))
    return "ground", -edge, edge


# Each finder yields (frame the situation is judged on, frame it is decided, option).

def find_ground(a, b):
    state, n = a["state"], len(a["state"])

    def way(raw, t, i):
        if raw not in ("F", "B"):
            return raw
        move = a["face"][i] * (1 if raw == "F" else -1)
        return "toward" if move == side_of(a, b, t) else "away"

    for i in range(1, n):
        s, before = state[i], state[i - 1]
        if s in TECH and before not in TECH:
            yield "tech", i - 1, i, "teched"
            yield "tech way", i - 1, i, way(TECH[s], i - 1, i)
        elif s in BOUND and before not in DOWN:
            yield "tech", i - 1, i, "missed"
            j = i
            while j < n and state[j] in BOUND:
                j += 1
            look = j - 1
            while j < n and state[j] in WAIT:
                j += 1
            # getting hit on the ground ends the situation without a choice
            if j < n and state[j] in GETUP:
                yield "getup", look, j, way(GETUP[state[j]], look, j)


def find_ledge(a, edge):
    state, n = a["state"], len(a["state"])
    for i in range(1, n):
        if state[i] != 252 or state[i - 1] in LEDGE:
            continue
        j = i
        while j < n and state[j] == 252:
            j += 1
        look = j - 1
        while j < n and state[j] in LEDGE:
            j += 1
        if j >= n:
            return
        if state[j] in LEDGE_EXIT:
            yield "ledge", look, j, LEDGE_EXIT[state[j]]
        elif state[j] in FALLING | AIR_JUMP | AERIAL | {AIRDODGE} or state[j] >= SPECIAL:
            option = "drop other"
            for k in range(j, min(j + LEDGE_WINDOW, n)):
                if state[k] in HURT | DEAD:
                    break
                if state[k] == 252:
                    option = "refresh"
                    break
                if not a["air"][k] and abs(a["x"][k]) <= edge + 1:
                    option = "drop to stage"
                    break
            yield "ledge", look, j, option


def find_shield(a):
    state, n = a["state"], len(a["state"])
    for i in range(1, n):
        if state[i] == GUARD_HIT or state[i - 1] != GUARD_HIT:
            continue
        for k in range(i, min(i + SHIELD_WINDOW, n)):
            s = state[k]
            if s in GUARD:
                continue
            if s == GUARD_HIT:
                yield "shield", i - 1, k, "hold"
            elif s == KNEEBEND:
                m = k
                while m < n - 1 and state[m] == KNEEBEND:
                    m += 1
                yield "shield", i - 1, k, "grab" if state[m] in GRAB else "jump"
            elif s in SHIELD_EXIT:
                yield "shield", i - 1, k, SHIELD_EXIT[s]
            break
        else:
            if i + SHIELD_WINDOW <= n:
                yield "shield", i - 1, i + SHIELD_WINDOW - 1, "hold"


def find_recovery(a, edge):
    state, n = a["state"], len(a["state"])
    knocked = False
    i = 1
    while i < n:
        s = state[i]
        if s in HURT:
            knocked = True
        elif s in DEAD or s in LEDGE or not a["air"][i]:
            knocked = False
        elif knocked and abs(a["x"][i]) > edge + 10:
            knocked = False
            move, route, lowest, j = "no special", None, a["y"][i], i
            while j < n and state[j] not in HURT | DEAD | THROWN:
                lowest = min(lowest, a["y"][j])
                if move == "no special":
                    move = special(a, j) or ("air dodge" if state[j] == AIRDODGE else move)
                if state[j] in LEDGE:
                    route = "low" if lowest < -40 else "ledge"
                    break
                if abs(a["x"][j]) <= edge:
                    route = "low" if lowest < -40 else "high" if a["y"][j] > 30 else "level"
                    break
                j += 1
            # deaths and edgeguards are left out, the route they wanted is unknown
            if route:
                yield "recovery route", i, j, route
            if route or move != "no special":
                yield "recovery move", i, min(j, n - 1), move
            i = j
            continue
        i += 1


def find_di(a, b):
    state, n = a["state"], len(a["state"])
    for i in range(1, n):
        s, before = state[i], state[i - 1]
        if s in THROWN and before not in THROWN:
            j = i
            while j < n and state[j] in THROWN:
                j += 1
            if j >= n or state[j] not in HURT:
                continue
        elif s in FLYING and before not in THROWN and (before not in FLYING or a["pct"][i] > a["pct"][i - 1]):
            # the animation is frozen during hitlag
            j = i + 1
            while j < n and state[j] == s and a["age"][j] == a["age"][i]:
                j += 1
            if j >= n or j == i + 1:
                continue
        else:
            continue
        x = a["stick_x"][j - 1] * side_of(a, b, i)
        yield "DI", i, j - 1, "in" if x > 0.3 else "out" if x < -0.3 else "neutral"


def find_respawn(a):
    state, n = a["state"], len(a["state"])
    for i in range(1, n):
        if state[i] != REBIRTH_WAIT or state[i - 1] == REBIRTH_WAIT:
            continue
        j = i
        while j < n and state[j] == REBIRTH_WAIT:
            j += 1
        if j >= n:
            return
        secs = (j - i) / 60
        yield "respawn wait", i, j, "under 1s" if secs < 1 else "1-3s" if secs < 3 else "over 3s"
        option = "fall"
        for k in range(j, min(j + 30, n)):
            s = state[k]
            if s in AIR_JUMP:
                option = "jump"
            elif s in AERIAL:
                option = "attack"
            elif s == AIRDODGE:
                option = "air dodge"
            elif special(a, k):
                option = "special"
            else:
                continue
            break
        yield "respawn exit", j - 1, j, option


def find_events(a, b, edge):
    found = [*find_ground(a, b), *find_shield(a), *find_di(a, b), *find_respawn(a)]
    # these need to know when a player is in the air, which old replays do not record
    if a["has_air"]:
        found += [*find_ledge(a, edge), *find_recovery(a, edge)]
    return sorted(found, key=lambda e: e[1])


def read_game(path, include_cpu=False):
    from peppi_py import read_slippi
    game = read_slippi(str(path))
    st = game.start
    if len(st.players) != 2 or st.is_teams or game.frames is None or st.stage not in STAGES:
        return []

    ids = np.asarray(game.frames.id)
    # rollbacks write the same frame more than once, the last copy is the real one
    _, rev = np.unique(ids[::-1], return_index=True)
    keep = len(ids) - 1 - rev
    data = [load_player(p, keep, len(ids)) for p in game.frames.ports]
    frame_ids = ids[keep]
    stage, edge = STAGES[st.stage]

    codes = []
    meta = game.metadata or {}
    meta_players = meta.get("players", {}) or {}
    for p in st.players:
        code = p.netplay.code if p.netplay else ""
        if not code:
            names = (meta_players.get(str(int(p.port)), {}) or {}).get("names") or {}
            code = names.get("code", "")
        codes.append(norm_code(code))

    rows = []
    for me in (0, 1):
        if int(st.players[me].type) != 0 and not include_cpu:
            continue
        a, b = data[me], data[1 - me]
        history = {k: [] for k in OPTIONS}
        for kind, t, i, option in find_events(a, b, edge):
            side = side_of(a, b, t)
            # only choices already finished by now count as history
            past = [o for done, o in history[kind] if done <= t]
            back = max(t - 5, 0)
            # for techs and getups, i is the landing or getup spot
            y = a["y"][i] if kind in ("tech", "tech way", "getup") else a["y"][t]
            surface, left, right = surface_at(stage, edge, a["x"][t], y)
            ahead, behind = (right, left) if side > 0 else (left, right)
            rows.append({
                "file": Path(path).name, "started": str(meta.get("startAt", "")),
                "frame": int(frame_ids[i]), "kind": kind,
                "option": option, "player": codes[me] or f"port {int(st.players[me].port) + 1}",
                "opponent": codes[1 - me] or f"port {int(st.players[1 - me].port) + 1}",
                "char": CHARS[st.players[me].character], "opp_char": CHARS[st.players[1 - me].character],
                "stage": stage, "percent": a["pct"][t], "opp_percent": b["pct"][t],
                "stocks": a["stocks"][t], "opp_stocks": b["stocks"][t],
                "opp_dist": abs(b["x"][t] - a["x"][t]), "opp_height": b["y"][t] - a["y"][t],
                "opp_airborne": b["air"][t],
                "opp_closing": -(b["x"][t] - b["x"][back]) * side,
                "facing_opp": float(a["face"][t] == side),
                "room_toward": edge - a["x"][t] * side, "room_away": edge + a["x"][t] * side,
                "surface": surface, "surface_toward": (ahead - a["x"][t]) * side,
                "surface_away": (a["x"][t] - behind) * side,
                "center_is_toward": float(a["x"][t] * side < 0),
                "opp_on_platform": float(b["y"][t] > 10 and not b["air"][t]), "height": a["y"][t],
                "drift": (a["x"][t] - a["x"][back]) * side, "rise": a["y"][t] - a["y"][back],
                "shield_hp": a["shield"][t], "jumps_left": a["jumps"][t],
                "state": str(a["state"][t]), "opp_state": str(b["state"][t]),
                "opp_last_move": str(b["move"][t]), "n_before": len(past),
                **{f"past_{k}": past.count(OPTIONS[kind][k]) if k < len(OPTIONS[kind]) else 0
                   for k in range(7)},
                "prev": past[-1] if past else "none",
                "prev2": past[-2] if len(past) > 1 else "none",
            })
            history[kind].append((i, option))
    return rows


def safe_read(job):
    path, include_cpu = job
    try:
        return read_game(path, include_cpu), None
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:  # the Rust parser can panic on a corrupt file
        return [], f"{Path(path).name}: {e}"


def cmd_extract(args):
    # public datasets list each game under both characters, so skip repeats
    unique = {(f.name, f.stat().st_size): f for f in Path(args.folder).rglob("*.slp")}
    files = sorted(unique.values())
    if args.limit:
        files = files[:args.limit]
    if not files:
        sys.exit(f"No .slp files found in {args.folder}")
    rows, bad = [], []
    jobs = [(str(f), args.include_cpu) for f in files]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for k, (r, err) in enumerate(pool.map(safe_read, jobs, chunksize=8), 1):
            rows += r
            if err:
                bad.append(err)
            if k % 500 == 0:
                print(f"  {k}/{len(files)} games")
    for err in bad[:5]:
        print(f"  could not read {err}")
    if not rows:
        sys.exit("No usable events. Only 1v1 games on legal stages count, and CPUs are skipped by default.")
    df = pd.DataFrame(rows)
    df.to_csv(args.events, index=False)
    print(f"{len(files)} files read, {len(bad)} unreadable, {df.file.nunique()} games used")
    for kind in OPTIONS:
        print(f"  {kind:<16}{(df.kind == kind).sum():>7}")
    print(f"Saved {args.events}")
    top = df[df.player.str.contains("#")].groupby("player").file.nunique().sort_values(ascending=False).head(5)
    if len(top):
        print("Most common codes: " + ", ".join(f"{c} ({n} games)" for c, n in top.items()))


def load_events(path):
    if not Path(path).exists():
        sys.exit(f"{path} not found. Run extract first.")
    text = {c: str for c in ["opp_last_move", "state", "opp_state", "started"]}
    df = pd.read_csv(path, dtype=text, keep_default_na=False)
    if "surface" not in df:
        sys.exit(f"{path} is from an older version. Run extract again.")
    return df


def table(df, kind, by, min_n):
    counts = pd.crosstab(df[by], df.option).reindex(columns=OPTIONS[kind], fill_value=0)
    if by == "percent range":
        counts = counts.reindex([p for p in PERCENTS if p in counts.index])
    n = counts.sum(axis=1)
    counts, n = counts[n >= min_n], n[n >= min_n]
    if counts.empty:
        return
    print(f"\n  {by:<14}{'n':>6}" + "".join(f"{o:>15}" for o in OPTIONS[kind]))
    for name, row in counts.iterrows():
        print(f"  {str(name):<14}{n[name]:>6}" + "".join(f"{v / n[name]:>15.0%}" for v in row))


def cmd_habits(args):
    df = load_events(args.events)
    if args.code:
        df = df[df.player == norm_code(args.code)]
    if args.char:
        df = df[df.char.str.lower() == args.char.lower()]
    if args.vs:
        df = df[df.opp_char.str.lower() == args.vs.lower()]
    if df.empty:
        sys.exit("No matching situations. Check the code, or run without filters to see if the data loaded.")
    df = df.copy()
    df["percent range"] = pd.cut(df.percent, [-1, 40, 80, 120, 999],
                                 labels=PERCENTS).astype(str)
    edge = df[["room_toward", "room_away"]].min(axis=1)
    df["position"] = np.where(df.surface != "ground", df.surface,
                              np.where(edge > 35, "center",
                                       np.where(df.room_away < df.room_toward, "back to ledge", "opp at ledge")))
    df["after"] = df.prev
    df["vs"] = df.opp_char
    print(f"{args.code or 'Everyone'}: {df.file.nunique()} games")
    for kind in [args.only] if args.only else OPTIONS:
        d = df[df.kind == kind]
        if d.empty:
            continue
        share = d.option.value_counts(normalize=True)
        bits = -(share * np.log2(share)).sum() / math.log2(len(OPTIONS[kind]))
        print(f"\n{kind.upper()} ({len(d)})   mixup score {abs(bits):.0%}")
        print("  " + "   ".join(f"{o} {share.get(o, 0):.0%}" for o in OPTIONS[kind]))
        if not args.only:
            continue
        for by in ["percent range", "position", "after", "vs"]:
            table(d, kind, by, args.min)
    print("\nMixup score is 100% when every option is used equally often. "
          "toward/away and in/out are relative to the opponent.")
    print(f"Rows with fewer than {args.min} situations are hidden." if args.only else
          "Add --only and a situation, like --only ledge, for percent, position and matchup tables.")


def cmd_techs(args):
    """Where tech rolls go, by surface and position, against both the opponent and the stage."""
    df = load_events(args.events)
    if args.code:
        df = df[df.player == norm_code(args.code)]
    if args.char:
        df = df[df.char.str.lower() == args.char.lower()]
    df = df[df.kind.isin(["tech", "tech way"])].copy()
    if df.empty:
        sys.exit("No matching techs.")
    near = df[["room_toward", "room_away"]].min(axis=1)
    half = df.stage.map({name: x for name, x in STAGES.values()})
    df["spot"] = np.where(df.surface != "ground", df.surface,
                          np.where(near < half / 3, "ground near ledge",
                                   np.where(near < half * 2 / 3, "ground midway", "ground center")))
    df["opponent is"] = np.where(df.center_is_toward == 1, "on center side", "on ledge side")
    to_center = (df.option == "toward") == (df.center_is_toward == 1)
    df["stage way"] = np.where(df.option == "in place", "in place", np.where(to_center, "to center", "to ledge"))
    order = ["ground center", "ground midway", "ground near ledge", "side platform", "top platform"]

    tried, way = df[df.kind == "tech"], df[df.kind == "tech way"]
    print(f"{'':<20}{'knockdowns':>11}{'teched':>9}   | {'techs':>6}{'in place':>10}{'toward opp':>12}{'away opp':>10}"
          f"{'to center':>11}{'to ledge':>10}")

    def line(name, a, b):
        o, w = b.option.value_counts(normalize=True), b["stage way"].value_counts(normalize=True)
        print(f"{name:<20}{len(a):>11}{(a.option == 'teched').mean():>9.0%}   | {len(b):>6}{o.get('in place', 0):>10.0%}"
              f"{o.get('toward', 0):>12.0%}{o.get('away', 0):>10.0%}{w.get('to center', 0):>11.0%}{w.get('to ledge', 0):>10.0%}")

    for spot in order:
        a, b = tried[tried.spot == spot], way[way.spot == spot]
        if len(b) >= args.min:
            line(spot, a, b)
    line("everywhere", tried, way)
    print("\nSplit by where the opponent is:")
    for spot in order:
        for where in ("on center side", "on ledge side"):
            a = tried[(tried.spot == spot) & (tried["opponent is"] == where)]
            b = way[(way.spot == spot) & (way["opponent is"] == where)]
            if len(b) >= args.min:
                print(f"  opponent {where}")
                line("  " + spot, a, b)


def to_x(df, cats):
    x = df[NUM].astype(float).copy()
    for c in CAT:
        lookup = {v: k for k, v in enumerate(cats[c])}
        x[c] = df[c].map(lookup).astype(float)
    return x


def make_cats(d):
    return {c: [v for v, n in d[c].value_counts().items() if n >= 10][:200] for c in CAT}


def fit(d, cats):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=30,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=0,
        categorical_features=[False] * len(NUM) + [True] * len(CAT))
    return m.fit(to_x(d, cats), d.option)


def find_sets(df):
    """Groups games that look like one set, so a set is never split between training and testing."""
    games = df.drop_duplicates("file").copy()
    games["pair"] = ["|".join(sorted([f"{r.player} {r.char}", f"{r.opponent} {r.opp_char}"]))
                     for r in games.itertuples()]
    games["time"] = pd.to_datetime(games.started, errors="coerce", utc=True, format="ISO8601")
    games = games.sort_values(["pair", "time"])
    gap = games.groupby("pair").time.diff()
    new = gap.isna() | (gap > pd.Timedelta(minutes=20))
    return df.file.map(dict(zip(games.file, new.cumsum())))


def guess_by_char(train, test, labels):
    """How often each character picks each option, leaning on the overall rate when a character is rare."""
    overall = train.option.value_counts(normalize=True).reindex(labels, fill_value=0)
    counts = pd.crosstab(train.char, train.option).reindex(columns=labels, fill_value=0)
    counts = counts.reindex(test.char.unique(), fill_value=0)
    rates = (counts + 10 * overall).div(counts.sum(axis=1) + 10, axis=0)
    return rates.loc[test.char].to_numpy()


def cmd_train(args):
    import joblib
    from sklearn.model_selection import GroupKFold
    df = load_events(args.events)
    df["set"] = find_sets(df)
    print(f"{df.file.nunique()} games in about {df.set.nunique()} sets. "
          "Every situation is tested once, by a model that never saw its set.\n")
    print(f"{'situation':<16}{'tested':>7}{'guess':>8}{'model':>8}{'gain':>7}   {'95% range':<16}{'log loss':<16}verdict")
    saved, report = {}, []
    for kind in OPTIONS:
        d = df[df.kind == kind]
        counts = d.option.value_counts()
        d = d[d.option.isin(counts[counts >= 20].index)].reset_index(drop=True)
        if len(d) >= 200 and d.option.nunique() == 1:
            print(f"{kind:<16}{len(d):>7}   almost always '{d.option.iloc[0]}', nothing to predict")
            continue
        if len(d) < 200 or d.option.nunique() < 2 or d.set.nunique() < 10:
            print(f"{kind:<16}{len(d):>7}   not enough data yet, skipped")
            continue
        labels = sorted(d.option.unique())
        truth = d.option.map({o: k for k, o in enumerate(labels)}).to_numpy()
        model_p, guess_p = np.zeros((len(d), len(labels))), np.zeros((len(d), len(labels)))
        for tr, te in GroupKFold(5).split(d, groups=d.set):
            train, test = d.iloc[tr], d.iloc[te]
            cats = make_cats(train)
            m = fit(train, cats)
            where = [labels.index(o) for o in m.classes_]
            model_p[np.ix_(te, where)] = m.predict_proba(to_x(test, cats))
            guess_p[te] = guess_by_char(train, test, labels)
        at = np.arange(len(d))
        hit = (model_p.argmax(1) == truth).astype(float)
        base = (guess_p.argmax(1) == truth).astype(float)
        loss = -np.log(np.clip(model_p[at, truth], 1e-6, 1)).mean()
        base_loss = -np.log(np.clip(guess_p[at, truth], 1e-6, 1)).mean()

        # resample whole sets, situations inside one set are not independent
        per_set = pd.DataFrame({"set": d.set, "gain": hit - base, "n": 1.0}).groupby("set").sum().to_numpy()
        pick = np.random.default_rng(0).integers(0, len(per_set), (2000, len(per_set)))
        gains = per_set[pick, 0].sum(1) / per_set[pick, 1].sum(1)
        lo, hi = np.percentile(gains, [2.5, 97.5])
        verdict = "beats guessing" if lo > 0 else "better odds only" if loss < base_loss - 0.01 else "no better"
        print(f"{kind:<16}{len(d):>7}{base.mean():>8.1%}{hit.mean():>8.1%}{(hit - base).mean() * 100:>+7.1f}   "
              f"{f'{lo * 100:+.1f} to {hi * 100:+.1f}':<16}{f'{base_loss:.3f} > {loss:.3f}':<16}{verdict}")
        report.append({"situation": kind, "tested": len(d), "guess": base.mean(), "model": hit.mean(),
                       "gain_low": lo, "gain_high": hi, "guess_log_loss": base_loss, "model_log_loss": loss,
                       "verdict": verdict})
        cats = make_cats(d)
        saved[kind] = {"model": fit(d, cats), "cats": cats}
    if saved:
        joblib.dump(saved, args.model)
        pd.DataFrame(report).to_csv("results.csv", index=False)
        print(f"\nguess = always picking that character's most common option. Lower log loss is better."
              f"\nSaved {args.model} and results.csv")


def cmd_review(args):
    import joblib
    if not Path(args.model).exists():
        sys.exit(f"{args.model} not found. Run train first.")
    saved = joblib.load(args.model)
    rows = read_game(args.replay, include_cpu=True)
    if not rows:
        sys.exit("Nothing to review in this game.")
    df = pd.DataFrame(rows).sort_values("frame")
    for r in df.to_dict("records"):
        if r["kind"] not in saved:
            continue
        s = saved[r["kind"]]
        p = s["model"].predict_proba(to_x(pd.DataFrame([r]), s["cats"]))[0]
        odds = sorted(zip(s["model"].classes_, p), key=lambda z: -z[1])
        secs = max(r["frame"], 0) / 60
        hit = "HIT " if odds[0][0] == r["option"] else "miss"
        print(f"{int(secs // 60)}:{secs % 60:04.1f}  {r['char']:<8} {r['percent']:>4.0f}%  {r['kind']:<14} "
              f"did {r['option']:<13} {hit}  " + "  ".join(f"{o} {v:.0%}" for o, v in odds))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("extract", help="read replays into events.csv")
    p.add_argument("folder")
    p.add_argument("--limit", type=int, help="only read the first N files")
    p.add_argument("--include-cpu", action="store_true")
    p.set_defaults(run=cmd_extract)
    p = sub.add_parser("habits", help="option breakdown for one player")
    p.add_argument("--code", help="connect code, yours or an opponent's")
    p.add_argument("--only", choices=list(OPTIONS), help="one situation in detail")
    p.add_argument("--char")
    p.add_argument("--vs", help="opponent character")
    p.add_argument("--min", type=int, default=10, help="hide rows with fewer situations")
    p.set_defaults(run=cmd_habits)
    p = sub.add_parser("techs", help="where techs go by position and platform")
    p.add_argument("--code")
    p.add_argument("--char")
    p.add_argument("--min", type=int, default=20)
    p.set_defaults(run=cmd_techs)
    p = sub.add_parser("train", help="train and test the prediction model")
    p.set_defaults(run=cmd_train)
    p = sub.add_parser("review", help="predictions for every situation in one replay")
    p.add_argument("replay")
    p.set_defaults(run=cmd_review)
    for p in sub.choices.values():
        p.add_argument("--events", default="events.csv")
        p.add_argument("--model", default="model.joblib")
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
