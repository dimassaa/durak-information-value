"""Export the browser-parity fixtures from the real Python engine.

Task 2 writes ``core.json``: the constants the JavaScript mirror stamps, the
production strategy-to-information-mode map, RNG vectors, and deal vectors.
Task 3 adds ``rules.json``: sampled and constructed positions, their ordered
legal actions, and the canonical state after every legal action.
Task 4 adds ``golden-basic.json``: complete RANDOM/GREEDY games, including one
capped game, that the JavaScript loop must replay action for action.
Task 5 adds ``particles.json`` and ``golden-conservative.json``: the uniform
opponent-hand prior and the CONSERVATIVE games built on it.
Task 6 adds ``search-vectors.json`` and ``golden-search.json``: fixed expectimax
decisions for both arms and complete games with ``SEARCH_UNIFORM`` and
``SEARCH_INFORMED``. The deck hypotheses in these fixtures are the COMPACT pile
(width ``unseen - hand_size``, next card last); a padded row would be read as
real cards by the leaf on every refill.
Task 7 adds ``suits-vectors.json`` and ``golden-suits.json``: exact draws from
the suit-count-conditioned prior and complete games with ``SUITS``.

Two decisions are load-bearing:

* The repository root is put on ``sys.path`` before ``durak`` is imported, so the
  script runs from a fresh clone as ``.venv/bin/python tools/export_web_fixtures.py``.
* The fixture is emitted with ``sort_keys=True`` and the settings the engine
  actually uses are asserted. A constant the engine does not use must not be
  stamped: the browser would then reproduce a run that never happened.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from durak.actions import (  # noqa: E402
    ATTACK,
    BEAT,
    STOP,
    TAKE,
    THROW,
    action_kind,
    pack_action,
    unpack_action,
)
from durak.cards import rank_of  # noqa: E402
from durak.config import get_settings  # noqa: E402
from durak.engine import (  # noqa: E402
    MAX_ACTIONS_PER_GAME,
    MOVES_PER_GAME_LIMIT,
    choose_action,
    play_block,
)
from durak.evaluation import (  # noqa: E402
    HIGH_RANK,
    SELECTED_WEIGHTS,
)
from durak.opponent import (  # noqa: E402
    MEMORY_PLY,
    _draw_particles,
    _suit_particles,
    unseen_cards,
)
from durak.rng import (  # noqa: E402
    GameStreams,
    RngStream,
    game_stream_states,
    mix_seed3,
    next_u64,
)
from durak.rules import (  # noqa: E402
    DEFAULT_SETTINGS,
    EMPTY,
    HAND_CAPACITY,
    HAND_TARGET,
    MAX_REDEALS,
    MAX_ROUNDS,
    THROWIN_CAP,
    GameState,
    acting_player,
    apply_action,
    check_invariants,
    legal_actions,
    setup_game,
)
from durak.runner import info_modes_for  # noqa: E402
from durak.search import expectimax  # noqa: E402
from durak.strategies import registered_ids  # noqa: E402
from durak.strategies.base import StrategyId  # noqa: E402
from durak.strategies.search_policy import (  # noqa: E402
    INFO_PARTICLES,
    INFO_TRUTH,
    PARTICLE_COUNT,
    SEARCH_DEPTH,
    WEIGHTS,
    _deck_hypotheses,
    _prior_particles,
)
from durak.tournament import Pairing  # noqa: E402
from durak.versions import ENGINE_VERSION  # noqa: E402

MASK64 = (1 << 64) - 1

# Bound used only to exercise next_below's rejection branch. The compiled
# primitive types `bound` as int64, so the bound must stay below 2**63. At
# 2**62 + 1 the first-candidate rejection probability is about one quarter; no
# game bound (1..52) could produce one in a feasible scan. The chosen accepted
# value is kept below 2**53 so it survives JSON and JavaScript's Number exactly.
_REJECTION_BOUND = (1 << 62) + 1


def dump(path: Path, payload: dict) -> None:
    """Write sorted, indented JSON with a trailing newline."""
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def check_production_settings() -> None:
    """Fail loudly if the engine is not the configuration the fixtures stamp.

    The browser mirror is only valid for these values. Silently recording a
    different default would make a parity failure look like a port bug.
    """
    settings = get_settings()
    _require(ENGINE_VERSION == 3, f"ENGINE_VERSION is {ENGINE_VERSION}, expected 3")
    _require(
        SEARCH_DEPTH == 2,
        f"search depth is {SEARCH_DEPTH}, expected 2; the browser mirror is depth-2 only",
    )
    _require(
        PARTICLE_COUNT == 100,
        f"particle count is {PARTICLE_COUNT}, expected 100",
    )
    _require(
        tuple(WEIGHTS) == tuple(SELECTED_WEIGHTS),
        f"search weights are {WEIGHTS}, expected the selected vector {SELECTED_WEIGHTS}",
    )
    _require(HIGH_RANK == 5, f"high-card rank is {HIGH_RANK}, expected 5")
    _require(
        MEMORY_PLY == 1_000_000,
        f"MEMORY_PLY is {MEMORY_PLY}, expected the default 1000000; a non-default "
        "DURAK_MEMORY_PLY has no browser mirror",
    )
    _require(
        settings.soft_penalty_lambda == 0.0,
        f"soft_penalty_lambda is {settings.soft_penalty_lambda}, expected 0.0",
    )
    _require(
        settings.throwin_defense_ranks is True,
        "throwin_defense_ranks must be True",
    )


def canonical_state(state: Any) -> dict:
    """Serialize a ``GameState`` per spec 7.2.1.

    Variable arrays are truncated to their live counts and every NumPy scalar is
    converted to a Python ``int``; a raw state cannot be ``json.dumps``-ed. The
    three RNG states become decimal strings because they exceed 2**53.

    ``deckSize`` and ``initialDeck`` are both the deck variant (36 or 52): the
    engine stores the variant in ``initial_deck`` and has no second field. They
    are kept separate names because the spec names both.
    """
    hand_sizes = [int(size) for size in state.hand_sizes]
    deck_size = int(state.initial_deck)

    return {
        "deckSize": deck_size,
        "initialDeck": deck_size,
        "deck": [int(card) for card in state.deck[: int(state.deck_len)]],
        "deckLen": int(state.deck_len),
        "trump": int(state.trump),
        "trumpCard": int(state.trump_card),
        "attacker": int(state.attacker),
        "roundIdx": int(state.round_idx),
        "winner": int(state.winner),
        "redeals": int(state.redeals),
        "hands": [
            [int(state.hands[player, index]) for index in range(hand_sizes[player])]
            for player in (0, 1)
        ],
        "handSizes": hand_sizes,
        "discard": [int(card) for card in state.discard[: int(state.discard_len)]],
        "discardLen": int(state.discard_len),
        "tableAttacks": [
            int(card) for card in state.table_attacks[: int(state.table_attack_count)]
        ],
        "tableAttackCount": int(state.table_attack_count),
        "tableDefenses": [
            int(card) for card in state.table_defenses[: int(state.table_defense_count)]
        ],
        "tableDefenseCount": int(state.table_defense_count),
        "bothHaveTrumps": bool(state.both_have_trumps),
        "firstAttackerRandomFallback": bool(state.first_attacker_random_fallback),
        "flagRedealsExceeded": bool(state.flag_redeals_exceeded),
        "lastTakeVoluntary": bool(state.last_take_voluntary),
        "throwinDefenseRanks": bool(state.throwin_defense_ranks),
        "rngState": str(int(state.rng_state)),
        "rngP0": str(int(state.rng_p0)),
        "rngP1": str(int(state.rng_p1)),
    }


# --- rules differential ------------------------------------------------------

# Every branch the rules differential must prove, in the order the brief names.
REQUIRED_RULE_CASES = (
    "opening-attack",
    "throw-in",
    "throw-in-cap",
    "throw-in-defense-rank",
    "beat",
    "voluntary-take",
    "forced-take",
    "stop",
    "last-card-attack-win",
    "last-card-beat-win",
    "empty-deck",
    "deck-36",
    "deck-52",
    "redeal-cap-fallback",
)

MAX_RULES_BYTES = 2 * 1024 * 1024
_RULES_EXTRA_CASES = 140

# These branches are constructed first, even though the corpus may contain a
# state that merely matches the predicate. A corpus last-card win often has an
# empty deck, so it cannot distinguish "win before refill" from "no cards to
# refill with"; the constructed positions keep the deck stocked. Likewise the
# corpus rarely reaches a seven-attack refusal, a defense-rank-only throw, or a
# refill attempt with an empty draw pile.
_CONSTRUCTED_FIRST = {
    "throw-in-cap",
    "throw-in-defense-rank",
    "last-card-attack-win",
    "last-card-beat-win",
    "empty-deck",
}


def _state_from_canonical(payload: dict) -> GameState:
    """Rebuild a mutable engine state from a canonical dict.

    The exporter needs one fresh copy per legal action because ``apply_action``
    mutates in place. Rebuilding through the canonical form also proves the
    fixture's states are complete: nothing the rules read can be missing.
    """
    hand_sizes = [int(size) for size in payload["handSizes"]]
    hands = np.full((2, HAND_CAPACITY), EMPTY, dtype=np.int16)
    for player in (0, 1):
        for index, card in enumerate(payload["hands"][player]):
            hands[player, index] = int(card)

    state = GameState(
        np.array([int(card) for card in payload["deck"]], dtype=np.int16),
        hands,
        np.array(hand_sizes, dtype=np.int8),
        int(payload["initialDeck"]),
        int(payload["trump"]),
        bool(payload["throwinDefenseRanks"]),
        int(payload["trumpCard"]),
    )
    state.deck_len = int(payload["deckLen"])
    state.trump = int(payload["trump"])
    state.trump_card = int(payload["trumpCard"])
    state.attacker = int(payload["attacker"])
    state.round_idx = int(payload["roundIdx"])
    state.winner = int(payload["winner"])
    state.redeals = int(payload["redeals"])
    state.discard = np.array([int(card) for card in payload["discard"]], dtype=np.int16)
    state.discard_len = int(payload["discardLen"])
    state.table_attacks = np.array(
        [int(card) for card in payload["tableAttacks"]], dtype=np.int16
    )
    state.table_attack_count = int(payload["tableAttackCount"])
    state.table_defenses = np.array(
        [int(card) for card in payload["tableDefenses"]], dtype=np.int16
    )
    state.table_defense_count = int(payload["tableDefenseCount"])
    state.both_have_trumps = bool(payload["bothHaveTrumps"])
    state.first_attacker_random_fallback = bool(payload["firstAttackerRandomFallback"])
    state.flag_redeals_exceeded = bool(payload["flagRedealsExceeded"])
    state.last_take_voluntary = bool(payload["lastTakeVoluntary"])
    state.throwin_defense_ranks = bool(payload["throwinDefenseRanks"])
    state.rng_state = np.uint64(int(payload["rngState"]))
    state.rng_p0 = np.uint64(int(payload["rngP0"]))
    state.rng_p1 = np.uint64(int(payload["rngP1"]))
    return state


def _card(rank: int, suit: int) -> int:
    """The card id of a (rank offset, suit) pair."""
    return rank * 4 + suit


def _position(
    hand0,
    hand1,
    trump: int,
    attacker: int = 0,
    table_attacks=(),
    table_defenses=(),
    discard=(),
    deck_size: int = 36,
    throwin_defense_ranks: bool = True,
) -> GameState:
    """Build a card-conserving position for the named branches.

    Every card not named in a hand, on the table, or in the discard goes into
    the draw pile, and ``check_invariants`` must be clean before the position is
    allowed into a fixture. A fixture that violates conservation would make the
    differential meaningless.
    """
    groups = (hand0, hand1, table_attacks, table_defenses, discard)
    named = [int(card) for group in groups for card in group]
    if len(set(named)) != len(named):
        raise RuntimeError(f"constructed position allocates a card twice: {sorted(named)}")

    hands = np.full((2, HAND_CAPACITY), EMPTY, dtype=np.int16)
    for index, card in enumerate(hand0):
        hands[0, index] = card
    for index, card in enumerate(hand1):
        hands[1, index] = card

    remaining = [card for card in range(deck_size) if card not in set(named)]
    state = GameState(
        np.array(remaining, dtype=np.int16),
        hands,
        np.array([len(hand0), len(hand1)], dtype=np.int8),
        deck_size,
        trump,
        throwin_defense_ranks,
    )
    state.discard = np.array(list(discard), dtype=np.int16)
    state.discard_len = len(discard)
    state.table_attacks = np.array(list(table_attacks), dtype=np.int16)
    state.table_attack_count = len(table_attacks)
    state.table_defenses = np.array(list(table_defenses), dtype=np.int16)
    state.table_defense_count = len(table_defenses)
    state.attacker = attacker
    # `trump` is a suit index; the marker card just has to belong to that suit.
    state.trump_card = min(
        (card for card in range(deck_size) if card % 4 == trump % 4), default=-1
    )

    mask = check_invariants(state)
    if mask != 0:
        raise RuntimeError(f"constructed position violates invariants: bitmask {mask}")
    return state


def _constructed_states() -> dict[str, GameState]:
    """Explicit positions for branches a first-legal corpus may never reach.

    These are not decorative: the throw-in cap, a defense-rank-only throw, a
    last-card win, and an empty draw pile are all reachable but rare under a
    deterministic driver, and the fixture has to prove them every run.
    """
    states: dict[str, GameState] = {}

    states["opening-attack"] = _position(
        [_card(0, 1), _card(1, 1)],
        [_card(0, 2), _card(1, 2)],
        trump=0,
    )

    # Six attacks is the cap: the attacker holds a rank match but a seventh
    # attack is refused.
    states["throw-in-cap"] = _position(
        [_card(rank, 3) for rank in range(6)],
        [_card(rank, 2) for rank in range(6)],
        trump=0,
        table_attacks=[_card(rank, 1) for rank in range(6)],
        table_defenses=[_card(rank, 0) for rank in range(6)],
    )

    # Card 7D matches only the defense card's rank; it is throwable because
    # throwinDefenseRanks is on.
    states["throw-in-defense-rank"] = _position(
        [_card(1, 2), _card(7, 2)],
        [_card(6, 3), _card(7, 3)],
        trump=0,
        table_attacks=[_card(0, 1)],
        table_defenses=[_card(1, 0)],
    )

    states["last-card-attack-win"] = _position(
        [_card(0, 1)],
        [_card(0, 2), _card(1, 2)],
        trump=0,
    )

    states["last-card-beat-win"] = _position(
        [_card(0, 2), _card(2, 2)],
        [_card(1, 1)],
        trump=0,
        table_attacks=[_card(0, 1)],
    )

    # All 36 cards are accounted for, so STOP exercises refill with an empty
    # draw pile.
    states["empty-deck"] = _position(
        [_card(7, 1), _card(8, 1)],
        [_card(7, 2), _card(8, 2)],
        trump=0,
        table_attacks=[_card(0, 1)],
        table_defenses=[_card(1, 0)],
        discard=[
            card
            for card in range(36)
            if card
            not in {
                _card(7, 1),
                _card(8, 1),
                _card(7, 2),
                _card(8, 2),
                _card(0, 1),
                _card(1, 0),
            }
        ],
    )

    states["deck-36"] = _position(
        [_card(0, 1)],
        [_card(0, 2)],
        trump=0,
        deck_size=36,
    )
    states["deck-52"] = _position(
        [_card(0, 1)],
        [_card(0, 2)],
        trump=0,
        deck_size=52,
    )

    # A single forced redeal with redeal_limit=1 is what sets the cap flag. The
    # default limit of 100 would need a genuine all-six-trumps deal.
    streams = GameStreams.from_parts(20261130, 0, 0)
    states["redeal-cap-fallback"] = setup_game(
        36, streams, force_redeal=True, redeal_limit=1
    )
    return states


def _candidate(state: GameState) -> dict:
    """A state plus its ordered legal actions and the action kinds present."""
    canonical = canonical_state(state)
    legal = [int(action) for action in legal_actions(state, acting_player(state))]
    return {
        "state": canonical,
        "legal": legal,
        "kinds": {int(action_kind(action)) for action in legal},
    }


def _thrown_ranks(candidate: dict) -> list[int]:
    return [
        int(unpack_action(action)[1])
        for action in candidate["legal"]
        if action_kind(action) == THROW
    ]


def _is_throwin_cap(candidate: dict) -> bool:
    state = candidate["state"]
    if state["tableAttackCount"] < THROWIN_CAP or THROW in candidate["kinds"]:
        return False
    attack_ranks = {int(rank_of(card)) for card in state["tableAttacks"]}
    defense_ranks = {int(rank_of(card)) for card in state["tableDefenses"]}
    if state["throwinDefenseRanks"]:
        attack_ranks |= defense_ranks
    return any(
        int(rank_of(card)) in attack_ranks
        for card in state["hands"][state["attacker"]]
    )


def _is_defense_rank_throw(candidate: dict) -> bool:
    if not candidate["state"]["throwinDefenseRanks"]:
        return False
    attack_ranks = {int(rank_of(card)) for card in candidate["state"]["tableAttacks"]}
    defense_ranks = {int(rank_of(card)) for card in candidate["state"]["tableDefenses"]}
    return any(
        int(rank_of(card)) in defense_ranks
        and int(rank_of(card)) not in attack_ranks
        for card in _thrown_ranks(candidate)
    )


_BRANCH_PREDICATES = {
    "opening-attack": lambda c: (
        c["state"]["tableAttackCount"] == 0 and ATTACK in c["kinds"]
    ),
    "throw-in": lambda c: THROW in c["kinds"],
    "throw-in-cap": _is_throwin_cap,
    "throw-in-defense-rank": _is_defense_rank_throw,
    "beat": lambda c: (
        BEAT in c["kinds"]
        and c["state"]["tableAttackCount"] > c["state"]["tableDefenseCount"]
    ),
    "voluntary-take": lambda c: TAKE in c["kinds"] and BEAT in c["kinds"],
    "forced-take": lambda c: TAKE in c["kinds"] and BEAT not in c["kinds"],
    "stop": lambda c: STOP in c["kinds"],
    "last-card-attack-win": lambda c: (
        ATTACK in c["kinds"]
        and c["state"]["handSizes"][c["state"]["attacker"]] == 1
    ),
    "last-card-beat-win": lambda c: (
        BEAT in c["kinds"]
        and c["state"]["handSizes"][1 - c["state"]["attacker"]] == 1
    ),
    "empty-deck": lambda c: c["state"]["deckLen"] == 0,
    "deck-36": lambda c: c["state"]["deckSize"] == 36,
    "deck-52": lambda c: c["state"]["deckSize"] == 52,
    "redeal-cap-fallback": lambda c: c["state"]["flagRedealsExceeded"] is True,
}


def _case_from_candidate(name: str, candidate: dict) -> dict:
    """Canonical state, legal actions, and every resulting state."""
    canonical = candidate["state"]
    state = _state_from_canonical(canonical)
    legal = [int(action) for action in legal_actions(state, acting_player(state))]
    if legal != candidate["legal"]:
        raise RuntimeError(f"{name}: legal actions changed between snapshots")

    after: dict[str, dict] = {}
    for action in legal:
        copy = _state_from_canonical(canonical)
        apply_action(copy, action, DEFAULT_SETTINGS)
        mask = check_invariants(copy)
        if mask != 0:
            raise RuntimeError(f"{name}: action {action} violates invariants: {mask}")
        after[str(action)] = canonical_state(copy)

    return {"name": name, "state": canonical, "legal": legal, "after": after}


def _first_legal_corpus() -> list[dict]:
    """At least 40 first-legal games over both decks, every state recorded.

    A deterministic driver is enough here: the point is broad real positions, not
    policy diversity. The corpus is sampled into the fixture afterwards, because
    serialising every state and every reply would blow past the 2 MB budget.
    """
    corpus: list[dict] = []
    for deck_size in (36, 52):
        for offset in range(20):
            run_seed = 20261201 + deck_size * 1000 + offset
            state = setup_game(
                deck_size,
                GameStreams.from_parts(run_seed, offset % 5, offset),
            )
            steps = 0
            while int(state.winner) == EMPTY:
                offered = legal_actions(state, acting_player(state))
                if offered.size == 0:
                    break
                corpus.append(_candidate(state))
                apply_action(state, int(offered[0]), DEFAULT_SETTINGS)
                mask = check_invariants(state)
                if mask != 0:
                    raise RuntimeError(
                        f"corpus game {deck_size}/{offset} step {steps} "
                        f"violates invariants: {mask}"
                    )
                steps += 1
                if steps > MAX_ROUNDS:
                    raise RuntimeError(
                        f"corpus game {deck_size}/{offset} exceeded the round cap"
                    )

    if len(corpus) < 40:
        raise RuntimeError(f"rules corpus has only {len(corpus)} positions")
    return corpus


def _named_cases(corpus: list[dict]) -> list[dict]:
    """Pick each required branch from the corpus, or from a constructed state."""
    constructed = _constructed_states()
    used: set[int] = set()
    cases: list[dict] = []

    for name in REQUIRED_RULE_CASES:
        predicate = _BRANCH_PREDICATES[name]
        candidate = None

        if name in _CONSTRUCTED_FIRST:
            state = constructed.get(name)
            if state is None:
                raise RuntimeError(f"no constructed state for branch {name}")
            candidate = _candidate(state)
            if not predicate(candidate):
                raise RuntimeError(f"constructed state does not exercise branch {name}")
        else:
            for index, corpus_case in enumerate(corpus):
                if index in used or not predicate(corpus_case):
                    continue
                used.add(index)
                candidate = corpus_case
                break

            if candidate is None:
                state = constructed.get(name)
                if state is None:
                    raise RuntimeError(f"no corpus or constructed state for branch {name}")
                candidate = _candidate(state)
                if not predicate(candidate):
                    raise RuntimeError(f"constructed state does not exercise branch {name}")

        cases.append(_case_from_candidate(name, candidate))

    return cases


def _sampled_cases(corpus: list[dict], start: int) -> list[dict]:
    """A deterministic, evenly spread slice of the corpus as extra coverage."""
    stride = max(1, len(corpus) // _RULES_EXTRA_CASES)
    cases: list[dict] = []
    for index, candidate in enumerate(corpus[::stride][:_RULES_EXTRA_CASES]):
        name = (
            f"corpus-{start + index:04d}"
            f"-d{candidate['state']['deckSize']}"
            f"-r{candidate['state']['roundIdx']}"
        )
        cases.append(_case_from_candidate(name, candidate))
    return cases


def _rules_bytes(payload: dict) -> int:
    return len(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")) + 1


def build_rules_cases():
    """The ``rules.json`` payload."""
    corpus = _first_legal_corpus()
    named = _named_cases(corpus)
    extra = _sampled_cases(corpus, start=0)

    # Named branches are non-negotiable; only the extra corpus is trimmed to fit
    # the 2 MB budget.
    while extra and _rules_bytes({"cases": named + extra}) > MAX_RULES_BYTES:
        if len(extra) == 1:
            extra = []
            break
        extra = extra[: len(extra) // 2]

    payload = {"cases": named + extra}
    if _rules_bytes(payload) > MAX_RULES_BYTES:
        raise RuntimeError(f"rules fixture exceeds {MAX_RULES_BYTES} bytes")
    return payload


def _json_bound(bound: int) -> int | str:
    """A bound as a JSON number unless it exceeds JavaScript's exact integer range."""
    return bound if bound <= 1 << 53 else str(bound)


def _next_below_vectors() -> list[dict]:
    """Deterministic ``next_below`` vectors, including a forced rejection."""
    vectors: list[dict] = []
    bounds = [1, 2, 36, 52, 100, 3, 5, 6, 7, 9, 13, 17, 26, 37, 51, 64, 12, 25, 50, 99]

    for index, bound in enumerate(bounds):
        seed = (0x9E3779B97F4A7C15 * (index + 1) + 17) & MASK64
        stream = RngStream(seed)
        before = stream.snapshot()
        value = stream.next_below(bound)
        vectors.append(
            {
                "state": str(before),
                "bound": _json_bound(bound),
                "value": int(value),
                "next": str(stream.snapshot()),
            }
        )

    vectors.append(_find_rejection_vector())
    return vectors


def _find_rejection_vector() -> dict:
    """Find a state/bound whose ``next_below`` rejects before it accepts.

    ``next_below`` rejects when a draw exceeds ``MASK - (MASK % bound)``. For any
    bound a game uses (1..52) that happens with probability below 2**-58, so this
    scans a bound near 2**63 instead. The vector still exercises the same loop
    and the same arithmetic.

    The accepted draw is followed through *every* rejection, not just the second
    draw: the fixture's ``value`` is what the primitive returns, and the Python
    primitive converts it through ``np.int64``. Keeping it below 2**53 also keeps
    it exact in JSON and JavaScript ``Number``.
    """
    bound = _REJECTION_BOUND
    limit = MASK64 - (MASK64 % bound)

    for seed in range(1_000_000):
        current = np.uint64(seed)
        rejected = False
        accepted = None

        for _ in range(64):
            draw, next_state = next_u64(current)
            current = np.uint64(int(next_state))
            if int(draw) > limit:
                rejected = True
                continue
            accepted = int(draw) % bound
            break

        if not rejected or accepted is None:
            continue
        if accepted >= 1 << 53:
            continue

        stream = RngStream(seed)
        before = stream.snapshot()
        value = stream.next_below(bound)
        if int(value) != accepted:
            raise RuntimeError(
                f"rejection simulation disagrees with next_below: {value} != {accepted}"
            )
        return {
            "state": str(before),
            "bound": _json_bound(bound),
            "value": int(value),
            "next": str(stream.snapshot()),
            "rejected": True,
        }

    raise RuntimeError("could not find a next_below rejection vector")


def _mix_seed3_vectors() -> list[dict]:
    coordinates = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (20261130, 3, 5),
        (2**31 - 1, 0, 0),
        (42, 42, 42),
        (7, 0, 9),
    ]
    return [
        {"parts": [run_seed, pairing_index, game_index],
         "value": str(int(mix_seed3(run_seed, pairing_index, game_index)))}
        for run_seed, pairing_index, game_index in coordinates
    ]


def _game_stream_vectors() -> list[dict]:
    coordinates = [
        (0, 0, 0),
        (1, 0, 0),
        (20261130, 3, 5),
        (2**31 - 1, 1, 2),
        (123, 45, 6),
    ]
    vectors = []
    for run_seed, pairing_index, game_index in coordinates:
        deal, p0, p1 = game_stream_states(run_seed, pairing_index, game_index)
        vectors.append(
            {
                "runSeed": run_seed,
                "pairingIndex": pairing_index,
                "gameIndex": game_index,
                "deal": str(int(deal)),
                "p0": str(int(p0)),
                "p1": str(int(p1)),
            }
        )
    return vectors


def _deal_vector(
    deck_size: int,
    run_seed: int,
    pairing_index: int,
    game_index: int,
    force_redeal: bool = False,
) -> dict:
    streams = GameStreams.from_parts(run_seed, pairing_index, game_index)
    state = setup_game(deck_size, streams, force_redeal=force_redeal)
    return {
        "deckSize": deck_size,
        "runSeed": run_seed,
        "pairingIndex": pairing_index,
        "gameIndex": game_index,
        "forceRedeal": force_redeal,
        "state": canonical_state(state),
    }


def _deal_vectors() -> list[dict]:
    """Six seed coordinates per deck, plus one vector per named deal branch.

    The forced-redeal vector exercises ``force_redeal=True`` (the JS test asserts
    ``redeals > 0``). The random-fallback vector uses seed 149 in a 36-card deck
    at pairing 0 / game 0, where neither hand holds a trump and the attacker is
    drawn uniformly (the JS test asserts ``firstAttackerRandomFallback``).

    No ``firstAttackerOverride`` vectors are emitted: Python's ``setup_game``
    does not expose the override, and the deal parity suite only needs the
    rule-derived attacker. The JS ``setupGame`` override is exercised by a
    direct JS test instead, so ``core.json`` never depends on a Python call the
    exporter would have to reach around the public setup path for.
    """
    vectors = []
    for deck_size in (36, 52):
        for offset in range(6):
            run_seed = 20261130 + deck_size * 100 + offset
            vectors.append(
                _deal_vector(
                    deck_size,
                    run_seed,
                    pairing_index=offset,
                    game_index=2 * offset + (0 if deck_size == 36 else 1),
                )
            )

    # Verified once against the engine; the seed is recorded so the fixture is
    # reproducible without a search.
    vectors.append(_deal_vector(36, 149, pairing_index=0, game_index=0))
    vectors.append(_deal_vector(36, 1, pairing_index=2, game_index=3, force_redeal=True))
    return vectors


# --- particle filter ---------------------------------------------------------

# A fixed stream and particle count for the prior vectors. They are recorded in
# the fixture, so the JS mirror never has to guess either.
_PARTICLE_RNG_STATE = 0x123456789ABCDEF0
_PARTICLE_COUNT_VECTOR = 20


def _particle_positions() -> list[tuple[str, GameState, int]]:
    """Eight states over both decks, varied hand sizes, and both observers.

    One state is deliberately sparse: the observer holds cards 0..8 and the
    discard holds every other non-trump, so the unseen set is six high trumps.
    A slot-indexed marginal read (``marginals[i]``) would hit known cards there
    and report zero resources, while the corrected card-indexed read reports the
    opponent's expected trumps. That state is what makes the read testable.
    """
    sparse_observer = list(range(9))
    sparse_discard = [
        card
        for card in range(36)
        if card % 4 != 0 and card not in sparse_observer
    ]

    return [
        (
            "d36-balanced",
            _position(
                [_card(rank, 1) for rank in range(6)],
                [_card(rank, 2) for rank in range(6)],
                trump=0,
            ),
            1,
        ),
        (
            "d36-table",
            _position(
                [_card(rank, 1) for rank in range(4)],
                [_card(rank, 2) for rank in range(3)],
                trump=0,
                table_attacks=[_card(0, 3), _card(1, 3)],
                table_defenses=[_card(2, 3)],
                discard=[_card(3, 2), _card(4, 3), _card(5, 2)],
            ),
            1,
        ),
        (
            "d36-small",
            _position(
                [_card(0, 0), _card(1, 0)],
                [_card(2, 0)],
                trump=2,
                discard=[_card(0, suit) for suit in (1, 2, 3)]
                + [_card(1, suit) for suit in (1, 2, 3)],
            ),
            0,
        ),
        (
            "d36-sparse-trumps",
            _position(
                sparse_observer,
                [12, 16, 20],
                trump=0,
                discard=sparse_discard,
            ),
            1,
        ),
        (
            "d52-balanced",
            _position(
                [_card(rank, 1) for rank in range(6, 12)],
                [_card(rank, 2) for rank in range(6, 12)],
                trump=3,
                deck_size=52,
            ),
            1,
        ),
        (
            "d52-table",
            _position(
                [_card(rank, 3) for rank in range(5)],
                [_card(rank, 0) for rank in range(2, 6)],
                trump=2,
                table_attacks=[_card(6, 0), _card(7, 0)],
                table_defenses=[_card(6, 1)],
                discard=[_card(8, 0), _card(8, 1)],
                deck_size=52,
            ),
            0,
        ),
        (
            "d52-small",
            _position(
                [51],
                [0],
                trump=1,
                discard=list(range(1, 11)),
                deck_size=52,
            ),
            1,
        ),
        (
            "d52-offset",
            _position(
                [4, 8, 12],
                [13, 17, 21, 25, 29],
                trump=2,
                discard=[0, 1, 2, 3],
                deck_size=52,
            ),
            0,
        ),
    ]


def build_particle_vectors() -> dict:
    """The ``particles.json`` payload: exact prior draws from the Python filter."""
    vectors = []
    for name, state, opponent in _particle_positions():
        unseen = unseen_cards(state, opponent)
        u_len = int(unseen.shape[0])
        hand_size = int(state.hand_sizes[opponent])
        particles, rng_after = _draw_particles(
            unseen,
            u_len,
            hand_size,
            _PARTICLE_COUNT_VECTOR,
            np.uint64(_PARTICLE_RNG_STATE),
        )
        vectors.append(
            {
                "name": name,
                "deckSize": int(state.initial_deck),
                "opponent": int(opponent),
                "k": _PARTICLE_COUNT_VECTOR,
                "state": canonical_state(state),
                "unseen": [int(card) for card in unseen],
                "particles": [
                    [int(card) for card in row] for row in particles
                ],
                "rngState": str(_PARTICLE_RNG_STATE),
                "rngStateAfter": str(int(rng_after)),
            }
        )
    return {"vectors": vectors}


def build_suit_vectors() -> dict:
    """The ``suits-vectors.json`` payload: exact suit-prior draws.

    The same eight positions as the uniform-prior fixture, so the two priors can
    be compared on identical observations. ``k=20`` and the fixed stream are
    recorded, so the JS mirror never guesses either.
    """
    vectors = []
    for name, state, opponent in _particle_positions():
        hand_size = int(state.hand_sizes[opponent])
        particles, rng_after = _suit_particles(
            state,
            opponent,
            _PARTICLE_COUNT_VECTOR,
            np.uint64(_PARTICLE_RNG_STATE),
        )
        if particles.shape != (_PARTICLE_COUNT_VECTOR, hand_size):
            raise RuntimeError(f"{name}: suit particles have the wrong shape")
        vectors.append(
            {
                "name": name,
                "deckSize": int(state.initial_deck),
                "opponent": int(opponent),
                "k": _PARTICLE_COUNT_VECTOR,
                "state": canonical_state(state),
                "particles": [
                    [int(card) for card in row] for row in particles
                ],
                "rngState": str(_PARTICLE_RNG_STATE),
                "rngStateAfter": str(int(rng_after)),
            }
        )

    if len(vectors) != 8:
        raise RuntimeError(f"suits vectors has {len(vectors)} cases, expected 8")
    if {vector["deckSize"] for vector in vectors} != {36, 52}:
        raise RuntimeError("suits vectors must cover both decks")
    return {"vectors": vectors}


# --- golden games ------------------------------------------------------------

# Eight distinct basic-policy matchups: four strategy pairs at both decks. RANDOM
# vs RANDOM has no distinct seat order, so it is not double-counted. Two run
# seeds each gives the sixteen games the parity suite walks.
_BASIC_MATCHUPS = (
    ("random-random", StrategyId.RANDOM, StrategyId.RANDOM),
    ("random-greedy", StrategyId.RANDOM, StrategyId.GREEDY),
    ("greedy-random", StrategyId.GREEDY, StrategyId.RANDOM),
    ("greedy-greedy", StrategyId.GREEDY, StrategyId.GREEDY),
)
_GOLDEN_DECKS = (36, 52)
_GOLDEN_SEEDS = (20261204, 20261205)

# The production round cap is unreachable by these policies: every round removes
# at least one card from a finite deck, so the game ends in tens of rounds, not
# ten thousand. Measured over 240,000 RANDOM/GREEDY games the maximum was 88
# rounds. The capped case therefore lowers the cap through the same test-only
# hook `playGame` exposes (default MAX_ROUNDS), pinning the round-start branch
# instead of leaving it permanently dead. The seed is recorded in the name, so
# the case is reproducible without repeating any search.
_GOLDEN_CAP_SEED = 20261206
_GOLDEN_CAP_ROUNDS = 8


def _play_basic_game(
    deck_size: int,
    strategy_p0: int,
    strategy_p1: int,
    info_p0: int,
    info_p1: int,
    run_seed: int,
    pairing_index: int,
    game_index: int,
    round_cap: int,
) -> tuple[list[int], Any]:
    """Play one game through the same step loop the JS ``playGame`` mirrors.

    `choose_action` is used rather than `play_block` because the fixture records
    the ordered action list, which `play_block` only writes through its sampled
    move telemetry. :func:`build_golden_basic` cross-checks three of these games
    against `play_block(record_moves=True, sample_modulus=1)`, so the two paths
    cannot silently drift.
    """
    state = setup_game(
        deck_size,
        GameStreams.from_parts(run_seed, pairing_index, game_index),
    )
    actions: list[int] = []

    while int(state.winner) == EMPTY:
        if len(actions) >= MAX_ACTIONS_PER_GAME:
            break
        player = int(acting_player(state))
        if (
            player == int(state.attacker)
            and int(state.table_attack_count) == 0
            and int(state.round_idx) >= round_cap
        ):
            break
        strategy = strategy_p0 if player == 0 else strategy_p1
        info = info_p0 if player == 0 else info_p1
        action = int(choose_action(state, player, strategy, info))
        actions.append(action)
        apply_action(state, action, DEFAULT_SETTINGS)

    return actions, state


def _golden_case(
    name: str,
    deck_size: int,
    strategy_p0: int,
    strategy_p1: int,
    info_p0: int,
    info_p1: int,
    run_seed: int,
    pairing_index: int,
    game_index: int,
    round_cap: int = MAX_ROUNDS,
) -> dict:
    actions, state = _play_basic_game(
        deck_size,
        int(strategy_p0),
        int(strategy_p1),
        int(info_p0),
        int(info_p1),
        run_seed,
        pairing_index,
        game_index,
        round_cap,
    )
    case = {
        "name": name,
        "deckSize": int(deck_size),
        "strategyP0": int(strategy_p0),
        "strategyP1": int(strategy_p1),
        "infoP0": int(info_p0),
        "infoP1": int(info_p1),
        "runSeed": int(run_seed),
        "pairingIndex": int(pairing_index),
        "gameIndex": int(game_index),
        "actions": actions,
        "winner": int(state.winner),
        "finalHandSizes": [int(size) for size in state.hand_sizes],
    }
    # Only the reduced cap is recorded: emitting `roundCap == MAX_ROUNDS` on
    # every normal case would suggest production ever overrides it.
    if round_cap != MAX_ROUNDS:
        case["roundCap"] = int(round_cap)
    return case


def _cross_check_golden(cases: list[dict]) -> None:
    """Prove three normal golden games against the compiled play_block loop.

    `play_block` records the chosen action on every move at modulus 1, so its
    move rows reconstruct the same action list. Capped games are skipped: their
    telemetry is truncated at `MOVES_PER_GAME_LIMIT`, which is unrelated to the
    step loop this cross-check is about.
    """
    checked = 0
    for case in cases:
        if checked == 3:
            break
        if case["winner"] == EMPTY or len(case["actions"]) >= MOVES_PER_GAME_LIMIT:
            continue

        outcomes, _rounds, moves = play_block(
            case["deckSize"],
            case["strategyP0"],
            case["strategyP1"],
            case["infoP0"],
            case["infoP1"],
            case["runSeed"],
            case["pairingIndex"],
            case["gameIndex"],
            1,
            DEFAULT_SETTINGS,
            False,
            True,
            0,
            1,
        )
        recorded = [
            int(pack_action(int(move["action_type"]), int(move["card_id"])))
            for move in moves
        ]
        if recorded != case["actions"]:
            raise RuntimeError(
                f"{case['name']}: play_block actions disagree with the step loop"
            )
        if int(outcomes[0]["winner"]) != case["winner"]:
            raise RuntimeError(f"{case['name']}: play_block winner disagrees")
        checked += 1

    if checked != 3:
        raise RuntimeError(f"only {checked} golden cases cross-checked against play_block")


def build_golden_basic() -> dict:
    """The ``golden-basic.json`` payload."""
    cases: list[dict] = []

    for deck_size in _GOLDEN_DECKS:
        for label, strategy_p0, strategy_p1 in _BASIC_MATCHUPS:
            pairing = Pairing(
                pairing_index=0,
                strategy_p0=int(strategy_p0),
                strategy_p1=int(strategy_p1),
                deck_size=deck_size,
                first_attacker_regime="RULE_DERIVED",
            )
            info_p0, info_p1 = (int(mode) for mode in info_modes_for(pairing))
            for run_seed in _GOLDEN_SEEDS:
                cases.append(
                    _golden_case(
                        f"{label}-d{deck_size}-seed{run_seed}",
                        deck_size,
                        strategy_p0,
                        strategy_p1,
                        info_p0,
                        info_p1,
                        run_seed,
                        pairing_index=0,
                        game_index=0,
                    )
                )

    capped = _golden_case(
        f"greedy-greedy-d36-seed{_GOLDEN_CAP_SEED}-roundcap{_GOLDEN_CAP_ROUNDS}",
        36,
        StrategyId.GREEDY,
        StrategyId.GREEDY,
        0,
        0,
        _GOLDEN_CAP_SEED,
        pairing_index=0,
        game_index=0,
        round_cap=_GOLDEN_CAP_ROUNDS,
    )
    if capped["winner"] != EMPTY:
        raise RuntimeError(
            f"seed {_GOLDEN_CAP_SEED} did not reach round cap {_GOLDEN_CAP_ROUNDS}"
        )
    cases.append(capped)

    if sum(1 for case in cases if case["winner"] == EMPTY) != 1:
        raise RuntimeError("golden-basic must contain exactly one capped game")
    _cross_check_golden(cases)
    return {"cases": cases}


# CONSERVATIVE against GREEDY in both seat orders at both decks: four distinct
# matchups, two seeds each. CONSERVATIVE reads the filter, so this is the first
# golden fixture whose action list depends on the particle port indirectly; the
# policy's action is rule-based, but the rules are only correct if the aggregate
# it is built on is.
_GOLDEN_CONSERVATIVE_MATCHUPS = (
    ("conservative-greedy", StrategyId.CONSERVATIVE, StrategyId.GREEDY),
    ("greedy-conservative", StrategyId.GREEDY, StrategyId.CONSERVATIVE),
)
_GOLDEN_CONSERVATIVE_SEEDS = (20261207, 20261208)


def build_golden_conservative() -> dict:
    """The ``golden-conservative.json`` payload."""
    cases: list[dict] = []

    for deck_size in _GOLDEN_DECKS:
        for label, strategy_p0, strategy_p1 in _GOLDEN_CONSERVATIVE_MATCHUPS:
            pairing = Pairing(
                pairing_index=0,
                strategy_p0=int(strategy_p0),
                strategy_p1=int(strategy_p1),
                deck_size=deck_size,
                first_attacker_regime="RULE_DERIVED",
            )
            info_p0, info_p1 = (int(mode) for mode in info_modes_for(pairing))
            for run_seed in _GOLDEN_CONSERVATIVE_SEEDS:
                cases.append(
                    _golden_case(
                        f"{label}-d{deck_size}-seed{run_seed}",
                        deck_size,
                        int(strategy_p0),
                        int(strategy_p1),
                        info_p0,
                        info_p1,
                        run_seed,
                        pairing_index=0,
                        game_index=0,
                    )
                )

    if len(cases) != 8:
        raise RuntimeError(f"golden-conservative has {len(cases)} cases, expected 8")
    return {"cases": cases}


# --- search vectors ----------------------------------------------------------

# Twenty fixed decisions sampled from real games, both arms, both decks. The
# positions are generated by a deterministic GREEDY driver so the fixture is
# reproducible without running a search to find the search positions.
_SEARCH_DECK_SIZES = (36, 52)
_SEARCH_BASE_SEED = 20261240
_SEARCH_GAMES_PER_DECK = 6
_SEARCH_VECTOR_TARGET = 20


def _search_candidates(deck_size: int) -> list[dict]:
    """Every distinct player-1 position of several GREEDY games, with both arms.

    Only the acting player's own stream matters: the search reads it for the
    particle draw and the shared deck shuffle and never writes it back, so the
    recorded position replays under either arm from the same state.
    """
    candidates: list[dict] = []
    seen: set[str] = set()

    for offset in range(_SEARCH_GAMES_PER_DECK):
        run_seed = _SEARCH_BASE_SEED + deck_size * 100 + offset
        state = setup_game(deck_size, GameStreams.from_parts(run_seed, offset, 0))
        steps = 0

        while int(state.winner) == EMPTY and steps < MAX_ACTIONS_PER_GAME:
            player = int(acting_player(state))
            if player == 1:
                canonical = canonical_state(state)
                key = json.dumps(canonical, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    # Each search mutates research telemetry, so the expected
                    # action is computed on a fresh copy of the recorded state.
                    particles_action = int(
                        choose_action(
                            _state_from_canonical(canonical),
                            1,
                            int(StrategyId.SEARCH_UNIFORM),
                            INFO_PARTICLES,
                        )
                    )
                    truth_action = int(
                        choose_action(
                            _state_from_canonical(canonical),
                            1,
                            int(StrategyId.SEARCH_INFORMED),
                            INFO_TRUTH,
                        )
                    )
                    candidates.append(
                        {
                            "state": canonical,
                            "particlesAction": particles_action,
                            "truthAction": truth_action,
                        }
                    )

            apply_action(
                state,
                int(choose_action(state, player, int(StrategyId.GREEDY), 0)),
                DEFAULT_SETTINGS,
            )
            steps += 1

        if steps >= MAX_ACTIONS_PER_GAME:
            raise RuntimeError(f"search corpus game {deck_size}/{offset} hit the action cap")

    if len(candidates) < 10:
        raise RuntimeError(
            f"search corpus for deck {deck_size} has only {len(candidates)} positions"
        )
    return candidates


def _even_picks(pool: list[dict], count: int) -> list[dict]:
    """A deterministic, evenly spread slice of `pool`, never shorter than `count`."""
    if len(pool) < count:
        raise RuntimeError(f"cannot pick {count} positions from a pool of {len(pool)}")
    stride = max(1, len(pool) // count)
    picked = pool[::stride][:count]
    index = 0
    while len(picked) < count:
        if pool[index] not in picked:
            picked.append(pool[index])
        index += 1
    return picked


def _vector_case(candidate: dict, info_mode: int, action: int, name: str) -> dict:
    state = candidate["state"]
    return {
        "name": name,
        "state": state,
        "infoMode": int(info_mode),
        "rngP1": state["rngP1"],
        "action": int(action),
    }


def _compact_pile_case(case: dict) -> dict:
    """A fixed state and particle set with the exact compact piles Python built.

    Pinning the particle set AND the shuffled piles makes the width, the shared
    order and the absence of padding one comparison, instead of inferring them
    from a winning action.
    """
    player = 1
    state = _state_from_canonical(case["state"])
    stream = np.uint64(int(case["state"]["rngP1"]))
    particles = _prior_particles(state, 1 - player, PARTICLE_COUNT, stream)
    decks = _deck_hypotheses(state, particles, player, stream)
    action = int(expectimax(state, player, particles, decks, WEIGHTS, SEARCH_DEPTH))
    if action != case["action"]:
        raise RuntimeError("compact-pile expectation disagrees with the recorded vector")

    return {
        "state": case["state"],
        "player": player,
        "rngState": str(int(stream)),
        "particles": [[int(card) for card in row] for row in particles],
        "decks": [[int(card) for card in row] for row in decks],
        "action": action,
    }


def build_search_vectors() -> dict:
    """The ``search-vectors.json`` payload.

    Five positions per arm per deck. One position where the two arms disagree is
    emitted under BOTH modes, which is the only direct evidence in the fixture
    that the arms are not the same function reading the same input.
    """
    pools = {deck_size: _search_candidates(deck_size) for deck_size in _SEARCH_DECK_SIZES}
    cases: list[dict] = []

    for deck_size in _SEARCH_DECK_SIZES:
        pool = pools[deck_size]
        differ = next(
            (c for c in pool if c["particlesAction"] != c["truthAction"]), None
        )
        others = [c for c in pool if c is not differ]
        picks = _even_picks(others, 4 if differ is not None else 5)
        particles_states = picks + ([differ] if differ is not None else [])
        truth_states = picks + ([differ] if differ is not None else [])

        for index, candidate in enumerate(particles_states):
            cases.append(
                _vector_case(
                    candidate,
                    INFO_PARTICLES,
                    candidate["particlesAction"],
                    f"particles-d{deck_size}-p{index:02d}",
                )
            )
        for index, candidate in enumerate(truth_states):
            cases.append(
                _vector_case(
                    candidate,
                    INFO_TRUTH,
                    candidate["truthAction"],
                    f"truth-d{deck_size}-p{index:02d}",
                )
            )

    if len(cases) != _SEARCH_VECTOR_TARGET:
        raise RuntimeError(
            f"search vectors has {len(cases)} cases, expected {_SEARCH_VECTOR_TARGET}"
        )

    states = {
        json.dumps(case["state"], sort_keys=True)
        for case in cases
        if case["infoMode"] == INFO_PARTICLES
    }
    truth_states = {
        json.dumps(case["state"], sort_keys=True)
        for case in cases
        if case["infoMode"] == INFO_TRUTH
    }
    if not states & truth_states:
        raise RuntimeError("search vectors contain no position under both arms")

    differing = [
        case
        for case in cases
        if any(
            other["state"] == case["state"]
            and other["infoMode"] != case["infoMode"]
            and other["action"] != case["action"]
            for other in cases
        )
    ]
    if not differing:
        raise RuntimeError("search vectors contain no position where the arms differ")

    return {"cases": cases, "compactPile": _compact_pile_case(cases[0])}


# --- golden search games -----------------------------------------------------

# Eight matrix games: each arm against GREEDY in both seats and both decks.
# Two more at 36 let the arms play each other in both directions. A search game
# costs roughly two orders of magnitude more than a GREEDY one, so one seed per
# case is enough; the fixture's job is parity, not statistics.
_SEARCH_GOLDEN_BASE_SEED = 20261210


def _search_golden_case(
    label: str,
    deck_size: int,
    strategy_p0: int,
    strategy_p1: int,
    seed_base: int,
) -> dict:
    """Play one search game, scanning seeds only to avoid a capped replay."""
    pairing = Pairing(
        pairing_index=0,
        strategy_p0=int(strategy_p0),
        strategy_p1=int(strategy_p1),
        deck_size=deck_size,
        first_attacker_regime="RULE_DERIVED",
    )
    info_p0, info_p1 = (int(mode) for mode in info_modes_for(pairing))

    for attempt in range(6):
        run_seed = seed_base + attempt
        case = _golden_case(
            f"{label}-d{deck_size}-seed{run_seed}",
            deck_size,
            int(strategy_p0),
            int(strategy_p1),
            info_p0,
            info_p1,
            run_seed,
            pairing_index=0,
            game_index=0,
        )
        if case["winner"] != EMPTY:
            return case

    raise RuntimeError(f"{label} at {deck_size} did not finish in six seeds")


def build_golden_search() -> dict:
    """The ``golden-search.json`` payload: ten complete search games."""
    cases: list[dict] = []
    index = 0

    for deck_size in _GOLDEN_DECKS:
        for arm, label in (
            (int(StrategyId.SEARCH_UNIFORM), "uniform"),
            (int(StrategyId.SEARCH_INFORMED), "informed"),
        ):
            cases.append(
                _search_golden_case(
                    f"{label}-greedy",
                    deck_size,
                    arm,
                    int(StrategyId.GREEDY),
                    _SEARCH_GOLDEN_BASE_SEED + index * 10,
                )
            )
            index += 1
            cases.append(
                _search_golden_case(
                    f"greedy-{label}",
                    deck_size,
                    int(StrategyId.GREEDY),
                    arm,
                    _SEARCH_GOLDEN_BASE_SEED + index * 10,
                )
            )
            index += 1

    for strategy_p0, strategy_p1, label in (
        (
            int(StrategyId.SEARCH_INFORMED),
            int(StrategyId.SEARCH_UNIFORM),
            "informed-uniform",
        ),
        (
            int(StrategyId.SEARCH_UNIFORM),
            int(StrategyId.SEARCH_INFORMED),
            "uniform-informed",
        ),
    ):
        cases.append(
            _search_golden_case(
                label,
                36,
                strategy_p0,
                strategy_p1,
                _SEARCH_GOLDEN_BASE_SEED + index * 10,
            )
        )
        index += 1

    if len(cases) != 10:
        raise RuntimeError(f"golden-search has {len(cases)} cases, expected 10")
    if len({case["name"] for case in cases}) != 10:
        raise RuntimeError("golden-search case names are not distinct")
    if any(case["winner"] == EMPTY for case in cases):
        raise RuntimeError("a golden-search game hit the round cap")
    return {"cases": cases}


# --- golden suits games ------------------------------------------------------

# Six games, one seed scanned per case only to avoid a capped replay. SUITS
# against GREEDY in both seats and both decks proves the mode works at both hand
# sizes; the two 36-card duels place SUITS against the uniform search arm in
# both directions, so the two priors are compared inside one game rather than
# only on fixed vectors.
_SUITS_GOLDEN_BASE_SEED = 20261220


def build_golden_suits() -> dict:
    """The ``golden-suits.json`` payload: six complete SUITS games."""
    cases: list[dict] = []
    index = 0

    for deck_size in _GOLDEN_DECKS:
        for strategy_p0, strategy_p1, label in (
            (int(StrategyId.SUITS), int(StrategyId.GREEDY), "suits-greedy"),
            (int(StrategyId.GREEDY), int(StrategyId.SUITS), "greedy-suits"),
        ):
            cases.append(
                _search_golden_case(
                    label,
                    deck_size,
                    strategy_p0,
                    strategy_p1,
                    _SUITS_GOLDEN_BASE_SEED + index * 10,
                )
            )
            index += 1

    for strategy_p0, strategy_p1, label in (
        (int(StrategyId.SUITS), int(StrategyId.SEARCH_UNIFORM), "suits-uniform"),
        (int(StrategyId.SEARCH_UNIFORM), int(StrategyId.SUITS), "uniform-suits"),
    ):
        cases.append(
            _search_golden_case(
                label,
                36,
                strategy_p0,
                strategy_p1,
                _SUITS_GOLDEN_BASE_SEED + index * 10,
            )
        )
        index += 1

    if len(cases) != 6:
        raise RuntimeError(f"golden-suits has {len(cases)} cases, expected 6")
    if len({case["name"] for case in cases}) != 6:
        raise RuntimeError("golden-suits case names are not distinct")
    if any(case["winner"] == EMPTY for case in cases):
        raise RuntimeError("a golden-suits game hit the round cap")
    return {"cases": cases}


def build_core() -> dict:
    """The ``core.json`` payload."""
    check_production_settings()
    settings = get_settings()

    strategy_modes = {}
    for strategy_id in registered_ids():
        pairing = Pairing(
            pairing_index=0,
            strategy_p0=int(strategy_id),
            strategy_p1=int(strategy_id),
            deck_size=36,
            first_attacker_regime="RULE_DERIVED",
        )
        strategy_modes[str(int(strategy_id))] = int(info_modes_for(pairing)[0])

    return {
        "constants": {
            "handTarget": HAND_TARGET,
            "throwinCap": THROWIN_CAP,
            "maxRedeals": MAX_REDEALS,
            "maxRounds": MAX_ROUNDS,
            "searchDepth": SEARCH_DEPTH,
            "particleCount": PARTICLE_COUNT,
            # The weights the search engine actually uses, and the frozen vector
            # they were selected as. They are asserted equal above.
            "evalWeights": [float(weight) for weight in WEIGHTS],
            "selectedWeights": [float(weight) for weight in SELECTED_WEIGHTS],
            "highRank": HIGH_RANK,
            "memoryPly": MEMORY_PLY,
            "softPenaltyLambda": settings.soft_penalty_lambda,
            "throwinDefenseRanks": settings.throwin_defense_ranks,
        },
        "strategyModes": strategy_modes,
        "rngVectors": {
            "nextBelow": _next_below_vectors(),
            "mixSeed3": _mix_seed3_vectors(),
            "gameStreams": _game_stream_vectors(),
        },
        "dealVectors": _deal_vectors(),
    }


def write_fixtures(out_dir: Path) -> None:
    """Write every fixture file this module owns into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dump(out_dir / "core.json", build_core())
    dump(out_dir / "rules.json", build_rules_cases())
    dump(out_dir / "golden-basic.json", build_golden_basic())
    dump(out_dir / "particles.json", build_particle_vectors())
    dump(out_dir / "golden-conservative.json", build_golden_conservative())
    dump(out_dir / "search-vectors.json", build_search_vectors())
    dump(out_dir / "golden-search.json", build_golden_search())
    dump(out_dir / "suits-vectors.json", build_suit_vectors())
    dump(out_dir / "golden-suits.json", build_golden_suits())


def main() -> None:
    write_fixtures(ROOT / "site" / "tests" / "fixtures")


if __name__ == "__main__":
    main()
