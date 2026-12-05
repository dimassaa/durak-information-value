"""Export the browser-parity fixtures from the real Python engine.

Task 2 writes one file, ``core.json``: the constants the JavaScript mirror stamps,
the production strategy-to-information-mode map, RNG vectors, and deal vectors.
Later tasks extend this module with rules, golden-game, particle, and policy
fixtures, reusing :func:`canonical_state` as the single state serializer.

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

from durak.config import get_settings  # noqa: E402
from durak.evaluation import (  # noqa: E402
    HIGH_RANK,
    SELECTED_WEIGHTS,
)
from durak.opponent import MEMORY_PLY  # noqa: E402
from durak.rng import (  # noqa: E402
    GameStreams,
    RngStream,
    game_stream_states,
    mix_seed3,
    next_u64,
)
from durak.rules import (  # noqa: E402
    HAND_TARGET,
    MAX_REDEALS,
    MAX_ROUNDS,
    THROWIN_CAP,
    setup_game,
)
from durak.runner import info_modes_for  # noqa: E402
from durak.strategies import registered_ids  # noqa: E402
from durak.strategies.search_policy import (  # noqa: E402
    PARTICLE_COUNT,
    SEARCH_DEPTH,
    WEIGHTS,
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


def main() -> None:
    write_fixtures(ROOT / "site" / "tests" / "fixtures")


if __name__ == "__main__":
    main()
