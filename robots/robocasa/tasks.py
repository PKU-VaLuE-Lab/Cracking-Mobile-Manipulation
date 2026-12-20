"""Canonical RoboCasa365 composite task registries and evaluation seed presets.

Matches *Cracking Mobile Manipulation: From Failure Diagnosis to Agentic Robot
System* (Table 12 and Appendix C) and the 32 RoboCasa365 target composite tasks
used for Subtask VLA co-training.
"""
from __future__ import annotations

#: 20 mobile-manipulation composite tasks evaluated in the paper (Table 12).
MOBILE_MANIPULATION_20: tuple[str, ...] = (
    "ArrangeBreadBasket",
    "BreadSelection",
    "DeliverStraw",
    "GarnishPancake",
    "GatherTableware",
    "GetToastedBread",
    "HeatKebabSandwich",
    "MakeIceLemonade",
    "PackIdenticalLunches",
    "PortionHotDogs",
    "RecycleBottlesByType",
    "ScrubCuttingBoard",
    "SearingMeat",
    "SeparateFreezerRack",
    "SetUpCuttingStation",
    "StackBowlsCabinet",
    "SteamInMicrowave",
    "StirVegetables",
    "StoreLeftoversInBowl",
    "WaffleReheat",
)

#: All 32 RoboCasa365 target composite tasks (matching mixtures.py).
COMPOSITE_ALL_32: tuple[str, ...] = (
    "ArrangeBreadBasket",
    "ArrangeTea",
    "BreadSelection",
    "CategorizeCondiments",
    "CuttingToolSelection",
    "DeliverStraw",
    "GarnishPancake",
    "GatherTableware",
    "GetToastedBread",
    "HeatKebabSandwich",
    "KettleBoiling",
    "LoadDishwasher",
    "MakeIceLemonade",
    "PackIdenticalLunches",
    "PanTransfer",
    "PortionHotDogs",
    "PreSoakPan",
    "PrepareCoffee",
    "RecycleBottlesByType",
    "RinseSinkBasin",
    "ScrubCuttingBoard",
    "SearingMeat",
    "SeparateFreezerRack",
    "SetUpCuttingStation",
    "StackBowlsCabinet",
    "SteamInMicrowave",
    "StirVegetables",
    "StoreLeftoversInBowl",
    "WaffleReheat",
    "WashFruitColander",
    "WashLettuce",
    "WeighIngredients",
)

#: Remaining 12 RoboCasa365 target composite tasks outside MOBILE_MANIPULATION_20.
TABLETOP_COMPOSITE_12: tuple[str, ...] = tuple(
    task for task in COMPOSITE_ALL_32 if task not in set(MOBILE_MANIPULATION_20)
)

#: Canonical evaluation seed sets.
DEV_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
HELDOUT_SEEDS: tuple[int, ...] = (100, 101, 102, 103, 104)
SINGLE_EVAL_SEED: int = 42

TASK_SUITES: dict[str, tuple[str, ...]] = {
    "mobile20": MOBILE_MANIPULATION_20,
    "tabletop12": TABLETOP_COMPOSITE_12,
    "composite32": COMPOSITE_ALL_32,
}


def resolve_task_suite(spec: str) -> list[str]:
    """Resolve a suite alias (``mobile20`` / ``composite32`` / ``tabletop12``)
    or comma-separated task names into an ordered list of RoboCasa task names.
    """
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("Task specification must be non-empty.")
    if raw in TASK_SUITES:
        return list(TASK_SUITES[raw])
    tasks = [part.strip() for part in raw.split(",") if part.strip()]
    if not tasks:
        raise ValueError(f"No valid task names parsed from {spec!r}.")
    return tasks
