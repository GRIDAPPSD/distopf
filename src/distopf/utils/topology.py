"""Topology diagnostics for voltage-variable connectivity."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import pandas as pd


_SWING_BUS_TYPES = frozenset(("SWING", "SWING_FREE", "IN"))


def _parse_phases(value: object) -> list[str]:
    """Parse standard and triplex phase strings into phase labels."""
    phases = str(value)
    if "s1" in phases or "s2" in phases:
        parsed = []
        if "s1" in phases:
            parsed.append("s1")
        if "s2" in phases:
            parsed.append("s2")
        return parsed
    return list(phases)


def find_unconstrained_bus_phases(
    bus_data: pd.DataFrame,
    branch_data: pd.DataFrame,
    swing_bus_types: Iterable[str] = _SWING_BUS_TYPES,
) -> pd.DataFrame:
    """Find bus-phase voltage variables with no incoming voltage equation.

    LinDistFlow creates one voltage variable for every ``(bus id, phase)`` in
    ``bus_data``. A non-swing variable receives a voltage-drop equation only
    when its phase appears on a branch entering that bus. Regulator branches
    are included automatically because they are still represented in
    ``branch_data``. Center-tap transformer secondary phases are likewise
    handled by their ``s1`` and ``s2`` branch phases.

    Parameters
    ----------
    bus_data : pandas.DataFrame
        Must contain ``id``, ``phases``, and optionally ``name`` and
        ``bus_type``.
    branch_data : pandas.DataFrame
        Must contain ``tb`` and ``phases``.
    swing_bus_types : iterable of str, default=("SWING", "SWING_FREE", "IN")
        Bus types whose voltage is fixed by the swing-voltage equations.

    Returns
    -------
    pandas.DataFrame
        Rows with ``id``, ``name``, ``phase``, and ``incoming_phases`` for
        bus-phase variables that are not reached by a voltage equality.
    """
    required_columns = {"id", "phases"}
    missing = required_columns - set(bus_data.columns)
    if missing:
        raise ValueError(f"bus_data is missing required columns: {sorted(missing)}")
    missing = {"tb", "phases"} - set(branch_data.columns)
    if missing:
        raise ValueError(f"branch_data is missing required columns: {sorted(missing)}")

    incoming_phases: defaultdict[int, set[str]] = defaultdict(set)
    for row in branch_data.itertuples(index=False):
        incoming_phases[int(row.tb)].update(_parse_phases(row.phases))

    swing_types = set(swing_bus_types)
    records = []
    for row in bus_data.itertuples(index=False):
        if getattr(row, "bus_type", None) in swing_types:
            continue
        bus_id = int(row.id)
        incoming = incoming_phases[bus_id]
        for phase in _parse_phases(row.phases):
            if phase not in incoming:
                records.append(
                    {
                        "id": bus_id,
                        "name": getattr(row, "name", bus_id),
                        "phase": phase,
                        "incoming_phases": "".join(sorted(incoming)),
                    }
                )

    return pd.DataFrame(records, columns=["id", "name", "phase", "incoming_phases"])


def is_open(status: object) -> bool:
    """True for a branch ``status`` of "OPEN" (out of service)."""
    return str(status).strip().upper() == "OPEN"


def closed_branches(branch_data: pd.DataFrame) -> pd.DataFrame:
    """Branches in service: rows whose ``status`` is not "OPEN"."""
    if "status" not in branch_data.columns:
        return branch_data
    return branch_data.loc[~branch_data["status"].map(is_open)]


def require_radial(branch_data: pd.DataFrame) -> None:
    """Raise ``ValueError`` if the closed branches contain a loop.

    Distribution power flow (FBS, LinDistFlow, BranchFlow) needs a radial
    network. Branches are added in table order; a branch whose ends are
    already connected closes a loop and is named in the error, as
    ``name (from_name -> to_name)``. Branches with ``status == "OPEN"`` are
    out of service and ignored.
    """
    parent: dict = {}

    def root(bus):
        parent.setdefault(bus, bus)
        while parent[bus] != bus:
            parent[bus] = parent[parent[bus]]
            bus = parent[bus]
        return bus

    closing = []
    for row in closed_branches(branch_data).itertuples(index=False):
        from_root, to_root = root(row.fb), root(row.tb)
        if from_root == to_root:
            name = getattr(row, "name", "")
            closing.append(f"{name} ({row.from_name} -> {row.to_name})")
        else:
            parent[from_root] = to_root
    if closing:
        raise ValueError(
            f"branch_data is not a tree: {len(closing)} loop(s), closed by "
            f"{', '.join(closing)}. Open one branch of each loop (e.g. a normally "
            "open tie switch that the model defines as closed) with open_lines."
        )


__all__ = [
    "closed_branches",
    "find_unconstrained_bus_phases",
    "is_open",
    "require_radial",
]
