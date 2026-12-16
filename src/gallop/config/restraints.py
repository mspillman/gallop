"""Typed restraint specifications for the configuration boundary."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class _RestraintBase(BaseModel):
    """Shared fields and validation policy for restraint specifications."""

    model_config = ConfigDict(extra="forbid")

    value: float
    weight: float = Field(gt=0.0)


class DistanceRestraint(_RestraintBase):
    """Restraint on the separation between two atoms in Angstroms."""

    type: Literal["distance"] = "distance"
    atom1: int | str
    atom2: int | str
    zm1: int | str | None = None
    zm2: int | str | None = None


class AngleRestraint(_RestraintBase):
    """Restraint on the angle between two bond vectors, in degrees."""

    type: Literal["angle"] = "angle"
    atom1: int | str
    atom2: int | str
    atom3: int | str
    atom4: int | str
    zm1: int | str | None = None
    zm2: int | str | None = None
    zm3: int | str | None = None
    zm4: int | str | None = None


class TorsionRestraint(_RestraintBase):
    """Restraint on a four-atom torsion angle, in degrees."""

    type: Literal["torsion"] = "torsion"
    atom1: int | str
    atom2: int | str
    atom3: int | str
    atom4: int | str
    zm1: int | str | None = None
    zm2: int | str | None = None
    zm3: int | str | None = None
    zm4: int | str | None = None


Restraint = Annotated[
    DistanceRestraint | AngleRestraint | TorsionRestraint,
    Field(discriminator="type"),
]
