"""Typed restraint specifications for the configuration boundary."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _RestraintBase(BaseModel):
    """Shared fields and validation policy for restraint specifications."""

    model_config = ConfigDict(extra="forbid")
    _zm_field_count: ClassVar[int] = 0

    value: float = Field(allow_inf_nan=False)
    weight: float = Field(gt=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_zm_selectors(self) -> Self:
        """Require all Z-matrix selectors for the restraint's atoms or none."""
        if self._zm_field_count == 0:
            return self
        values = [
            getattr(self, f"zm{index}") for index in range(1, self._zm_field_count + 1)
        ]
        specified = [
            value is not None and not (isinstance(value, str) and value == "")
            for value in values
        ]
        if any(specified) and not all(specified):
            raise ValueError(
                "Provide Z-matrix selectors for every atom of the restraint or for none"
            )
        return self


class DistanceRestraint(_RestraintBase):
    """Restraint on the separation between two atoms in Angstroms."""

    _zm_field_count: ClassVar[int] = 2
    type: Literal["distance"] = "distance"
    atom1: int | str
    atom2: int | str
    zm1: int | str | None = None
    zm2: int | str | None = None


class AngleRestraint(_RestraintBase):
    """Restraint on the angle between two bond vectors, in degrees."""

    _zm_field_count: ClassVar[int] = 4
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

    _zm_field_count: ClassVar[int] = 4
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
