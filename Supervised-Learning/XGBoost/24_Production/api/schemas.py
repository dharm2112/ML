from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tenure_months: int | None = Field(ge=0, le=10**12)
    monthly_charge: float | None = Field(ge=0, le=10**12)
    support_calls: int | None = Field(ge=0, le=10**12)
    contract: Literal["monthly", "annual", "two_year"] | None

    @model_validator(mode="after")
    def check_observed(self):
        if all(value is None for value in self.model_dump().values()):
            raise ValueError("At least one observation is required")
        return self


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[Customer] = Field(min_length=1, max_length=500)
