"""태양광 관측값 및 예측 API. 시각은 한국 표준시(KST)의 시간 구간 라벨."""

from typing import Literal

from data import weather
from data.daily_features import (
    CORE_COLUMNS,
    SEQ_LEN,
    parse_timestamp,
    validate_sequence,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DailyPoint(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    timestamp: str
    region: Literal["제주"] = "제주"
    generation_mwh: float = Field(ge=0)
    capacity_mw: float = Field(gt=0)
    temperature: float
    humidity: float = Field(ge=0, le=100)
    # 풍속이 필요한 모델인지는 예측할 때 확인한다.
    wind_speed: float | None = Field(default=None, ge=0)
    cloud_cover: float = Field(ge=0, le=10)

    @field_validator("timestamp")
    @classmethod
    def timestamp_is_daily(cls, value):
        return parse_timestamp(value).isoformat()


class TargetForecast(BaseModel):
    """예측 대상일의 예보. 생략하면 서버에 저장된 예보를 쓴다."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    forecast_temperature: float
    forecast_humidity: float
    forecast_wind_speed: float
    forecast_cloud_cover: float
    forecast_radiation: float

    @model_validator(mode="after")
    def within_physical_range(self):
        weather.validate_point(self.model_dump())
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sequence: list[DailyPoint] = Field(min_length=SEQ_LEN, max_length=SEQ_LEN)
    target_forecast: TargetForecast | None = None

    @model_validator(mode="after")
    def continuous_days(self):
        validate_sequence([r.model_dump() for r in self.sequence], columns=CORE_COLUMNS)
        return self


class PredictResponse(BaseModel):
    predicted_generation_mwh: float
    target_timestamp: str
    region: str
    model_version: str
    prediction_id: str
    input_end_timestamp: str
    issued_at: str
    forecast_context: str
    monitoring_eligible: bool
    exclusion_reason: str | None


class BatchTestResponse(BaseModel):
    dataset_sha256: str
    predictions: list[float]
    records: list[dict]
    drift_check: dict


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: Literal["normal", "drift"]
    start_timestamp: str = "2024-04-28T00:00:00"

    @field_validator("start_timestamp")
    @classmethod
    def timestamp_is_daily(cls, value):
        return parse_timestamp(value).isoformat()


class RollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(pattern=r"^[1-9][0-9]{0,8}$")
