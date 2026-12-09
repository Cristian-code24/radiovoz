from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import requests


WEATHER_CODES = {
    0: "Despejado",
    1: "Mayormente despejado",
    2: "Parcialmente nublado",
    3: "Nublado",
    45: "Niebla",
    48: "Niebla con escarcha",
    51: "Llovizna ligera",
    53: "Llovizna moderada",
    55: "Llovizna intensa",
    56: "Llovizna helada ligera",
    57: "Llovizna helada intensa",
    61: "Lluvia ligera",
    63: "Lluvia moderada",
    65: "Lluvia intensa",
    66: "Lluvia helada ligera",
    67: "Lluvia helada intensa",
    71: "Nevada ligera",
    73: "Nevada moderada",
    75: "Nevada intensa",
    77: "Granizo pequeño",
    80: "Chubascos ligeros",
    81: "Chubascos moderados",
    82: "Chubascos violentos",
    85: "Chubascos de nieve ligeros",
    86: "Chubascos de nieve intensos",
    95: "Tormenta",
    96: "Tormenta con granizo ligero",
    99: "Tormenta con granizo intenso",
}


@dataclass(frozen=True)
class WeatherSnapshot:
    temperature_c: float
    humidity_percent: int
    feels_like_c: float
    condition: str
    observed_at: str


class WeatherService:
    def __init__(
        self,
        cache_path: Path,
        latitude: float,
        longitude: float,
        city: str,
        timeout_seconds: int = 8,
    ) -> None:
        self.cache_path = cache_path
        self.latitude = latitude
        self.longitude = longitude
        self.city = city
        self.timeout_seconds = timeout_seconds

    def fetch_current(self) -> WeatherSnapshot:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": self.latitude,
                "longitude": self.longitude,
                "current": (
                    "temperature_2m,relative_humidity_2m,"
                    "apparent_temperature,weather_code"
                ),
                "timezone": "auto",
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        current = payload["current"]
        snapshot = WeatherSnapshot(
            temperature_c=float(current["temperature_2m"]),
            humidity_percent=int(
                Decimal(str(current["relative_humidity_2m"])).quantize(
                    Decimal("1"), rounding=ROUND_HALF_UP
                )
            ),
            feels_like_c=float(current["apparent_temperature"]),
            condition=WEATHER_CODES.get(int(current["weather_code"]), "Estado no disponible"),
            observed_at=str(current["time"]),
        )
        self._write_cache(snapshot)
        return snapshot

    def cached_current(self) -> WeatherSnapshot | None:
        try:
            payload: dict[str, Any] = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if "snapshot" in payload:
                if (
                    float(payload["latitude"]) != self.latitude
                    or float(payload["longitude"]) != self.longitude
                ):
                    return None
                payload = payload["snapshot"]
            return WeatherSnapshot(**payload)
        except FileNotFoundError:
            return None
        except OSError as error:
            raise RuntimeError(f"No se pudo leer la caché meteorológica: {error}") from error
        except (json.JSONDecodeError, TypeError, ValueError, KeyError) as error:
            raise RuntimeError(f"La caché meteorológica está dañada: {error}") from error

    def _write_cache(self, snapshot: WeatherSnapshot) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.cache_path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(
                {
                    "latitude": self.latitude,
                    "longitude": self.longitude,
                    "snapshot": asdict(snapshot),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary_path.replace(self.cache_path)

    @staticmethod
    def describe_cache_age(snapshot: WeatherSnapshot) -> str:
        try:
            observed = datetime.fromisoformat(snapshot.observed_at)
            return f"último dato: {observed:%Y-%m-%d %H:%M}"
        except ValueError:
            return f"último dato: {snapshot.observed_at}"
