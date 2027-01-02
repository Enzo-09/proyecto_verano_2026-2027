"""Fixtures compartidas por toda la suite."""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture(autouse=True)
def _sin_wikipedia_en_vivo(monkeypatch: pytest.MonkeyPatch) -> None:
    """La etapa 01 no consulta Wikipedia en los tests: el resultado dependería de la red y del artículo del día.

    Para probar con datos externos, pasar `fact_pack_fetcher` o llamar a `src.fact_pack` con un cliente propio.
    """
    stage_script = importlib.import_module("src.stages.01_script")
    monkeypatch.setattr(stage_script, "fetch_wikipedia_fact_pack", lambda *args, **kwargs: None)
