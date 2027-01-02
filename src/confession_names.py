"""Nombres prohibidos de `confesiones_venganza`: qué nombres se sugieren a los prompts y cómo se reemplazan sin LLM.

El gate bloquea los nombres de `script.banned_names`, pero si uno entra en el outline o en la `CastBible`, el redactor y
cada reparación lo vuelven a escribir porque la ficha lo manda (caso `20270102_002`: "Juan" abortó el job).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel

from src.dialogue_voices import Gender, guess_name_gender
from src.script_guards import (
    _CASE_SENSITIVE_SINGLE_BANNED_NAMES,
    _COMMON_GIVEN_NAMES_ES_EN,
    DEFAULT_BANNED_LLM_NAMES,
    _strip_accents_lower_guard,
)

ModelT = TypeVar("ModelT", bound=BaseModel)

SUGGESTED_NAMES: dict[Gender, tuple[str, ...]] = {
    "F": ("Sofía", "Valeria", "Camila", "Lucía", "Paula", "Elena", "Daniela", "Carolina", "Julieta", "Natalia"),
    "M": ("Tomás", "Martín", "Diego", "Nicolás", "Lucas", "Julián", "Andrés", "Gabriel", "Ramiro", "Esteban"),
}

_NAME = r"(?-i:[A-ZÁÉÍÓÚÑ][a-záéíóúüñ]+)"
_TITLE_RE = re.compile(r"^(?:Dra?\.|Doctora?|Sra?\.|Señora?|Lic\.)\s+", re.IGNORECASE)
# "Consultoría JR" no es una persona: lo reescribe el LLM, porque cambiarlo por un nombre rompería la frase.
_COMPANY_RE = re.compile(r"^(?:consultor|empresa|compa[ñn][ií]a|grupo|corporaci|estudio|bufete|abogados|despacho)", re.IGNORECASE)
_fold = _strip_accents_lower_guard


def map_strings(value: Any, transform: Callable[[str], str]) -> Any:
    """Aplica `transform` a cada texto de una estructura JSON, sin tocar las claves."""
    if isinstance(value, str):
        return transform(value)
    if isinstance(value, list):
        return [map_strings(item, transform) for item in value]
    if isinstance(value, dict):
        return {key: map_strings(item, transform) for key, item in value.items()}
    return value


class BannedNameReplacer:
    """Reemplaza cada nombre prohibido siempre por el mismo nombre libre del pool, respetando el género.

    `aliases` recuerda lo ya reemplazado: la misma instancia da el mismo nombre en la ficha y en todas las escenas.
    """

    def __init__(self, banned_names: Sequence[str], *, seed: str = "", protected_text: str = "") -> None:
        self.banned = list(dict.fromkeys([*banned_names, *DEFAULT_BANNED_LLM_NAMES]))
        people = {_TITLE_RE.sub("", name).strip() for name in self.banned if not _COMPANY_RE.match(name)}
        singles = {name for name in people if name and " " not in name}
        # Un nombre que trae el tema pedido por el usuario no se cambia: la tarjeta diría uno y la historia otro.
        title_words = {_fold(word) for word in re.findall(r"\w+", protected_text)}
        self.protected = sorted(name for name in singles if _fold(name) in title_words)
        self._singles = {_fold(name) for name in singles} - title_words
        full = sorted((n for n in people if " " in n and not {_fold(w) for w in n.split()} & title_words), key=len, reverse=True)
        # Mayúsculas igual que el detector: indistintas, salvo en los nombres que también son palabras comunes ("aria").
        self._full_re = re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, full)) or '(?!)'})(?!\w)", re.IGNORECASE)
        alternatives = "|".join(
            re.escape(n) if n.casefold() in _CASE_SENSITIVE_SINGLE_BANNED_NAMES else f"(?i:{re.escape(n)})"
            for n in sorted(singles)
            if _fold(n) in self._singles
        )
        self._single_re = re.compile(
            rf"(?:(?P<given>{_NAME})\s+)?(?<!\w)(?P<name>{alternatives or '(?!)'})(?!\w)(?:\s+(?P<next>{_NAME}))?"
        )
        self._offset = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
        self.aliases: dict[str, str] = {}

    def suggestions(self) -> dict[Gender, list[str]]:
        """Pool sin prohibidos, rotado por job para que todos los videos no usen los mismos dos nombres."""
        pools: dict[Gender, list[str]] = {}
        for gender, names in SUGGESTED_NAMES.items():
            free = [name for name in names if _fold(name) not in self._singles]
            start = self._offset % len(free) if free else 0
            pools[gender] = free[start:] + free[:start]
        return pools

    def prompt_variables(self) -> dict[str, str]:
        pools = self.suggestions()
        return {
            "banned_names": ", ".join(f'"{name}"' for name in self.banned),
            "suggested_names": f"mujeres: {', '.join(pools['F'])}; hombres: {', '.join(pools['M'])}",
        }

    def _alias(self, name: str, used: set[str], genders: Mapping[str, Gender]) -> str:
        key = _fold(name)
        if key not in self.aliases:
            taken = used | {_fold(alias) for alias in self.aliases.values()}
            pool = self.suggestions()[genders.get(key) or guess_name_gender(name)]
            self.aliases[key] = next((item for item in pool if _fold(item) not in taken), pool[0])
        return self.aliases[key]

    def replace(
        self, texts: Sequence[str], *, genders: Mapping[str, Gender] | None = None, known_text: str = ""
    ) -> list[str]:
        """Devuelve `texts` sin nombres prohibidos. `known_text` aporta otros nombres del elenco que no se pueden repetir."""
        used = {_fold(word) for text in (*texts, known_text) for word in re.findall(_NAME, text)}

        def _full(match: re.Match[str]) -> str:
            first = match.group(0).split()[0]  # "Elena Vásquez" -> "Elena"; "Juan Pérez" -> el alias de "Juan"
            return self._alias(first, used, genders or {}) if _fold(first) in self._singles else first

        def _single(match: re.Match[str]) -> str:
            given, following = match["given"], match["next"]
            if given == "San":
                return match.group(0)
            keeps_next = following is not None and following.casefold() not in _COMMON_GIVEN_NAMES_ES_EN
            tail = f" {following}" if keeps_next else ""  # "Juan Carlos" es una sola persona
            if given is not None and given.casefold() in _COMMON_GIVEN_NAMES_ES_EN and _fold(given) not in self._singles:
                return f"{given}{tail}"  # "Mateo Vance", "Luis Juan": ya tiene otro nombre
            lead = f"{given} " if given is not None else ""
            return f"{lead}{self._alias(match['name'], used, genders or {})}{tail}"

        return [self._single_re.sub(_single, self._full_re.sub(_full, text)) for text in texts]

    def replace_in_model(self, model: ModelT, *, genders: Mapping[str, Gender] | None = None, known_text: str = "") -> ModelT:
        """Lo mismo sobre todos los textos de un modelo; devuelve el mismo objeto si no había nada que cambiar."""
        payload = model.model_dump(mode="json")
        texts: list[str] = []
        map_strings(payload, lambda text: texts.append(text) or text)
        replaced = iter(self.replace(texts, genders=genders, known_text=known_text))
        cleaned = map_strings(payload, lambda _text: next(replaced))
        return model if cleaned == payload else type(model).model_validate(cleaned)


def confession_name_genders(source: Any) -> dict[str, Gender]:
    """Género declarado de protagonista y antagonista, por nombre de pila."""
    genders: dict[str, Gender] = {}
    for role in ("protagonist", "antagonist"):
        name, gender = getattr(source, f"{role}_name", None), getattr(source, f"{role}_gender", None)
        if name and gender:
            genders[_fold(_TITLE_RE.sub("", name).split()[0])] = gender
    return genders
