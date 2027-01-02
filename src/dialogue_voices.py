"""Quién habla y con qué tono en cada réplica de `confesiones_venganza`.

Las etiquetas del guion (`[VOZ_FEMENINA]`, …) no alcanzan: faltan en muchas réplicas y a veces marcan una del propio
narrador. Acá manda la atribución (`respondí`, `me dijo Ana`) y la etiqueta solo desempata. El resultado es el mismo
texto con etiquetas internas `[REPLICA_n]` y, por cada una, la voz y la prosodia con que se sintetiza.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from src.confession_coherence import resolve_protagonist_gender
from src.models import CharacterAge, DialogueEmotion, GenderVoices, Scene, SpeechProsody, TTSConfig
from src.providers.tts import VoiceFallback, resolve_voice_gender
from src.tts_text_normalizer import DIALOGUE_VOICE_TAG_RE

Gender = Literal["F", "M"]

MAX_PITCH_SHIFT_HZ = 25

_NAME = r"(?-i:[A-ZÁÉÍÓÚÑ][a-záéíóúüñ]+)"
_TAG = DIALOGUE_VOICE_TAG_RE.pattern
_LINE_RE = re.compile(
    rf"(?P<tag>{_TAG})?(?P<quote>\"[^\"\n]+\"|“[^”\n]+”|«[^»\n]+»)|(?P<bare_tag>{_TAG})(?P<bare>[^\n.!?\"“«\[]+[.!?]?)",
    re.IGNORECASE,
)

_FIRST_PERSON = (
    r"dije|respondí|pregunté|contesté|insistí|repliqué|grité|solté|espeté|susurré|murmuré|agregué|añadí|repetí|exclamé|"
    r"bromeé|reclamé|interrumpí|admití|confesé|supliqué|rogué|ordené|advertí|comenté|aseguré|ironicé|continué|escribí|"
    r"expliqué|pedí|envié|mandé|recordé|aclaré|sentencié|pensé|mentí|corté|anuncié"
)
_THIRD_PERSON = (
    r"dijo|dijeron|respondió|preguntó|contestó|insistió|replicó|gritó|soltó|espetó|susurró|murmuró|agregó|añadió|repitió|"
    r"exclamó|bromeó|reclamó|interrumpió|admitió|confesó|suplicó|rogó|ordenó|advirtió|presionó|comentó|acusó|aseguró|"
    r"ironizó|continuó|escribió|explicó|pidió|envió|mandó|recordó|aclaró|sentenció|comenzó|decía|sollozó|amenazó|"
    r"anunció|reprendió|defendió|intervino|se\s+burló|se\s+rió|(?:oí|escuché)\s+decir"
)
_CLITICS = r"(?:(?:me|te|le|les|nos|se|lo|la)\s+){0,2}"
_FIRST_RE = re.compile(rf"\b(?:{_FIRST_PERSON})\b", re.IGNORECASE)
_THIRD_RE = re.compile(rf"\b(?:{_THIRD_PERSON})\b", re.IGNORECASE)
_AFTER_RE = re.compile(
    rf"[\s,.;:…—–-]*{_CLITICS}(?:(?P<first>{_FIRST_PERSON})|(?P<third>{_THIRD_PERSON}))\b", re.IGNORECASE
)
_INCOMING_RE = re.compile(
    r"\b(?:recibí|llegó|leí|vi|dejó)\b[^.!?]*\b(?:mensaje|correo|audio|nota|whatsapp|mail|carta)\b", re.IGNORECASE
)

# Parentesco u oficio -> (género, edad aproximada)
_ROLES: dict[str, tuple[Gender, CharacterAge]] = {
    "hermana": ("F", "adulto"), "hermano": ("M", "adulto"), "madre": ("F", "mayor"), "padre": ("M", "mayor"),
    "mamá": ("F", "mayor"), "papá": ("M", "mayor"), "suegra": ("F", "mayor"), "suegro": ("M", "mayor"),
    "abuela": ("F", "mayor"), "abuelo": ("M", "mayor"), "tía": ("F", "mayor"), "tío": ("M", "mayor"),
    "madrastra": ("F", "mayor"), "padrastro": ("M", "mayor"), "hija": ("F", "joven"), "hijo": ("M", "joven"),
    "sobrina": ("F", "joven"), "sobrino": ("M", "joven"), "nieta": ("F", "joven"), "nieto": ("M", "joven"),
    "esposa": ("F", "adulto"), "esposo": ("M", "adulto"), "marido": ("M", "adulto"), "novia": ("F", "adulto"),
    "novio": ("M", "adulto"), "exnovia": ("F", "adulto"), "exnovio": ("M", "adulto"), "exesposa": ("F", "adulto"),
    "exesposo": ("M", "adulto"), "prima": ("F", "adulto"), "primo": ("M", "adulto"), "cuñada": ("F", "adulto"),
    "cuñado": ("M", "adulto"), "amiga": ("F", "adulto"), "amigo": ("M", "adulto"), "jefa": ("F", "adulto"),
    "jefe": ("M", "adulto"), "compañera": ("F", "adulto"), "compañero": ("M", "adulto"), "socia": ("F", "adulto"),
    "socio": ("M", "adulto"), "vecina": ("F", "adulto"), "vecino": ("M", "adulto"), "abogada": ("F", "adulto"),
    "abogado": ("M", "adulto"), "directora": ("F", "adulto"), "director": ("M", "adulto"),
}  # fmt: skip
_ROLE_RE = re.compile(rf"\b(?:{'|'.join(sorted(_ROLES, key=len, reverse=True))})\b", re.IGNORECASE)
_BOSS_RE = re.compile(r"\b(?:ceo|jef[ea]|director[a]?|gerente|dueñ[oa]|supervisor[a]?)\b", re.IGNORECASE)
_AGE_RE = re.compile(r"\b(\d{1,2})\s+años\b")
_FEMALE_NAMES_WITHOUT_A = frozenset(
    "abigail abril ángeles beatriz belén carmen consuelo dolores elizabeth ester esther flor guadalupe inés irene isabel "
    "jazmín leonor lourdes luz mabel marisol mercedes milagros miriam monserrat nicole noemí paz pilar raquel rocío rosario "
    "ruth sol soledad yamile zoe ines belen rocio noemi jazmin ashley jennifer karen margaret mary nancy rachel sarah susan "
    "claire emily hannah betty".split()
)
_MALE_NAMES_WITH_A = frozenset("luca bautista borja nicola joshua garcía garcia".split())
_SELF_NAME_RE = re.compile(rf"\b(?:soy|me\s+llamo|mi\s+nombre\s+es)\s+(?P<name>{_NAME})", re.IGNORECASE)

# El orden importa: gana el primero que aparece en la acotación
_EMOTION_RES: tuple[tuple[DialogueEmotion, re.Pattern[str]], ...] = tuple(
    (emotion, re.compile(pattern, re.IGNORECASE))
    for emotion, pattern in (
        ("quebrado", r"quebrad|temblor|temblando|sollo[zc]|llor(?:ando|ó|é)|lágrimas|suplic|supliqu|hilo de voz"),
        (
            "burlon",
            r"\bburl|sarc[aá]s|ir[oó]ni|mofa|\bsorna\b|carcajada|condescend|desprecio|desdén|sonrisa (?:torcida|falsa|cínica)|"
            r"\bse rió\b|riéndose",
        ),
        ("enojado", r"\bgrit|furios|enoj|\brabia\b|\bira\b|\bespet[óé]|bram[óé]|rugi|exaltad|acusatorio|hostil|\bexplot[óé]"),
        ("frio", r"\bfr[ií]o\b|\bfría\b|fríamente|frialdad|\bsec[oa]\b|secamente|cortante|helad|tajante|sin emoción|sin rodeos|amenaz"),
        ("susurro", r"susurr|en voz baja|murmur|al oído"),
    )
)


@dataclass(frozen=True, slots=True)
class DialogueCue:
    """Cómo se sintetiza una réplica. `strong` pide pausa dramática antes y después."""

    voice: str
    speaker: str
    speed_factor: float = 1.0
    pitch_hz: int = 0
    volume_pct: int = 0
    emotion: DialogueEmotion | None = None
    strong: bool = False


@dataclass(frozen=True, slots=True)
class _Character:
    key: str
    gender: Gender
    age: CharacterAge = "adulto"


_NARRATOR = _Character("narrador", "F")  # centinela: la voz del narrador no depende de este género


def guess_name_gender(name: str) -> Gender:
    first = name.split()[0].casefold()
    if first in _FEMALE_NAMES_WITHOUT_A:
        return "F"
    return "F" if first.endswith("a") and first not in _MALE_NAMES_WITH_A else "M"


def _describe(name: str, description: str, declared: str | None = None) -> _Character:
    role = _ROLE_RE.search(description or "")
    role_gender, age = _ROLES[role.group(0).lower()] if role else (None, "adulto")
    if years := _AGE_RE.search(description or ""):
        value = int(years.group(1))
        age = "joven" if value < 20 else "mayor" if value >= 55 else "adulto"
    gender = declared if declared in ("F", "M") else role_gender or guess_name_gender(name)
    return _Character(name.split()[0], gender, age)  # type: ignore[arg-type]


class _Cast:
    """Personajes que hablan, en orden de aparición. El antagonista va primero."""

    def __init__(self, scenes: Sequence[Scene], cast_bible: Any | None) -> None:
        texts = [DIALOGUE_VOICE_TAG_RE.sub("", scene.narration_text) for scene in scenes]
        full_text = "\n".join(texts)
        self.characters: dict[str, _Character] = {}
        self.role_owner: dict[str, str] = {}
        self.narrator_gender = resolve_protagonist_gender(cast_bible)
        narrator = str(getattr(cast_bible, "protagonist_name", None) or "")
        self_name = _SELF_NAME_RE.search(re.sub(r"\"[^\"\n]*\"", "", full_text))
        self.narrator_name = (narrator or (self_name["name"] if self_name else "")).split(" ")[0]

        self.antagonist: _Character | None = None
        antagonist_name = str(getattr(cast_bible, "antagonist_name", None) or "")
        if antagonist_name:
            relation = str(getattr(cast_bible, "antagonist_relation", "") or "")
            self.antagonist = _describe(antagonist_name, relation, getattr(cast_bible, "antagonist_gender", None))
            self._add(self.antagonist, relation)
        for raw in getattr(cast_bible, "supporting_characters", None) or ():
            name, _, role = str(raw).partition("(")
            if name.strip():
                self._add(_describe(name, role), role)
        for match in re.finditer(rf"\b(?:{_THIRD_PERSON})\s+(?P<name>{_NAME})", full_text, re.IGNORECASE):
            self._add(_describe(match["name"], self._introduction(match["name"], full_text)), "")

    def _add(self, character: _Character, relation: str) -> None:
        if character.key == self.narrator_name or character.key in self.characters:
            return
        self.characters[character.key] = character
        if role := _ROLE_RE.search(relation):
            self.role_owner.setdefault(role.group(0).lower(), character.key)
        if _BOSS_RE.search(relation):
            self.role_owner.setdefault("jefa" if character.gender == "F" else "jefe", character.key)

    @staticmethod
    def _introduction(name: str, text: str) -> str:
        """`mi suegra Carmen` / `Carmen, mi suegra`: el parentesco pegado al nombre."""
        roles = _ROLE_RE.pattern
        match = re.search(rf"\b(?:mi|su|nuestr[oa])\s+({roles}),?\s+{name}\b|\b{name},\s+(?:mi|su|un|una)\s+({roles})", text)
        return next((g for g in match.groups() if g), "") if match else ""

    def find(self, text: str) -> _Character | None:
        """Último personaje nombrado en `text`, por nombre o por parentesco."""
        found: list[tuple[int, _Character]] = []
        for key, character in self.characters.items():
            found += [(m.start(), character) for m in re.finditer(rf"\b{re.escape(key)}\b", text)]
        for match in re.finditer(rf"\b(?:mi|su)\s+(?P<role>{_ROLE_RE.pattern})", text, re.IGNORECASE):
            found.append((match.start(), self._by_role(match["role"].lower())))
        return max(found, key=lambda item: item[0])[1] if found else None

    def _by_role(self, role: str) -> _Character:
        owner = self.role_owner.get(role)
        return self.characters[owner] if owner else _Character(role, *_ROLES[role])

    def latest(self, text: str, gender: Gender | None) -> _Character | None:
        """Último mencionado de ese género; si no hay, el antagonista cuando corresponde."""
        candidates = {c.key: c for c in self.characters.values() if gender in (None, c.gender)}
        # `Carlos, que se ríe de las deudas de Ana, me llamó`: quien va detrás de una preposición no es el sujeto
        for lead in (r"(?<!\bde )(?<!\ba )(?<!\bcon )(?<!\bpor )(?<!\bsobre )(?<!\bcontra )", ""):
            positions = {
                key: max((m.start() for m in re.finditer(rf"{lead}\b{re.escape(key)}\b", text)), default=-1)
                for key in candidates
            }
            best = max(positions, key=positions.__getitem__, default=None)
            if best is not None and positions[best] >= 0:
                return candidates[best]
        if self.antagonist is not None and gender in (None, self.antagonist.gender):
            return self.antagonist
        return None

    def addressed(self, quote: str) -> str | None:
        """Nombre al que se le habla dentro de la réplica (`María, ¿tienes tiempo?`)."""
        for name in (self.narrator_name, *self.characters):
            if name and re.search(rf"(?:^|[,¡¿!?.…]\s*|\b[Hh]ola,?\s+){re.escape(name)}\s*(?=[,.!?…]|$)", quote):
                return name
        return None


def _tag_gender(tag: str | None, cast: _Cast) -> Gender | None:
    if tag is None:
        return None
    label = tag.upper()
    if "FEMENINA" in label:
        return "F"
    if "MASCULINA" in label:
        return "M"
    return cast.antagonist.gender if cast.antagonist is not None else None


def _subject(window: str, verb_end: int, verb_start: int, cast: _Cast) -> _Character | None:
    """Sujeto de un verbo de habla en tercera persona: detrás (`dijo Ana`) o delante (`Ana me dijo`)."""
    after = re.match(r"(?:,?\s+(?!a\s)[\wáéíóúñ]+){1,3}", window[verb_end:])
    if after and (found := cast.find(after.group(0))):
        return found
    before = re.split(r"[.!?;]", window[:verb_start])[-1]
    return cast.find(re.sub(rf"\ba\s+(?:{_NAME}|mi\s+\w+)", "", before))


def _clause_after(text: str) -> str:
    """Acotación que sigue a la cita, hasta el fin de la oración o la próxima cita."""
    return re.split(r"(?<=[.!?…])\s|[\"“«\[\n]", text, maxsplit=1)[0][:160]


def _clause_before(text: str) -> str:
    """Oración abierta que introduce la cita. Vacía si la anterior ya cerró y no termina en `:`."""
    line = re.split(r"[\n\"”»]", text)[-1].rstrip()
    if not line or line[-1] in ".!?":
        return ""
    return re.split(r"(?<=[.!?])\s+", line)[-1][-200:]


def _introduces(clause: str) -> bool:
    """`… me dijo: "…"` introduce una réplica; `envió un correo con el asunto "…"`, no."""
    if clause.endswith(":"):
        return True
    verbs = [*_FIRST_RE.finditer(clause), *_THIRD_RE.finditer(clause)]
    return bool(verbs) and len(clause) - max(v.end() for v in verbs) <= 12


def detect_emotion(attribution: str) -> DialogueEmotion | None:
    return next((emotion for emotion, pattern in _EMOTION_RES if pattern.search(attribution)), None)


def _iter_lines(text: str) -> Iterator[tuple[int, int, str, str | None]]:
    """`(inicio, fin, réplica, etiqueta)` de cada cita o tramo etiquetado, sin las palabras sueltas entre comillas."""
    for match in _LINE_RE.finditer(text):
        tag = match["tag"] or match["bare_tag"]
        line = (match["quote"] or match["bare"]).strip()
        inner = DIALOGUE_VOICE_TAG_RE.search(line)
        if inner:  # `"¿[VOZ_MASCULINA] María?`
            tag = tag or inner.group(0)
            line = DIALOGUE_VOICE_TAG_RE.sub("", line)
        yield match.start(), match.end(), line, tag


def _resolve_scene_lines(
    text: str, cast: _Cast
) -> list[tuple[int, int, str, _Character | None, DialogueEmotion | None]]:
    """Hablante y emoción por línea. `None` como hablante: comillas que no son diálogo."""
    resolved: list[tuple[int, int, str, _Character | None, DialogueEmotion | None]] = []
    turns: list[_Character] = []
    line_end = attribution_end = 0
    prev_emotion: DialogueEmotion | None = None
    for start, end, line, tag in _iter_lines(text):
        after, before = _clause_after(text[end:]), _clause_before(text[:start])
        history = DIALOGUE_VOICE_TAG_RE.sub("", text[:start])
        gender = _tag_gender(tag, cast)
        addressed = cast.addressed(line)
        speaker: _Character | None = None
        attribution = ""

        after_match = _AFTER_RE.match(after)
        if after_match:
            attribution = after
            if after_match["first"]:
                speaker = _NARRATOR
            else:
                speaker = _subject(after, after_match.end(), after_match.start("third"), cast)
        elif before and _introduces(before):
            firsts, thirds = list(_FIRST_RE.finditer(before)), list(_THIRD_RE.finditer(before))
            if firsts and (not thirds or firsts[-1].start() > thirds[-1].start()):
                speaker, attribution = _NARRATOR, before
            elif thirds:
                attribution = before
                speaker = _subject(before, thirds[-1].end(), thirds[-1].start(), cast)
            elif _INCOMING_RE.search(before):
                attribution = before
                speaker = cast.find(before)
        named = speaker is not None

        back_to_back = bool(turns) and not text[line_end:start].strip(" .,;")
        continues = (
            bool(turns) and not attribution and not back_to_back and not text[attribution_end:start].strip(" ")
        )
        is_sentence = len(line.split()) >= 4 and line.rstrip("\"”»")[-1:] in ".!?…"
        if not (tag or attribution or continues or addressed or is_sentence):
            resolved.append((start, end, line, None, None))
            continue

        if continues and gender in (None, cast.narrator_gender if turns[-1] is _NARRATOR else turns[-1].gender):
            # `"…", soltó Ana, cruzando los brazos. "Siempre tienes que tener la razón."`
            speaker = turns[-1]
        if speaker is None and back_to_back and turns[-1] is not _NARRATOR and gender is None:
            speaker = _NARRATOR  # réplica sin etiqueta pegada a la de otro personaje
        if addressed and not named:
            if addressed == cast.narrator_name and speaker in (None, _NARRATOR):
                speaker = cast.latest(history, gender) or _anonymous(gender)
            elif speaker is not None and speaker.key == addressed or speaker is None and addressed != cast.narrator_name:
                speaker = _NARRATOR
        if speaker is None and attribution:
            # `insistió` a secas: quien se nombró desde la última réplica o, si no, el interlocutor de la conversación
            others = [turn for turn in turns[-4:] if turn is not _NARRATOR and gender in (None, turn.gender)]
            if others and cast.find(text[line_end:start]) is None:
                speaker = others[-1]
        if speaker is None and (gender is not None or attribution):
            speaker = cast.latest(history, gender) or _anonymous(gender)
        if speaker is None:
            speaker = _NARRATOR

        emotion = detect_emotion(attribution)
        if emotion is None and continues and turns[-1] is speaker:
            emotion = prev_emotion
        resolved.append((start, end, line, speaker, emotion))
        turns.append(speaker)
        line_end = end
        attribution_end, prev_emotion = end + (len(after) if after_match else 0), emotion
    return resolved


def _anonymous(gender: Gender | None) -> _Character | None:
    return _Character("mujer" if gender == "F" else "hombre", gender) if gender else None


def resolve_gendered_tts(tts_cfg: TTSConfig, gender: Gender | None) -> TTSConfig:
    """Configuración de TTS con un narrador del género del protagonista.

    Una voz elegida a mano se respeta solo si ya es de ese género.
    """
    voices = tts_cfg.voices_by_gender.get(gender) if gender else None
    if voices is None:
        return tts_cfg
    if tts_cfg.uses_local_voice:
        # Con Kokoro habla el bloque local, que tiene que ser el de ese género
        return tts_cfg.model_copy(update={"voice": voices.narrator, "kokoro": voices.kokoro or tts_cfg.kokoro})
    if resolve_voice_gender(tts_cfg.voice) == gender:
        return tts_cfg.model_copy(update={"kokoro": voices.kokoro or tts_cfg.kokoro})
    if tts_cfg.provider == "kokoro" and voices.kokoro is not None:
        return tts_cfg.model_copy(update={"voice": voices.kokoro.voice_spec, "kokoro": voices.kokoro})
    return tts_cfg.model_copy(update={"voice": voices.narrator, "kokoro": voices.kokoro or tts_cfg.kokoro})


def _secondary_pool(voices: GenderVoices, tts_cfg: TTSConfig) -> list[str]:
    pool = voices.kokoro_secondary if tts_cfg.provider == "kokoro" else voices.secondary
    return [voice for voice in pool if voice.lower() != tts_cfg.effective_voice.lower()]


def build_voice_fallbacks(tts_cfg: TTSConfig) -> dict[str, VoiceFallback]:
    """Reserva de cada voz de Edge: del mismo género y distinta de la del narrador y de las demás, si alcanzan."""
    fallbacks: dict[str, VoiceFallback] = {}
    for voices in tts_cfg.voices_by_gender.values():
        pool = [v for v in voices.secondary if v.lower() != tts_cfg.voice.lower()]
        for idx, voice in enumerate(pool):
            fallbacks[voice.lower()] = VoiceFallback(
                edge_voice=pool[(idx + 1) % len(pool)] if len(pool) > 1 else None,
                kokoro_voice=voices.kokoro_secondary[idx % len(voices.kokoro_secondary)] if voices.kokoro_secondary else None,
            )
    return fallbacks


def _combine(base: float, prosodies: Sequence[SpeechProsody | None]) -> tuple[float, int, int]:
    speed, pitch, volume = base, 0, 0
    for prosody in prosodies:
        if prosody is not None:
            speed *= prosody.speed_factor
            pitch += prosody.pitch_hz
            volume += prosody.volume_pct
    return round(speed, 4), max(-MAX_PITCH_SHIFT_HZ, min(MAX_PITCH_SHIFT_HZ, pitch)), volume


def assign_dialogue_voices(
    scenes: Sequence[Scene],
    cast_bible: Any | None,
    tts_cfg: TTSConfig,
) -> tuple[list[Scene], dict[str, DialogueCue]]:
    """Escenas con etiquetas internas `[REPLICA_n]` y la voz de cada una.

    `tts_cfg` ya trae la voz del narrador (`resolve_gendered_tts`). Las réplicas neutras del narrador quedan sin
    etiqueta: se leen de corrido con la narración.
    """
    cast = _Cast(scenes, cast_bible)
    pools: Mapping[str, list[str]] = {
        gender: _secondary_pool(voices, tts_cfg) for gender, voices in tts_cfg.voices_by_gender.items()
    }
    assigned: dict[str, str] = {}
    counters: dict[str, int] = {}

    def _voice_for(character: _Character) -> str:
        if character.key not in assigned:
            pool = pools.get(character.gender) or [tts_cfg.effective_voice]
            index = counters.get(character.gender, 0)
            counters[character.gender] = index + 1
            assigned[character.key] = pool[index % len(pool)]
        return assigned[character.key]

    if cast.antagonist is not None:
        _voice_for(cast.antagonist)

    cues: dict[str, DialogueCue] = {}
    result: list[Scene] = []
    for scene_idx, scene in enumerate(scenes):
        text = scene.narration_text
        pieces: list[str] = []
        cursor = 0
        for start, end, line, speaker, emotion in _resolve_scene_lines(text, cast):
            pieces.append(text[cursor:start])
            cursor = end
            if speaker is None or (speaker is _NARRATOR and emotion is None):
                # El tramo sin comillas conserva el espacio que separaba la etiqueta
                pieces.append(line)
                continue
            is_narrator = speaker is _NARRATOR
            speed, pitch, volume = _combine(
                1.0,
                [
                    tts_cfg.emotion_prosody.get(emotion) if emotion else None,
                    None if is_narrator else tts_cfg.age_prosody.get(speaker.age),
                ],
            )
            tag = f"REPLICA_{len(cues) + 1}"
            cues[tag] = DialogueCue(
                voice=tts_cfg.effective_voice if is_narrator else _voice_for(speaker),
                speaker=speaker.key,
                speed_factor=speed,
                pitch_hz=pitch,
                volume_pct=volume,
                emotion=emotion,
                # La frase del antagonista en el gancho es la humillación que mueve la historia
                strong=emotion is not None or (scene_idx == 0 and speaker is cast.antagonist),
            )
            pieces.append(f"[{tag}]{line}")
        pieces.append(text[cursor:])
        result.append(scene.model_copy(update={"narration_text": "".join(pieces)}))
    return result, cues
