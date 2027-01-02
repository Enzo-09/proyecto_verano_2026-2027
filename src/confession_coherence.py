"""Auditoría determinista de coherencia narrativa de `confesiones_venganza`.

Corre dentro de `run_script_console_qa_gate`, es decir, al cerrar la etapa de guion, antes del TTS y antes del render.
Cada detector devuelve hallazgos bloqueantes; `apply_confession_coherence_fixes` corrige sin LLM los casos que tienen una
única corrección posible (género, puntuación del diálogo, evento ambiguo) para no gastar una reescritura en ellos.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from src.script_guards import (
    _CAST_ROLE_GROUPS,
    _COMMON_GIVEN_NAMES_ES_EN,
    _OPENING_SENTENCE_RE,
    ConfessionPlotIssue,
    _cast_role_group,
    _declared_cast_roles,
    _strip_accents_lower_guard,
    normalize_spanish_dialogue_quotes,
    resolve_confession_scene_role,
)
from src.tts_text_normalizer import split_sentences_safe, strip_dialogue_voice_tags

ProtagonistGender = Literal["F", "M"]

CONFESSION_COHERENCE_CATEGORIES: frozenset[str] = frozenset(
    {
        "confession_gender_mismatch",
        "confession_hook_repetition",
        "confession_illogical_hook",
        "confession_abrupt_introduction",
        "confession_cliche_company",
        "confession_unintroduced_character",
        "confession_channel_contradiction",
        "confession_ambiguous_event",
        "confession_broken_dialogue",
    }
)

# `(?-i:…)`: la mayúscula inicial cuenta también en los patrones con `IGNORECASE`.
_NAME = r"(?-i:[A-ZÁÉÍÓÚÑ][a-záéíóúüñ]+)"
_VOICE_TAG = r"\[VOZ_\w+\]\s*"
_QUOTE_SPAN_RE = re.compile(r'"[^"\n]*"|«[^»\n]*»|“[^”\n]*”')


def _outside_quotes(text: str, transform: Callable[[str], str]) -> str:
    """Aplica `transform` solo a lo que dice quien narra, sin tocar las citas."""
    result: list[str] = []
    cursor = 0
    for span in _QUOTE_SPAN_RE.finditer(text):
        result += [transform(text[cursor : span.start()]), span.group(0)]
        cursor = span.end()
    return "".join([*result, transform(text[cursor:])])


def _blank_quotes(text: str) -> str:
    """Vacía las citas conservando las posiciones."""
    return _QUOTE_SPAN_RE.sub(lambda m: '"' + " " * (len(m.group(0)) - 2) + '"', text)


def _narration(scene: Any) -> str:
    return normalize_spanish_dialogue_quotes(strip_dialogue_voice_tags(str(getattr(scene, "narration_text", "") or "")))


def _compact(text: str, limit: int = 130) -> str:
    cleaned = " ".join(text.split())
    return cleaned if len(cleaned) <= limit else cleaned[:limit].rsplit(" ", 1)[0] + "…"


# --- Género de quien narra ----------------------------------------------------------------------------


def resolve_protagonist_gender(cast_bible: Any | None) -> ProtagonistGender | None:
    """`F` o `M` según la ficha; `None` si no hay ficha."""
    declared = getattr(cast_bible, "protagonist_gender", None)
    if declared in ("F", "M"):
        return declared
    return {"female": "F", "male": "M"}.get(str(getattr(cast_bible, "narrator_gender", "") or ""))  # type: ignore[return-value]


def confession_aita_phrase(gender: ProtagonistGender | None) -> str:
    """Comienzo de la pregunta de apertura concordado con quien narra."""
    return "¿Soy la mala" if gender == "F" else "¿Soy el malo"


_AITA_PHRASE_RE = re.compile(
    r"\b(?P<verb>soy|fui|ser[eé])(?P<yo>\s+yo)?\s+(?:el|la)\s+(?P<noun>mal|villan)[oa]\b"
    r"(?!\s+(?:persona|influencia|pareja|compañía|noticia|hij|herman|madre|padre))",
    re.IGNORECASE,
)
_ADVERB = r"(?:muy|tan|más|un\s+poco|bastante|casi|ya|también|todavía|demasiado|ahí|allí|[a-záéíóú]+mente)"
_NARRATOR_STATE_RE = re.compile(
    r"\b(?:estoy|estuve|soy|fui|sigo|(?:me\s+)?quedé|me\s+(?:sentí|siento|sentía|encontré|encontraba|vi|veía|puse|fui|desperté)|"
    r"yo\s+(?:estaba|era)|terminé|acabé|seguí|amanecí|volví|llegué|salí|he\s+(?:sido|estado))"
    rf"(?:\s+{_ADVERB}){{0,2}}\s+"
    r"(?P<adj>[a-záéíóúñ]{2,}(?:ad|id)[oa]|(?:sol|content|hart|segur|tont|list|furios|nervios|tranquil|cieg|celos|orgullos|"
    r"muert|ingenu|sord|mud|loc|enferm|quiet|frí|seri|rot|sincer|honest|dispuest|devuelt|expuest)[oa])\b",
    re.IGNORECASE,
)
_NOT_AN_ADJECTIVE = frozenset(
    "demasiado demasiada enseguida vestido cuidado sentido comida salida entrada partido mercado sábado pasado apellido "
    "pedido marido llamada bebida medida".split()
)


def _wrong_gender_states(text: str, gender: ProtagonistGender) -> list[re.Match[str]]:
    wrong = "o" if gender == "F" else "a"
    hits = []
    for m in _NARRATOR_STATE_RE.finditer(text):
        adj = m["adj"].lower()
        if adj[-1] != wrong or adj in _NOT_AN_ADJECTIVE:
            continue
        # "Fui solo a decírselo": ahí `solo` es adverbio.
        if adj == "solo" and not re.match(r"\s*(?:[.,;:!?]|$)|\s+en\s+(?:mi|la|casa)\b", text[m.end() :]):
            continue
        hits.append(m)
    return hits


def find_narrator_gender_mismatches(text: str, gender: ProtagonistGender | None) -> list[str]:
    """Frases de quien narra (fuera de las citas) cuyo género no concuerda con el declarado."""
    if gender is None:
        return []
    narrated = _blank_quotes(normalize_spanish_dialogue_quotes(text or ""))
    wrong = "o" if gender == "F" else "a"
    hits = [m.group(0) for m in _AITA_PHRASE_RE.finditer(narrated) if m.group(0)[-1].lower() == wrong]
    hits += [m.group(0) for m in _wrong_gender_states(narrated, gender)]
    return list(dict.fromkeys(hits))


def align_narrator_gender(text: str, gender: ProtagonistGender | None) -> str:
    """Hace concordar "¿Soy el malo…?" y los adjetivos en primera persona con el género declarado."""
    if gender is None or not text:
        return text

    def _phrase(m: re.Match[str]) -> str:
        fixed = f"{m['verb']}{m['yo'] or ''} {'la' if gender == 'F' else 'el'} {m['noun']}{'a' if gender == 'F' else 'o'}"
        return fixed.upper() if m.group(0).isupper() else fixed

    def _fix(segment: str) -> str:
        segment = _AITA_PHRASE_RE.sub(_phrase, segment)
        for m in reversed(_wrong_gender_states(segment, gender)):
            vowel = "a" if gender == "F" else "o"
            segment = segment[: m.end() - 1] + (vowel.upper() if m["adj"].isupper() else vowel) + segment[m.end() :]
        return segment

    return _outside_quotes(text, _fix)


# --- Gancho -------------------------------------------------------------------------------------------

_HOOK_STOPWORDS = frozenset(
    """
    para como cuando donde desde hasta despues antes porque entre sobre tras luego frente delante todo toda todos todas
    este esta esto estos estas ella ellos ellas quien tambien solo haber habia habian hice hizo hacer haberle
    descubri descubrir enterarme entere supe dijo decir segun contra hacia nunca siempre malo mala fuera
    """.split()
)
MIN_REPEATED_HOOK_KEYWORDS = 2


def _hook_keywords(text: str) -> dict[str, str]:
    """`{raíz: palabra}`: "humilló" y "humillación" cuentan como la misma."""
    words = re.findall(r"[a-zñ]{4,}", _strip_accents_lower_guard(text))
    return {w[:5]: w for w in words if w not in _HOOK_STOPWORDS}


def opening_question(text: str) -> str | None:
    """La pregunta del gancho, si está en las 3 primeras oraciones."""
    sentences = [m.group(0) for _, m in zip(range(3), _OPENING_SENTENCE_RE.finditer(text or ""))]
    sentence = next((s for s in sentences if "?" in s), None)
    return sentence and sentence[: sentence.index("?") + 1]


def find_hook_repetition(title: str, text: str) -> list[str]:
    """Palabras clave del título de la tarjeta que la pregunta de apertura vuelve a decir (vacío si son menos de 2)."""
    question = opening_question(text)
    if not title or question is None:
        return []
    in_title, in_question = _hook_keywords(title), _hook_keywords(question)
    repeated = [word for stem, word in in_question.items() if stem in in_title]
    return repeated if len(repeated) >= MIN_REPEATED_HOOK_KEYWORDS else []


_DISCOVERY = r"\b(?:descubr(?:í|ir|imos|iera)|(?:me\s+enter[eé]|enterarme)(?:\s+de)?|supe|saber)\s+que\b"
_ILLOGICAL_DISCOVERY_RE = re.compile(
    rf"{_DISCOVERY}[^.?!;\"]{{0,80}}?\b(?:me|nos)\s+(?:hab[ií]an?\s+|estaban?\s+)?"
    r"(?:(?:humill|insult|ridiculiz|abofete|golpe|avergonz|escupi|empuj)\w+|grit(?:ó|aba|ado|ando)\b"
    r"|(?:dijo|llamó|dejó|echó|trató|dicho|llamado|dejado|echado|tratado)\b(?=[^.?!;\"]*\b(?:frente\s+a|delante\s+de|en\s+mi\s+cara)\b))"
    r"[^.?!;\"]*",
    re.IGNORECASE,
)
# Lo que pasó sin que quien narra lo presenciara sí se puede descubrir.
_BEHIND_BACK_RE = re.compile(
    r"\b(?:espaldas|secreto|chats?|grupo\s+de|mensajes?|audios?|redes|video|correos?|foro|publicaci[oó]n)\b", re.IGNORECASE
)


def find_illogical_discoveries(text: str) -> list[str]:
    """"Descubrí que me humilló frente a todos": nadie descubre algo que le hicieron en la cara."""
    narrated = _blank_quotes(normalize_spanish_dialogue_quotes(text or ""))
    return [_compact(m.group(0)) for m in _ILLOGICAL_DISCOVERY_RE.finditer(narrated) if not _BEHIND_BACK_RE.search(m.group(0))]


# --- Presentación de quien narra ----------------------------------------------------------------------

_SELF_NAME_RE = re.compile(rf"\b(?:[Ss]oy|[Mm]e\s+llamo|[Mm]i\s+nombre\s+es)\s+(?P<name>{_NAME})")
_SELF_AGE_RE = re.compile(r"\b[Tt]engo\s+(?:\d{2}|[a-záéíóú]+(?:\s+y\s+[a-záéíóú]+)?)\s+años\b|,\s+\d{2}\s+años\b")
_SELF_JOB_RE = re.compile(r"\b(?:[Ss]oy\s+(?:un[oa]?\s+)?[a-záéíóúñ]{4,}|[Tt]rabajo\s+(?:como|en|de|para)|de\s+profesión)\b")
_MAX_CV_RUN_WORDS = 22


def find_cv_introductions(text: str) -> list[str]:
    """Nombre, edad y profesión de corrido: "Soy María, tengo 28 años y soy ingeniera en…"."""
    sentences = split_sentences_safe(_blank_quotes(normalize_spanish_dialogue_quotes(text or "")))
    for size in (1, 2, 3):
        for start in range(len(sentences) - size + 1):
            run = " ".join(sentences[start : start + size])
            if size > 1 and len(run.split()) > _MAX_CV_RUN_WORDS:
                continue
            if all(pattern.search(run) for pattern in (_SELF_NAME_RE, _SELF_AGE_RE, _SELF_JOB_RE)):
                return [_compact(run)]
    return []


_CLICHE_SURNAME = r"(?:G[oó]mez|P[eé]rez|Garc[ií]a|L[oó]pez|Rodr[ií]guez|Mart[ií]nez|Hern[aá]ndez|Gonz[aá]lez|Fern[aá]ndez|S[aá]nchez)"
_COMPANY_WORD = (
    r"(?:Abogados|Bufete|Despacho|Estudio|Consultor[ií]a|Consultora|Constructora|Inmobiliaria|Grupo|Empresas?|Corporaci[oó]n|"
    r"Industrias|Contadores|Seguros|Firma)"
)
_CLICHE_COMPANY_RE = re.compile(
    rf"\b{_COMPANY_WORD}(?:\s+(?:Jur[ií]dico|Contable|Legal|de|y))?\s+{_CLICHE_SURNAME}\b"
    rf"|\b{_CLICHE_SURNAME}\s+(?:(?:&|y|e)\s+(?:Asociad[oa]s|Hijos|Hermanos|C[ií]a\.?)|{_COMPANY_WORD})(?!\w)"
)


def find_cliche_companies(text: str) -> list[str]:
    """Empresas de relleno: un rubro más uno de los apellidos más comunes ("Abogados Gómez")."""
    return list(dict.fromkeys(m.group(0) for m in _CLICHE_COMPANY_RE.finditer(text or "")))


# --- Personajes sin presentar -------------------------------------------------------------------------

_EXTRA_ROLE_WORDS = (
    "director directora gerente gerenta dueno duena ceo supervisor supervisora cliente clienta profesor profesora doctor doctora "
    "licenciado licenciada ingeniero ingeniera arquitecto arquitecta enfermero enfermera ninera recepcionista padrino madrina "
    "testigo juez jueza portero conserje cajero cajera mesero mesera administrador administradora agente asesor asesora consultor "
    "consultora invitado invitada companeros amigos mejor bebe nino nina mellizo melliza gemelo gemela"
).split()
_ROLE_WORDS = frozenset(_CAST_ROLE_GROUPS) | (frozenset(_EXTRA_ROLE_WORDS) - {"mejor"})
# Nombres que también son un mes, una ciudad, una marca o un sustantivo: solo cuentan si la ficha los declara.
_AMBIGUOUS_NAMES = frozenset("abril mercedes santiago rosa victoria milagros gloria luz sol paz salvador franco valentín valentin".split())
_ROLE_MODIFIER = (
    r"(?:\s+(?:mayor|menor|gemel[oa]|mellizo|melliza|polític[oa]|íntim[oa]|cercan[oa]|general|legal|"
    r"del?\s+(?!(?:mi|su|tu|nuestr[oa])s?\b)[a-záéíóúñ]+(?:\s+[a-záéíóúñ]+){0,2}|en\s+[a-záéíóúñ]+))*"
)
_ROLE_BEFORE_RE = re.compile(
    rf"(?P<role>[a-záéíóúñ]+){_ROLE_MODIFIER}\s*[,:]?\s*(?:(?:que\s+)?se\s+llam(?:a|aba)\s+)?(?:{_NAME}\.?\s+)?$", re.IGNORECASE
)
_NAMING_BEFORE_RE = re.compile(
    r"\b(?:(?:me|se)\s+llam(?:o|a|aba)|llamad[oa]|mi\s+nombre\s+es|soy|un[oa]?\s+tal(?:\s+de)?|Dra?\.|Doctora?|Licenciad[oa]|Señora?|"
    r"Don|Doña|(?:saliendo|casad[oa]|comprometid[oa]|casé|convivo|vivo|años|matrimonio|relación|noviazgo)\s+con)\s+$",
    re.IGNORECASE,
)
_ROLE_AFTER_RE = re.compile(
    rf"^(?:\s+{_NAME})?(?:\s*,\s*(?:que\s+(?:es|era)\s+)?|\s+(?:es|era|fue|había\s+sido|ha\s+sido)\s+)"
    r"(?:(?:el|la|un|una|mi|su|nuestro|nuestra|uno\s+de\s+mis|una\s+de\s+mis)\s+)?"
    r"(?:(?:mejor|gran|viej[oa]|antigu[oa]|propi[oa]|únic[oa]|otr[oa]|actual|futur[oa]|ex)\s+)?(?P<role>[a-záéíóúñ]+)",
    re.IGNORECASE,
)
_WORKPLACE_AFTER_RE = re.compile(
    rf"^(?:\s+{_NAME})?(?:\s*,\s*(?:(?:el|la)\s+)?del?\s+[a-záéíóúñ]+|\s*,?\s+(?:que\s+)?trabaj\w+\s+(?:conmigo|con|en|como|para)\b)"
)
_LATE_INTRO_RE = re.compile(
    r"^(?:Él\s+|Ella\s+)?(?:es|era|fue|somos|éramos|trabaj\w+|nos\s+conoc\w+|l[oa]\s+conoc\w+|crecimos)\b", re.IGNORECASE
)
_NEW_ROLE_RE = re.compile(r"\bun[oa]?\s+(?:[a-záéíóúñ]+\s+)?([a-záéíóúñ]+)", re.IGNORECASE)
_MY_ROLE_RE = re.compile(r"\b(?:mi|mis|nuestr[oa])\s+(?:propi[oa]\s+|mejor\s+|querid[oa]\s+)?([a-záéíóúñ]+)", re.IGNORECASE)


_TITLES = frozenset({"Dr", "Dra", "Sr", "Sra", "Lic", "Don", "Doña", "Señor", "Señora"})


def _is_role(word: str) -> bool:
    return _strip_accents_lower_guard(word) in _ROLE_WORDS


def _declared_names(cast_bible: Any | None) -> set[str]:
    raw = [str(getattr(cast_bible, "antagonist_name", "") or "")]
    raw += [re.split(r"[(:–—,]", str(item))[0] for item in getattr(cast_bible, "supporting_characters", ()) or ()]
    return {
        _strip_accents_lower_guard(tokens[0])
        for name in raw
        if (tokens := [t for t in re.findall(_NAME, name) if not _is_role(t) and t not in _TITLES])
    }


def _protagonist_names(texts: Sequence[str], cast_bible: Any | None) -> set[str]:
    names = {str(getattr(cast_bible, "protagonist_name", "") or "")}
    names |= {str(e.name) for e in getattr(cast_bible, "entities", ()) or () if e.role == "protagonista"}
    names |= {m["name"] for text in texts for m in _SELF_NAME_RE.finditer(_blank_quotes(text))}
    return {_strip_accents_lower_guard(token) for name in names for token in name.split()[:1]}


def find_unintroduced_characters(texts: Sequence[str], cast_bible: Any | None = None) -> list[tuple[int, str, str]]:
    """Ternas `(posición de la escena, nombre, oración)` de personajes cuya primera mención no dice quiénes son.

    Los nombres se comparan sin tildes: "Maria" es la misma que "María".

    Alcanza con el vínculo o el oficio pegado al nombre ("mi amigo Carlos", "Carlos, un compañero"), en la oración siguiente
    ("Era mi vecino"), o con que la narración ya haya hablado de "mi hermana" si la ficha dice que ese nombre es el suyo.
    """
    texts = [normalize_spanish_dialogue_quotes(strip_dialogue_voice_tags(text or "")) for text in texts]
    declared, own = _declared_names(cast_bible), _protagonist_names(texts, cast_bible)
    declared_roles = _declared_cast_roles(cast_bible) if cast_bible is not None else {}
    roles = {_strip_accents_lower_guard(name): role for name, role in declared_roles.items()}
    antagonist = _strip_accents_lower_guard((str(getattr(cast_bible, "antagonist_name", "") or "").split() or [""])[0])
    seen: set[str] = set(own)
    told: set[str] = set()  # palabras de vínculo que ya aparecieron como "mi ..."
    found: list[tuple[int, str, str]] = []

    def _known_by_role(name: str) -> bool:
        groups = {_cast_role_group(word) for word in told}
        declared_role, allowed = roles.get(name, ("", set()))
        if (allowed - {"otro"}) & groups:
            return True
        role_words = set(re.findall(r"[a-zñ]+", _strip_accents_lower_guard(declared_role)))
        if "otro" in allowed and role_words & told:
            return True
        # Ficha con un cargo sin vínculo reconocible ("CEO de la empresa"): alcanza con que ya se hablara de alguien.
        return name == antagonist and not allowed and any(_is_role(word) for word in told)

    for pos, text in enumerate(texts):
        blanked = _blank_quotes(text)
        sentences = split_sentences_safe(blanked)
        cursor = 0
        for idx, sentence in enumerate(sentences):
            start = blanked.find(sentence, cursor)
            cursor = max(cursor, start + len(sentence))
            literal = text[start : start + len(sentence)] if start >= 0 else sentence
            mentions = [
                m
                for m in re.finditer(_NAME, sentence)
                if _strip_accents_lower_guard(m.group(0)) in declared
                or (m.group(0).casefold() in _COMMON_GIVEN_NAMES_ES_EN and m.group(0).casefold() not in _AMBIGUOUS_NAMES)
            ]
            for m in mentions:
                name, before, after = m.group(0), sentence[: m.start()], sentence[m.end() :]
                key = _strip_accents_lower_guard(name)
                if key in seen:
                    continue
                if re.search(rf"(?:&|\b{_COMPANY_WORD}(?:\s+\w+)?)\s*$", before) or re.match(r"\s*&", after):
                    continue  # nombre de empresa
                first_name = re.search(rf"({_NAME})\s+$", before)
                if first_name and first_name[1].casefold() in _COMMON_GIVEN_NAMES_ES_EN:
                    continue  # segundo nombre de alguien
                seen.add(key)
                told |= {_strip_accents_lower_guard(w) for w in _MY_ROLE_RE.findall(before)}
                role_before, role_after = _ROLE_BEFORE_RE.search(before), _ROLE_AFTER_RE.match(after)
                following = sentences[idx + 1] if idx + 1 < len(sentences) else ""
                previous = sentences[idx - 1] if idx else ""
                introduced = (
                    (role_before is not None and _is_role(role_before["role"]))
                    or _NAMING_BEFORE_RE.search(before)
                    or (role_after is not None and _is_role(role_after["role"]))
                    or _WORKPLACE_AFTER_RE.match(after)
                    or (_LATE_INTRO_RE.match(re.sub(rf"^{name}\s+", "", following)) and any(_is_role(w) for w in re.findall(r"[^\W\d_]+", following)))
                    or any(_is_role(w) for w in _NEW_ROLE_RE.findall(previous))
                    or (not before.strip() and re.search(r"\b(?:Dra?|Sra?|Lic)\.$", previous.strip()))
                    or _known_by_role(key)
                )
                if not introduced:
                    found.append((pos, name, _compact(literal)))
            told |= {_strip_accents_lower_guard(w) for w in _MY_ROLE_RE.findall(sentence)}
    return found


# --- Canal de comunicación ----------------------------------------------------------------------------

_CALL_RE = re.compile(
    rf"\b(?:me|nos)\s+(?:volvió\s+a\s+llamar|llamó|telefoneó)(?:\s+{_NAME})?"
    r"(?=\s+(?:por\s+(?:whatsapp|teléfono|celular|videollamada|zoom)|al\s+(?:celular|teléfono|trabajo)|para|de\s+nuevo|otra\s+vez)\b|\s*[.,:;])"
    r"|\b(?:contest|atend)[éí]\s+(?:la|su)\s+llamada\b|\ben\s+(?:la|una|plena)\s+(?:video)?llamada\b",
    re.IGNORECASE,
)
_WRITTEN_RE = re.compile(
    r"\b(?:decía|ponía|rezaba|leía|leí)\s+(?:en\s+)?(?:el|su|aquel|ese|un)\s+(?:mensaje|texto|chat|correo)\b"
    r"|\b(?:el|su)\s+(?:mensaje|texto)\s+(?:decía|terminaba|venía)\b|\bemojis?\b|\bemoticon\w*|\bcaritas?\s+(?:sonrient|feli)\w+"
    r"|\"\s*,?\s*(?:me\s+)?(?:escribió|tecleó)\b",
    re.IGNORECASE,
)
_NEW_MESSAGE_RE = re.compile(
    r"\b(?:mand[óo]|envi[óo]|dej[óo]|llegó|recibí|colg\w+|no\s+(?:contest|atend)\w+|después|luego|más\s+tarde|minutos|al\s+rato|"
    r"antes|escribió\s+(?:por|un))\b",
    re.IGNORECASE,
)
_TEXTED_RE = re.compile(
    r"\b(?:me|nos)\s+(?:escribió|(?:mandó|envió)\s+un\s+(?:mensaje|whatsapp|texto|correo))\b(?!\s+de\s+(?:voz|audio))", re.IGNORECASE
)
_SPOKEN_RE = re.compile(
    r"\b(?:gritó|susurró|murmuró|colgó)\b|\bcon\s+(?:(?:una?|su|la)\s+)?(?:voz|tono\s+de\s+voz)\b|\botro\s+lado\s+de\s+la\s+línea\b",
    re.IGNORECASE,
)
_NEW_ENCOUNTER_RE = re.compile(
    r"\b(?:llam\w+|contest\w+|atend\w+|audios?|nota\s+de\s+voz|llegu?[éó]|apareci\w+|entr[éó]|vino|después|luego|cuando|encontr\w+|"
    r"sali\w+|salí|puerta|al\s+día|esa\s+(?:noche|tarde)|horas?|minutos)\b",
    re.IGNORECASE,
)
_CHANNEL_WINDOW = 260


def find_channel_contradictions(text: str) -> list[str]:
    """Una llamada que se lee como mensaje escrito ("me llamó…", "decía el mensaje con emojis"), o al revés."""
    unified = normalize_spanish_dialogue_quotes(strip_dialogue_voice_tags(text or ""))
    hits: list[str] = []
    for paragraph in unified.split("\n"):
        narrated = _blank_quotes(paragraph)
        for starts, clashes, bridges in (
            (_CALL_RE, _WRITTEN_RE, _NEW_MESSAGE_RE),
            (_TEXTED_RE, _SPOKEN_RE, _NEW_ENCOUNTER_RE),
        ):
            for start in starts.finditer(narrated):
                clash = clashes.search(narrated, start.end(), start.end() + _CHANNEL_WINDOW)
                if clash is None or bridges.search(narrated, start.end(), clash.start()):
                    continue
                hits.append(f"{_compact(start.group(0), 50)} … {_compact(clash.group(0).strip(chr(34) + ' ,'), 50)}")
                break
    return list(dict.fromkeys(hits))


_WHATSAPP_CALL_RE = re.compile(rf"\b(me|nos)(\s+)llamó((?:\s+{_NAME})?\s+por\s+whatsapp)\b", re.IGNORECASE)


def _fix_channel(text: str) -> str:
    """`me llamó por WhatsApp` + `decía el mensaje` → `me escribió por WhatsApp`."""

    def _paragraph(paragraph: str) -> str:
        if not any("llam" in hit.split("…")[0].lower() for hit in find_channel_contradictions(paragraph)):
            return paragraph
        return _outside_quotes(paragraph, lambda part: _WHATSAPP_CALL_RE.sub(r"\1\2escribió\3", part, count=1))

    return "\n".join(_paragraph(p) for p in text.split("\n"))


# --- Evento ambiguo -----------------------------------------------------------------------------------

_BIRTHDAY_RE = re.compile(r"\bcumplea[ñn]os\b", re.IGNORECASE)
_OTHER_ANNUAL_EVENT_RE = re.compile(r"\b(?:aniversario|boda|graduaci[oó]n|jubilaci[oó]n)\b", re.IGNORECASE)
_REAL_NEW_YEAR_RE = re.compile(
    r"\b(?:fin\s+de\s+año|nochevieja|noche\s*buena|navidad|treinta\s+y\s+uno\s+de\s+diciembre|31\s+de\s+diciembre|uvas|campanadas|"
    r"(?:fiesta|cena|noche|víspera)\s+de\s+año\s+nuevo|primero\s+de\s+enero|1\s+de\s+enero)\b",
    re.IGNORECASE,
)
_NEW_YEAR_TOAST_RE = re.compile(
    r"\b(?P<verb>brindis|brind(?:ar|é|ó|amos|aron|ando|aba|ábamos)|celebr\w+|festej\w+)(?P<mid>[^.?!;\"]{0,40}?)\b"
    r"(?P<event>(?P<prep>por\s+)?(?:el\s+|un\s+)?(?:nuevo\s+año(?!\s+(?:de|junt))|año\s+nuevo))\b",
    re.IGNORECASE,
)


def _ambiguous_toasts(text: str, context: str) -> list[re.Match[str]]:
    if _REAL_NEW_YEAR_RE.search(context) or not (_BIRTHDAY_RE.search(context) or _OTHER_ANNUAL_EVENT_RE.search(context)):
        return []
    return list(_NEW_YEAR_TOAST_RE.finditer(text))


# --- Atribución de diálogo ----------------------------------------------------------------------------

_SPEECH_VERB = (
    r"(?:dij[eo]|dijeron|pregunt[éó]|preguntaron|respond(?:í|ió)|contest[éó]|insist(?:í|ió)|repli(?:qué|có)|grit[éó]|gritaron|"
    r"solt[éó]|espet[éó]|susurr[éó]|murmur[éó]|agreg(?:ué|ó)|añad(?:í|ió)|repet(?:í)|repitió|exclam[éó]|brome[éó]|reclam[éó]|"
    r"interrump(?:í|ió)|admit(?:í|ió)|confes[éó]|suplic[óo]|supliqué|rog[óo]|rogué|orden[éó]|advert(?:í)|advirtió|presion[éó]|"
    r"coment[éó]|acus[éó]|asegur[éó]|ironi(?:cé|zó)|continu[óé]|escrib(?:í|ió))"
)
_ATTRIBUTION = rf"(?:(?:me|le|les|nos)\s+)?{_SPEECH_VERB}\b"
_ATTRIBUTION_AFTER_RE = re.compile(rf"\s*,?\s*{_ATTRIBUTION}")
_UNQUOTED_SPEECH_RE = re.compile(
    rf"(?P<tag>{_VOICE_TAG})?(?P<speech>(?:[¿¡][^¿?¡!\"\n\[\]]+[?!]\s*)+)(?P<sep>,\s*|\s*)(?=(?!me\s+pregunté){_ATTRIBUTION})"
)
_SPLIT_ATTRIBUTION_RE = re.compile(rf"(?P<close>[^\s\"]\")\s*\.\s+(?={_ATTRIBUTION})")
# Tras la réplica de otro personaje, una pregunta en segunda persona fuera de las comillas sigue siendo suya.
_LOOSE_QUESTION_RE = re.compile(
    rf"(?P<lead>(?P<tag>{_VOICE_TAG})?\"[^\"\n]+\"\s*,?\s*{_ATTRIBUTION}[^.\"¿\n]*\.\s*)"
    r"(?P<question>¿(?![^?\n]*\b(?:imaginas|puedes\s+creer|crees\s+que\s+(?:exager|hice|estuvo)|habrías|harías|ustedes)\b)"
    r"[^?\n\"]*\b(?:crees|sabes|tienes|quieres|puedes|piensas|entiendes|recuerdas|vas|estás|eres|te)\b[^?\n\"]*\?)(?!\s*\")",
    re.IGNORECASE,
)
_ELLIPSIS_END_RE = re.compile(r"(?:…|\.{3})\s*$")


def _glued_quote_openings(text: str) -> list[tuple[int, int, int]]:
    """`(fin del texto previo, inicio de la cita, fin)` de las réplicas que arrancan sin punto ni dos puntos antes."""
    hits: list[tuple[int, int, int]] = []
    previous_end = 0
    for span in re.finditer(r'"[^"\n]*"', text):
        before = re.sub(rf"{_VOICE_TAG}$", "", text[previous_end : span.start()])
        lead = before.rstrip()
        attributed = _ATTRIBUTION_AFTER_RE.match(text, span.end()) is not None
        clause = re.split(r"[.!?…:\n]", lead)[-1]
        if lead and "\n" not in before[len(lead) :]:
            glued = bool(_ELLIPSIS_END_RE.search(lead)) and (attributed or len(span.group(0).split()) >= 3)
            # Atribuida dos veces o metida en otra frase: `Me miró "No vales nada", dijo Ana`.
            glued |= attributed and (lead[-1].isalnum() or lead[-1] == ",") and not re.search(rf"\b{_SPEECH_VERB}\b", clause)
            if glued:
                hits.append((previous_end + len(lead), span.start(), span.end()))
        previous_end = span.end()
    return hits


# El modelo abrió la segunda voz y el texto se cortó antes de la réplica (`20270102_901`).
_ORPHAN_VOICE_TAG_RE = re.compile(r"\[VOZ_\w+\]\s*(?=\Z|\[VOZ_)")


def find_broken_dialogue(text: str, *, check_loose_questions: bool = True) -> list[str]:
    """Réplicas sin comillas, pegadas a la narración, cortadas o con el verbo declarativo separado por un punto."""
    unified = normalize_spanish_dialogue_quotes(strip_dialogue_voice_tags(text or ""))
    hits = [(text or "")[max(0, m.start() - 40) : m.end()] for m in _ORPHAN_VOICE_TAG_RE.finditer(text or "")]
    hits += [unified[max(0, start - 45) : end][:140] for start, _open, end in _glued_quote_openings(unified)]
    narrated = _blank_quotes(unified)
    for m in _UNQUOTED_SPEECH_RE.finditer(narrated):
        hits.append(unified[m.start() : m.end() + 25])
    hits += [unified[max(0, m.start() - 40) : m.end() + 20] for m in _SPLIT_ATTRIBUTION_RE.finditer(unified)]
    if check_loose_questions:
        hits += [m["question"] for m in _LOOSE_QUESTION_RE.finditer(unified)]
    hits += [paragraph[-120:] for paragraph in unified.split("\n") if paragraph.count('"') % 2]
    return list(dict.fromkeys(_compact(hit) for hit in hits))


def repair_dialogue_attribution(text: str, *, fix_loose_questions: bool = True) -> str:
    """Corrige sin LLM la puntuación de las réplicas. Conserva las etiquetas de segunda voz."""
    fixed = normalize_spanish_dialogue_quotes(text or "")
    # `"¿[VOZ_MASCULINA] María?` → `[VOZ_MASCULINA]"¿María?`
    fixed = re.sub(r'"([¿¡])\s*(\[VOZ_\w+\])\s*', r'\2"\1', fixed)
    if any(paragraph.count('"') % 2 for paragraph in fixed.split("\n")):
        return fixed  # sin comillas pareadas no se sabe qué es diálogo

    def _quote(m: re.Match[str]) -> str:
        return f'{(m["tag"] or "").strip()}"{m["speech"].strip()}", '

    fixed = _sub_outside_quotes(fixed, _UNQUOTED_SPEECH_RE, _quote)
    fixed = _SPLIT_ATTRIBUTION_RE.sub(lambda m: f"{m['close']}, ", fixed)
    if fix_loose_questions:
        fixed = _LOOSE_QUESTION_RE.sub(lambda m: f'{m["lead"]}{(m["tag"] or "").strip()}"{m["question"]}"', fixed)
    for lead_end, quote_start, _end in reversed(_glued_quote_openings(fixed)):
        lead = re.sub(r"(?:…|\.{3}|,)\s*$", "", fixed[:lead_end]).rstrip()
        fixed = f"{lead}: {fixed[lead_end:quote_start].strip()}{fixed[quote_start:]}"
    return fixed


def _sub_outside_quotes(text: str, pattern: re.Pattern[str], repl: Callable[[re.Match[str]], str]) -> str:
    """Sustituye sobre el texto completo, salteando las coincidencias que caen dentro de una cita."""
    spans = [m.span() for m in _QUOTE_SPAN_RE.finditer(text)]
    return pattern.sub(
        lambda m: m.group(0) if any(start < m.end() and m.start() < end for start, end in spans) else repl(m), text
    )


# --- Auditoría completa -------------------------------------------------------------------------------


def _opening_issues(title: str, text: str) -> list[tuple[str, str, tuple[str, ...]]]:
    issues: list[tuple[str, str, tuple[str, ...]]] = []
    repeated = find_hook_repetition(title, text)
    if repeated:
        issues.append(
            (
                "confession_hook_repetition",
                f"la pregunta de apertura repite palabras clave de la tarjeta ({', '.join(repeated)}). "
                "Pregunta por lo que hiciste y deja la traición para la oración siguiente, con otras palabras.",
                tuple(repeated),
            )
        )
    return issues


def find_block_coherence_issues(
    text: str,
    *,
    role: str | None,
    cast_bible: Any | None,
    title: str = "",
    prior_texts: Sequence[str] = (),
    context: str = "",
) -> list[tuple[str, str, tuple[str, ...]]]:
    """`(categoría, mensaje, muestras)` de una escena. `prior_texts` son las anteriores, donde ya se presentó gente."""
    issues = _opening_issues(title, text) if role in (None, "apertura") else []
    gender = resolve_protagonist_gender(cast_bible)

    def _add(category: str, hits: Sequence[str], message: str) -> None:
        if hits:
            quoted = "; ".join(f"'{hit}'" for hit in hits[:3])
            issues.append((category, message.format(hits=quoted), tuple(hits[:5])))

    who = "una mujer" if gender == "F" else "un hombre"
    _add(
        "confession_gender_mismatch",
        find_narrator_gender_mismatches(text, gender),
        f"quien narra es {who} y estas frases no concuerdan: {{hits}}. La pregunta empieza con '{confession_aita_phrase(gender)}'.",
    )
    _add(
        "confession_illogical_hook",
        find_illogical_discoveries(text),
        "nadie 'descubre' lo que le hicieron en la cara: {hits}. Cuenta el hecho directo, sin 'descubrí que'.",
    )
    _add(
        "confession_abrupt_introduction",
        find_cv_introductions(text),
        "presentación de currículum: {hits}. Reparte nombre, edad y oficio en 2 o 3 frases ligadas al conflicto.",
    )
    _add(
        "confession_cliche_company",
        find_cliche_companies(text),
        "nombre de empresa de relleno: {hits}. Nombra el rubro o el lugar concreto sin inventar una razón social.",
    )
    unknown = [
        (name, sentence)
        for pos, name, sentence in find_unintroduced_characters([*prior_texts, text], cast_bible)
        # Un bloque suelto de la mitad de la historia, sin los anteriores, no permite saber a quién ya se presentó.
        if pos == len(prior_texts) and (prior_texts or role in (None, "apertura"))
    ]
    if unknown:
        issues.append(
            (
                "confession_unintroduced_character",
                "personaje nombrado sin decir quién es: "
                + "; ".join(f"{name} en '{sentence}'" for name, sentence in unknown[:3])
                + ". Agrega su vínculo en esa misma mención o quita el nombre.",
                tuple(name for name, _sentence in unknown[:5]),
            )
        )
    _add(
        "confession_channel_contradiction",
        find_channel_contradictions(text),
        "el canal cambia sin explicación: {hits}. Una llamada se oye y un mensaje se lee: deja uno solo.",
    )
    _add(
        "confession_ambiguous_event",
        [_compact(m.group(0)) for m in _ambiguous_toasts(_blank_quotes(text or ""), " ".join([context, title, *prior_texts, text or ""]))],
        "suena a Año Nuevo, pero la escena es otra celebración: {hits}. En un cumpleaños se brinda por un nuevo año de vida.",
    )
    _add(
        "confession_broken_dialogue",
        find_broken_dialogue(text, check_loose_questions=role not in ("apertura", "narrator_outro")),
        "diálogo mal cerrado o mal atribuido: {hits}. Cada réplica va entre comillas, después de punto o dos puntos, "
        "o seguida de coma y verbo ('\"...\", me dijo Ana').",
    )
    return issues


_SENTENCE_BREAK_RE = re.compile(r"(?:[.!?…]+[\"”»)]*\s+(?=[A-ZÁÉÍÓÚÑ¿¡\"“«\[])|\n+)")
INTRODUCTION_CATEGORIES: frozenset[str] = frozenset({"confession_unintroduced_character", "confession_abrupt_introduction"})


@dataclass(frozen=True)
class IntroductionIssue:
    """Presentación fallida de un personaje y el tramo `[start, end)` de la escena que hay que reescribir."""

    failures: tuple[tuple[str, str], ...]  # (categoría, mensaje del control)
    names: tuple[str, ...]  # personajes sin presentar en el tramo
    start: int
    end: int

    @property
    def messages(self) -> list[str]:
        return [message for _category, message in self.failures]


_NOT_MY_ROLES = frozenset({"amante", "complice"})


def introduction_phrase(name: str, cast_bible: Any | None) -> str | None:
    """ "mi esposa María", según el vínculo de la ficha; `None` si el vínculo es con otra persona o no está claro."""
    declared = [(str(getattr(cast_bible, "antagonist_name", "") or ""), str(getattr(cast_bible, "antagonist_relation", "") or ""))]
    for item in getattr(cast_bible, "supporting_characters", ()) or ():
        who, _sep, role = str(item).partition("(")
        declared.append((who, role))
    key = _strip_accents_lower_guard(name)
    relation = next((role for who, role in declared if key in _strip_accents_lower_guard(who).split()), "")
    for m in re.finditer(r"(?P<ex>\bex[\s-]+)?\b(?P<role>[^\W\d_]+)", relation):
        role = m["role"].lower()
        if not _is_role(role):
            continue
        # "hermana de mi esposa", "amante de Valeria": no es un vínculo con quien narra.
        other = re.match(r"\s+(?:de\s+(?!quien\b)(?:(?:mi|su|la|el)\b|[A-ZÁÉÍÓÚÑ])|del\s+(?!narrador|protagonista))", relation[m.end() :])
        if other or _strip_accents_lower_guard(role) in _NOT_MY_ROLES:
            return None
        return f"mi {'ex ' if m['ex'] else ''}{role} {name}"
    return None


def find_introduction_issues(
    text: str, *, cast_bible: Any | None, prior_texts: Sequence[str] = ()
) -> list[IntroductionIssue]:
    """Fallos de `INTRODUCTION_CATEGORIES` de una escena, con la oración exacta a reparar; los que se tocan van juntos."""
    blanked = _blank_quotes(text)
    breaks = [0, *(m.end() for m in _SENTENCE_BREAK_RE.finditer(blanked)), len(text)]
    spans = [(start, start + len(text[start:end].rstrip())) for start, end in zip(breaks, breaks[1:]) if text[start:end].strip()]
    found: list[tuple[int, int, tuple[str, str], tuple[str, ...]]] = []
    for category, message, samples in find_block_coherence_issues(
        text, role="apertura" if not prior_texts else "acto_1", cast_bible=cast_bible, prior_texts=prior_texts
    ):
        if category == "confession_unintroduced_character":
            for name in samples:
                mention = re.search(rf"\b{name}\b", blanked)
                found += [(a, b, (category, message), (name,)) for a, b in spans if mention and a <= mention.start() < b]
        elif category == "confession_abrupt_introduction":
            runs = [
                (spans[first][0], spans[first + size - 1][1])
                for size in (1, 2, 3)
                for first in range(len(spans) - size + 1)
            ]
            found += [(a, b, (category, message), ()) for a, b in runs if find_cv_introductions(text[a:b])][:1]
    merged: list[IntroductionIssue] = []
    for start, end, failure, names in sorted(found):
        if merged and start < merged[-1].end:
            last = merged.pop()
            failures = tuple(dict.fromkeys([*last.failures, failure]))
            merged.append(IntroductionIssue(failures, last.names + names, last.start, max(last.end, end)))
        else:
            merged.append(IntroductionIssue((failure,), names, start, end))
    return merged


def detect_confession_coherence_issues(
    scenes: Sequence[Any],
    cast_bible: Any | None = None,
    *,
    title: str = "",
) -> list[ConfessionPlotIssue]:
    """Auditoría de coherencia narrativa de todo el guion: un hallazgo por escena y categoría."""
    texts = [_narration(scene) for scene in scenes]
    context = " ".join(texts)
    found: list[ConfessionPlotIssue] = []
    for pos, (scene, text) in enumerate(zip(scenes, texts)):
        sid = int(getattr(scene, "scene_id", pos + 1))
        found += [
            ConfessionPlotIssue(category=category, scene_id=sid, message=f"Escena {sid}: {message}", samples=samples)
            for category, message, samples in find_block_coherence_issues(
                text,
                role=resolve_confession_scene_role(pos, len(scenes)),
                cast_bible=cast_bible,
                title=title,
                prior_texts=texts[:pos],
                context=context,
            )
        ]
    wrong_title = find_narrator_gender_mismatches(title, resolve_protagonist_gender(cast_bible))
    if wrong_title and scenes:
        sid = int(getattr(scenes[0], "scene_id", 1))
        found.append(
            ConfessionPlotIssue(
                category="confession_gender_mismatch",
                scene_id=sid,
                message=f"Título: '{wrong_title[0]}' no concuerda con el género declarado de quien narra.",
                samples=tuple(wrong_title[:3]),
            )
        )
    return found


def fix_confession_text(text: str, *, role: str | None, cast_bible: Any | None, context: str = "") -> str:
    """Correcciones sin LLM de una escena: género, canal, evento ambiguo y puntuación del diálogo."""
    loose = role not in ("apertura", "narrator_outro")
    fixed = text
    if find_broken_dialogue(text, check_loose_questions=loose) or re.search(r'"[¿¡]\s*\[VOZ_', text):
        fixed = repair_dialogue_attribution(text, fix_loose_questions=loose)
    fixed = align_narrator_gender(fixed, resolve_protagonist_gender(cast_bible))
    fixed = _fix_channel(fixed)
    if _BIRTHDAY_RE.search(f"{context} {fixed}"):
        for m in reversed(_ambiguous_toasts(_blank_quotes(fixed), f"{context} {fixed}")):
            fixed = f"{fixed[: m.start('event')]}{m['prep'] or ''}un nuevo año de vida{fixed[m.end('event') :]}"
    return fixed


def apply_confession_coherence_fixes(script: Any, cast_bible: Any | None) -> Any:
    """Devuelve el `ScriptDocument` con las correcciones sin LLM aplicadas al título y a cada escena."""
    context = " ".join([script.title, *(scene.narration_text for scene in script.scenes)])
    total = len(script.scenes)
    scenes = []
    for pos, scene in enumerate(script.scenes):
        fixed = fix_confession_text(
            scene.narration_text, role=resolve_confession_scene_role(pos, total), cast_bible=cast_bible, context=context
        )
        scenes.append(scene if fixed == scene.narration_text else scene.model_copy(update={"narration_text": fixed}))
    title = align_narrator_gender(script.title, resolve_protagonist_gender(cast_bible))
    if title == script.title and all(new is old for new, old in zip(scenes, script.scenes)):
        return script
    return script.model_copy(update={"title": title, "scenes": scenes})


def validate_outline_leads(outline: Any) -> list[str]:
    """Errores de la metadata de personajes del outline, antes de redactar el guion y los títulos."""
    errors: list[str] = []
    protagonist = str(outline.protagonist_name).strip()
    antagonist = str(outline.antagonist_name).strip()
    characters = [str(item).strip() for item in outline.characters]
    if protagonist.split()[0].casefold() == antagonist.split()[0].casefold():
        errors.append("`protagonist_name` y `antagonist_name` no pueden ser el mismo nombre.")
    for field_name, name in (("protagonist_name", protagonist), ("antagonist_name", antagonist)):
        if not any(name.split()[0].casefold() in item.casefold() for item in characters):
            errors.append(f"`{field_name}` ('{name}') debe figurar también en `characters`.")
    expected, wrong = ("narradora", "narrador") if outline.protagonist_gender == "F" else ("narrador", "narradora")
    for item in characters:
        if item.casefold().startswith(protagonist.split()[0].casefold()) and re.search(rf"\b{wrong}\b", item, re.IGNORECASE):
            errors.append(f"`protagonist_gender` es '{outline.protagonist_gender}', pero `characters` dice '{wrong}'; usa '{expected}'.")
        elif not re.search(r"[(:,–—-]\s*\w", item):
            errors.append(f"El personaje '{item}' no dice quién es: agrega su vínculo entre paréntesis.")
    corpus = [str(outline.working_topic), str(outline.core_angle), str(outline.conflict), *characters]
    for block in outline.blocks:
        corpus += [str(block.title), *map(str, block.beats), *map(str, block.exclusive_facts)]
    mismatches = find_narrator_gender_mismatches(str(outline.working_topic), outline.protagonist_gender)
    if mismatches:
        errors.append(
            f"`working_topic` dice '{mismatches[0]}', pero quien narra es '{outline.protagonist_gender}': "
            f"usa '{confession_aita_phrase(outline.protagonist_gender)}'."
        )
    errors += [f"Construcción ilógica: '{hit}'. Cuenta el hecho directo." for hit in _find_all(find_illogical_discoveries, corpus)[:2]]
    companies = _find_all(find_cliche_companies, corpus)
    if companies:
        errors.append(f"Empresas con nombre de relleno ({', '.join(companies[:3])}): usa el rubro o un nombre poco común.")
    return errors


def _find_all(finder: Callable[[str], list[str]], texts: Iterable[str]) -> list[str]:
    """Une sin repetir lo que `finder` encuentra en cada texto."""
    return list(dict.fromkeys(hit for text in texts for hit in finder(text)))
