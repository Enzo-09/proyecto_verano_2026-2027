"""Hechos del guion y QA determinista para el packaging de `confesiones_venganza`.

`02_script.json` es la única fuente de verdad: de ahí salen el resumen factual que recibe el LLM, los controles que
aprueban o rechazan cada título, hook y descripción, y los textos de reserva si el LLM no logra uno válido.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import get_close_matches

from src.confession_coherence import (
    ProtagonistGender,
    confession_aita_phrase,
    find_narrator_gender_mismatches,
    resolve_protagonist_gender,
)
from src.models import CastBible, ScriptDocument
from src.script_guards import _COMMON_GIVEN_NAMES_ES_EN, resolve_confession_scene_role
from src.tts_text_normalizer import split_sentences_safe, strip_script_dialogue_voice_tags

NO_DATA = "(sin dato en el guion)"
MIN_SCRIPT_SUPPORT = 0.5
MIN_DESCRIPTION_SUPPORT = 0.35
MAX_FACT_CHARS = 260
# Con menos escenas (`--test-mode`) el guion no alcanza a repetir un vínculo aunque sea el central.
_MIN_SCENES_FOR_CENTRALITY = 5


def _norm(text: str) -> str:
    """Minúsculas sin tildes, con los hashtags CamelCase separados en palabras."""
    spaced = re.sub(r"(?<=[a-zà-ÿ])(?=[A-ZÀ-Ý])", " ", text or "")
    decomposed = unicodedata.normalize("NFKD", spaced)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


# --- Frases incompletas -------------------------------------------------------------------------------

# Se comparan con tilde: "qué", "sí", "mí" o "más" sí pueden cerrar una frase; "que", "si", "mi" o "mas", no.
_DANGLING_FINAL_WORDS = frozenset(
    """
    a al ante bajo con contra de del desde durante en entre hacia hasta mediante para por según sin sobre tras
    el la los las un una unos unas lo
    y e o u ni que pero sino porque aunque mientras cuando donde como si cuyo cuya quien cual
    mi mis tu su sus nuestro nuestra
    me se te le les nos
    he ha han hemos había habían habíamos habia habian haber hubiera hubiese habría habrían
    muy tan
    """.split()
)
_OPEN_ENDING_RE = re.compile(r"[,;:(\[¿¡«“—–-]\s*$")
_PLACEHOLDER_RE = re.compile(r"\[[^\]\n]{2,160}\]|\{\{[^}\n]*\}\}")


def detect_incomplete_phrase(text: str) -> str | None:
    """Devuelve el motivo si `text` quedó cortado a mitad de frase, o `None` si cierra una idea."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "está vacío"
    if _OPEN_ENDING_RE.search(cleaned):
        return f"termina en un signo abierto ({cleaned[-1]!r})"
    for opener, closer in (("«", "»"), ("“", "”"), ("¿", "?"), ("¡", "!"), ("(", ")")):
        if cleaned.count(opener) > cleaned.count(closer):
            return f"abre {opener!r} y nunca lo cierra"
    if cleaned.count('"') % 2:
        return "abre comillas y nunca las cierra"
    cut = re.search(r"([^\W\d_]+)\s*(?:…|\.\.\.)\s*\S", cleaned)
    if cut and cut.group(1).casefold() in _DANGLING_FINAL_WORDS:
        return f"corta la frase en {cut.group(1)!r} antes de los puntos suspensivos"
    words = re.findall(r"[^\W_]+", cleaned)
    if [w.casefold() for w in words[-2:]] in (["el", "sobre"], ["un", "sobre"], ["ese", "sobre"], ["muy", "bajo"]):
        return None  # "me entregó el sobre" cierra la frase: ahí no es preposición
    if words and words[-1].casefold() in _DANGLING_FINAL_WORDS:
        return f"termina cortado en {words[-1]!r}"
    return None


def detect_placeholder_leak(text: str) -> str | None:
    """Marcador de la plantilla del prompt (`[HUMILLACIÓN]`, `{{x}}`) que el modelo copió sin completar."""
    match = _PLACEHOLDER_RE.search(text or "")
    return match.group(0) if match else None


# --- Temas de alto riesgo -----------------------------------------------------------------------------

_DWELLING = r"(?:casas?|viviendas?|departamentos?|apartamentos?|depto|inmuebles?|propiedad(?:es)?)"
_SELL = r"vend(?:i|io|ia|iste|imos|ieron|er\w*|id[oa]s?|iendo\w*)"
_EVICT = r"(?:ech(?:e|o|a|an|ar\w*|aron|aba\w*|ado|ando\w*)|desaloj\w*|expuls\w*)"
_OWN = (
    r"(?:pag(?:o|ue|aba\w*|ar\w*|aron|ado|ada|amos|ando)|compr(?:e|o|a|ar\w*|aba|amos|aron|ado|ada)|cost(?:e|o|aba)|"
    r"hipotec\w*|escrituras?|a (?:mi|su|nuestro) nombre|quit(?:e|o|ar\w*|aron|ado))"
)


def _pair(left: str, right: str, gap: str) -> str:
    return rf"\b{left}\b{gap}\b{right}\b|\b{right}\b{gap}\b{left}\b"


def _same_phrase(left: str, right: str) -> str:
    return _pair(left, right, r"[^.!?]{0,45}?")


def _nearby(left: str, right: str) -> str:
    return _pair(left, right, r"[\s\S]{0,140}?")


_WIFE = r"\b(?:ex ?)?esposas?\b|\bmi (?:ex ?)?(?:mujer|senora)\b"
_HUSBAND = r"\b(?:ex ?)?esposos?\b|\b(?:ex ?)?maridos?\b"
_MARRIED = r"\bmatrimoni\w*|\bcasad[oa]s?\b|\bconyuges?\b"
_I_WAS_FIRED = (
    r"\bme despid(?:io|ieron|en|e)\b|\b(?:fui|quede|estas|esta usted) despedid[oa]\b|\bmi (?:propio )?despido\b|"
    r"\bme ech(?:o|aron) (?:del?|de la|de mi) (?:trabajo|empleo|empresa|oficina|estudio|puesto)\b|"
    r"\bme quede sin (?:trabajo|empleo)\b"
)
_ANY_DISMISSAL = r"\bdespidos?\b|(?<!se )\bdespid(?:io|ieron)\b|\b(?:fui|fue|fueron|ser|quedo|quede|estas) despedid[oa]s?\b"


@dataclass(frozen=True, slots=True)
class HighRiskTheme:
    """Tema que un título no puede mencionar sin respaldo.

    `evidence` busca el mismo hecho en el guion, no la palabra suelta: "llegué a casa" no respalda "vendí la casa".
    Con `central=True`, una mención al pasar tampoco alcanza.
    """

    label: str
    trigger: re.Pattern[str]
    evidence: re.Pattern[str]
    central: bool = False
    english: re.Pattern[str] | None = None  # para `thumbnail_bg_prompt`, que se escribe en inglés


def _theme(label: str, trigger: str, evidence: str = "", *, central: bool = False, english: str = "") -> HighRiskTheme:
    return HighRiskTheme(
        label=label,
        trigger=re.compile(trigger),
        evidence=re.compile(f"{trigger}|{evidence}" if evidence else trigger),
        central=central,
        english=re.compile(english) if english else None,
    )


HIGH_RISK_THEMES: tuple[HighRiskTheme, ...] = (
    _theme("divorcio", r"\bdivorci\w*", english=r"\bdivorc\w*"),
    _theme("esposa como personaje central", _WIFE, _MARRIED, central=True, english=r"\bwife\b"),
    _theme("esposo como personaje central", _HUSBAND, _MARRIED, central=True, english=r"\bhusband\b"),
    _theme("matrimonio", r"\bmatrimoni\w*", f"{_WIFE}|{_HUSBAND}|{_MARRIED}", central=True),
    _theme(
        "infidelidad",
        r"\binfiel(?:es)?\b|\binfidelidad(?:es)?\b|\bamantes?\b|\bmetio a otr[oa]\b|\bcon otr[oa] (?:hombre|mujer)\b",
        r"\bme engan\w+|\bengan\w+ con\b",
    ),
    _theme(
        "boda",
        r"\bbodas?\b|\bcasamientos?\b|\bluna de miel\b|\bme case\b|\bnos casamos\b",
        r"\bcasar(?:me|nos|se)\b",
        english=r"\bwedding\b|\bbride\b|\bgroom\b|\bengagement ring\b",
    ),
    _theme("herencia", r"\bherencias?\b|\bhered(?:e|o|ar\w*|aron|ad[oa]s?|er[oa]s?)\b|\btestamentos?\b"),
    _theme(
        "venta de una casa o vivienda",
        _same_phrase(_SELL, _DWELLING),
        _nearby(_SELL, _DWELLING),
        english=r"\bfor[- ]sale\b",
    ),
    _theme(
        "echar a alguien de una casa o quedarse sin ella",
        _same_phrase(_EVICT, _DWELLING) + r"|\bsin (?:mi |su |una )?casa\b|\bperd\w+ (?:la|mi|su) casa\b",
        _nearby(_EVICT, _DWELLING),
    ),
    _theme(
        "compra, pago o propiedad de una casa",
        _same_phrase(_OWN, _DWELLING) + r"|\bhipotec\w*",
        _nearby(_OWN, _DWELLING),
        english=r"\bhouse keys?\b|\bmortgage\b|\bproperty deed\b",
    ),
    _theme("casa o vivienda", r"\bcasas?\b|\bviviendas?\b", rf"\b{_DWELLING}\b|\bhogar\b"),
    _theme("despido del narrador", _I_WAS_FIRED),
    _theme("despido", _ANY_DISMISSAL, r"\bdespedir\w*|\bdespedid[oa]s?\b"),
)


def _has_evidence(theme: HighRiskTheme, norm_title: str, norm_scenes: list[str]) -> bool:
    if theme.evidence.search(norm_title):
        return True
    counts = [sum(1 for _ in theme.evidence.finditer(scene)) for scene in norm_scenes]
    if not theme.central or len(norm_scenes) < _MIN_SCENES_FOR_CENTRALITY:
        return sum(counts) >= 1
    return sum(counts) >= 3 or sum(1 for c in counts if c) >= 2


# --- Hechos del guion ---------------------------------------------------------------------------------

_RELATION_RE = re.compile(
    r"\bmis? (?:ex ?)?(?:mejor )?("
    r"jef[ea]s?|gerente|director[a]?|supervisor[a]?|soci[oa]s?|compa[nñ]er[oa]s?|emplead[oa]s?|"
    r"espos[oa]|marido|mujer|novi[oa]|prometid[oa]|pareja|"
    r"padres?|madre|pap[aá]|mam[aá]|padrastro|madrastra|herman[oa]s?|hermanastr[oa]|hij[oa]s?|hijastr[oa]|"
    r"suegr[oa]s?|cu[nñ]ad[oa]|t[ií][oa]s?|prim[oa]s?|abuel[oa]s?|sobrin[oa]s?|yerno|nuera|"
    r"amig[oa]s?|vecin[oa]s?|caser[oa]|inquilin[oa]s?"
    r")\b",
    re.IGNORECASE,
)
_OCCUPATION_RE = re.compile(r"^(?:Trabaj(?:o|é|aba)|Soy (?!el mal|la mal)|Tengo \d+|Llev(?:o|aba) )")
_UPDATE_RE = re.compile(r"^(?:\w+ )?actualizaci[oó]n\b", re.IGNORECASE)
_FIRST_PERSON_PAST_RE = re.compile(r"\b[a-záéíóúñ]{2,}[éí]\b", re.IGNORECASE)
_NOT_A_VERB = frozenset(
    "así aquí ahí allí también qué sé sí mí café día mía tía todavía compañía economía mayoría garantía policía".split()
)
_VERB_RE = re.compile(
    r"\b(?:es|son|era|eran|fue|[a-záéíóúñ]{2,}(?:é|í|ó|aron|ieron|eron|aban?|ían?))\b", re.IGNORECASE
)
_QUOTE_RE = re.compile(r"[«“\"]([^«»“”\"]{8,90})[»”\"]")
_STEM_STOPWORDS = frozenset(
    """
    todo toda todos todas nada nadie algo alguien cuando como porque para pero este esta esto estos estas esos esas ella
    ellos entre sobre hasta desde donde quien cual solo mismo misma tambien despues antes luego ahora siempre nunca
    habia habian tenia estaba estaban fueron fuera hice hizo hacer haber sido cada otra otro otros otras mientras aunque
    segun contra malo mala soy eres crees exagere exagero correcto mucho muchos menos anos dias meses semanas veces
    """.split()
)


def _stems(text: str) -> list[str]:
    """Raíces aproximadas: "humilló" y "humillación" coinciden; "casa" y "casado", no."""
    return [
        tok[:5]
        for tok in re.findall(r"[a-z0-9]+", _norm(text))
        if len(tok) >= 4 and tok not in _STEM_STOPWORDS
    ]


@dataclass(frozen=True, slots=True)
class ScriptFacts:
    """Resumen factual extraído de `02_script.json`. Las oraciones son literales del guion."""

    premise: str
    protagonist: str
    antagonist: str
    relationship: str
    conflict: tuple[str, ...]
    twist: tuple[str, ...]
    key_quotes: tuple[str, ...]
    scene_lines: tuple[str, ...]
    person_names: tuple[str, ...]
    absent_themes: tuple[str, ...]
    script_stems: frozenset[str]
    protagonist_gender: ProtagonistGender | None = None
    opening_stems: frozenset[str] = frozenset()
    figures: tuple[str, ...] = ()
    figure_contexts: tuple[str, ...] = ()
    spoiler_words: tuple[str, ...] = ()
    proper_names: frozenset[str] = frozenset()


def _person_names(script: ScriptDocument) -> Counter[str]:
    counts: Counter[str] = Counter()
    for scene in script.scenes:
        for token in re.findall(r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\b", scene.narration_text):
            if token.casefold() in _COMMON_GIVEN_NAMES_ES_EN:
                counts[token] += 1
    return counts


def _clip(sentence: str) -> str:
    cleaned = " ".join(sentence.split())
    if len(cleaned) <= MAX_FACT_CHARS:
        return cleaned
    return cleaned[:MAX_FACT_CHARS].rsplit(" ", 1)[0] + " [...]"


# --- Detalles que arruinan el giro ---------------------------------------------------------------------

# Cómo se probó: no va en ningún campo, ni siquiera en la miniatura.
_TECHNICAL_RE = re.compile(
    r"\bdirecci(?:on|ones) ip\b|\bips?\b|\bmontos?\b|\bfichas?\b|\btransferencias?\b|\bauditorias?\b|\bforenses?\b|"
    r"\boffshore\b|\bservidor(?:es)?\b|\bremitentes?\b|\bhistorial crediticio\b|\bmovimientos bancarios\b"
)
# Cómo terminó: se permite si el guion ya lo cuenta en el título o en la primera escena.
_OUTCOME_RE = re.compile(
    r"\blicencias?\b|\bcolegio de abogad[oa]s\b|\b(?:desaloj|embarg|congelad|suspend|denunci|demand|fraud|delit|deten|"
    r"investigacion|condena|quiebra|bancarrota|arrest|despid|despedid)\w*|\bcarcel\b|\bpres[oa]\b"
)


def _spoiler_hits(text: str, opening_stems: frozenset[str], *, technical_only: bool = False) -> list[str]:
    norm = _norm(text)
    hits = [m.group(0) for m in _TECHNICAL_RE.finditer(norm)]
    if not technical_only:
        hits += [m.group(0) for m in _OUTCOME_RE.finditer(norm)]
    return [hit for hit in dict.fromkeys(hits) if not set(_stems(hit)) or not set(_stems(hit)) <= opening_stems]


_FIGURE_RE = re.compile(
    r"(?:[$€]\s?\d[\d.,]*(?:\s?(?:mil|millones))?|\b\d[\d.,]*\s?(?:%|(?:mil |millones de )?(?:d[oó]lares|euros|pesos)|"
    r"horas|d[ií]as|semanas|meses|a[nñ]os|clientes|invitados))",
    re.IGNORECASE,
)


def _figure_contexts(texts: list[str], figures: tuple[str, ...]) -> tuple[str, ...]:
    """Cada cifra con las palabras que la rodean, para que el LLM sepa a qué se refiere."""
    joined = " ".join(" ".join(text.split()) for text in texts)
    contexts = []
    for figure in figures:
        pos = joined.find(figure)
        before, after = joined[:pos].split()[-6:], joined[pos + len(figure) :].split()[:6]
        contexts.append(f"{figure} («{' '.join([*before, figure, *after])}»)")
    return tuple(contexts)


def _proper_names(script: ScriptDocument) -> frozenset[str]:
    """Palabras que el guion escribe siempre con mayúscula inicial, también a mitad de oración."""
    text = " ".join(scene.narration_text for scene in script.scenes)
    inside = set(re.findall(r"(?<=[a-záéíóúñ,] )[A-ZÁÉÍÓÚÑ][A-Za-záéíóúñ]+\b", text))
    lower = set(re.findall(r"\b[a-záéíóúñ]+\b", text))
    return frozenset(word for word in inside if word.lower() not in lower)


def hashtag_is_grounded(tag: str, facts: ScriptFacts) -> bool:
    """Todas las palabras de un hashtag CamelCase existen en el guion o son del nicho."""
    niche = {"reddi", "histo", "confe", "karma", "venga", "drama", "famil", "relat", "insta", "traic"}
    stems = set(_stems(tag))
    return bool(stems) and stems <= facts.script_stems | niche and not find_ungrounded_themes(tag, facts)


def has_conjugated_verb(text: str) -> bool:
    return any(word.casefold() not in _NOT_A_VERB for word in _VERB_RE.findall(text))


def _first_person_actions(sentence: str) -> int:
    return sum(1 for w in _FIRST_PERSON_PAST_RE.findall(sentence) if w.casefold() not in _NOT_A_VERB)


def is_first_person(text: str) -> bool:
    """El narrador aparece en `text`; una pregunta final al público no cuenta si hay algo más."""
    statement = re.sub(r"¿[^?]*\?", " ", text)
    checked = statement if re.search(r"\w", statement) else text
    return bool(re.search(r"\b(?:me|mi|mis|yo|conmigo|soy)\b", _norm(checked))) or _first_person_actions(checked) > 0


def _top_sentences(texts: Iterable[str], title_stems: set[str], *, limit: int) -> tuple[str, ...]:
    """Las oraciones que más comparten con la premisa y más acciones del narrador tienen, en orden narrativo."""
    sentences = [s.strip() for text in texts for s in split_sentences_safe(text) if len(s.strip()) >= 25]
    scored = [
        (
            2 * len(title_stems & set(_stems(s)))
            + min(2, _first_person_actions(s))
            + (8 if _UPDATE_RE.match(s) else 0),  # las Actualizaciones cuentan cómo terminó la venganza
            -pos,
            s,
        )
        for pos, s in enumerate(sentences)
    ]
    best = sorted(sorted(scored, reverse=True)[:limit], key=lambda item: -item[1])
    return tuple(_clip(s) for score, _, s in best if score > 0)


def _gender_from_question(texts: list[str]) -> ProtagonistGender | None:
    """Sin ficha, el género lo dice la pregunta de apertura, que el gate ya exigió concordada."""
    opening = _norm(texts[0]) if texts else ""
    if "soy la mala" in opening:
        return "F"
    return "M" if "soy el malo" in opening else None


def extract_script_facts(script: ScriptDocument, *, cast_bible: CastBible | None = None) -> ScriptFacts:
    """Extrae los hechos de `02_script.json`.

    `cast_bible` solo desempata quién es el antagonista, y solo si su nombre aparece en el guion.
    """
    script = strip_script_dialogue_voice_tags(script)
    texts = [scene.narration_text for scene in script.scenes]
    title = " ".join(script.title.split())
    title_stems = set(_stems(title))
    norm_title = _norm(title)
    norm_scenes = [_norm(text) for text in texts]

    names = _person_names(script)
    antagonist = names.most_common(1)[0][0] if names else NO_DATA
    if cast_bible is not None and cast_bible.antagonist_name.strip():
        hinted = cast_bible.antagonist_name.strip()
        if any(re.search(rf"\b{re.escape(hinted.split()[0])}\b", text) for text in texts):
            antagonist = hinted

    title_relation = _RELATION_RE.search(title)
    if title_relation:
        relationship = title_relation.group(0).lower()
    else:
        relations = Counter(m.group(0).lower() for text in texts for m in _RELATION_RE.finditer(text))
        relationship = relations.most_common(1)[0][0] if relations else NO_DATA

    sentences = [s.strip() for text in texts for s in split_sentences_safe(text)]
    occupation = next((s for s in sentences if _OCCUPATION_RE.match(s)), "")

    total = len(texts)
    roles = [resolve_confession_scene_role(pos, total) for pos in range(total)]
    late = [t for t, role in zip(texts, roles) if role in {"acto_3", "acto_4"}] or texts[total // 2 :]
    opening = [s for s in split_sentences_safe(texts[0]) if s.strip()][:1] if texts else []
    conflict = [_clip(s) for s in opening]
    conflict += [s for s in _top_sentences(texts[:2], title_stems, limit=4) if s not in conflict]

    quotes = list(dict.fromkeys(q.strip() for text in (title, *texts[:1]) for q in _QUOTE_RE.findall(text) if len(q.split()) >= 2))
    scene_lines = []
    for scene in script.scenes:
        first = next((s for s in split_sentences_safe(scene.narration_text) if s.strip()), "")
        scene_lines.append(f"{(scene.chapter_title or f'Escena {scene.scene_id}').strip()}: {_clip(first)}")

    opening_stems = frozenset(_stems(" ".join([title, *texts[:1]])))
    figures = tuple(dict.fromkeys(" ".join(f.split()) for text in texts for f in _FIGURE_RE.findall(text)))[:6]

    return ScriptFacts(
        premise=title,
        protagonist=_clip(occupation) if occupation else NO_DATA,
        antagonist=antagonist,
        relationship=relationship,
        conflict=tuple(conflict[:4]),
        twist=_top_sentences(late, title_stems, limit=5),
        key_quotes=tuple(quotes[:3]),
        scene_lines=tuple(scene_lines),
        person_names=tuple(names),
        absent_themes=tuple(t.label for t in HIGH_RISK_THEMES if not _has_evidence(t, norm_title, norm_scenes)),
        script_stems=frozenset(_stems(" ".join([title, *texts]))),
        protagonist_gender=resolve_protagonist_gender(cast_bible) or _gender_from_question(texts),
        opening_stems=opening_stems,
        figures=figures,
        figure_contexts=_figure_contexts(texts, figures),
        spoiler_words=tuple(_spoiler_hits(" ".join(texts), opening_stems)),
        proper_names=_proper_names(script),
    )


def script_facts_prompt_vars(facts: ScriptFacts) -> dict[str, str]:
    """Variables `{{fact_*}}` de los prompts de packaging."""

    def _bullets(items: Iterable[str]) -> str:
        return "\n".join(f"- {item}" for item in items) or f"- {NO_DATA}"

    return {
        "aita_phrase": confession_aita_phrase(facts.protagonist_gender),
        "fact_protagonist_gender": {"F": "mujer", "M": "hombre"}.get(facts.protagonist_gender or "", NO_DATA),
        "fact_premise": facts.premise,
        "fact_protagonist": facts.protagonist,
        "fact_antagonist": facts.antagonist,
        "fact_relationship": facts.relationship,
        "fact_conflict": _bullets(facts.conflict),
        "fact_twist": _bullets(facts.twist),
        "fact_key_quotes": _bullets(facts.key_quotes),
        "fact_scenes": _bullets(facts.scene_lines),
        "fact_person_names": ", ".join(facts.person_names) or NO_DATA,
        "fact_figures": "; ".join(facts.figure_contexts) or NO_DATA,
        "fact_spoilers": ", ".join(facts.spoiler_words) or NO_DATA,
        "fact_scene_count": str(len(facts.scene_lines)),
        "fact_absent_themes": ", ".join(facts.absent_themes) or "cualquier tema ajeno a los hechos",
    }


# --- Controles ----------------------------------------------------------------------------------------


def find_ungrounded_themes(text: str, facts: ScriptFacts, *, english: bool = False) -> list[str]:
    """Temas de alto riesgo que `text` menciona y el guion no respalda."""
    norm = _norm(text)
    hits: list[str] = []
    for theme in HIGH_RISK_THEMES:
        pattern = theme.english if english else theme.trigger
        if theme.label in facts.absent_themes and pattern is not None and pattern.search(norm):
            hits.append(theme.label)
    return hits


def script_support(text: str, facts: ScriptFacts) -> float:
    """Proporción de palabras con contenido de `text` que existen en el guion (0.0 si no tiene ninguna)."""
    stems = _stems(text)
    return sum(1 for s in stems if s in facts.script_stems) / len(stems) if stems else 0.0


def gender_errors(text: str, facts: ScriptFacts, *, field: str) -> list[str]:
    """La pregunta estilo Reddit y los adjetivos en primera persona concuerdan con quien narra."""
    wrong = find_narrator_gender_mismatches(text, facts.protagonist_gender)
    if not wrong:
        return []
    return [f"{field} no concuerda con el género de quien narra ('{wrong[0]}'); usa '{confession_aita_phrase(facts.protagonist_gender)}'."]


def spoiler_errors(text: str, facts: ScriptFacts, *, field: str, technical_only: bool = False) -> list[str]:
    """Detalles de la investigación o del desenlace que `text` adelanta."""
    hits = _spoiler_hits(text, facts.opening_stems, technical_only=technical_only)
    if not hits:
        return []
    return [f"{field} adelanta el giro ({', '.join(hits)}); insinúa la respuesta sin decir cómo fue ni cómo terminó."]


def subject_errors(text: str, facts: ScriptFacts, *, field: str) -> list[str]:
    """`text` nombra al antagonista por su vínculo con quien narra ("mi hermana", "mi jefe")."""
    if facts.relationship == NO_DATA:
        return []
    noun = _norm(facts.relationship).split()[-1]
    if re.search(rf"\b{re.escape(noun)}\b", _norm(text)):
        return []
    return [f"{field} no tiene un sujeto claro: nombra a la persona como '{facts.relationship}'."]


def quote_errors(text: str, facts: ScriptFacts, *, field: str) -> list[str]:
    """Una cita solo entra si es la frase hiriente central, no una línea cualquiera del diálogo."""
    allowed = _norm(" ".join([facts.premise, *facts.key_quotes]))
    for match in re.finditer(r"(?:^|(?<=[\s:¿¡(]))[«“\"'‘]([^«»“”\"'‘’]{4,})[»”\"'’]", text):
        words = " ".join(re.findall(r"\w+", _norm(match.group(1))))
        if words not in " ".join(re.findall(r"\w+", allowed)):
            return [f"{field} usa una cita suelta del guion ({match.group(0)}); cuenta el conflicto con tus palabras."]
    return []


# Terminan como un infinitivo y no lo son.
_NOT_INFINITIVE = frozenset(
    "lugar hogar mujer ayer bar mar par azar altar collar dolar celular similar popular familiar militar particular "
    "titular escolar millar taller alquiler caracter primer tercer cualquier placer poder deber ser amanecer atardecer "
    "anochecer porvenir pesar militar auxiliar ejemplar lunar solar hangar super lider cancer chofer alfiler".split()
)
_CLITICS = r"(?:me|te|se|nos|lo|la|le|los|las|les|melo|mela|selo|sela|selos|selas)?"
_INFINITIVE_RE = re.compile(rf"([a-z]{{2,}}(?:ar|er|ir)){_CLITICS}")


def _is_infinitive(word: str) -> bool:
    match = _INFINITIVE_RE.fullmatch(_norm(word))
    return bool(match) and match.group(1) not in _NOT_INFINITIVE


def detect_broken_infinitive(text: str) -> str | None:
    """Infinitivo suelto donde iba un verbo conjugado: "ME HUMILLÓ… Y CONSEGUIR PRUEBAS".

    "por denunciarla y dejarla sola" es correcto: el segundo infinitivo depende del primero.
    """
    for clause in re.split(r"[.…;:,¿?¡!]+", text or ""):
        words = re.findall(r"[^\W\d_]+", clause)
        lead = 0
        while lead < len(words) and _norm(words[lead]) in {"y", "e", "o", "pero", "entonces", "luego", "asi", "que"}:
            lead += 1
        if lead < len(words) and _is_infinitive(words[lead]):
            return " ".join(words[: lead + 2])
        for pos in range(1, len(words) - 1):
            if _norm(words[pos]) in {"y", "e", "pero"} and _is_infinitive(words[pos + 1]):
                if not any(_is_infinitive(w) for w in words[:pos]):
                    return " ".join(words[pos : pos + 3])
    return None


def hook_repeats_title(hook: str, title: str) -> bool:
    """El hook no aporta nada: todas sus palabras con contenido ya se leen en el título."""
    hook_stems, title_stems = set(_stems(hook)), set(_stems(title))
    if hook_stems:
        return hook_stems <= title_stems
    return " ".join(re.findall(r"\w+", _norm(hook))) in " ".join(re.findall(r"\w+", _norm(title)))


# Reacciones que un hook puede decir aunque el guion no use esas palabras: no afirman ningún hecho.
_NEUTRAL_HOOK_WORDS = frozenset(
    "venir vio quede perdone perdono perdonar canse callar calle calladas callada callado acabo acabar vuelta espero esperaba "
    "imagino tarde arrepintio arrepentida arrepentido rogo suplico pago paga cara caro limite basta silencio quedo "
    "juego riesgo plazo sola solo gratis lagrimas palabras".split()
)


_HOOK_OPENERS = frozenset("no ya se le les me nos esta este todo todos nadie nunca nada por sin y el la los las mi mis su sus yo".split())


def _hook_shape_error(hook: str) -> str | None:
    """Un hook es una frase: no un sustantivo suelto ("MÚSICA CESÓ") ni una cifra sin decir de qué ("250 MIL")."""
    words = re.findall(r"[^\W_]+", hook.casefold())
    if not words:
        return "está vacío"
    if words[0].isdigit():
        units = {"mil", "millones", "horas", "dias", "días", "semanas", "meses", "años", "dólares", "euros", "pesos"}
        return None if any(not w.isdigit() and w not in units for w in words) else "da una cifra sin decir qué significa"
    if words[-1] in {"quedó", "quedé", "tuvo", "tuve", "tenía", "dieron", "dio", "valía", "pagué", "perdí", "perdió"}:
        return f"queda sin complemento después de '{words[-1]}'"
    if words[0] in _HOOK_OPENERS or (_VERB_RE.fullmatch(words[0]) and words[0] not in _NOT_A_VERB):
        return None
    return "no empieza con un verbo ni con una negación"


def hook_fact_errors(hook: str, facts: ScriptFacts, *, field: str) -> list[str]:
    """El hook sale del guion o es una reacción neutra; nunca inventa una cifra ni muestra cómo se probó."""
    errors = grounding_errors(hook, facts, field=field, min_support=0.0) or spoiler_errors(
        hook, facts, field=field, technical_only=True
    )
    if errors:
        return errors
    unknown = [n for n in re.findall(r"\d+", hook) if not any(n in re.findall(r"\d+", f) for f in facts.figures)]
    if unknown:
        return [f"{field} usa una cifra que no está en el guion ({', '.join(unknown)})."]
    spelled = re.search(r"\b(?:mil|millon(?:es)?|cien|ciento|\w*cient[oa]s|veinti\w+|\w+enta|\w*quinient[oa]s)\b", _norm(hook))
    if spelled and not re.search(r"\d", hook) and spelled.group(0) not in _norm(facts.premise).split():
        return [f"{field} escribe una cifra en palabras ('{spelled.group(0)}'); usa los dígitos reales del guion."]
    if _mentions_person(hook, facts):
        return [f"{field} usa un nombre propio; nombra a la persona por su vínculo."]
    infinitive = detect_broken_infinitive(hook)
    if infinitive:
        return [f"{field} deja un infinitivo suelto ('{infinitive}'); conjuga el verbo."]
    words = [w for w in re.findall(r"[a-z]+", _norm(hook)) if w not in _NEUTRAL_HOOK_WORDS]
    if _stems(" ".join(words)) and script_support(" ".join(words), facts) < MIN_SCRIPT_SUPPORT:
        return [f"{field} no está anclado al guion: la mayoría de sus palabras no aparecen en los hechos reales."]
    shape = _hook_shape_error(hook)
    if shape:
        return [f"{field} {shape}; escribe una frase que se entienda sola."]
    return gender_errors(hook, facts, field=field)


# --- Capítulos ----------------------------------------------------------------------------------------

_INTERNAL_LABEL_WORDS = frozenset(
    """
    edad profesion vinculo relacion personaje personajes protagonista antagonista narrador presentacion introduccion
    contexto gancho conflicto escalada discusion discusiones tension prueba pruebas irrefutable irrefutables definitiva
    plan planes ejecucion consecuencia consecuencias inmediatas desenlace giro climax cierre conclusion conclusiones
    reflexion reflexiones final finales resolucion venganza karma traicion confrontacion descubrimiento acto escena
    parte capitulo bloque nudo inicio antecedentes detonante
    """.split()
)
MIN_CHAPTER_WORDS, MAX_CHAPTER_WORDS = 3, 9


def is_internal_chapter_label(title: str) -> bool:
    """Etiqueta de la estructura del guion ("Ejecución del plan y consecuencias") y no un hecho de la historia."""
    words = [w for w in re.findall(r"[a-z]+", _norm(title)) if len(w) >= 4 and w not in {"para", "entre", "sobre"}]
    return bool(words) and all(get_close_matches(w, _INTERNAL_LABEL_WORDS, n=1, cutoff=0.82) for w in words)


def chapter_sentence_case(title: str, proper_names: frozenset[str] = frozenset()) -> str:
    """Mayúscula solo al comienzo, en los nombres propios y después de un punto o de `¿`/`¡`."""
    names = {name.casefold(): name for name in proper_names}
    words = " ".join(title.split()).strip(" .,:;-–—").split(" ")
    result = []
    for pos, word in enumerate(words):
        bare = word.strip("¿¡\"'«»“”().,;:!?…")
        fixed = word.lower()
        if bare.casefold() in names:
            fixed = word.lower().replace(bare.lower(), names[bare.casefold()])
        if pos == 0 or words[pos - 1][-1:] in ".!?":
            fixed = re.sub(r"[^\W\d_]", lambda m: m.group(0).upper(), fixed, count=1)
        result.append(fixed)
    return " ".join(result)


def chapter_errors(title: str, facts: ScriptFacts, *, field: str) -> list[str]:
    count = len(title.split())
    if not MIN_CHAPTER_WORDS <= count <= MAX_CHAPTER_WORDS:
        return [f"{field} debe tener entre {MIN_CHAPTER_WORDS} y {MAX_CHAPTER_WORDS} palabras (recibido: {count})."]
    if is_internal_chapter_label(title):
        return [f"{field} es una etiqueta de estructura; usa un objeto, lugar o gesto concreto de esa escena."]
    if _mentions_person(title, facts):
        return [f"{field} usa un nombre propio; nombra a la persona por su vínculo."]
    cut = detect_incomplete_phrase(title)
    if cut:
        return [f"{field} está incompleto: {cut}."]
    return [*spoiler_errors(title, facts, field=field), *grounding_errors(title, facts, field=field)]


def grounding_errors(text: str, facts: ScriptFacts, *, field: str, min_support: float = MIN_SCRIPT_SUPPORT) -> list[str]:
    """Motivos por los que `text` no se sostiene en `02_script.json` (lista vacía si está anclado)."""
    leaked = detect_placeholder_leak(text)
    if leaked:
        return [f"{field} dejó sin completar un marcador de la plantilla ({leaked}); escribí el hecho real del guion."]
    themes = find_ungrounded_themes(text, facts)
    if themes:
        return [f"{field} menciona temas que no existen en el guion: {', '.join(themes)}. Usá solo los hechos reales."]
    if script_support(text, facts) < min_support:
        return [f"{field} no está anclado al guion: la mayoría de sus palabras no aparecen en los hechos reales."]
    return []


def description_grounding_errors(description: str, facts: ScriptFacts) -> list[str]:
    """Temas ajenos en toda la descripción y anclaje al guion en los párrafos narrativos."""
    field = "`description`"
    errors = grounding_errors(description, facts, field=field, min_support=0.0)
    if errors:
        return errors
    narrative = next((p for p in re.split(r"\n\s*\n", description) if p.strip() and not p.strip().startswith("#")), "")
    return grounding_errors(narrative, facts, field=field, min_support=MIN_DESCRIPTION_SUPPORT)


# --- Textos de reserva: siempre salen del guion, nunca de un título del LLM -----------------------------

_CLAUSE_SPLIT_RE = re.compile(
    r"[.,;:…¿?¡!«»“”\"()]+|\s+(?:y|pero|mientras|porque|hasta que|(?:después|despues) de que|"
    r"(?:después|despues) de descubrir que)\s+",
    re.IGNORECASE,
)
_CLAUSE_TAIL_RE = re.compile(r"\s+(?:en|durante|frente|delante|ante|desde|para)\s+", re.IGNORECASE)
_BAD_CLAUSE_START = frozenset(
    "que cuando mientras porque aunque si como donde pero sino y e o u ni de del cuyo cuya quien cual después antes "
    "hasta para lo".split()
)


def _clauses(text: str) -> list[str]:
    return [" ".join(part.split()) for part in _CLAUSE_SPLIT_RE.split(text) if part and part.strip()]


def _mentions_person(text: str, facts: ScriptFacts) -> bool:
    words = set(re.findall(r"[a-z]+", _norm(text)))
    return any(_norm(name) in words for name in facts.person_names)


def _premise_overlap(text: str, facts: ScriptFacts) -> int:
    return len(set(_stems(facts.premise)) & set(_stems(text)))


def _is_standalone(clause: str) -> bool:
    words = clause.split()
    return (
        bool(words)
        and words[0].casefold() not in _BAD_CLAUSE_START
        and detect_incomplete_phrase(clause) is None
        and any(w.casefold() not in _NOT_A_VERB for w in _VERB_RE.findall(clause))
        and not re.match(r"soy (?:yo )?(?:el|la) mal[oa]\b", _norm(clause))
    )


def script_hook_candidates(facts: ScriptFacts, *, min_words: int, max_words: int) -> list[str]:
    """Hooks en MAYÚSCULAS con cláusulas completas de la premisa y, si no alcanzan, del giro y del conflicto."""
    from_premise = [
        _CLAUSE_TAIL_RE.split(clause)[0] if len(clause.split()) > max_words else clause
        for clause in _clauses(facts.premise)
    ]
    from_premise.sort(key=lambda c: -len(c.split()))  # una de 5–7 palabras cuenta más que una de 4
    from_body = [
        c for s in (*facts.twist, *facts.conflict) for c in _clauses(s) if re.search(r"\b(?:me|mi|mis)\b", c, re.I)
    ]
    from_body.sort(key=lambda c: -_premise_overlap(c, facts))
    hooks = [
        clause.upper()
        for clause in (*from_premise, *from_body)
        if min_words <= len(clause.split()) <= max_words
        and _is_standalone(clause)
        and not _mentions_person(clause, facts)
        and not grounding_errors(clause, facts, field="hook")
    ]
    return list(dict.fromkeys(hooks))


def scene_chapter_candidates(narration: str, facts: ScriptFacts) -> list[str]:
    """Frases cortas y literales de la escena que sirven de capítulo, primero las que narra el protagonista."""
    narrated = re.sub(r"[«“\"][^«»“”\"]*[»”\"]", ". ", narration)
    clauses = [
        chapter_sentence_case(clause, facts.proper_names)
        for clause in _clauses(narrated)
        if MIN_CHAPTER_WORDS + 1 <= len(clause.split()) <= MAX_CHAPTER_WORDS and _is_standalone(clause)
    ]
    valid = [c for c in dict.fromkeys(clauses) if not chapter_errors(c, facts, field="capítulo")]
    return sorted(valid, key=lambda c: -min(1, _first_person_actions(c)))


def shorten_to_complete_phrase(text: str, max_chars: int) -> str:
    """Acorta `text` solo donde termina una oración o una cláusula completa; `""` si no hay un corte limpio."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return "" if detect_incomplete_phrase(cleaned) else cleaned
    cuts = [m.start() + 1 for m in re.finditer(r"[.!?…»](?=\s)", cleaned)]
    cuts += [m.start() for m in re.finditer(r"[,;]\s+|\s+(?:y|pero)\s+", cleaned)]
    for cut in sorted(cuts, reverse=True):
        candidate = cleaned[:cut].rstrip(" ,;:.")
        if 25 <= len(candidate) <= max_chars and detect_incomplete_phrase(candidate) is None:
            return candidate
    return ""


def premise_clause(facts: ScriptFacts, *, max_chars: int = 50) -> str:
    """Primera frase completa de la premisa que nombra al antagonista ("Mi hermana me humilló en mi cumpleaños")."""
    for clause in _clauses(facts.premise):
        if len(clause) <= max_chars and _is_standalone(clause) and not subject_errors(clause, facts, field=""):
            return f"{clause[0].upper()}{clause[1:]}"
    return ""


def script_title_candidates(facts: ScriptFacts, *, max_chars: int) -> list[str]:
    """Títulos armados solo con texto literal del guion: la premisa y las oraciones que más comparten con ella."""
    clauses = [c for c in _clauses(facts.premise) if _is_standalone(c)]
    short_premise = shorten_to_complete_phrase(facts.premise, max_chars)
    candidates = [short_premise]
    for closing in reversed(clauses[1:]):
        candidates.append(f"{clauses[0].upper()}… {closing.upper()}")
        candidates.append(f"{clauses[0]}. {closing[0].upper()}{closing[1:]}")
    candidates += [f"{c[0].upper()}{c[1:]}" for c in clauses if len(c) >= 40]
    candidates += [
        s for s in (*facts.conflict, *facts.twist) if len(s) >= 40 and "[...]" not in s and _premise_overlap(s, facts) >= 2
    ]
    candidates.append(short_premise.upper())
    return [
        c
        for c in dict.fromkeys(candidates)
        if c
        and len(c) <= max_chars
        and detect_incomplete_phrase(c) is None
        and not _mentions_person(c, facts)
        and not grounding_errors(c, facts, field="título")
    ]
