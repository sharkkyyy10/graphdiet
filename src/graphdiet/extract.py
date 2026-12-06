"""Rule-based, deterministic triple extraction.

Pipeline per document: read the dateline, split sentences, match a verb lexicon of sentence patterns
(including apposition and passive forms), then link every mention to an entity:

* full names are canonical; their first mention registers aliases (surname, company root),
* short names resolve through the document's aliases first, then the global alias table,
* pronouns ("she", "he") and definite descriptions ("the company", "the firm") resolve to the document's
  topic (the person or company its title names) when it agrees in type and gender and has been mentioned,
  otherwise to the most recent agreeing entity.

The extractor is part of the system under evaluation, so :func:`evaluate` measures its precision and recall
against the world's ground truth.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from graphdiet import lexicon

CAP = r"[A-Z][A-Za-z0-9]*"
NAME = rf"{CAP}(?: {CAP})*"
PRON = r"(?:[Ss]he|[Hh]e|[Tt]he (?:company|firm))\b"
M = rf"(?:{PRON}|{NAME})"
Y = r"(?P<y>\d{4})"

_PERSON, _COMPANY, _CITY, _PRODUCT = "person", "company", "city", "product"
KINDS = {
    "born_in": (_PERSON, _CITY),
    "works_at": (_PERSON, _COMPANY),
    "mentored": (_PERSON, _PERSON),
    "founded": (_PERSON, _COMPANY),
    "ceo_of": (_PERSON, _COMPANY),
    "located_in": (_COMPANY, _CITY),
    "acquired": (_COMPANY, _COMPANY),
    "supplies": (_COMPANY, _COMPANY),
    "makes": (_COMPANY, _PRODUCT),
}


def _p(pattern: str) -> re.Pattern[str]:
    return re.compile(
        pattern.replace("{S}", rf"(?P<s>{M})").replace("{O}", rf"(?P<o>{M})").replace("{Y}", Y) + r"\."
    )


#: verb lexicon: relation -> sentence patterns (full match). {S} subject, {O} object, {Y} year.
LEXICON: dict[str, tuple[re.Pattern[str], ...]] = {
    "born_in": (
        _p(r"{S} was born in {O}"),
        _p(r"Born in {O}, {S} [a-z][^.]*"),
        _p(r"{S} is a native of {O}"),
        _p(r"{S} hails from {O}"),
    ),
    "works_at": (
        _p(r"{S} has worked at {O} since {Y}"),
        _p(r"{S} joined {O} in {Y}"),
        _p(r"In {Y}, {S} took a job at {O}"),
    ),
    "founded": (
        _p(r"{S} founded {O} in {Y}"),
        _p(r"{O} was founded by {S} in {Y}"),
        _p(r"{O}, founded by {S} in {Y}, [a-z][^.]*"),
        _p(r"In {Y}, {S} (?:started|founded) {O}"),
    ),
    "ceo_of": (
        _p(r"{S} became (?:chief executive|CEO) of {O} in {Y}"),
        _p(r"In {Y}, {O} named {S} as its (?:chief executive|CEO)"),
        _p(r"{S}, who took over as (?:CEO|chief executive) of {O} in {Y}, [a-z][^.]*"),
        _p(r"{O} appointed {S} (?:CEO|chief executive) in {Y}"),
    ),
    "located_in": (
        _p(r"{S} is (?:headquartered|based) in {O}"),
        _p(r"(?P<o>" + CAP + r")-based (?P<s>" + NAME + r") [a-z][^.]*"),
    ),
    "acquired": (
        _p(r"{S} (?:acquired|bought) {O} in {Y}"),
        _p(r"{O} was acquired by {S} in {Y}"),
        _p(r"In {Y}, {S} (?:bought|acquired) {O}"),
    ),
    "supplies": (
        _p(r"{S} supplies {O}"),
        _p(r"{S} is a supplier to {O}"),
        _p(r"{O} buys parts from {S}"),
    ),
    "makes": (
        _p(r"{S} makes the {O}"),
        _p(r"The {O} is made by {S}"),
        _p(r"In {Y}, {S} launched the {O}"),
        _p(r"{S} launched the {O} in {Y}"),
    ),
    "mentored": (
        _p(r"{S} mentored {O}"),
        _p(r"{O} was mentored by {S}"),
        _p(r"{O} trained under {S}"),
    ),
}

_SENT_SPLIT = re.compile(r"(?<=\.)\s+(?=[A-Z])")
_NAME_SCAN = re.compile(rf"\b{NAME}\b")
_PRON_RE = re.compile(rf"^{PRON}$")
_SUFFIXES = frozenset(lexicon.COMPANY_SUFFIXES)


@dataclass(frozen=True, slots=True)
class Triple:
    subj: str
    rel: str
    obj: str
    date: int | None
    sentence_id: str
    doc_id: str
    doc_year: int

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.subj, self.rel, self.obj)


@dataclass(frozen=True, slots=True)
class ParsedDoc:
    id: str
    year: int
    sentences: list[tuple[str, str]]  # (sentence id, text)
    title: str = ""


def parse_doc(doc_id: str, text: str) -> ParsedDoc:
    lines = text.split("\n")
    m = re.match(r"Published (\d{4})", lines[1] if len(lines) > 1 else "")
    year = int(m.group(1)) if m else 0
    body = " ".join(line.strip() for line in lines[2:] if line.strip())
    parts = [s for s in _SENT_SPLIT.split(body) if s]
    title = lines[0].strip() if lines else ""
    return ParsedDoc(doc_id, year, [(f"{doc_id}.s{i + 1}", s) for i, s in enumerate(parts)], title)


def read_docs(docs_dir: Path) -> list[ParsedDoc]:
    files = sorted(docs_dir.glob("*.txt"), key=lambda p: (len(p.stem), p.stem))
    return [parse_doc(p.stem, p.read_text(encoding="utf-8")) for p in files]


def _person_name(mention: str) -> bool:
    parts = mention.split()
    return len(parts) >= 2 and parts[0] in lexicon.GENDER_OF_FIRST


def _company_name(mention: str) -> bool:
    parts = mention.split()
    return len(parts) >= 2 and parts[-1] in _SUFFIXES


def build_alias_table(docs: Iterable[ParsedDoc]) -> dict[str, set[str]]:
    """Global aliases from first (full-name) mentions: surname -> people, root -> companies."""
    table: dict[str, set[str]] = defaultdict(set)
    for doc in docs:
        for _, text in doc.sentences:
            for m in _NAME_SCAN.finditer(text):
                name = m.group(0)
                if _person_name(name):
                    table[name.split()[-1]].add(name)
                elif _company_name(name):
                    table[" ".join(name.split()[:-1])].add(name)
    return dict(table)


def doc_topic(title: str) -> tuple[str, str] | None:
    """The person or company a document's title names, if any (its discourse topic)."""
    for m in _NAME_SCAN.finditer(title):
        name = m.group(0)
        if _person_name(name):
            return name, _PERSON
        if _company_name(name):
            return name, _COMPANY
    return None


class _DocState:
    """Per-document linking state: local aliases, the document topic and a recency list of entities."""

    def __init__(self, global_aliases: dict[str, set[str]], topic: tuple[str, str] | None = None) -> None:
        self.aliases: dict[str, str] = {}
        self.recent: list[tuple[str, str]] = []
        self.global_aliases = global_aliases
        self.topic = topic

    def _agrees(self, name: str, kind: str, want_kind: str, gender: str | None) -> bool:
        if kind != want_kind:
            return False
        return gender is None or lexicon.GENDER_OF_FIRST.get(name.split()[0]) == gender

    def register(self, name: str, kind: str) -> None:
        if kind == _PERSON:
            self.aliases[name.split()[-1]] = name
        elif kind == _COMPANY:
            self.aliases[" ".join(name.split()[:-1])] = name

    def touch(self, name: str, kind: str) -> None:
        self.recent.append((name, kind))

    def resolve_pronoun(self, mention: str) -> tuple[str, str] | None:
        """Topic first (when it agrees and has been mentioned), then the most recent agreeing entity."""
        low = mention.lower()
        want, gender = (_PERSON, "f" if low == "she" else "m") if low in ("she", "he") else (_COMPANY, None)
        if self.topic and self.topic in self.recent and self._agrees(*self.topic, want, gender):
            return self.topic
        for name, kind in reversed(self.recent):
            if self._agrees(name, kind, want, gender):
                return name, kind
        return None

    def resolve(self, mention: str, kind: str) -> str | None:
        if _PRON_RE.match(mention):
            hit = self.resolve_pronoun(mention)
            return hit[0] if hit and hit[1] == kind else None
        if kind == _PERSON:
            if _person_name(mention):
                self.register(mention, kind)
                return mention
            return self._alias(mention)
        if kind == _COMPANY:
            if _company_name(mention):
                self.register(mention, kind)
                return mention
            return self._alias(mention)
        return mention  # cities and products are named in full

    def _alias(self, mention: str) -> str | None:
        if mention in self.aliases:
            return self.aliases[mention]
        hits = self.global_aliases.get(mention, set())
        return next(iter(hits)) if len(hits) == 1 else None

    def scan(self, text: str) -> None:
        """Update recency with every person or company named in a sentence, in reading order."""
        for m in _NAME_SCAN.finditer(text):
            name = m.group(0)
            if _person_name(name):
                self.register(name, _PERSON)
                self.touch(name, _PERSON)
            elif _company_name(name):
                self.register(name, _COMPANY)
                self.touch(name, _COMPANY)
            else:
                for token in (name, name.split()[-1]):
                    full = self.aliases.get(token)
                    if full:
                        self.touch(full, _PERSON if _person_name(full) else _COMPANY)
                        break


def extract_sentence(text: str) -> list[tuple[str, re.Match[str]]]:
    hits = []
    for rel, patterns in LEXICON.items():
        for pat in patterns:
            m = pat.fullmatch(text)
            if m:
                hits.append((rel, m))
                break
    return hits


def extract_doc(doc: ParsedDoc, global_aliases: dict[str, set[str]]) -> list[Triple]:
    state = _DocState(global_aliases, doc_topic(doc.title))
    out: list[Triple] = []
    for sid, text in doc.sentences:
        for rel, m in extract_sentence(text):
            sk, ok = KINDS[rel]
            spans = sorted((m.start(g), g) for g in ("s", "o"))
            resolved: dict[str, str | None] = {}
            for _, g in spans:
                resolved[g] = state.resolve(m.group(g), sk if g == "s" else ok)
                if _PRON_RE.match(m.group(g)) and resolved[g]:
                    state.touch(resolved[g] or "", sk if g == "s" else ok)
            s, o = resolved["s"], resolved["o"]
            if s and o and s != o:
                y = m.groupdict().get("y")
                out.append(Triple(s, rel, o, int(y) if y else None, sid, doc.id, doc.year))
        state.scan(text)
    return out


def extract(docs: list[ParsedDoc]) -> list[Triple]:
    aliases = build_alias_table(docs)
    triples: list[Triple] = []
    for doc in docs:
        triples.extend(extract_doc(doc, aliases))
    return triples


@dataclass(frozen=True, slots=True)
class ExtractionScore:
    precision: float
    recall: float
    f1: float
    date_accuracy: float
    extracted: int
    gold: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "date_accuracy": round(self.date_accuracy, 4),
            "extracted": self.extracted,
            "gold": self.gold,
        }


def evaluate(
    gold: Iterable[tuple[str, tuple[str, str, str], int | None]], triples: Iterable[Triple]
) -> ExtractionScore:
    """Precision and recall of (sentence, subject, relation, object) against the world's statements."""
    gold_map = {(sid, key): date for sid, key, date in gold}
    got = {(t.sentence_id, t.key): t.date for t in triples}
    hit = set(gold_map) & set(got)
    p = len(hit) / len(got) if got else 0.0
    r = len(hit) / len(gold_map) if gold_map else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    dated = [k for k in hit if gold_map[k] is not None]
    date_ok = sum(1 for k in dated if got[k] == gold_map[k]) / len(dated) if dated else 1.0
    return ExtractionScore(p, r, f1, date_ok, len(got), len(gold_map))
