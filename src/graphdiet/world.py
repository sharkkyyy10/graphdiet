"""Seeded generator of a fictional universe with exact ground truth.

The world holds people, companies, cities and products linked by typed relations. It renders documents in
natural-sounding sentences (40 templates, coreference, distractors and dated contradictions) and asks
questions whose supporting fact ids are known exactly. A quarter of the questions are unanswerable: the slot
they ask about holds no fact, and the gold answer is "unknown".

The question templates double as the cue-to-slot rules (:func:`parse_question`) used by the absence block.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from graphdiet import lexicon
from graphdiet.rand import rng

# --------------------------------------------------------------------------------------------- schema

PERSON, COMPANY, CITY, PRODUCT = "person", "company", "city", "product"

#: relation -> (subject kind, object kind, always dated)
RELATIONS: dict[str, tuple[str, str, bool]] = {
    "born_in": (PERSON, CITY, False),
    "works_at": (PERSON, COMPANY, True),
    "mentored": (PERSON, PERSON, False),
    "founded": (PERSON, COMPANY, True),
    "ceo_of": (PERSON, COMPANY, True),
    "located_in": (COMPANY, CITY, False),
    "acquired": (COMPANY, COMPANY, True),
    "supplies": (COMPANY, COMPANY, False),
    "makes": (COMPANY, PRODUCT, False),
}

#: question-facing slot -> (relation, side the slot's entity sits on). "subj" means the entity is the
#: relation's subject and the value is its object.
SLOTS: dict[str, tuple[str, str]] = {
    "born_in": ("born_in", "subj"),
    "works_at": ("works_at", "subj"),
    "mentored_by": ("mentored", "obj"),
    "founded_by": ("founded", "obj"),
    "ceo": ("ceo_of", "obj"),
    "located_in": ("located_in", "subj"),
    "acquired_by": ("acquired", "obj"),
    "made_by": ("makes", "obj"),
}

#: slots that hold at most one true value per entity; conflicting claims on these are disputes
FUNCTIONAL_SLOTS: frozenset[str] = frozenset(
    {"born_in", "located_in", "founded_by", "acquired_by", "made_by", "mentored_by"}
)


def slot_of(rel: str, side: str) -> str | None:
    for name, (r, s) in SLOTS.items():
        if r == rel and s == side:
            return name
    return None


@dataclass(frozen=True, slots=True)
class Entity:
    name: str
    kind: str
    gender: str | None = None
    short: str | None = None


@dataclass(slots=True)
class Fact:
    id: int
    subj: str
    rel: str
    obj: str
    date: int | None = None
    #: a superseded claim: asserted by an older source, contradicted by fact ``conflict_of``
    stale: bool = False
    conflict_of: int | None = None
    #: sentence ids that state this fact
    src: list[str] = field(default_factory=list)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.subj, self.rel, self.obj)


@dataclass(slots=True)
class Sentence:
    id: str
    text: str
    facts: list[int]


@dataclass(slots=True)
class Document:
    id: str
    year: int
    title: str
    sentences: list[Sentence]

    def text(self) -> str:
        body = " ".join(s.text for s in self.sentences)
        return f"{self.title}\nPublished {self.year}\n\n{body}\n"


Chain = tuple[str, tuple[str, ...]]  # (start entity name, slots followed in order)


@dataclass(slots=True)
class Question:
    id: str
    kind: str
    text: str
    answer: str
    support: list[int]
    entities: list[str]
    chains: list[Chain]
    absent: list[str] = field(default_factory=list)
    year: int | None = None

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


@dataclass(frozen=True, slots=True)
class WorldConfig:
    seed: int = 1
    n_people: int = 1200
    n_companies: int = 900
    n_cities: int = 300
    n_products: int = 600
    n_questions: int = 2000
    unanswerable_share: float = 0.25
    conflict_rate: float = 0.10

    @staticmethod
    def quick(seed: int = 1) -> WorldConfig:
        return WorldConfig(
            seed=seed, n_people=300, n_companies=225, n_cities=75, n_products=150, n_questions=400
        )


@dataclass(slots=True)
class World:
    config: WorldConfig
    entities: dict[str, Entity]
    facts: list[Fact]
    docs: list[Document]
    questions: list[Question]

    def true_facts(self) -> list[Fact]:
        return [f for f in self.facts if not f.stale]

    def to_json(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "entities": [asdict(e) for e in self.entities.values()],
            "facts": [asdict(f) for f in self.facts],
            "docs": [asdict(d) for d in self.docs],
            "questions": [asdict(q) for q in self.questions],
        }

    @staticmethod
    def from_json(data: dict[str, Any]) -> World:
        ents = {e["name"]: Entity(**e) for e in data["entities"]}
        facts = [Fact(**f) for f in data["facts"]]
        docs = [
            Document(
                id=d["id"],
                year=d["year"],
                title=d["title"],
                sentences=[Sentence(**s) for s in d["sentences"]],
            )
            for d in data["docs"]
        ]
        questions = []
        for q in data["questions"]:
            q = dict(q)
            q["chains"] = [(c[0], tuple(c[1])) for c in q["chains"]]
            questions.append(Question(**q))
        return World(WorldConfig(**data["config"]), ents, facts, docs, questions)

    def save(self, out: Path) -> None:
        """Write ``docs/<id>.txt`` (the only input of extraction) and ``world.json`` (ground truth)."""
        (out / "docs").mkdir(parents=True, exist_ok=True)
        for d in self.docs:
            (out / "docs" / f"{d.id}.txt").write_text(d.text(), encoding="utf-8")
        (out / "world.json").write_text(json.dumps(self.to_json(), separators=(",", ":")), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> World:
        p = path / "world.json" if path.is_dir() else path
        return World.from_json(json.loads(p.read_text(encoding="utf-8")))


# ------------------------------------------------------------------------------------------ templates

#: 30 relation templates. ``{s}``/``{o}`` are subject/object mentions, ``{y}`` the fact's year.
FACT_TEMPLATES: dict[str, tuple[str, ...]] = {
    "born_in": (
        "{s} was born in {o}.",
        "Born in {o}, {s} grew up far from the coast.",
        "{s} is a native of {o}.",
    ),
    "works_at": (
        "{s} has worked at {o} since {y}.",
        "{s} joined {o} in {y}.",
        "In {y}, {s} took a job at {o}.",
    ),
    "founded": (
        "{s} founded {o} in {y}.",
        "{o} was founded by {s} in {y}.",
        "{o}, founded by {s} in {y}, is privately held.",
        "In {y}, {s} started {o}.",
    ),
    "ceo_of": (
        "{s} became chief executive of {o} in {y}.",
        "In {y}, {o} named {s} as its chief executive.",
        "{s}, who took over as CEO of {o} in {y}, declined to comment.",
        "{o} appointed {s} CEO in {y}.",
    ),
    "located_in": (
        "{s} is headquartered in {o}.",
        "{s} is based in {o}.",
        "{o}-based {s} reported steady sales.",
    ),
    "acquired": ("{s} acquired {o} in {y}.", "{o} was acquired by {s} in {y}.", "In {y}, {s} bought {o}."),
    "supplies": ("{s} supplies {o}.", "{s} is a supplier to {o}.", "{o} buys parts from {s}."),
    "makes": (
        "{s} makes the {o}.",
        "The {o} is made by {s}.",
        "In {y}, {s} launched the {o}.",
        "{s} launched the {o} in {y}.",
    ),
    "mentored": ("{s} mentored {o}.", "{o} was mentored by {s}.", "{o} trained under {s}."),
}
#: templates of ``makes`` that state a year (the others do not)
DATED_MAKES = (2, 3)

#: 10 distractor templates: they mention entities but state no relation. ``{p}`` person, ``{c}`` company,
#: ``{x}`` city, ``{d}`` product.
DISTRACTORS: tuple[str, ...] = (
    "Analysts expect {c} to grow next year.",
    "{x} is known for its long winters.",
    "{p} spoke at a conference in {x}.",
    "Shares of {c} rose slightly.",
    "{p} declined to comment.",
    "{p} visited {c} last spring.",
    "{c} opened a small office in {x}.",
    "The {d} was reviewed favourably.",
    "Few people outside {x} had heard of {c}.",
    "{p} praised the {d} in an interview.",
)

assert sum(len(v) for v in FACT_TEMPLATES.values()) + len(DISTRACTORS) == 40

# ------------------------------------------------------------------------------------------ questions

#: (kind, text template, chains as (placeholder, slots)). These are also the cue-to-slot rules.
QUESTION_TEMPLATES: tuple[tuple[str, str, tuple[tuple[str, tuple[str, ...]], ...]], ...] = (
    ("1hop", "Where was {e} born?", (("e", ("born_in",)),)),
    ("1hop", "Where is {e} headquartered?", (("e", ("located_in",)),)),
    ("1hop", "Who founded {e}?", (("e", ("founded_by",)),)),
    ("1hop", "Which company makes the {e}?", (("e", ("made_by",)),)),
    ("1hop", "Who acquired {e}?", (("e", ("acquired_by",)),)),
    ("1hop", "Who mentored {e}?", (("e", ("mentored_by",)),)),
    ("2hop", "Who founded the company that acquired {e}?", (("e", ("acquired_by", "founded_by")),)),
    ("2hop", "Where is the company that makes the {e} headquartered?", (("e", ("made_by", "located_in")),)),
    ("2hop", "Where was the founder of {e} born?", (("e", ("founded_by", "born_in")),)),
    ("2hop", "Who mentored the founder of {e}?", (("e", ("founded_by", "mentored_by")),)),
    (
        "3hop",
        "Where was the founder of the company that acquired {e} born?",
        (("e", ("acquired_by", "founded_by", "born_in")),),
    ),
    (
        "3hop",
        "Where was the founder of the company that makes the {e} born?",
        (("e", ("made_by", "founded_by", "born_in")),),
    ),
    (
        "3hop",
        "Where is the company that acquired the maker of the {e} headquartered?",
        (("e", ("made_by", "acquired_by", "located_in")),),
    ),
    (
        "comparison",
        "Which was founded earlier, {e1} or {e2}?",
        (("e1", ("founded_by",)), ("e2", ("founded_by",))),
    ),
    (
        "comparison",
        "Which was acquired first, {e1} or {e2}?",
        (("e1", ("acquired_by",)), ("e2", ("acquired_by",))),
    ),
    ("temporal", "Who ran {e} in {y}?", (("e", ("ceo",)),)),
)


def _template_regex(text: str) -> re.Pattern[str]:
    pattern = re.escape(text)
    pattern = pattern.replace(r"\{e1\}", r"(?P<e1>.+?)").replace(r"\{e2\}", r"(?P<e2>.+?)")
    pattern = pattern.replace(r"\{e\}", r"(?P<e>.+?)").replace(r"\{y\}", r"(?P<y>\d{4})")
    return re.compile(f"^{pattern}$", re.IGNORECASE)


#: most specific first, so "Where was the founder of X born?" is not read as "Where was {e} born?"
_CUE_RULES = sorted(
    ((_template_regex(t), t, chains) for _, t, chains in QUESTION_TEMPLATES),
    key=lambda r: -len(re.sub(r"\{\w+\}", "", r[1])),
)


@dataclass(frozen=True, slots=True)
class ParsedQuestion:
    chains: list[Chain]
    year: int | None


def parse_question(text: str) -> ParsedQuestion | None:
    """Cue-to-slot rules: map a question to the (entity, slot) chains it implies, or None if no rule fits.

    Entity mentions are returned exactly as written; callers link them to graph entities.
    """
    t = " ".join(text.strip().split())
    for regex, _, chains in _CUE_RULES:
        m = regex.match(t)
        if not m:
            continue
        groups = m.groupdict()
        year = int(groups["y"]) if groups.get("y") else None
        return ParsedQuestion([(groups[ph].strip(), slots) for ph, slots in chains], year)
    return None


# ------------------------------------------------------------------------------------------ generator


class _Gen:
    def __init__(self, cfg: WorldConfig) -> None:
        self.cfg = cfg
        self.r = rng(cfg.seed)
        self.entities: dict[str, Entity] = {}
        self.facts: list[Fact] = []
        self.by_slot: dict[tuple[str, str], list[Fact]] = defaultdict(list)
        self.kinds_cache: dict[str, list[str]] = {}

    # ---- helpers
    def pick(self, seq: Sequence[str]) -> str:
        return seq[int(self.r.integers(len(seq)))]

    def chance(self, p: float) -> bool:
        return bool(self.r.random() < p)

    def year(self, lo: int, hi: int) -> int:
        return int(self.r.integers(lo, hi + 1))

    def unique(self, make: Callable[[], str], taken: set[str]) -> str:
        for _ in range(10_000):
            s = make()
            if s not in taken and s not in self.entities:
                taken.add(s)
                return s
        raise RuntimeError("name space exhausted")

    def syllable_word(self, endings: Sequence[str]) -> str:
        w = (
            self.pick(lexicon.ONSETS)
            + self.pick(lexicon.VOWELS)
            + self.pick(lexicon.CODAS)
            + self.pick(endings)
        )
        return w[0].upper() + w[1:].lower()

    def kinds(self, kind: str) -> list[str]:
        return [e.name for e in self.entities.values() if e.kind == kind]

    def add_fact(self, subj: str, rel: str, obj: str, date: int | None = None) -> Fact:
        f = Fact(id=len(self.facts), subj=subj, rel=rel, obj=obj, date=date)
        self.facts.append(f)
        for side, ent in (("subj", subj), ("obj", obj)):
            slot = slot_of(rel, side)
            if slot:
                self.by_slot[(ent, slot)].append(f)
        return f

    # ---- entities
    def make_entities(self) -> None:
        taken: set[str] = set()
        for _ in range(self.cfg.n_people):
            gender = "f" if self.chance(0.5) else "m"
            first_pool = lexicon.FIRST_F if gender == "f" else lexicon.FIRST_M

            def person(fp: Sequence[str] = first_pool) -> str:
                return f"{self.pick(fp)} {self.pick(lexicon.SURNAMES)}"

            name = self.unique(person, taken)
            self.entities[name] = Entity(name, PERSON, gender, name.split()[-1])
        roots: set[str] = set()
        for _ in range(self.cfg.n_companies):
            root = self.unique(lambda: self.syllable_word(lexicon.COMPANY_ENDINGS), roots)
            name = f"{root} {self.pick(lexicon.COMPANY_SUFFIXES)}"
            self.entities[name] = Entity(name, COMPANY, None, root)
        for _ in range(self.cfg.n_cities):
            city = self.unique(lambda: self.syllable_word(lexicon.CITY_ENDINGS), roots)
            self.entities[city] = Entity(city, CITY)
        codes: set[str] = set()
        for _ in range(self.cfg.n_products):

            def product() -> str:
                letter = chr(ord("A") + int(self.r.integers(26)))
                return f"{self.pick(lexicon.PRODUCT_WORDS)} {letter}{int(self.r.integers(1, 10))}"

            name = self.unique(product, codes)
            self.entities[name] = Entity(name, PRODUCT)
        self.kinds_cache = {k: self.kinds(k) for k in (PERSON, COMPANY, CITY, PRODUCT)}

    # ---- facts
    def make_facts(self) -> None:
        people, companies = self.kinds_cache[PERSON], self.kinds_cache[COMPANY]
        cities, products = self.kinds_cache[CITY], self.kinds_cache[PRODUCT]
        for p in people:
            if self.chance(0.95):
                self.add_fact(p, "born_in", self.pick(cities))
            for c in sorted({self.pick(companies) for _ in range(int(self.r.integers(1, 4)))}):
                self.add_fact(p, "works_at", c, self.year(1990, 2024))
            if self.chance(0.6):
                mentor = self.pick(people)
                if mentor != p:
                    self.add_fact(mentor, "mentored", p)
        founded_year: dict[str, int] = {}
        for c in companies:
            fy = self.year(1950, 2015)
            founded_year[c] = fy
            if self.chance(0.95):
                self.add_fact(c, "located_in", self.pick(cities))
            if self.chance(0.85):
                self.add_fact(self.pick(people), "founded", c, fy)
            n_ceo = int(self.r.integers(1, 5))
            starts = sorted({self.year(fy + 1, 2024) for _ in range(n_ceo)})
            ceos = list(dict.fromkeys(self.pick(people) for _ in range(len(starts) * 2)))[: len(starts)]
            for who, y in zip(ceos, starts, strict=False):
                self.add_fact(who, "ceo_of", c, y)
            for buyer in sorted({self.pick(companies) for _ in range(int(self.r.integers(1, 5)))}):
                if buyer != c:
                    self.add_fact(c, "supplies", buyer)
        for c in companies:
            if self.chance(0.3):
                buyer = self.pick(companies)
                if buyer != c:
                    self.add_fact(
                        buyer, "acquired", c, self.year(max(founded_year[c], founded_year[buyer]) + 1, 2025)
                    )
        for d in products:
            if self.chance(0.97):
                maker = self.pick(companies)
                self.add_fact(
                    maker, "makes", d, self.year(founded_year[maker], 2025) if self.chance(0.5) else None
                )

    def make_conflicts(self) -> list[Fact]:
        """Give ``conflict_rate`` of the functional facts an older source that claims a different value."""
        stale: list[Fact] = []
        for f in list(self.facts):
            slot = next((s for s in FUNCTIONAL_SLOTS if SLOTS[s][0] == f.rel), None)
            if slot is None or not self.chance(self.cfg.conflict_rate):
                continue
            side = SLOTS[slot][1]
            value_kind = RELATIONS[f.rel][1] if side == "subj" else RELATIONS[f.rel][0]
            pool = self.kinds_cache[value_kind]
            current = f.obj if side == "subj" else f.subj
            wrong = self.pick(pool)
            if wrong == current:
                continue
            subj, obj = (f.subj, wrong) if side == "subj" else (wrong, f.obj)
            if subj == obj:
                continue
            s = Fact(
                id=len(self.facts), subj=subj, rel=f.rel, obj=obj, date=f.date, stale=True, conflict_of=f.id
            )
            self.facts.append(s)
            stale.append(s)
        return stale

    # ---- documents
    def mention(self, ent: str, doc_seen: set[str], anchor: str, initial: bool) -> str:
        e = self.entities[ent]
        if ent not in doc_seen:
            doc_seen.add(ent)
            return ent
        if ent == anchor and initial and e.kind in (PERSON, COMPANY) and self.chance(0.3):
            if e.kind == PERSON:
                return "she" if e.gender == "f" else "he"
            return self.pick(("the company", "the firm"))
        if e.short and e.kind in (PERSON, COMPANY) and self.chance(0.35):
            return e.short
        return ent

    def render(self, template: str, values: dict[str, str], seen: set[str], anchor: str) -> str:
        first = re.match(r"^\{(\w)\}", template)
        parts: dict[str, str] = {}
        for key, ent in values.items():
            if key == "y":
                parts[key] = ent
                continue
            parts[key] = self.mention(ent, seen, anchor, initial=bool(first and first.group(1) == key))
        text = template.format(**parts)
        return text[0].upper() + text[1:]

    def fact_sentence(self, f: Fact, seen: set[str], anchor: str) -> str:
        options = FACT_TEMPLATES[f.rel]
        if f.rel == "makes":
            idx = [i for i in range(len(options)) if (i in DATED_MAKES) == (f.date is not None)]
            template = options[idx[int(self.r.integers(len(idx)))]]
        else:
            template = self.pick(options)
        values = {"s": f.subj, "o": f.obj}
        if f.date is not None:
            values["y"] = str(f.date)
        return self.render(template, values, seen, anchor)

    def distractor(self, seen: set[str], anchor: str) -> str:
        values = {
            "p": self.pick(self.kinds_cache[PERSON]),
            "c": self.pick(self.kinds_cache[COMPANY]),
            "x": self.pick(self.kinds_cache[CITY]),
            "d": self.pick(self.kinds_cache[PRODUCT]),
        }
        template = self.pick(DISTRACTORS)
        used = {k: v for k, v in values.items() if "{" + k + "}" in template}
        return self.render(template, used, seen, anchor)

    def make_docs(self, stale: list[Fact]) -> list[Document]:
        anchor_of: dict[int, str] = {}
        for f in self.facts:
            if f.stale:
                continue
            anchor_of[f.id] = {
                "born_in": f.subj,
                "works_at": f.subj,
                "mentored": f.obj,
                "founded": f.obj,
                "ceo_of": f.obj,
                "located_in": f.subj,
                "acquired": f.obj,
                "supplies": f.subj,
                "makes": f.subj,
            }[f.rel]
        grouped: dict[str, list[Fact]] = defaultdict(list)
        for fid, a in anchor_of.items():
            grouped[a].append(self.facts[fid])
        stale_by_true = {s.conflict_of: s for s in stale}
        docs: list[Document] = []
        for anchor in grouped:  # insertion order: deterministic
            facts = grouped[anchor]
            order = [facts[i] for i in self.r.permutation(len(facts))]
            dates = [f.date for f in facts if f.date is not None]
            year = min(2026, max(2017, max(dates, default=2017) + int(self.r.integers(0, 2))))
            doc = Document(id=f"d{len(docs) + 1}", year=year, title=f"Profile: {anchor}", sentences=[])
            seen: set[str] = set()
            items: list[Fact | None] = list(order)
            for _ in range(int(self.r.integers(1, 4))):
                items.insert(int(self.r.integers(1, len(items) + 1)), None)
            for item in items:
                text = (
                    self.distractor(seen, anchor) if item is None else self.fact_sentence(item, seen, anchor)
                )
                sid = f"{doc.id}.s{len(doc.sentences) + 1}"
                doc.sentences.append(Sentence(sid, text, [] if item is None else [item.id]))
                if item is not None:
                    item.src.append(sid)
            docs.append(doc)
            for f in facts:
                s = stale_by_true.get(f.id)
                if s is None:
                    continue
                brief = Document(
                    id=f"d{len(docs) + 1}",
                    year=year - int(self.r.integers(1, 6)),
                    title="News brief",
                    sentences=[],
                )
                bseen: set[str] = set()
                lines: list[tuple[str, list[int]]] = [(self.fact_sentence(s, bseen, ""), [s.id])]
                lines.insert(int(self.r.integers(0, 2)), (self.distractor(bseen, ""), []))
                for text, ids in lines:
                    sid = f"{brief.id}.s{len(brief.sentences) + 1}"
                    brief.sentences.append(Sentence(sid, text, ids))
                    if ids:
                        s.src.append(sid)
                docs.append(brief)
        return docs

    # ---- questions
    def follow(self, ent: str, slot: str) -> list[tuple[Fact, str]]:
        side = SLOTS[slot][1]
        return [(f, f.obj if side == "subj" else f.subj) for f in self.by_slot.get((ent, slot), [])]

    def walk(self, start: str, slots: Iterable[str]) -> tuple[list[int], str | None, str | None]:
        """Follow functional slots. Returns (support ids, final value, first absent slot id)."""
        support: list[int] = []
        cur = start
        for slot in slots:
            hits = self.follow(cur, slot)
            if not hits:
                return support, None, f"{cur}.{slot}"
            if len(hits) > 1:
                return support, None, "ambiguous"
            f, cur = hits[0]
            support.append(f.id)
        return support, cur, None

    def make_questions(self) -> list[Question]:
        n_un = round(self.cfg.n_questions * self.cfg.unanswerable_share)
        n_ans = self.cfg.n_questions - n_un
        mix = {"1hop": 0.25, "2hop": 0.25, "3hop": 0.15, "comparison": 0.15, "temporal": 0.20}
        quota = {k: round(v * n_ans) for k, v in mix.items()}
        quota["1hop"] += n_ans - sum(quota.values())
        start_kind = {
            "born_in": PERSON,
            "mentored_by": PERSON,
            "located_in": COMPANY,
            "founded_by": COMPANY,
            "acquired_by": COMPANY,
            "ceo": COMPANY,
            "made_by": PRODUCT,
        }
        out: list[Question] = []
        texts: set[str] = set()
        by_kind: dict[str, list[tuple[str, tuple[tuple[str, tuple[str, ...]], ...]]]] = defaultdict(list)
        for kind, text, chains in QUESTION_TEMPLATES:
            by_kind[kind].append((text, chains))

        def emit(q: Question) -> bool:
            if q.text in texts:
                return False
            texts.add(q.text)
            out.append(q)
            return True

        def chain_question(kind: str, want_answerable: bool) -> Question | None:
            pool = [t for k, ts in by_kind.items() if k in ("1hop", "2hop", "3hop") for t in ts]
            if want_answerable:
                pool = by_kind[kind]
            text, chains = pool[int(self.r.integers(len(pool)))]
            slots = chains[0][1]
            start = self.pick(self.kinds_cache[start_kind[slots[0]]])
            support, value, absent = self.walk(start, slots)
            if absent == "ambiguous":
                return None
            if want_answerable and value is None:
                return None
            if not want_answerable and absent is None:
                return None
            hops = {1: "1hop", 2: "2hop", 3: "3hop"}[len(slots)]
            return Question(
                id="",
                kind=hops if want_answerable else "unanswerable",
                text=text.format(e=start),
                answer=value if value is not None else "unknown",
                support=support,
                entities=[start],
                chains=[(start, slots)],
                absent=[] if absent is None else [absent],
            )

        def comparison() -> Question | None:
            text, chains = by_kind["comparison"][int(self.r.integers(2))]
            slot = chains[0][1][0]
            a, b = self.pick(self.kinds_cache[COMPANY]), self.pick(self.kinds_cache[COMPANY])
            fa, fb = self.follow(a, slot), self.follow(b, slot)
            if a == b or len(fa) != 1 or len(fb) != 1:
                return None
            ya, yb = fa[0][0].date, fb[0][0].date
            if ya is None or yb is None or ya == yb:
                return None
            return Question(
                id="",
                kind="comparison",
                text=text.format(e1=a, e2=b),
                answer=a if ya < yb else b,
                support=[fa[0][0].id, fb[0][0].id],
                entities=[a, b],
                chains=[(a, (slot,)), (b, (slot,))],
            )

        def temporal() -> Question | None:
            c = self.pick(self.kinds_cache[COMPANY])
            tenures = sorted((f for f, _ in self.follow(c, "ceo")), key=lambda f: f.date or 0)
            if not tenures:
                return None
            i = int(self.r.integers(len(tenures)))
            start = tenures[i].date or 0
            end = (tenures[i + 1].date or 2026) - 1 if i + 1 < len(tenures) else 2025
            if end < start:
                return None
            y = self.year(start, end)
            support = [tenures[i].id] + ([tenures[i + 1].id] if i + 1 < len(tenures) else [])
            return Question(
                id="",
                kind="temporal",
                text=f"Who ran {c} in {y}?",
                answer=tenures[i].subj,
                support=support,
                entities=[c],
                chains=[(c, ("ceo",))],
                year=y,
            )

        makers: dict[str, Callable[[], Question | None]] = {
            "1hop": lambda: chain_question("1hop", True),
            "2hop": lambda: chain_question("2hop", True),
            "3hop": lambda: chain_question("3hop", True),
            "comparison": comparison,
            "temporal": temporal,
        }
        plan = [(k, n) for k, n in quota.items()] + [("unanswerable", n_un)]
        for kind, n in plan:
            made, tries = 0, 0
            while made < n:
                tries += 1
                if tries > 400 * max(n, 1):
                    raise RuntimeError(f"could not generate enough {kind} questions")
                q = chain_question("1hop", False) if kind == "unanswerable" else makers[kind]()
                if q is not None and emit(q):
                    made += 1
        order = self.r.permutation(len(out))
        shuffled = [out[i] for i in order]
        for i, q in enumerate(shuffled):
            q.id = f"q{i + 1}"
        return shuffled


def generate(cfg: WorldConfig) -> World:
    """Build the whole world deterministically from ``cfg.seed``."""
    g = _Gen(cfg)
    g.make_entities()
    g.make_facts()
    stale = g.make_conflicts()
    docs = g.make_docs(stale)
    questions = g.make_questions()
    return World(cfg, g.entities, g.facts, docs, questions)


def fact_counts(world: World) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for f in world.facts:
        counts[f.rel] += 1
    return dict(sorted(counts.items()))


def question_counts(world: World) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for q in world.questions:
        counts[q.kind] += 1
    return dict(sorted(counts.items()))


def support_reachable(world: World, q: Question) -> bool:
    """Every gold fact lies on a path from a question entity through the gold facts themselves."""
    if not q.support:
        return True
    facts = [world.facts[i] for i in q.support]
    reached = set(q.entities)
    pending = list(facts)
    while pending:
        nxt = [f for f in pending if not ({f.subj, f.obj} & reached)]
        if len(nxt) == len(pending):
            return False
        for f in pending:
            if {f.subj, f.obj} & reached:
                reached |= {f.subj, f.obj}
        pending = nxt
    return True
