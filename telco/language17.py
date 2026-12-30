import re
from random import Random

from telco.integrity14 import inspect_label, reading, verify_pair
from telco.synthesis import Fact, Item


def plan(block: int, rng: Random) -> list[tuple[int, str]]:
    choices = [(0, t) for t in ("TRUE", "FALSE") for _ in range(10)]
    for n, count in ((3, 4), (4, 10), (5, 6)):
        choices.extend((n, "ABCDE"[(block + i) % n]) for i in range(count))
    rng.shuffle(choices)
    return choices


def variation(text: str) -> str:
    words = {
        "send": "transmit",
        "notify": "inform",
        "prior to": "before",
        "following receipt of": "after receiving",
        "in order to": "to",
        "in the absence of": "without",
        "upon receiving": "on receipt of",
        "is used to": "serves to",
        "consists of": "is made up of",
        "is required to": "must",
        "in the event that": "if",
    }
    for k, v in words.items():
        text = re.sub(r"(?<![\w-])" + k + r"(?![\w-])", v, text)
    return text


def phrases(f: Fact, mc: bool, index: int) -> tuple[str, str]:
    s = f.stem.rstrip(".")
    t = variation(s)
    if f.kind == "actor":
        choices = (
            (
                (
                    f"To {t}, which entity has the obligation to act?",
                    f"Which node or function is required to {s}?",
                ),
                (f"Whose duty is it to {t}?", f"Who shall {s}?"),
                (f"Which party must {t}?", f"Which entity is assigned the task to {s}?"),
            )
            if mc
            else (
                (f"It falls to the @ to {t}.", f"The @ is required to {s}."),
                (f"To comply, the @ must {t}.", f"The duty to {s} rests with the @."),
                (f"The @ is tasked with this action: {t}.", f"It is mandatory for the @ to {s}."),
            )
        )
    elif f.kind == "definition":
        choices = (
            (
                (f"What does the standard call {t}?", f"Which expression denotes {s}?"),
                (f"Which name applies to {t}?", f"Which term is used for {s}?"),
                (f"Identify the term denoting {t}.", f"Which option means {s}?"),
            )
            if mc
            else (
                (f"In this context, @ denotes {t}.", f"The term @ means {s}."),
                (f"@ is the name given to {t}.", f"By definition, @ refers to {s}."),
                (f"The designation @ stands for {t}.", f"The expression @ describes {s}."),
            )
        )
    elif f.kind == "field":
        k, c = re.findall('"([^"]+)"', s)
        choices = (
            (
                (f"How is {k} classified under {c}?", f"Which {c} is given for {k}?"),
                (f"What should be entered for {c} against {k}?", f"For {k}, what is the {c}?"),
                (f'Which value corresponds to "{k}" in {c}?', f"Find the {c} associated with {k}."),
            )
            if mc
            else (
                (f"Under {c}, {k} is marked @.", f"The {c} entry for {k} reads @."),
                (f'For "{k}", {c} is recorded as @.', f"The {c} listed against {k} is @."),
                (f"{k} carries the value @ in {c}.", f"@ is the specified {c} for {k}."),
            )
        )
    else:
        if s.count("____") != 1 or mc and not s.endswith("____"):
            raise ValueError("Bad value")
        a = t.replace("____", "@")
        b = s.replace("____", "@")
        if mc:
            u, v = t[:-4].rstrip(), s[:-4].rstrip()
            choices = (
                (f"{u} what amount?", f"{v} which value?"),
                (f"{u} how much?", f"Using the units in the options, {v} what value?"),
                (f"In equivalent units, {u} what value?", f"{v} which of these values?"),
            )
        else:
            choices = (
                (f"{a}.", f"Under the stated conditions, {b}."),
                (f"After conversion, {a}.", f"The specification states that {b}."),
                (f"According to the requirements, {a}.", f"In equivalent units, {b}."),
            )
    return choices[index % 3]


def suffix(f: Fact) -> str:
    return f" (according to 3GPP Rel-19, {f.standard} {f.spec})"


def composite(a: Fact, b: Fact, mc: bool) -> tuple[str, str]:
    if (
        a.kind != b.kind
        or a.kind not in {"actor", "definition"}
        or a.spec != b.spec
        or a.standard != b.standard
        or a.doc == b.doc
        or a.key == b.key
        or a.value.casefold() == b.value.casefold()
    ):
        raise ValueError("Incompatible evidence")
    x, y = a.stem.rstrip("."), b.stem.rstrip(".")
    name = "responsible entities" if a.kind == "actor" else "defined terms"
    prefix = (
        f"Which pair of {name} corresponds, in order, to"
        if mc
        else (f"The {name} are @ respectively for")
    )
    tail = f"Which {name} apply in that order?" if mc else (f"The {name} in that order are @.")
    end = "?" if mc else "."
    return (
        f"{prefix} (1) {variation(x)} and (2) {variation(y)}{end}",
        f"Consider two items: first, {x}; second, {y}. {tail}",
    )


def claims(a: Fact, b: Fact) -> list[str]:
    x, y = a.value, b.value
    return [f"{x} / {y}", f"{y} / {x}", f"{x} / {x}", f"{y} / {y}", "Neither is specified"]


def verify(x: Item, y: Item, other: Fact | None) -> None:
    verify_pair(x, y)
    f = x.fact
    if other:
        choices = claims(f, other)
        templates = [composite(f, other, bool(x.options))]
        if x.options and (
            not set(x.options.values()) <= set(choices)
            or len(set(x.options.values())) != len(x.options)
            or x.options[x.answer] != choices[0]
        ):
            raise ValueError("Invalid pair label")
        values = choices[:4]
    else:
        templates = [phrases(f, bool(x.options), i) for i in range(3)]
        if x.options:
            inspect_label(x)
        values = []
    for a, b in templates:
        if x.options:
            if x.question == a + suffix(f) and y.question == b + suffix(f):
                return
            continue
        left, right = (a + suffix(f)).split("@")
        if not x.question.startswith(left) or not x.question.endswith(right):
            continue
        value = x.question.removeprefix(left).removesuffix(right)
        if not value or y.question != b.replace("@", value) + suffix(f):
            continue
        if values and value not in values:
            continue
        ok = value == values[0] if values else reading(value, f)
        if x.answer == ("TRUE" if ok else "FALSE"):
            return
    raise ValueError("Invalid surface or label")


def dual(a: Fact, b: Fact, n: int, label: str, rng: Random) -> tuple[Item, Item]:
    u, v = composite(a, b, bool(n))
    pair = claims(a, b)
    opts = {}
    val = ""
    if n:
        others = rng.sample(pair[1:], n - 1)
        others.insert("ABCDE".index(label), pair[0])
        opts = dict(zip("ABCDE"[:n], others, strict=True))
    else:
        val = pair[0] if label == "TRUE" else rng.choice(pair[1:4])
    x = Item(a, u.replace("@", val) + suffix(a), opts, label)
    y = Item(a, v.replace("@", val) + suffix(a), opts, label)
    verify(x, y, b)
    return x, y
