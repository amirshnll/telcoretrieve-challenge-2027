import re

from open_telco_rag.challenge.questions import ChallengeQuestion as Question

from telco.claim20 import split_claim
from telco.match23 import amount, sentences
from telco.meaning import VALUE, Measure
from telco.trim24 import preserve

GAP = re.compile(r"(?:\.{3}|…|_{2,}|\[blank\])")
END = re.compile(r"\b(?:except|after|when|before|unless|if|during|only|not|never)\b", re.IGNORECASE)


def locate_amount(q: Question, texts: tuple[str, ...]) -> str:
    stem, inverted = split_claim(q.question)
    if inverted or not q.options or len(GAP.findall(stem)) != 1:
        return ""
    if not all(VALUE.fullmatch(v) for v in q.options.values()):
        return ""
    target = stem.rpartition("?")[2].strip() if "?" in stem else stem
    if not GAP.search(target):
        target = stem.rstrip("?")
    forms = [amount(GAP.sub(v, target)) for v in sorted(q.options.values())]
    keys = {x[0] for x in forms if x}
    dims = {x[1].dimension for x in forms if x}
    if not all(forms) or len(keys) != 1 or len(dims) != 1:
        return ""
    candidates: dict[Measure, str] = {}
    for line in sentences(texts):
        if (ref := amount(line)) and ref[0] in keys and ref[1].dimension in dims:
            candidates.setdefault(ref[1], line)
    return next(iter(candidates.values())) if len(candidates) == 1 else ""


def portion(text: str, phrase: str) -> str:
    match = re.search(r"(?<![\w.+/-])" + re.escape(phrase) + r"(?![\w/])", text)
    if not match:
        return text
    left = list(re.finditer(r"\S+", text[:match.start()]))
    right = list(re.finditer(r"\S+", text[match.end():]))
    start = left[-6].start() if len(left) > 6 else 0
    end = match.end() + right[3].end() if len(right) > 4 else len(text)
    result = text[start:end]
    return result if preserve(text, result) else text


def sentence(text: str, actor: str) -> str:
    m = re.search(r"\b" + re.escape(actor) + r" (?:shall|must) \S+(?: \S+){2}", text)
    if not m or END.search(text[m.end():]) or not preserve(text, text[:m.end()]):
        return text
    return text[:m.end()]
