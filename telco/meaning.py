import re
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Self

from telco.compression import terms

SCALES = {
    "time": {
        "ns": "0.000000001",
        "µs": "0.000001",
        "us": "0.000001",
        "ms": "0.001",
        "millisecond": "0.001",
        "milliseconds": "0.001",
        "s": "1",
        "second": "1",
        "seconds": "1",
        "min": "60",
        "minute": "60",
        "minutes": "60",
        "hours": "3600",
        "hour": "3600",
    },
    "length": {"m": "1", "km": "1000"},
    "data": {"bit": "1", "bits": "1", "byte": "8", "bytes": "8", "octet": "8", "octets": "8"},
    "frequency": {"Hz": "1", "kHz": "1000", "MHz": "1000000", "GHz": "1000000000", "mHz": "0.001"},
    "gain": {"dB": "1"},
    "power": {"dBm": "1"},
    "percent": {"%": "1"},
}
UNITS = {u: (d, Decimal(v)) for d, units in SCALES.items() for u, v in units.items()}
WORDS = {
    name: str(i)
    for i, name in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        ]
    )
}
VALUE = re.compile(
    r"(?<![\w.+/,-])([+-]?\d+(?:\.\d+)?|"
    + "|".join(WORDS)
    + r")\s*("
    + "|".join(UNITS)
    + r")(?![\w/])"
)


@dataclass(frozen=True)
class Measure:
    dimension: str
    magnitude: Decimal

    @classmethod
    def parse(cls, raw: str, unit: str) -> Self:
        kind, scale = UNITS[unit]
        return cls(kind, Decimal(WORDS.get(raw, raw)) * scale)

    def render(self, unit: str) -> str:
        kind, scale = UNITS[unit]
        if kind != self.dimension:
            raise ValueError("Incompatible units")
        return f"{format((self.magnitude / scale).normalize(), 'f')} {unit}"


def measures(text: str) -> set[Measure]:
    return {Measure.parse(n, u) for n, u in VALUE.findall(text.replace("\u2212", "-"))}


def equivalents(source: str, request: str) -> str:
    units = dict.fromkeys(u for _, u in VALUE.findall(request))
    result: dict[str, None] = {}
    for match in VALUE.finditer(source.replace("\u2212", "-")):
        m = Measure.parse(match[1], match[2])
        for u in units:
            dim, scale = UNITS[u]
            if dim == m.dimension and scale != UNITS[match[2]][1]:
                converted = m.render(u)
                if len(converted) <= 22 and Measure.parse(*converted.split()) == m:
                    result[f"{match[0]} = {converted}"] = None
    return ", ".join(list(result)[:3])


NAMES = {
    "user equipment": "UE",
    "mobile station": "MS",
    "mobility management entity": "MME",
    "mobile switching centre": "MSC",
    "visitor location register": "VLR",
    "home location register": "HLR",
    "session management function": "SMF",
    "access and mobility management function": "AMF",
    "user plane function": "UPF",
    "network function": "NF",
    "radio access network": "RAN",
    "packet data network": "PDN",
    "network exposure function": "NEF",
    "policy control function": "PCF",
    "service centre": "SC",
    "short message": "SM",
    "home subscriber server": "HSS",
    "radio resource control": "RRC",
    "network repository function": "NRF",
    "quality of service": "QoS",
    "base station": "BS",
    "physical layer": "PHY",
    "public land mobile network": "PLMN",
    "equipment identity register": "EIR",
    "tracking area": "TA",
    "resource block": "RB",
}
ALIASES = {
    **NAMES,
    "latency": "delay",
    "upper bound": "maximum",
    "lower bound": "minimum",
    "limit": "maximum",
    "one direction": "one way",
    "noise reduction": "noise suppression",
    "terminal": "UE",
    "notify": "inform",
    "reported": "notify",
    "enrolment": "subscription",
    "activate": "enable",
    "must": "shall",
    "mandatory": "shall",
    "transmit": "send",
    "length": "size",
    "duration": "time",
    "clock time": "time",
    "identifier": "identity",
    "forbidden": "prohibited",
    "permitted": "allowed",
    "obligatory": "mandatory",
    "data rate": "bit rate",
    "establish": "set up",
}


def matcher(choices: dict[str, str]) -> re.Pattern[str]:
    return re.compile(
        r"\b(?:"
        + "|".join(
            re.escape(s).replace(r"\ ", r"[\s-]+") for s in sorted(choices, key=len, reverse=True)
        )
        + r")\b",
        re.IGNORECASE,
    )


ALIAS = matcher(ALIASES)
ENTITY = matcher(NAMES)


def translated(text: str, regex: re.Pattern[str], choices: dict[str, str]) -> list[str]:
    return [choices[re.sub(r"[\s-]+", " ", m.group().lower())] for m in regex.finditer(text)]


def mentions(text: str) -> set[str]:
    return set(translated(text, ENTITY, NAMES)) | set(re.findall(r"\b[A-Z][A-Z0-9]{1,6}\b", text))


def expand(text: str) -> str:
    extra = dict.fromkeys(
        v
        for v in translated(text, ALIAS, ALIASES)
        if not re.search(r"\b" + re.escape(v) + r"\b", text, re.IGNORECASE)
    )
    return " ".join([text, *list(extra)[:8]])


@lru_cache(maxsize=4096)
def features(text: str) -> frozenset[str]:
    return frozenset(terms(expand(text)))
