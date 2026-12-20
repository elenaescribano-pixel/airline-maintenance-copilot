"""FAA SDR text cleaning and 13-system ATA taxonomy handling.

The cleaning rules match the IE University AI & ML final-project notebook:
lowercase, strip manual references and numeric tokens (to avoid ATA-code
leakage), expand mechanic abbreviations, drop short reports, and remove
exact / near-duplicate discrepancy texts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from airline_copilot.paths import TAXONOMY_PATH

ABBREV = {
    "inop": "inoperative",
    "r&r": "removed and replaced",
    "r/r": "removed and replaced",
    "lh": "left",
    "rh": "right",
    "fwd": "forward",
    "eng": "engine",
    "hyd": "hydraulic",
    "chk": "check",
    "ops": "operational",
    "pax": "passenger",
    "acft": "aircraft",
    "a/c": "aircraft",
    "msg": "message",
    "insp": "inspection",
    "c/w": "complied with",
    "iaw": "in accordance with",
}

# Manual references such as "AMM 32-42-21". The first two digits are the ATA
# chapter, so leaving them in would leak the routing label.
REF = re.compile(
    r"\b(?:amm|srm|ipc|cmm|tsm|fim|wdm|mm|ata|task card|task|eo|sb|ad|ref|tc)\b[\s#:.]*[\w-]*\d[\w-]*",
    re.I,
)

FILLER = {
    "removed", "replaced", "remove", "replace", "installed", "install", "found", "check", "checked", "good",
    "operational", "accordance", "complied", "performed", "aircraft", "returned", "service", "per", "noted",
    "inspection", "inspected", "reinstalled", "tested", "test", "item", "work", "order", "action", "corrective",
    "maintenance", "discrepancy", "repaired", "repair", "ok", "ref", "reference", "iaw", "satisfactory", "complete",
    "rev", "fr", "bs", "sta", "nr", "fs", "btw", "ec", "ship", "located", "right", "left", "forward", "aft",
    "filed", "permanent", "airbus", "boeing", "grounded", "flt", "mx", "req", "log", "card",
}

SDR_COLUMNS = [
    "OperatorControlNumber",
    "DifficultyDate",
    "JASCCode",
    "AircraftMake",
    "AircraftModel",
    "RegistryNNumber",
    "PartName",
    "Discrepancy",
]


def load_taxonomy(path: str | Path | None = None) -> dict:
    """Load the 13-system JSON taxonomy used by routing and evaluation."""
    taxonomy_path = Path(path) if path else TAXONOMY_PATH
    if taxonomy_path.exists():
        with taxonomy_path.open() as fh:
            return json.load(fh)
    return dict(DEFAULT_TAXONOMY)


DEFAULT_TAXONOMY = {
    "21": {
        "name": "Air conditioning & pressurization",
        "team": "Environmental systems",
        "desc": "cabin air conditioning, air packs, cabin pressure, smoke or fume smell, temperature control, cooling fans",
        "seeds": ["pack", "pressurization", "cabin pressure", "fume", "smell", "odor", "temperature", "bleed"],
    },
    "25": {
        "name": "Equipment & furnishings",
        "team": "Cabin interiors",
        "desc": "passenger seats, galley, lavatory, cabin interior panels, life vests, flashlights and emergency equipment",
        "seeds": ["seat", "galley", "lavatory", "recline", "tray", "carpet", "flashlight", "life vest"],
    },
    "26": {
        "name": "Fire protection",
        "team": "Fire protection",
        "desc": "fire and smoke detection, fire extinguishers, fire bottles, smoke detectors, fire warning",
        "seeds": ["fire", "smoke detector", "extinguisher", "bottle", "squib", "fire warning"],
    },
    "27": {
        "name": "Flight controls",
        "team": "Flight controls",
        "desc": "ailerons, elevators, rudder, flaps, slats, spoilers, trim, actuators of the flight control surfaces",
        "seeds": ["aileron", "elevator", "rudder", "flap", "slat", "spoiler", "trim", "actuator"],
    },
    "28": {
        "name": "Fuel",
        "team": "Fuel systems",
        "desc": "fuel tanks, fuel pumps, fuel leaks, fuel quantity indication, fuel valves",
        "seeds": ["fuel", "fuel pump", "fuel leak", "tank", "fuel quantity", "refuel"],
    },
    "29": {
        "name": "Hydraulic power",
        "team": "Hydraulics",
        "desc": "hydraulic system, hydraulic pumps, hydraulic fluid leaks, hydraulic pressure, reservoirs",
        "seeds": ["hydraulic", "hyd", "reservoir", "hydraulic pump", "fluid", "pressure"],
    },
    "32": {
        "name": "Landing gear",
        "team": "Landing gear",
        "desc": "landing gear, wheels, tires, brakes, anti skid, nose wheel steering, gear retraction",
        "seeds": ["landing gear", "gear", "brake", "tire", "wheel", "anti skid", "steering", "strut"],
    },
    "33": {
        "name": "Lights",
        "team": "Electrical / lighting",
        "desc": "emergency lights, exit signs, cabin lights, landing lights, navigation lights, floor path lighting",
        "seeds": ["light", "lights", "exit sign", "emergency light", "lamp", "illuminated", "strobe"],
    },
    "49": {
        "name": "Auxiliary power unit (APU)",
        "team": "APU",
        "desc": "auxiliary power unit, APU start, APU shutdown, APU generator, APU oil",
        "seeds": ["apu", "auxiliary power", "apu start", "apu shutdown"],
    },
    "52": {
        "name": "Doors",
        "team": "Doors",
        "desc": "passenger doors, cargo doors, emergency exits, door seals, door slides, door latches",
        "seeds": ["door", "cargo door", "exit", "slide", "latch", "door seal", "hinge"],
    },
    "53": {
        "name": "Fuselage structure",
        "team": "Structures",
        "desc": "fuselage skin, frames, stringers, floor beams, corrosion and cracks in the fuselage structure",
        "seeds": ["fuselage", "corrosion", "crack", "frame", "stringer", "skin", "floor beam", "doubler"],
    },
    "57": {
        "name": "Wings",
        "team": "Structures (wing)",
        "desc": "wing structure, wing skin, spars, ribs, wing tips, corrosion and cracks in the wing",
        "seeds": ["wing", "spar", "rib", "wing skin", "winglet", "wing tip", "leading edge"],
    },
    "72": {
        "name": "Engine",
        "team": "Powerplant",
        "desc": "turbine engine, fan blades, compressor, combustion, engine vibration, engine shutdown, borescope damage",
        "seeds": ["engine", "blade", "compressor", "turbine", "borescope", "vibration", "combustor"],
    },
}

TAXONOMY = load_taxonomy()
CHAPTERS = list(TAXONOMY)


def clean(text: str) -> str:
    """Lowercase, drop manual references / digits, and expand abbreviations."""
    t = str(text).lower()
    t = t.replace("<br>", " ").replace("'", "")
    t = re.sub(r"\[\d+\]", " ", t)
    t = REF.sub(" ", t)
    for key, value in ABBREV.items():
        t = re.sub(r"(?<![\w/&])" + re.escape(key) + r"(?![\w/&])", value, t)
    t = re.sub(r"\S*\d\S*", " ", t)
    t = re.sub(r"[^a-z\s.,/-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def problem_part(text: str) -> str:
    """Keep the first sentence (the problem); the rest is usually the fix."""
    first = re.split(r"(?<=[a-z])\.\s| / ", text, maxsplit=1)[0]
    return " ".join(first.split()[:40])


def _simple_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]{2,}", text.lower())


def tokens(text: str, norm: str = "lemma", drop_filler: bool = False) -> list[str]:
    """Tokenize, drop stop words, then optionally stem or lemmatize."""
    try:
        from gensim.parsing.preprocessing import STOPWORDS
        from gensim.utils import simple_preprocess

        toks = [w for w in simple_preprocess(text, min_len=2) if w not in STOPWORDS]
    except ImportError:
        stop = {
            "the", "and", "for", "with", "that", "this", "from", "was", "were", "are",
            "not", "but", "had", "has", "have", "into", "onto", "during", "after",
        }
        toks = [w for w in _simple_tokens(text) if w not in stop]

    if drop_filler:
        toks = [w for w in toks if w not in FILLER]

    if norm == "stem":
        try:
            from nltk.stem import PorterStemmer

            stemmer = PorterStemmer()
            toks = [stemmer.stem(w) for w in toks]
        except ImportError:
            pass
    elif norm == "lemma":
        try:
            import simplemma

            toks = [simplemma.lemmatize(w, lang="en") for w in toks]
        except ImportError:
            pass
    return toks


def assign_ata(df: pd.DataFrame, taxonomy: dict | None = None) -> pd.DataFrame:
    """Derive the ATA chapter from JASCCode and keep the 13 operational systems."""
    taxonomy = taxonomy or TAXONOMY
    chapters = list(taxonomy)
    out = df.copy()
    out["ata"] = out["JASCCode"].astype(str).str[:2]
    return out[out["ata"].isin(chapters)].copy()


def drop_near_duplicates(df: pd.DataFrame, threshold: float = 0.90) -> pd.DataFrame:
    """Drop later reports on the same aircraft whose TF-IDF cosine is >= threshold."""
    if df.empty:
        return df.copy()
    tfidf = TfidfVectorizer(min_df=1).fit(df["text"])
    drop: set = set()
    grouped = df.groupby("RegistryNNumber", dropna=False)
    for _, group in grouped:
        if len(group) < 2:
            continue
        matrix = tfidf.transform(group["text"])
        sim = (matrix @ matrix.T).toarray()
        idx = group.index.tolist()
        for i in range(len(idx)):
            if idx[i] in drop:
                continue
            for j in range(i + 1, len(idx)):
                if sim[i, j] >= threshold:
                    drop.add(idx[j])
    return df.drop(index=list(drop))


def prepare_reports(
    df: pd.DataFrame,
    taxonomy: dict | None = None,
    min_words: int = 8,
    dedupe: bool = True,
) -> pd.DataFrame:
    """Clean discrepancy text, attach problem spans, and optionally de-duplicate."""
    taxonomy = taxonomy or TAXONOMY
    work = assign_ata(df, taxonomy)
    work["text"] = work["Discrepancy"].map(clean)
    work["problem"] = work["text"].map(problem_part)
    work = work[work["text"].str.split().str.len() >= min_words]
    if dedupe:
        work = work.drop_duplicates("text")
        work = drop_near_duplicates(work)
    if "year" not in work.columns and "DifficultyDate" in work.columns:
        parsed = pd.to_datetime(work["DifficultyDate"], errors="coerce")
        work["year"] = parsed.dt.year
    return work.reset_index(drop=True)


def load_sdr_csv(path: str | Path, usecols: Iterable[str] | None = None) -> pd.DataFrame:
    """Load an FAA SDR CSV (or the sample file) with string dtypes."""
    cols = list(usecols) if usecols is not None else None
    frame = pd.read_csv(path, dtype=str, encoding_errors="replace")
    if cols:
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns in {path}: {missing}")
        keep = [c for c in cols if c in frame.columns]
        extra = [c for c in ("year", "ata", "text", "problem") if c in frame.columns]
        frame = frame[keep + extra]
    return frame


def load_and_prepare(path: str | Path, **kwargs) -> pd.DataFrame:
    """Load a CSV and run the full cleaning / taxonomy pipeline."""
    raw = load_sdr_csv(path)
    if "year" not in raw.columns and "DifficultyDate" in raw.columns:
        raw = raw.copy()
        raw["year"] = pd.to_datetime(raw["DifficultyDate"], errors="coerce").dt.year
    return prepare_reports(raw, **kwargs)
