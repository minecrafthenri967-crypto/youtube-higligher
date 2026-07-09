"""Built-in "virality" query set.

The Lighthouse models were trained on English QVHighlights captions, so the
queries sent to the model must be English full sentences (vlog-style) even
though the UI is German. Each query also carries a German label for display
and a weight expressing how strongly that category signals "viral" content.
"""

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class ViralityQuery:
    id: str
    query_en: str      # sentence actually sent to the model
    label_de: str      # label shown in the German UI
    weight: float      # how strongly this category counts towards virality


VIRALITY_QUERIES: List[ViralityQuery] = [
    ViralityQuery("funny",     "A person does something funny and everyone is laughing",   "Lustige Momente",       1.0),
    ViralityQuery("surprise",  "Something surprising and unexpected suddenly happens",     "Überraschende Momente", 1.0),
    ViralityQuery("emotional", "A person gets emotional and is visibly moved or crying",   "Emotionale Momente",    1.0),
    ViralityQuery("action",    "Fast paced exciting action is happening",                  "Action",                1.0),
    ViralityQuery("hype",      "People cheer clap and react with excitement",              "Jubel & Reaktionen",    1.0),
    ViralityQuery("fail",      "Someone fails and something goes hilariously wrong",       "Fails / Pannen",        0.8),
    ViralityQuery("conflict",  "People argue and have a heated discussion",                "Streit / Drama",        0.7),
    ViralityQuery("cute",      "A cute animal or a baby does something adorable",          "Süße Momente",          0.6),
]

# The user-supplied custom query counts extra towards the ranking.
CUSTOM_QUERY_WEIGHT = 1.5

# Id used for the custom query in results / explanations.
CUSTOM_QUERY_ID = "custom"


def query_by_id(query_id: str) -> ViralityQuery:
    for q in VIRALITY_QUERIES:
        if q.id == query_id:
            return q
    raise KeyError(query_id)


def label_for(query_id: str) -> str:
    """Human-readable German label for a query id (custom query included)."""
    if query_id == CUSTOM_QUERY_ID:
        return "Eigene Suche"
    try:
        return query_by_id(query_id).label_de
    except KeyError:
        return query_id
