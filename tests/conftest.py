import pytest

from raglab.types import Dataset, Document

TOY_DOCS = [
    Document("d1", "Aspirin reduces the risk of heart attack in adults.", "Aspirin and heart"),
    Document("d2", "Vitamin D deficiency is linked to bone fractures.", "Vitamin D"),
    Document("d3", "Regular exercise lowers blood pressure and heart disease.", "Exercise"),
    Document("d4", "Smoking causes lung cancer and many other cancers.", "Smoking"),
    Document("d5", "Statins lower cholesterol and cardiovascular events.", "Statins"),
    Document("d6", "Sleep deprivation impairs memory consolidation.", "Sleep"),
]

TOY_QUERIES = {
    "q1": "does aspirin prevent heart attacks",
    "q2": "what causes lung cancer",
    "q3": "sleep and memory",
    "q4": "drugs that reduce cardiovascular risk",
}

TOY_QRELS = {
    "q1": {"d1": 1},
    "q2": {"d4": 1},
    "q3": {"d6": 1},
    "q4": {"d5": 2, "d1": 1},
}


@pytest.fixture
def toy_dataset() -> Dataset:
    return Dataset(name="toy", corpus=TOY_DOCS, queries=TOY_QUERIES, qrels=TOY_QRELS)
