"""CPU inference and travel-specific post-processing shared by the app and notebook."""

import re
from functools import lru_cache


MODELS = {
    "sentiment": (
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "sentiment-analysis",
    ),
    "categories": (
        "MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33",
        "zero-shot-classification",
    ),
    "entities": ("dslim/distilbert-NER", "token-classification"),
}

MAX_CHARACTERS = 1500
TOPIC_THRESHOLD = 0.55
ASPECTS = {
    "Price": re.compile(r"\b(?:price[sd]?|costs?|rates?|fees?|value|budget|affordable|overpriced|expensive|cheap)\b", re.I),
    "Service": re.compile(r"\b(?:service|staff|reception|front desk|housekeeping|employees?)\b", re.I),
    "Rooms": re.compile(r"\b(?:rooms?|beds?|suites?|bathrooms?|showers?)\b", re.I),
    "Food": re.compile(r"\b(?:food|breakfast|lunch|dinner|meals?|restaurants?|buffet|coffee)\b", re.I),
}
TOPICS = {
    "pricing and value for money": "Price and value",
    "customer service and staff": "Staff and service",
    "hotel rooms and accommodations": "Rooms and accommodation",
    "food and dining": "Food and dining",
    "location and transportation": "Location and transport",
    "sightseeing and local attractions": "Sightseeing and attractions",
    "pools, gyms, spas, and other hotel amenities": "Facilities and amenities",
}
INTENTS = {
    "booking a flight": "Book a flight",
    "booking a hotel room": "Book accommodation",
    "recommending places to visit or eat": "Find recommendations",
    "getting directions or finding local transportation": "Find transport or directions",
    "estimating the cost of a trip": "Ask about costs",
    "asking for general travel information": "Other travel information",
}
ENTITY_TYPES = {"LOC": "Place", "ORG": "Organization", "PER": "Person", "MISC": "Miscellaneous"}
MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Oct\.?|Nov\.?|Dec\.?)"
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
TRAVEL_ENTITIES = {
    "Date": re.compile(
        rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|{MONTHS}\s+{DAY}(?:,?\s+\d{{4}})?|"
        rf"{DAY}\s+{MONTHS}(?:\s+\d{{4}})?|today|tomorrow|next\s+(?:week|month|"
        r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))\b", re.I
    ),
    "Budget amount": re.compile(
        r"(?:[$€£]\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:USD|EUR|GBP|VND)\b)", re.I
    ),
    "Duration": re.compile(r"\b\d+\s*(?:days?|nights?|weeks?)\b", re.I),
}


@lru_cache(maxsize=len(MODELS))
def load_model(name):
    """Download a public checkpoint on first use and keep its CPU pipeline in memory."""
    import torch
    from transformers import pipeline

    model_id, task = MODELS[name]
    torch.set_num_threads(2)
    options = {"aggregation_strategy": "simple", "stride": 64} if name == "entities" else {}
    return pipeline(
        task, model=model_id, device=-1, model_kwargs={"use_safetensors": True}, **options
    )


def _validated_text(text):
    text = text.strip()
    if not text:
        raise ValueError("Enter some text to analyze.")
    if len(text) > MAX_CHARACTERS:
        raise ValueError(f"Keep your text to {MAX_CHARACTERS:,} characters or fewer.")
    return text


def _review_clauses(text):
    for sentence in re.split(r"(?<=[.!?])\s+|[;\n]+", text):
        # Split contrast clauses. Split 'and' only when both sides name an aspect.
        contrast = re.split(r"\s*,?\s*\b(?:but|however|whereas|while|although)\b[,\s]+", sentence, flags=re.I)
        for clause in contrast:
            parts = re.split(r",?\s+and\s+", clause, flags=re.I)
            if all(any(pattern.search(part) for pattern in ASPECTS.values()) for part in parts):
                yield from (part.strip(" ,") for part in parts)
            else:
                yield clause.strip(" ,")


def _sentiment(result):
    return {"label": result["label"].capitalize(), "score": float(result["score"])}


def _aspect_sentiment(text, classifier):
    matched = []
    for clause in _review_clauses(text):
        aspects = [name for name, pattern in ASPECTS.items() if pattern.search(clause)]
        if aspects:
            matched.append((clause, aspects))
    if not matched:
        return []

    predictions = classifier([clause for clause, _ in matched], truncation=True, batch_size=8)
    evidence = {name: [] for name in ASPECTS}
    for (clause, aspects), prediction in zip(matched, predictions, strict=True):
        for aspect in aspects:
            evidence[aspect].append({"text": clause, **_sentiment(prediction)})

    results = []
    for aspect, items in evidence.items():
        if items:
            labels = {item["label"] for item in items}
            results.append({
                "aspect": aspect, "label": labels.pop() if len(labels) == 1 else "Mixed",
                "evidence": items,
            })
    return results


def _classify(text, labels, *, multi_label, template):
    prediction = load_model("categories")(
        text, candidate_labels=list(labels), multi_label=multi_label,
        hypothesis_template=template,
    )
    return [
        {"label": labels[label], "score": float(score)}
        for label, score in zip(prediction["labels"], prediction["scores"], strict=True)
    ]


def analyze_review(text):
    """Return overall sentiment, aspect evidence and independently scored topics."""
    text = _validated_text(text)
    classifier = load_model("sentiment")
    overall = _sentiment(classifier(text, truncation=True)[0])
    aspects = _aspect_sentiment(text, classifier)
    topics = _classify(text, TOPICS, multi_label=True, template="This review discusses {}.")
    return {
        "sentiment": overall,
        "aspects": aspects,
        "topics": [topic for topic in topics if topic["score"] >= TOPIC_THRESHOLD],
    }


def _request_entities(text):
    # Explicit travel patterns take precedence where two detectors cover the same text.
    entities = []
    for kind, pattern in TRAVEL_ENTITIES.items():
        for match in pattern.finditer(text):
            entities.append({
                "text": match[0], "type": kind, "start": match.start(), "end": match.end(),
                "source": "Pattern", "score": None,
            })
    spans = [(item["start"], item["end"]) for item in entities]
    for prediction in load_model("entities")(text):
        start, end = int(prediction["start"]), int(prediction["end"])
        if any(start < previous_end and end > previous_start for previous_start, previous_end in spans):
            continue
        category = prediction["entity_group"]
        entities.append({
            "text": text[start:end], "type": ENTITY_TYPES.get(category, category),
            "start": start, "end": end, "source": "Model", "score": float(prediction["score"]),
        })
        spans.append((start, end))
    return sorted(entities, key=lambda item: item["start"])


def analyze_request(text):
    """Rank candidate intents and extract the original spans of travel entities."""
    text = _validated_text(text)
    intents = _classify(text, INTENTS, multi_label=False, template="The traveler is asking about {}.")
    return {"intent": intents[0], "alternatives": intents[1:3], "entities": _request_entities(text)}
