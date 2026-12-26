import re

from app.config import (
    COMPLEXITY_THRESHOLD,
    FAST_MODEL,
    HEAVY_MODEL
)


HEAVY_KEYWORDS = [
    "architect", "architecture", "design", "optimize", "debug",
    "refactor", "system", "algorithm", "complexity", "big o",
    "compare", "tradeoff", "trade-off", "step by step", "prove",
    "derive", "analyze", "analyse", "benchmark", "production",
    "distributed", "microservice", "concurrency", "async", "security",
    "vulnerability", "sql", "schema", "database", "pipeline"
]


SIMPLE_PATTERNS = [
    r"^(hi|hello|hey|good morning|good evening|thanks|thank you)\b",
    r"^what is\b",
    r"^define\b",
    r"^who is\b",
    r"^meaning of\b",
    r"^translate\b",
    r"^summarize\b"
]


CODE_PATTERNS = [
    r"```",
    r"\bdef\s+\w+\(",
    r"\bclass\s+\w+",
    r"\bimport\s+\w+",
    r"\bSELECT\b.+\bFROM\b",
    r"Traceback \(most recent call last\)",
    r"Error:|Exception:|SyntaxError|TypeError",
    r"[{};]{2,}"
]


def inspect_prompt(prompt: str) -> dict:

    text = prompt.strip()
    lower_text = text.lower()
    word_count = len(text.split())

    score = 20
    reasons = []

    # Check for code or errors
    for pattern in CODE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            score += 35
            reasons.append("Contains code or error trace (+35)")
            break

    # Check prompt length
    if word_count > 120:
        score += 25
        reasons.append(f"Long prompt: {word_count} words (+25)")

    elif word_count > 50:
        score += 12
        reasons.append(f"Medium prompt: {word_count} words (+12)")

    elif word_count <= 8:
        score -= 10
        reasons.append(f"Very short prompt: {word_count} words (-10)")

    # Check technical keywords
    matched_keywords = []

    for keyword in HEAVY_KEYWORDS:
        if keyword in lower_text:
            matched_keywords.append(keyword)

    if matched_keywords:
        bonus = min(len(matched_keywords) * 10, 30)
        score += bonus

        reasons.append(
            f"Technical keywords [{', '.join(matched_keywords[:3])}] (+{bonus})"
        )

    # Check multiple questions
    if text.count("?") >= 2:
        score += 10
        reasons.append("Multiple questions (+10)")

    # Check simple questions
    for pattern in SIMPLE_PATTERNS:
        if re.search(pattern, lower_text) and word_count <= 15:
            score -= 20
            reasons.append("Simple lookup or greeting (-20)")
            break

    # Keep score between 0 and 100
    score = max(0, min(100, score))

    # Select model based on complexity
    if score >= COMPLEXITY_THRESHOLD:
        target_model = HEAVY_MODEL
        route_tier = "HEAVY"
    else:
        target_model = FAST_MODEL
        route_tier = "FAST"

    return {
        "complexity_score": score,
        "route_tier": route_tier,
        "target_model": target_model,
        "word_count": word_count,
        "reasons": reasons or ["Standard query (base score)"]
    }