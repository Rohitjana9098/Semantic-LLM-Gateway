import time
import httpx


from app.config import (
    GROQ_API_KEY,
    OPENROUTER_API_KEY,
    GROQ_BASE_URL,
    OPENROUTER_BASE_URL,
    FAST_MODEL,
    HEAVY_MODEL,
    MODEL_PRICING_PER_1M,
    USD_TO_INR
)


def calculate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:

    pricing = MODEL_PRICING_PER_1M.get(model)

    if pricing is None:
        pricing = MODEL_PRICING_PER_1M[HEAVY_MODEL]

    input_cost = (prompt_tokens / 1000000) * pricing["input"]
    output_cost = (completion_tokens / 1000000) * pricing["output"]

    total_cost = input_cost + output_cost

    return total_cost


def calculate_savings(
    actual_model: str,
    prompt_tokens: int,
    completion_tokens: int,
    is_cache_hit: bool = False
) -> dict:

    # Calculate baseline cost using HEAVY_MODEL
    baseline_usd = calculate_cost_usd(
        HEAVY_MODEL,
        prompt_tokens,
        completion_tokens
    )

    # Calculate actual cost
    if is_cache_hit:
        actual_usd = 0.0
    else:
        actual_usd = calculate_cost_usd(
            actual_model,
            prompt_tokens,
            completion_tokens
        )

    # Calculate savings
    saved_usd = baseline_usd - actual_usd

    if saved_usd < 0:
        saved_usd = 0.0

    saved_inr = saved_usd * USD_TO_INR

    return {
        "baseline_cost_usd": round(baseline_usd, 8),
        "actual_cost_usd": round(actual_usd, 8),
        "saved_usd": round(saved_usd, 8),
        "saved_inr": round(saved_inr, 6)
    }


async def call_llm(prompt: str, target_model: str, route_tier: str) -> dict:

    # Select provider based on route tier
    if route_tier == "FAST":
        url = GROQ_BASE_URL
        api_key = GROQ_API_KEY
        provider = "Groq"

    else:
        url = OPENROUTER_BASE_URL
        api_key = OPENROUTER_API_KEY
        provider = "OpenRouter"

    # Check API key
    if not api_key:
        raise ValueError(f"Missing API key for {provider}. Check your .env file.")

    # Request headers
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # Request payload
    payload = {
        "model": target_model,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.7
    }

    # Start timer
    start_time = time.perf_counter()

    # Send API request
    async with httpx.AsyncClient(timeout=45.0) as client:

        response = await client.post(
            url,
            headers=headers,
            json=payload
        )

        response.raise_for_status()

        data = response.json()

    # Calculate latency
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # Extract response text
    reply_text = data["choices"][0]["message"]["content"]

    # Get actual model used by provider
    served_model = data.get("model", target_model)

    # Extract token usage
    usage = data.get("usage", {})

    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))

    total_tokens = int(
        usage.get("total_tokens", prompt_tokens + completion_tokens)
    )

    # Calculate cost and savings
    costs = calculate_cost_usd(
        target_model,
        prompt_tokens,
        completion_tokens
    )

    savings = calculate_savings(
        target_model,
        prompt_tokens,
        completion_tokens,
        is_cache_hit=False
    )

    return {
        "response": reply_text,
        "provider": provider,
        "model": target_model,
        "served_model": served_model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "latency_ms": latency_ms,
        "cost_usd": round(costs, 8),
        **savings
    }
    