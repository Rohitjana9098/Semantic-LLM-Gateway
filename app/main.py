from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.cache import get_cached_response, store_response
from app.inspector import inspect_prompt
from app.router import call_llm, calculate_savings
from app.tracker import init_db, log_request, get_summary_metrics, get_recent_logs

# Initialize SQLite table on startup
init_db()

app = FastAPI(
    title="Semantic LLM Gateway & Cost-Routing Proxy",
    version="1.0.0",
)


class PromptRequest(BaseModel):
    prompt: str


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "Semantic LLM Gateway"}


@app.post("/ask")
async def ask_gateway(request: PromptRequest):
    prompt = request.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    # 1. Check Semantic Cache first
    cached = get_cached_response(prompt)
    if cached is not None:
        savings = calculate_savings(
            actual_model=cached["original_model"],
            prompt_tokens=cached["prompt_tokens_saved"],
            completion_tokens=cached["completion_tokens_saved"],
            is_cache_hit=True,
        )

        log_request(
            prompt=prompt,
            cache_status="HIT",
            similarity=cached["similarity"],
            complexity_score=None,
            route_tier="CACHE",
            provider="ChromaDB",
            model=cached["original_model"],
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            tokens_saved=cached["total_tokens_saved"],
            baseline_cost_usd=savings["baseline_cost_usd"],
            actual_cost_usd=0.0,
            saved_usd=savings["saved_usd"],
            saved_inr=savings["saved_inr"],
            latency_ms=cached["latency_ms"],
        )

        return {
            "response": cached["response"],
            "cache_status": "HIT",
            "matched_prompt": cached["matched_prompt"],
            "similarity": cached["similarity"],
            "route_tier": "CACHE",
            "provider": "ChromaDB",
            "model": cached["original_model"],
            "complexity_score": None,
            "reasons": ["Semantic cache hit — 0 LLM tokens used"],
            "tokens_used": 0,
            "tokens_saved": cached["total_tokens_saved"],
            "latency_ms": cached["latency_ms"],
            **savings,
        }

    # 2. Cache MISS -> Inspect complexity & choose model
    inspection = inspect_prompt(prompt)

    # 3. Route to Groq (FAST) or OpenRouter (HEAVY)
    try:
        llm_result = await call_llm(
            prompt=prompt,
            target_model=inspection["target_model"],
            route_tier=inspection["route_tier"],
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {str(e)}")

    # 4. Save new response in Semantic Cache
    store_response(
        prompt=prompt,
        response=llm_result["response"],
        model=llm_result["model"],
        prompt_tokens=llm_result["prompt_tokens"],
        completion_tokens=llm_result["completion_tokens"],
        total_tokens=llm_result["total_tokens"],
    )

    # 5. Log metrics into SQLite
    log_request(
        prompt=prompt,
        cache_status="MISS",
        similarity=None,
        complexity_score=inspection["complexity_score"],
        route_tier=inspection["route_tier"],
        provider=llm_result["provider"],
        model=llm_result["served_model"],
        prompt_tokens=llm_result["prompt_tokens"],
        completion_tokens=llm_result["completion_tokens"],
        total_tokens=llm_result["total_tokens"],
        tokens_saved=0,
        baseline_cost_usd=llm_result["baseline_cost_usd"],
        actual_cost_usd=llm_result["actual_cost_usd"],
        saved_usd=llm_result["saved_usd"],
        saved_inr=llm_result["saved_inr"],
        latency_ms=llm_result["latency_ms"],
    )

    return {
        "response": llm_result["response"],
        "cache_status": "MISS",
        "matched_prompt": None,
        "similarity": None,
        "route_tier": inspection["route_tier"],
        "provider": llm_result["provider"],
        "model": llm_result["served_model"],
        "complexity_score": inspection["complexity_score"],
        "reasons": inspection["reasons"],
        "tokens_used": llm_result["total_tokens"],
        "tokens_saved": 0,
        "latency_ms": llm_result["latency_ms"],
        "baseline_cost_usd": llm_result["baseline_cost_usd"],
        "actual_cost_usd": llm_result["actual_cost_usd"],
        "saved_usd": llm_result["saved_usd"],
        "saved_inr": llm_result["saved_inr"],
    }


@app.get("/metrics")
def metrics():
    return get_summary_metrics()


@app.get("/recent")
def recent(limit: int = 20):
    return get_recent_logs(limit=limit)
