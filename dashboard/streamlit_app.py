"""
Semantic LLM Gateway - Streamlit dashboard (UI/UX v2)

Run:   streamlit run app.py
Deps:  pip install streamlit pandas plotly
"""

import html
import random
import re
from difflib import SequenceMatcher

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Semantic LLM Gateway",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------- config
SIMILARITY_THRESHOLD = 0.92
HEAVY_COMPLEXITY_CUTOFF = 50
USD_TO_INR = 85.0
USD_PER_TOKEN = 5e-7  # baseline price per token, used for savings maths
TIME_SENSITIVE = ["today", "now", "latest", "current", "price", "news", "live", "right now", "this week"]
TIERS = ["CACHE", "FAST", "HEAVY"]
TIER_COLORS = {"CACHE": "#0D9488", "FAST": "#4F46E5", "HEAVY": "#EA580C"}
TIER_CHIP = {"CACHE": "chip-cache", "FAST": "chip-fast", "HEAVY": "chip-heavy", "BYPASS": "chip-gray"}

QUICK_PROMPTS = [
    ("FAST · GROQ", "What is Docker?", "FAST"),
    ("CACHE HIT · CHROMADB", "Can you explain Docker?", "CACHE"),
    ("HEAVY · OPENROUTER", "Debug this Python Traceback Error and optimize...", "HEAVY"),
    ("BYPASS · TIME-SENSITIVE", "What is the bitcoin price today?", "BYPASS"),
]

DOCKER_ANSWER = (
    "Docker is an open-source containerization platform that packages an application "
    "and all of its dependencies into a lightweight, portable container. Unlike virtual "
    "machines, containers share the host OS kernel, making them start in milliseconds "
    "with minimal overhead."
)

SEED_CACHE = {"What is Docker?": DOCKER_ANSWER, "Can you explain Docker?": DOCKER_ANSWER}

SEED_LOG = [
    dict(id=10, prompt="What is the bitcoin price today?", cache_status="MISS", route_tier="FAST",
         provider="Groq", complexity=22, similarity=0.0, tokens=142, saved_tok=0, saved_inr=0.0, latency_ms=295.3),
    dict(id=11, prompt="Debug this Python Traceback Error and optimize...", cache_status="MISS", route_tier="HEAVY",
         provider="OpenRouter", complexity=78, similarity=0.3120, tokens=486, saved_tok=0, saved_inr=0.0, latency_ms=842.0),
    dict(id=12, prompt="Can you explain Docker?", cache_status="HIT", route_tier="CACHE",
         provider="ChromaDB", complexity=18, similarity=0.9612, tokens=0, saved_tok=240, saved_inr=0.0102, latency_ms=18.4),
]

SEED_LAST = dict(
    prompt="Can you explain Docker?", response=DOCKER_ANSWER, cache_status="HIT", route_tier="CACHE",
    provider="ChromaDB", complexity=18, similarity=0.9612, matched_prompt="What is Docker?",
    tokens_used=0, tokens_saved=240, latency_ms=18.4,
    reasons=[
        "Semantic similarity 0.9612 ≥ 0.92 threshold",
        "No time-sensitive bypass keywords detected",
        "Served from ChromaDB cache with 0 upstream tokens",
    ],
)

# ----------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* Scope Inter to our own HTML blocks only. A broad [class*="st-"] selector also hit
   Streamlit's Material icon spans, so the expander arrow rendered as text over its label. */
.kpi, .banner, .gw-title, .gw-pipeline, .stage, .chip, .status, .section-label,
.card-title, .card-sub, .empty, .row {
  font-family: 'Inter', system-ui, sans-serif;
}
.mono, code { font-family: 'JetBrains Mono', monospace; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }

.row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
.gw-title { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; font-size: 26px; font-weight: 700; letter-spacing: -0.5px; color: #18181B; }
.gw-pipeline { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 10px; color: #52525B; font-size: 13px; }
.stage { background: #F4F4F5; border: 1px solid #D4D4D8; border-radius: 6px; padding: 3px 10px; font-size: 12px; font-weight: 600; color: #18181B; }

.chip { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid transparent; white-space: nowrap; }
.chip-cache { background: #CCFBF1; color: #0F766E; border-color: rgba(15,118,110,.3); }
.chip-fast { background: #E0E7FF; color: #4F46E5; border-color: rgba(79,70,229,.3); }
.chip-heavy { background: #FFEDD5; color: #C2410C; border-color: rgba(194,65,12,.3); }
.chip-gray { background: #F4F4F5; color: #52525B; border-color: #D4D4D8; }

.kpi { background: #FFFFFF; border: 1px solid #E4E4E7; border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,.04); }
.kpi-label { font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #52525B; }
.kpi-value { font-size: 24px; font-weight: 700; letter-spacing: -0.4px; color: #18181B; margin-top: 6px; line-height: 1.2; font-variant-numeric: tabular-nums; }
.kpi-value.teal { color: #0F766E; }
.kpi-sub { font-size: 12px; color: #52525B; margin-top: 4px; font-variant-numeric: tabular-nums; }

.banner { border-radius: 12px; padding: 12px 16px; border: 1px solid; font-size: 14px; color: #18181B; display: flex; flex-direction: column; gap: 8px; }
.banner-hit { background: rgba(204,251,241,.55); border-color: rgba(15,118,110,.4); }
.banner-miss { background: #F4F4F5; border-color: #D4D4D8; }
.banner-meta { color: #52525B; font-size: 13px; }

.empty { border: 1px dashed #D4D4D8; border-radius: 12px; padding: 28px; text-align: center; color: #52525B; }

.status { display: flex; align-items: center; justify-content: space-between; gap: 8px; background: #CCFBF1; border: 1px solid rgba(15,118,110,.3); border-radius: 8px; padding: 8px 12px; color: #0F766E; font-weight: 600; font-size: 13px; }
.dot { width: 9px; height: 9px; border-radius: 50%; background: #0D9488; display: inline-block; margin-right: 8px; box-shadow: 0 0 0 3px rgba(13,148,136,.2); }
.section-label { font-size: 11px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: #52525B; margin: 22px 0 8px; }
.card-title { font-size: 15px; font-weight: 600; color: #18181B; }
.card-sub { font-size: 12px; color: #52525B; margin-bottom: 4px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------- helpers
def money_safe(text) -> str:
    """Stop Streamlit reading two $ signs as LaTeX."""
    return str(text).replace("$", r"\$")


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def similarity(a: str, b: str) -> float:
    """Stand-in for embedding cosine similarity. Swap for sentence-transformers + ChromaDB."""
    return SequenceMatcher(None, normalise(a), normalise(b)).ratio()


def complexity_score(prompt: str) -> int:
    score = min(len(prompt.split()) * 2, 40)
    if re.search(r"traceback|error|debug|optimi[sz]e|refactor|```|\bdef\b|\bclass\b|\bcode\b", prompt, re.I):
        score += 40
    if re.search(r"\b(explain|compare|design|architect|why)\b", prompt, re.I):
        score += 10
    return min(score, 100)


def time_sensitive_hits(prompt: str) -> list:
    return [k for k in TIME_SENSITIVE if re.search(rf"\b{re.escape(k)}\b", prompt, re.I)]


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.3))


def simulated_latency(tier: str) -> float:
    lo, hi = {"CACHE": (10, 25), "FAST": (200, 350), "HEAVY": (600, 900)}[tier]
    return round(random.uniform(lo, hi), 1)


def call_upstream(provider: str, prompt: str) -> str:
    """Placeholder for the real Groq / OpenRouter request."""
    return f"[{provider} demo answer] Replace call_upstream() with your real LLM call."


def saved_inr_for(tokens_saved: int) -> float:
    return tokens_saved * USD_PER_TOKEN * USD_TO_INR


def kpi(label: str, value: str, sub: str = "", teal: bool = False) -> str:
    value_cls = "kpi-value teal" if teal else "kpi-value"
    sub_html = f'<div class="kpi-sub">{money_safe(sub)}</div>' if sub else ""
    return (f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="{value_cls}">{money_safe(value)}</div>{sub_html}</div>')


def result_banner(last: dict) -> str:
    if last["cache_status"] == "HIT":
        return (
            '<div class="banner banner-hit">'
            '<div class="row"><span class="chip chip-cache">CACHE HIT</span>'
            f'<span>Similarity <b class="mono">{last["similarity"]:.4f}</b></span>'
            f'<span class="banner-meta">Matched “{html.escape(last["matched_prompt"])}”</span></div>'
            '<div class="banner-meta">Provider <b>ChromaDB</b> · Model <span class="mono">all-MiniLM-L6-v2</span></div>'
            '</div>'
        )
    chip = TIER_CHIP[last["route_tier"]]
    return (
        '<div class="banner banner-miss">'
        f'<div class="row"><span class="chip {chip}">{last["route_tier"]}</span>'
        f'<span>Upstream call via <b>{last["provider"]}</b></span>'
        f'<span class="banner-meta">Similarity {last["similarity"]:.4f}</span></div>'
        '</div>'
    )


def route(prompt: str, cache: dict) -> dict:
    """Cache -> complexity inspector -> router. Returns a decision dict with the response."""
    bypass = time_sensitive_hits(prompt)

    best_prompt, best_sim = None, 0.0
    for cached in cache:
        s = similarity(prompt, cached)
        if s > best_sim:
            best_prompt, best_sim = cached, s

    complexity = complexity_score(prompt)

    if not bypass and best_sim >= SIMILARITY_THRESHOLD:
        status, tier, provider = "HIT", "CACHE", "ChromaDB"
        response = cache[best_prompt]
        tokens_used, tokens_saved = 0, estimate_tokens(response)
        reasons = [
            f"Semantic similarity {best_sim:.4f} ≥ {SIMILARITY_THRESHOLD} threshold",
            "No time-sensitive bypass keywords detected",
            "Served from ChromaDB cache with 0 upstream tokens",
        ]
    else:
        status = "MISS"
        tier = "HEAVY" if complexity >= HEAVY_COMPLEXITY_CUTOFF else "FAST"
        provider = "OpenRouter" if tier == "HEAVY" else "Groq"
        response = call_upstream(provider, prompt)
        tokens_used, tokens_saved = estimate_tokens(prompt + " " + response), 0
        reasons = []
        if bypass:
            reasons.append(f"Time-sensitive keyword(s) {', '.join(bypass)} → cache bypassed")
        else:
            reasons.append(f"Best cache similarity {best_sim:.4f} below {SIMILARITY_THRESHOLD} threshold")
        op = "≥" if tier == "HEAVY" else "<"
        reasons.append(f"Complexity {complexity} {op} {HEAVY_COMPLEXITY_CUTOFF} → {tier} tier")
        if not bypass:
            cache[prompt] = response  # remember the answer for future semantic hits

    return dict(
        cache_status=status, route_tier=tier, provider=provider, complexity=complexity,
        similarity=round(best_sim, 4), matched_prompt=best_prompt if status == "HIT" else None,
        response=response, tokens_used=tokens_used, tokens_saved=tokens_saved,
        latency_ms=simulated_latency(tier), reasons=reasons,
    )


def record(prompt: str, d: dict) -> None:
    st.session_state.log.append(dict(
        id=st.session_state.next_id, prompt=prompt, cache_status=d["cache_status"],
        route_tier=d["route_tier"], provider=d["provider"], complexity=d["complexity"],
        similarity=d["similarity"], tokens=d["tokens_used"], saved_tok=d["tokens_saved"],
        saved_inr=round(saved_inr_for(d["tokens_saved"]), 4), latency_ms=d["latency_ms"],
    ))
    st.session_state.next_id += 1


def style_fig(fig, height: int = 280):
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#52525B", size=12),
        legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5),
        legend_title_text="",
    )
    return fig


def init_state() -> None:
    defaults = {
        "log": [dict(r) for r in SEED_LOG],
        "cache": dict(SEED_CACHE),
        "next_id": 13,
        "last": dict(SEED_LAST),
        "prompt_input": "Can you explain Docker?",
        "pending": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def queue_prompt(text: str) -> None:
    """Quick-fill: fill the box and run it straight away."""
    st.session_state.prompt_input = text
    st.session_state.pending = text


def reset_state() -> None:
    for key in ("log", "cache", "next_id", "last", "pending"):
        st.session_state.pop(key, None)
    st.session_state.prompt_input = "Can you explain Docker?"
    init_state()


init_state()

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        '<div class="status"><span><span class="dot"></span>Gateway online</span>'
        '<span class="mono">FastAPI :8000</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">Quick-fill test prompts</div>', unsafe_allow_html=True)
    st.caption("Click a prompt to run it instantly.")
    for label, text, kind in QUICK_PROMPTS:
        st.markdown(f'<span class="chip {TIER_CHIP[kind]}">{label}</span>', unsafe_allow_html=True)
        st.button(text, key=f"quick-{label}", on_click=queue_prompt, args=(text,), use_container_width=True)

    st.divider()
    st.button("Reset demo data", on_click=reset_state, use_container_width=True)

# ----------------------------------------------------------------- header
st.markdown(
    '<div class="gw-title">Semantic LLM Gateway'
    '<span class="chip chip-fast">Cloud Paper</span>'
    f'<span class="chip chip-cache" style="margin-left:auto">Similarity ≥ {SIMILARITY_THRESHOLD}</span></div>'
    '<div class="gw-pipeline">'
    '<span class="stage">ChromaDB Cache</span><span>→</span>'
    '<span class="stage">Complexity Inspector</span><span>→</span>'
    '<span class="stage">Groq / OpenRouter Router</span><span>→</span>'
    '<span class="stage">SQLite Telemetry</span></div>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------- playground
st.markdown('<div class="section-label">Prompt playground</div>', unsafe_allow_html=True)
with st.form("prompt_form", clear_on_submit=False):
    st.text_area(
        "Prompt",
        key="prompt_input",
        height=100,
        placeholder="Ask anything…",
        label_visibility="collapsed",
    )
    btn_col, hint_col = st.columns([1, 3])
    with btn_col:
        submitted = st.form_submit_button("Send Prompt", type="primary", use_container_width=True)
    with hint_col:
        st.caption("Tip: press Ctrl/⌘ + Enter to send.")

# Work out what (if anything) to route this run
prompt_to_run = None
if st.session_state.pending:
    prompt_to_run = st.session_state.pending
    st.session_state.pending = None
elif submitted:
    prompt_to_run = st.session_state.prompt_input.strip()
    if not prompt_to_run:
        st.toast("Type a prompt first.", icon="✏️")

if prompt_to_run:
    with st.spinner("Checking cache → inspecting complexity → routing…"):
        decision = route(prompt_to_run, st.session_state.cache)
    record(prompt_to_run, decision)
    st.session_state.last = dict(prompt=prompt_to_run, **decision)
    st.toast(f"{decision['cache_status']} · {decision['route_tier']} tier", icon="⚡")

# ----------------------------------------------------------------- result
last = st.session_state.last
if last is None:
    st.markdown('<div class="empty">Send a prompt to see routing, cost savings and the response.</div>',
                unsafe_allow_html=True)
else:
    st.markdown(result_banner(last), unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="section-label" style="margin-top:0">Gateway response</div>',
                    unsafe_allow_html=True)
        st.markdown(money_safe(last["response"]))

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Latency", f"{last['latency_ms']:.1f} ms"), unsafe_allow_html=True)
    k2.markdown(kpi("Tokens used", f"{last['tokens_used']:,}"), unsafe_allow_html=True)
    k3.markdown(kpi("Tokens saved", f"{last['tokens_saved']:,}", teal=True), unsafe_allow_html=True)
    k4.markdown(kpi("Saved (₹)", f"₹{saved_inr_for(last['tokens_saved']):.4f}", teal=True),
                unsafe_allow_html=True)

    with st.expander("Routing decision & cost breakdown"):
        for reason in last["reasons"]:
            st.markdown(f"- {money_safe(reason)}")
        baseline = (last["tokens_used"] + last["tokens_saved"]) * USD_PER_TOKEN
        actual = last["tokens_used"] * USD_PER_TOKEN
        st.json({
            "cache_status": last["cache_status"],
            "route_tier": last["route_tier"],
            "baseline_cost_usd": round(baseline, 6),
            "actual_cost_usd": round(actual, 6),
            "saved_usd": round(baseline - actual, 6),
            "saved_inr": round((baseline - actual) * USD_TO_INR, 4),
        })

# ----------------------------------------------------------------- telemetry
log_df = pd.DataFrame(st.session_state.log)
total = len(log_df)
hits = int((log_df.cache_status == "HIT").sum())
hit_rate = hits / total * 100 if total else 0.0
saved_tok_total = int(log_df.saved_tok.sum())
saved_inr_total = float(log_df.saved_inr.sum())
avg_latency = float(log_df.latency_ms.mean()) if total else 0.0

st.markdown('<div class="section-label">Live gateway telemetry</div>', unsafe_allow_html=True)
t = st.columns(5)
t[0].markdown(kpi("Total requests", f"{total}", f"{hits} served from cache"), unsafe_allow_html=True)
t[1].markdown(kpi("Cache hit rate", f"{hit_rate:.1f}%", f"{hits} of {total} requests", teal=True),
              unsafe_allow_html=True)
t[2].markdown(kpi("Tokens saved", f"{saved_tok_total:,}", teal=True), unsafe_allow_html=True)
t[3].markdown(kpi("Cost saved (₹)", f"₹{saved_inr_total:.4f}",
                  f"≈ ${saved_inr_total / USD_TO_INR:.5f} USD"), unsafe_allow_html=True)
t[4].markdown(kpi("Avg latency", f"{avg_latency:.1f} ms"), unsafe_allow_html=True)

# ----------------------------------------------------------------- charts
st.markdown('<div class="section-label">Traffic & latency</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)

with c1:
    with st.container(border=True):
        st.markdown(f'<div class="card-title">Traffic distribution</div>'
                    f'<div class="card-sub">{total} requests by route</div>', unsafe_allow_html=True)
        counts = pd.DataFrame({
            "tier": TIERS,
            "count": [int((log_df.route_tier == t_).sum()) for t_ in TIERS],
        })
        fig = px.pie(counts, names="tier", values="count", hole=0.68,
                     color="tier", color_discrete_map=TIER_COLORS)
        fig.update_traces(textinfo="none", hovertemplate="%{label}: %{value} (%{percent})<extra></extra>")
        fig.add_annotation(
            text=f"<b>{hit_rate:.1f}%</b><br><span style='font-size:11px'>cache hit</span>",
            showarrow=False, font=dict(size=20, color="#18181B"),
        )
        st.plotly_chart(style_fig(fig), config={"displayModeBar": False}, use_container_width=True)

with c2:
    with st.container(border=True):
        st.markdown('<div class="card-title">Latency per request</div>'
                    '<div class="card-sub">Last 10 requests · hover for the prompt</div>',
                    unsafe_allow_html=True)
        recent = log_df.tail(10).copy()
        recent["req"] = "#" + recent["id"].astype(str)
        fig2 = px.bar(
            recent, x="req", y="latency_ms", color="route_tier",
            color_discrete_map=TIER_COLORS,
            category_orders={"req": list(recent["req"]), "route_tier": TIERS},
            hover_data={"prompt": True, "req": False, "route_tier": False},
            labels={"latency_ms": "Latency (ms)", "req": "Request", "route_tier": "Route"},
        )
        fig2.update_layout(bargap=0.35, xaxis_title=None, yaxis_title=None)
        fig2.update_yaxes(gridcolor="#E4E4E7", zeroline=False)
        fig2.update_xaxes(showgrid=False)
        st.plotly_chart(style_fig(fig2), config={"displayModeBar": False}, use_container_width=True)

# ----------------------------------------------------------------- log
st.markdown('<div class="section-label">Recent requests</div>', unsafe_allow_html=True)
f1, f2, f3 = st.columns([3, 2, 1])
query = f1.text_input("Search prompts", placeholder="Filter by prompt text…")
tiers_selected = f2.multiselect("Route tier", TIERS, default=TIERS)

cols = ["id", "prompt", "cache_status", "route_tier", "provider", "complexity",
        "similarity", "tokens", "saved_tok", "saved_inr", "latency_ms"]
view = log_df[log_df.route_tier.isin(tiers_selected)] if len(log_df) else log_df
if query.strip():
    view = view[view.prompt.str.contains(query.strip(), case=False, regex=False)]
view = view.sort_values("id", ascending=False)[cols]

f3.download_button(
    "Export CSV",
    data=view.to_csv(index=False).encode("utf-8"),
    file_name="gateway_requests.csv",
    mime="text/csv",
    use_container_width=True,
)

if view.empty:
    st.info("No requests match these filters.")
else:
    st.dataframe(
        view,
        hide_index=True,
        use_container_width=True,
        height=min(460, 60 + 35 * len(view)),
        column_config={
            "id": st.column_config.NumberColumn("#", width="small"),
            "prompt": st.column_config.TextColumn("Prompt", width="large"),
            "cache_status": st.column_config.TextColumn("Cache"),
            "route_tier": st.column_config.TextColumn("Route"),
            "provider": st.column_config.TextColumn("Provider"),
            "complexity": st.column_config.NumberColumn("Complexity"),
            "similarity": st.column_config.NumberColumn("Similarity", format="%.4f"),
            "tokens": st.column_config.NumberColumn("Tokens"),
            "saved_tok": st.column_config.NumberColumn("Tokens saved"),
            "saved_inr": st.column_config.NumberColumn("Saved (₹)", format="₹%.4f"),
            "latency_ms": st.column_config.NumberColumn("Latency (ms)", format="%.1f"),
        },
    )
st.caption(f"Showing {len(view)} of {total} requests")