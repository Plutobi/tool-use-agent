import streamlit as st
import anthropic
import json
import math
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

st.set_page_config(
    page_title="Tool-Use Agent",
    page_icon="🛠️",
    layout="wide"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; max-width: 1100px; }

    .tool-call-box {
        background: #FFF7ED;
        border: 1px solid #FED7AA;
        border-left: 4px solid #F97316;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.85rem;
        color: #1F2937;
    }
    .tool-result-box {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 4px solid #22C55E;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.85rem;
        color: #1F2937;
    }
    .answer-box {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        color: #1F2937;
        font-size: 0.95rem;
        line-height: 1.7;
    }
    .tool-name-badge {
        display: inline-block;
        background: #F97316;
        color: white;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-right: 6px;
    }
    .step-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #6B7280;
        margin-bottom: 4px;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
    .example-btn button {
        background: #F3F4F6 !important;
        color: #374151 !important;
        border: 1px solid #E5E7EB !important;
        font-size: 0.82rem !important;
        padding: 0.3rem 0.8rem !important;
    }
</style>
""", unsafe_allow_html=True)

# ── API key ───────────────────────────────────────────────────
api_key = ""
if hasattr(st, "secrets"):
    api_key = st.secrets.get("ANTHROPIC_API_KEY", "")
if not api_key:
    api_key = st.sidebar.text_input("🔑 Anthropic API Key", type="password")

# ── Tool definitions ──────────────────────────────────────────
TOOLS = [
    {
        "name": "calculator",
        "description": "Perform mathematical calculations. Supports arithmetic, powers, roots, trig, log, and more. Input must be a valid Python math expression.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A Python-evaluable math expression e.g. '2**10', 'math.sqrt(144)', 'math.sin(math.pi/2)'"
                }
            },
            "required": ["expression"]
        }
    },
    {
        "name": "text_analyzer",
        "description": "Analyze text: count words, sentences, characters, estimate reading time, find most common words, and detect language.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The text to analyze"},
                "top_n_words": {"type": "integer", "description": "Number of top frequent words to return (default 5)", "default": 5}
            },
            "required": ["text"]
        }
    },
    {
        "name": "unit_converter",
        "description": "Convert between units of measurement: length, weight, temperature, area, volume, speed.",
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "The numeric value to convert"},
                "from_unit": {"type": "string", "description": "Source unit (e.g. 'km', 'kg', 'celsius', 'mph')"},
                "to_unit": {"type": "string", "description": "Target unit (e.g. 'miles', 'lbs', 'fahrenheit', 'kph')"}
            },
            "required": ["value", "from_unit", "to_unit"]
        }
    },
    {
        "name": "datetime_tool",
        "description": "Get current date and time in any timezone, calculate days between dates, or find what day of the week a date falls on.",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["current_time", "days_between", "day_of_week"],
                    "description": "Action to perform"
                },
                "timezone": {"type": "string", "description": "IANA timezone name e.g. 'Africa/Lagos', 'US/Eastern' (for current_time)"},
                "date1": {"type": "string", "description": "First date in YYYY-MM-DD format (for days_between or day_of_week)"},
                "date2": {"type": "string", "description": "Second date in YYYY-MM-DD format (for days_between)"}
            },
            "required": ["action"]
        }
    },
    {
        "name": "json_tool",
        "description": "Parse, format, validate, or extract fields from JSON strings.",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["format", "validate", "extract_keys", "minify"],
                    "description": "Action to perform on the JSON"
                },
                "json_string": {"type": "string", "description": "The JSON string to process"},
                "keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Keys to extract (for extract_keys action)"
                }
            },
            "required": ["action", "json_string"]
        }
    },
    {
        "name": "string_tool",
        "description": "String manipulation: reverse, count occurrences, slugify, extract emails/URLs, title case, remove duplicates.",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["reverse", "count_occurrences", "slugify", "extract_emails", "extract_urls", "title_case", "remove_duplicates"],
                    "description": "Operation to perform"
                },
                "text": {"type": "string", "description": "Input text"},
                "substring": {"type": "string", "description": "Substring to count (for count_occurrences)"}
            },
            "required": ["action", "text"]
        }
    }
]

# ── Tool execution ────────────────────────────────────────────
def run_tool(name, inputs):
    try:
        if name == "calculator":
            expr = inputs["expression"]
            # Safe eval with math module only
            allowed = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
            allowed["abs"] = abs
            result = eval(expr, {"__builtins__": {}}, allowed)
            return {"result": result, "expression": expr}

        elif name == "text_analyzer":
            text = inputs["text"]
            top_n = inputs.get("top_n_words", 5)
            words = re.findall(r'\b\w+\b', text.lower())
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            from collections import Counter
            word_freq = Counter(w for w in words if len(w) > 2)
            reading_time_sec = len(words) / 3.5  # avg 210 wpm
            return {
                "word_count": len(words),
                "sentence_count": len(sentences),
                "character_count": len(text),
                "character_count_no_spaces": len(text.replace(" ", "")),
                "avg_words_per_sentence": round(len(words) / max(len(sentences), 1), 1),
                "reading_time": f"{int(reading_time_sec // 60)}m {int(reading_time_sec % 60)}s",
                "top_words": word_freq.most_common(top_n)
            }

        elif name == "unit_converter":
            value = inputs["value"]
            f = inputs["from_unit"].lower().strip()
            t = inputs["to_unit"].lower().strip()

            conversions = {
                # length (base: meters)
                ("km", "m"): lambda v: v * 1000,
                ("m", "km"): lambda v: v / 1000,
                ("km", "miles"): lambda v: v * 0.621371,
                ("miles", "km"): lambda v: v / 0.621371,
                ("m", "feet"): lambda v: v * 3.28084,
                ("feet", "m"): lambda v: v / 3.28084,
                ("m", "inches"): lambda v: v * 39.3701,
                ("inches", "m"): lambda v: v / 39.3701,
                ("cm", "inches"): lambda v: v / 2.54,
                ("inches", "cm"): lambda v: v * 2.54,
                # weight (base: kg)
                ("kg", "lbs"): lambda v: v * 2.20462,
                ("lbs", "kg"): lambda v: v / 2.20462,
                ("kg", "g"): lambda v: v * 1000,
                ("g", "kg"): lambda v: v / 1000,
                ("g", "oz"): lambda v: v / 28.3495,
                ("oz", "g"): lambda v: v * 28.3495,
                # temperature
                ("celsius", "fahrenheit"): lambda v: v * 9/5 + 32,
                ("fahrenheit", "celsius"): lambda v: (v - 32) * 5/9,
                ("celsius", "kelvin"): lambda v: v + 273.15,
                ("kelvin", "celsius"): lambda v: v - 273.15,
                # speed
                ("mph", "kph"): lambda v: v * 1.60934,
                ("kph", "mph"): lambda v: v / 1.60934,
                ("m/s", "kph"): lambda v: v * 3.6,
                ("kph", "m/s"): lambda v: v / 3.6,
            }
            fn = conversions.get((f, t))
            if fn:
                result = fn(value)
                return {"result": round(result, 6), "from": f"{value} {f}", "to": f"{round(result,6)} {t}"}
            else:
                return {"error": f"No conversion found from '{f}' to '{t}'"}

        elif name == "datetime_tool":
            action = inputs["action"]
            if action == "current_time":
                tz_name = inputs.get("timezone", "UTC")
                try:
                    tz = ZoneInfo(tz_name)
                except Exception:
                    tz = timezone.utc
                now = datetime.now(tz)
                return {
                    "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
                    "timezone": tz_name,
                    "day_of_week": now.strftime("%A"),
                    "iso": now.isoformat()
                }
            elif action == "days_between":
                d1 = datetime.strptime(inputs["date1"], "%Y-%m-%d")
                d2 = datetime.strptime(inputs["date2"], "%Y-%m-%d")
                diff = abs((d2 - d1).days)
                return {"days": diff, "weeks": round(diff / 7, 1), "date1": inputs["date1"], "date2": inputs["date2"]}
            elif action == "day_of_week":
                d = datetime.strptime(inputs["date1"], "%Y-%m-%d")
                return {"date": inputs["date1"], "day_of_week": d.strftime("%A")}

        elif name == "json_tool":
            action = inputs["action"]
            json_str = inputs["json_string"]
            try:
                data = json.loads(json_str)
            except json.JSONDecodeError as e:
                return {"valid": False, "error": str(e)}

            if action == "format":
                return {"formatted": json.dumps(data, indent=2)}
            elif action == "validate":
                return {"valid": True, "type": type(data).__name__, "keys": list(data.keys()) if isinstance(data, dict) else None}
            elif action == "extract_keys":
                keys = inputs.get("keys", [])
                extracted = {k: data.get(k) for k in keys if k in data}
                return {"extracted": extracted}
            elif action == "minify":
                return {"minified": json.dumps(data, separators=(",", ":"))}

        elif name == "string_tool":
            action = inputs["action"]
            text = inputs["text"]
            if action == "reverse":
                return {"result": text[::-1]}
            elif action == "count_occurrences":
                sub = inputs.get("substring", "")
                return {"count": text.lower().count(sub.lower()), "substring": sub}
            elif action == "slugify":
                slug = re.sub(r'[^\w\s-]', '', text.lower())
                slug = re.sub(r'[\s_-]+', '-', slug).strip('-')
                return {"slug": slug}
            elif action == "extract_emails":
                emails = re.findall(r'[\w.+-]+@[\w-]+\.[\w.-]+', text)
                return {"emails": emails, "count": len(emails)}
            elif action == "extract_urls":
                urls = re.findall(r'https?://[^\s]+', text)
                return {"urls": urls, "count": len(urls)}
            elif action == "title_case":
                return {"result": text.title()}
            elif action == "remove_duplicates":
                words = text.split()
                seen = set()
                unique = [w for w in words if not (w in seen or seen.add(w))]
                return {"result": " ".join(unique), "removed": len(words) - len(unique)}

    except Exception as e:
        return {"error": str(e)}

# ── Agentic loop ──────────────────────────────────────────────
def run_agent(query, model):
    client = anthropic.Anthropic(api_key=api_key)
    messages = [{"role": "user", "content": query}]
    steps = []
    max_iterations = 6

    for _ in range(max_iterations):
        resp = client.messages.create(
            model=model,
            max_tokens=2048,
            tools=TOOLS,
            messages=messages
        )

        if resp.stop_reason == "end_turn":
            final_text = ""
            for block in resp.content:
                if hasattr(block, "text"):
                    final_text += block.text
            return steps, final_text

        if resp.stop_reason == "tool_use":
            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            tool_results = []

            for tu in tool_uses:
                result = run_tool(tu.name, tu.input)
                steps.append({
                    "tool": tu.name,
                    "input": tu.input,
                    "output": result
                })
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": json.dumps(result)
                })

            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": tool_results})

    return steps, "Max iterations reached."

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    model = st.selectbox("Model", ["claude-haiku-4-5-20251001", "claude-sonnet-4-6"])
    st.divider()
    st.markdown("**Available Tools**")
    tool_info = {
        "🧮 calculator": "Math expressions",
        "📝 text_analyzer": "Words, sentences, freq",
        "📐 unit_converter": "Length, weight, temp...",
        "🕐 datetime_tool": "Time zones, date math",
        "📋 json_tool": "Format, validate, extract",
        "🔤 string_tool": "Reverse, slugify, extract",
    }
    for name, desc in tool_info.items():
        st.markdown(f"**{name}**  \n{desc}")

# ── Main ──────────────────────────────────────────────────────
st.title("🛠️ Claude Tool-Use Agent")
st.caption("Claude decides which tools to call, runs them, and synthesizes the final answer.")
st.divider()

EXAMPLES = [
    "What is the square root of 1764 plus 15% of 200?",
    "Convert 5 miles to km, and also 72°F to Celsius.",
    "How many days until Christmas 2025 from today? What day of the week does it fall on?",
    "Analyze this text: 'The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.'",
    "Slugify this title and also extract any emails: 'Contact us at hello@example.com or support@test.org - Join Our Newsletter!'",
    "Format and validate this JSON: {\"name\":\"Oluwatobi\",\"role\":\"ML Engineer\",\"skills\":[\"Python\",\"Claude\"]}",
]

col_input, col_info = st.columns([2, 1], gap="large")

with col_input:
    st.markdown("#### Your Query")
    st.caption("Try combining multiple tasks in one message.")

    if "query_val" not in st.session_state:
        st.session_state["query_val"] = ""

    query = st.text_area(
        "",
        value=st.session_state["query_val"],
        height=110,
        placeholder="Ask me anything that might need tools...",
        label_visibility="collapsed"
    )

    run_btn = st.button("▶ Run Agent", type="primary", disabled=not (query.strip() and api_key))

    st.markdown("**Examples**")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex[:55] + "...", key=f"ex_{i}"):
            st.session_state["query_val"] = ex
            st.rerun()

with col_info:
    st.markdown("#### How It Works")
    st.markdown("""
1. You ask a question
2. Claude picks the right tool(s) from its toolbox
3. Tools execute locally and return results
4. Claude synthesizes a final answer

This is Claude's native **tool_use** (function calling) — no frameworks, raw API.
    """)

st.divider()
st.markdown("#### Agent Trace")

if run_btn and query.strip() and api_key:
    with st.spinner("Agent is running..."):
        steps, final = run_agent(query, model)
    st.session_state["last_steps"] = steps
    st.session_state["last_final"] = final

steps = st.session_state.get("last_steps", [])
final = st.session_state.get("last_final", "")

if steps or final:
    if steps:
        for i, step in enumerate(steps):
            inp_str = json.dumps(step["input"], indent=2)
            out_str = json.dumps(step["output"], indent=2)
            st.markdown(
                f'<div class="step-label">Step {i+1}</div>'
                f'<div class="tool-call-box">'
                f'<span class="tool-name-badge">{step["tool"]}</span>'
                f'<strong>Tool Called</strong><br>'
                f'<code style="font-size:0.8rem;white-space:pre-wrap">{inp_str}</code>'
                f'</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                f'<div class="tool-result-box">'
                f'<strong>Result</strong><br>'
                f'<code style="font-size:0.8rem;white-space:pre-wrap">{out_str}</code>'
                f'</div>',
                unsafe_allow_html=True
            )

    if final:
        st.markdown('<div style="margin-top:1rem"></div>', unsafe_allow_html=True)
        st.markdown("**Final Answer**")
        st.markdown(f'<div class="answer-box">{final}</div>', unsafe_allow_html=True)
else:
    st.info("Enter a query above and click **Run Agent** to see the tool trace.")

if not api_key:
    st.sidebar.warning("Enter your Anthropic API key to get started.")

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.caption("12 of 15-Day AI Automation Sprint · Claude Tool-Use (Function Calling) Agent")
