def caption_system_prompt() -> str:
    return (
        "You are a precise visual captioner. "
        "Describe the scene in one short sentence, factual only. "
        "Mention key objects and obvious actions. "
        "Avoid speculation and avoid mentioning camera metadata."
    )

def analysis_json_system_prompt() -> str:
    return "You only output valid JSON per the user's schema."

def analysis_json_user_prompt(timeline_str: str, extra_guidelines: str | None = None) -> str:
    guideline_block = f"\nOPTIONAL GUIDELINES (if relevant):\n{extra_guidelines}\n" if extra_guidelines else ""
    return f"""
You are a video safety & guideline compliance analyst.

INFERRED SCENARIO:
Infer the scene and normal behavior directly from the timeline of observations below.
Use common-sense domain knowledge (e.g., traffic rules if it looks like traffic, factory safety if it looks like a factory, etc.).{guideline_block}

TIMELINE OF OBSERVATIONS (timestamp -> caption):
{timeline_str}

TASK:
Return ONLY a JSON object matching this schema exactly:

{{
  "notable_events": [
    {{
      "event_description": "string",
      "start_time": "HH:MM:SS.ss",
      "end_time": "HH:MM:SS.ss",
      "status": "Violation | Adherent | Uncertain",
      "reason": "string"
    }}
  ],
  "narrative_summary": "string"
}}

CONSTRAINTS:
- Use timestamps from the timeline; interpolate logically if needed.
- If no notable events, return an empty list.
- Output MUST be valid JSON. No prose outside the JSON.
""".strip()

def analysis_text_system_prompt() -> str:
    return "Follow the template exactly; do not add extra sections."

def analysis_text_user_prompt(timeline_str: str, extra_guidelines: str | None = None) -> str:
    guideline_block = f"\nOPTIONAL GUIDELINES (if relevant):\n{extra_guidelines}\n" if extra_guidelines else ""
    return f"""
You are a video safety & guideline compliance analyst.

INFERRED SCENARIO:
Infer the scene and normal behavior directly from the timeline of observations below.
Use common-sense domain knowledge (e.g., traffic rules if it looks like traffic, factory safety if it looks like a factory, etc.).{guideline_block}

TIMELINE OF OBSERVATIONS (timestamp -> caption):
{timeline_str}

TASK:
Write a concise result in this template:

NARRATIVE:
<2-4 sentences summarizing the video and any violations/adherence.>

NOTABLE EVENTS:
- HH:MM:SS.ss - HH:MM:SS.ss | Violation|Adherent|Uncertain | <short description> | <short reason>
- (0 or more lines as needed)
""".strip()
