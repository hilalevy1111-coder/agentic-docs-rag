import json
from datetime import datetime, timedelta
from typing import Literal, Optional

from llama_index.core import PromptTemplate
from pydantic import BaseModel, Field

import config

ItemType = Literal["decisions", "rules", "warnings", "changes"]


class StructuredQuery(BaseModel):
    item_types: list[ItemType] = Field(description="Which item lists to search")
    keywords: list[str] = Field(default_factory=list, description=(
        "Words to match (ANY of them). Items are written mostly in ENGLISH, so give English "
        "words first, plus Hebrew variants, e.g. ['rtl', 'right-to-left', 'ימין לשמאל']. "
        "Empty list = no text filter (return everything)."))
    tool: Optional[Literal["claude_code", "copilot"]] = None
    since_days: Optional[int] = Field(None, description="Only items from the last N days")
    severity: Optional[Literal["low", "medium", "high"]] = None
    latest_only: bool = Field(False, description="True if the user asks what is current / latest / in force")


QUERY_PROMPT = PromptTemplate(
    """Translate the user's question into a query over a JSON knowledge base.
Today is {today}.
The knowledge base has 4 lists:
- decisions: title, summary, tags
- rules: rule, scope, notes, tags
- warnings: area, message, severity (low/medium/high), tags
- changes: table, change (created/dropped/added/removed/modified), fields, description
Every item has source.tool (claude_code / copilot) and observed_at (date).

Question: {question}
"""
)

ANSWER_PROMPT = PromptTemplate(
    """Answer the question using ONLY these items extracted from the project docs.
Items are sorted newest first (observed_at). Today is {today}.
- If the question asks what is current, the newest item is in force; mention older versions briefly.
- For list questions include ALL items, grouped sensibly, and merge obvious duplicates.
- Cite each item as [tool · file].
- Answer in the same language as the question.

Query used: {query}
Items:
{items}

Question: {question}
Answer:"""
)


def load_kb() -> dict:
    try:
        with open(config.KNOWLEDGE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print("knowledge.json not found: run extract.py first")
        return {"items": {}}


def parse_date(value):
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def run_query(q: StructuredQuery, kb: dict) -> list[dict]:
    since = datetime.now() - timedelta(days=q.since_days) if q.since_days else None
    words = [w.lower() for w in q.keywords]
    found = []
    for kind in q.item_types:
        for item in kb.get("items", {}).get(kind, []):
            content = {k: v for k, v in item.items() if k not in ("source", "id")}
            text = json.dumps(content, ensure_ascii=False).lower()
            if words and not any(w in text for w in words):
                continue
            if q.tool and item["source"]["tool"] != q.tool:
                continue
            if q.severity and item.get("severity") != q.severity:
                continue
            when = parse_date(item.get("observed_at"))
            if since and (when is None or when < since):
                continue
            found.append({**item, "type": kind})
    found.sort(key=lambda i: i.get("observed_at") or "", reverse=True)
    return found[:3] if q.latest_only else found