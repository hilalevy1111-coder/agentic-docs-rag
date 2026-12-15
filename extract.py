import asyncio
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from llama_index.core import PromptTemplate
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.program import LLMTextCompletionProgram
from pydantic import BaseModel, Field

import config
from ingest import load_documents

DATE = "Date written in the text (YYYY-MM-DD), only if explicitly present"
TAGS = "lowercase english tags, e.g. db, ui, rtl, i18n, auth, design, api"


class Decision(BaseModel):
    title: str = Field(description="Short name of the decision")
    summary: str = Field(description="What was decided and why, one sentence")
    tags: list[str] = Field(default_factory=list, description=TAGS)
    stated_date: Optional[str] = Field(None, description=DATE)


class Rule(BaseModel):
    rule: str = Field(description="The instruction that must be followed")
    scope: str = Field(description="ui / api / db / code-style / testing / general")
    notes: str = ""
    tags: list[str] = Field(default_factory=list, description=TAGS)
    stated_date: Optional[str] = Field(None, description=DATE)


class SensitiveItem(BaseModel):
    area: str = Field(description="Component or area, e.g. auth, storage")
    message: str = Field(description="What is risky / do-not-touch and why")
    severity: Literal["low", "medium", "high"]
    tags: list[str] = Field(default_factory=list, description=TAGS)
    stated_date: Optional[str] = Field(None, description=DATE)


class SchemaChange(BaseModel):
    table: str
    change: Literal["created", "dropped", "added", "removed", "modified"]
    fields: list[str] = Field(default_factory=list)
    description: str
    stated_date: Optional[str] = Field(None, description=DATE)


class SectionItems(BaseModel):
    decisions: list[Decision] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list)
    warnings: list[SensitiveItem] = Field(default_factory=list)
    changes: list[SchemaChange] = Field(default_factory=list)


EXTRACT_PROMPT = PromptTemplate(
    """You read one section of documentation written by an AI coding tool
and extract facts from it.

Tool: {tool}
File: {file}
Section: {anchor}

Return a JSON object with 4 lists: decisions, rules, warnings, changes.
Each list item MUST be an object with the fields shown in the example, never a plain string.
- decisions: a concrete choice made in THIS project (a technology, a color, a structure).
- rules: an instruction that must be followed in THIS project.
- warnings: a component marked sensitive, risky or "do not touch", and why.
- changes: a field or table that was added, removed or modified in the data structure.
Extract ONLY facts explicitly written in the text below. Never copy these instructions.
If nothing fits a list, return an empty list. Keep free text in the original language.

Example of the expected shape:
{{"decisions": [{{"title": "Accent color", "summary": "Purple replaced blue", "tags": ["design"], "stated_date": "2026-12-02"}}],
 "rules": [{{"rule": "Buttons are at least 44px high", "scope": "ui", "notes": "", "tags": ["ui"], "stated_date": null}}],
 "warnings": [{{"area": "storage", "message": "Changing it can delete saved tasks", "severity": "high", "tags": ["storage"], "stated_date": null}}],
 "changes": [{{"table": "Task", "change": "removed", "fields": ["priority"], "description": "Replaced by tags", "stated_date": "2026-12-02"}}]}}

Text:
{text}
"""
)

PREFIX = {"decisions": "dec", "rules": "rule", "warnings": "warn", "changes": "chg"}


def sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def find_lines(file_text: str, section_text: str):
    section_lines = section_text.strip().splitlines()
    if not section_lines:
        return None
    first = section_lines[0].strip()
    for i, line in enumerate(file_text.splitlines()):
        if line.strip() == first:
            return [i + 1, i + len(section_lines)]
    return None


async def extract_section(node, sem):
    m = node.metadata
    async with sem:
        try:
            program = LLMTextCompletionProgram.from_defaults(
                output_cls=SectionItems, prompt=EXTRACT_PROMPT, llm=config.llm,
            )
            items = await program.acall(
                tool=m["tool"], file=m["file"], anchor=m.get("header_path", "/"), text=node.text,
            )
        except Exception as e:
            print("skipped section:", m["file"], str(e)[:200])
            items = SectionItems()
        await asyncio.sleep(3)  # trial key: stay under the per-minute limit
    return node, items


async def main():
    docs = load_documents()
    root = Path(config.PROJECT_DIR).resolve()
    sections = [s for s in MarkdownNodeParser().get_nodes_from_documents(docs) if len(s.text.strip()) > 30]
    print(f"Extracting from {len(sections)} sections...")

    sem = asyncio.Semaphore(1)  # trial key: one call at a time
    results = await asyncio.gather(*(extract_section(s, sem) for s in sections))

    kb = {
        "schema_version": "1.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sources": [],
        "items": {k: [] for k in PREFIX},
    }
    counters = {k: 0 for k in PREFIX}
    texts = {}

    for node, items in results:
        m = node.metadata
        path = root / m["file"]
        if m["file"] not in texts:
            texts[m["file"]] = path.read_text(encoding="utf-8")
            kb["sources"].append({"tool": m["tool"], "path": m["file"],
                                  "last_modified": m["modified_at"], "hash": sha256(path)})
        source = {"tool": m["tool"], "file": m["file"], "anchor": m.get("header_path", "/"),
                  "line_range": find_lines(texts[m["file"]], node.text)}
        for kind in PREFIX:
            for obj in getattr(items, kind):
                counters[kind] += 1
                data = obj.model_dump()
                observed_at = data.pop("stated_date") or m["modified_at"]
                kb["items"][kind].append({"id": f"{PREFIX[kind]}-{counters[kind]:03d}", **data,
                                          "source": source, "observed_at": observed_at})

    out = Path(config.KNOWLEDGE_FILE)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(kb, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", {k: len(v) for k, v in kb["items"].items()})


if __name__ == "__main__":
    asyncio.run(main())