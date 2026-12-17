import json
from datetime import date

from llama_index.core import PromptTemplate
from llama_index.core.program import LLMTextCompletionProgram
from llama_index.core.schema import NodeWithScore
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import ToolMetadata
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step

import config
from query_structured import ANSWER_PROMPT, QUERY_PROMPT, StructuredQuery, load_kb, run_query
from search import postprocess, retriever, synthesizer

MIN_SCORE = 0.1       # calibrated on our data: correct answers ~0.19, junk ~0.01
MAX_ATTEMPTS = 2

REWRITE_PROMPT = PromptTemplate(
    "Rewrite the question as a short search query for technical markdown docs "
    "written by AI coding tools. Include key terms in Hebrew AND English. "
    "Attempt #{attempt}: use different wording. Return ONE plain line, no markdown, no explanations.\n"
    "Question: {question}"
)

ROUTES = [
    ToolMetadata(
        name="semantic",
        description=("Open questions about a topic: how something works, how to install, "
                     "what was chosen for one specific thing, explanations. "
                     "Answer is found in one or a few text passages."),
    ),
    ToolMetadata(
        name="structured",
        description=("Questions that need FULL coverage or filtering: a list of ALL decisions/rules/"
                     "warnings, which options or values were defined in the project (e.g. which "
                     "categories, domains or languages exist), the CURRENT/latest version of a "
                     "guideline, a TIME range (last week, this month), what was added/removed in "
                     "the data structure, things marked sensitive, or something repeated across documents."),
    ),
]


# ---------- Events: what the NEXT step needs ----------
class RouteEvent(Event):
    question: str

class SemanticSearchEvent(Event):
    query: str

class StructuredSearchEvent(Event):
    question: str

class RetrievedEvent(Event):
    nodes: list[NodeWithScore]

class RetryEvent(Event):
    reason: str

class StructuredResultEvent(Event):
    query: dict
    found: list[dict]


async def add_trace(ctx: Context, name: str):
    async with ctx.store.edit_state() as state:
        state["trace"] = state.get("trace", []) + [name]


class DocsAgent(Workflow):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.selector = LLMSingleSelector.from_defaults(llm=config.llm)
        self.query_program = LLMTextCompletionProgram.from_defaults(
            output_cls=StructuredQuery, prompt=QUERY_PROMPT, llm=config.llm,
        )
        self.kb = load_kb()

    async def _final(self, ctx: Context, answer: str, sources: list[str]) -> dict:
        return {
            "answer": answer,
            "sources": sources,
            "route": await ctx.store.get("route", default="none"),
            "trace": await ctx.store.get("trace", default=[]),
        }

    # 1. sanity checks (no LLM)
    @step
    async def validate(self, ctx: Context, ev: StartEvent) -> RouteEvent | StopEvent:
        question = (getattr(ev, "question", "") or "").strip()
        await ctx.store.set("question", question)
        await ctx.store.set("attempts", 0)
        await add_trace(ctx, "validate")
        if len(question) < 3:
            return StopEvent(result=await self._final(
                ctx, "השאלה ריקה או קצרה מדי. נסי לנסח שאלה מלאה.", []))
        return RouteEvent(question=question)

    # 2. router: semantic or structured?
    @step
    async def route(self, ctx: Context, ev: RouteEvent) -> SemanticSearchEvent | StructuredSearchEvent:
        result = await self.selector.aselect(ROUTES, query=ev.question)
        choice = ROUTES[result.selections[0].index].name
        await ctx.store.set("route", choice)
        await add_trace(ctx, f"route:{choice}")
        if choice == "structured":
            return StructuredSearchEvent(question=ev.question)
        return SemanticSearchEvent(query=ev.question)

    # 3a. vector search + quality gate
    @step
    async def semantic_search(self, ctx: Context, ev: SemanticSearchEvent) -> RetrievedEvent | RetryEvent:
        await add_trace(ctx, "semantic_search")
        await ctx.store.set("tried_semantic", True)
        nodes = postprocess(await retriever.aretrieve(ev.query), ev.query)
        if not nodes:
            return RetryEvent(reason="no_results")
        if (nodes[0].score or 0) < MIN_SCORE:
            return RetryEvent(reason="low_confidence")
        return RetrievedEvent(nodes=nodes)

    # 3b. try again from a different angle (bounded!)
    @step
    async def rewrite_query(self, ctx: Context, ev: RetryEvent) -> SemanticSearchEvent | StructuredSearchEvent | StopEvent:
        attempts = await ctx.store.get("attempts") + 1
        await ctx.store.set("attempts", attempts)
        await add_trace(ctx, f"retry:{ev.reason}")
        question = await ctx.store.get("question")
        if attempts > MAX_ATTEMPTS:
            # last chance: the same fact may sit as a clean item in the structured layer
            if not await ctx.store.get("tried_structured", default=False):
                await add_trace(ctx, "fallback:structured")
                return StructuredSearchEvent(question=question)
            return StopEvent(result=await self._final(
                ctx, "לא מצאתי מידע מספיק במסמכים כדי לענות על השאלה.", []))
        new_query = await config.llm.apredict(REWRITE_PROMPT, question=question, attempt=attempts)
        return SemanticSearchEvent(query=new_query.strip())

    # 4. structured: LLM fills a query object, Python runs it
    @step
    async def structured_search(self, ctx: Context, ev: StructuredSearchEvent) -> StructuredResultEvent | SemanticSearchEvent | StopEvent:
        await add_trace(ctx, "structured_search")
        await ctx.store.set("tried_structured", True)
        query = await self.query_program.acall(question=ev.question, today=date.today().isoformat())
        found = run_query(query, self.kb)
        if not found and query.since_days:
            # a time range with no items IS the answer - don't fall back to semantic search
            await add_trace(ctx, "empty_time_range")
            latest = max((i.get("observed_at") or "" for lst in self.kb.get("items", {}).values() for i in lst), default="")
            return StopEvent(result=await self._final(
                ctx,
                f"לא נמצאו בתיעוד שינויים ב־{query.since_days} הימים האחרונים. "
                f"העדכון האחרון שתועד הוא מתאריך {latest[:10]}.",
                [],
            ))
        if not found:
            if await ctx.store.get("tried_semantic", default=False):
                # both routes tried - stop honestly instead of looping
                return StopEvent(result=await self._final(
                    ctx, "לא מצאתי מידע מספיק במסמכים כדי לענות על השאלה.", []))
            await add_trace(ctx, "fallback:semantic")
            return SemanticSearchEvent(query=ev.question)
        return StructuredResultEvent(query=query.model_dump(), found=found)

    # 5a. answer from text chunks
    @step
    async def answer_from_chunks(self, ctx: Context, ev: RetrievedEvent) -> StopEvent:
        await add_trace(ctx, "answer_from_chunks")
        question = await ctx.store.get("question")
        response = await synthesizer.asynthesize(question, nodes=ev.nodes)
        sources = [f"{n.node.metadata.get('tool')} · {n.node.metadata.get('file')} · "
                   f"{n.node.metadata.get('header_path', '')}" for n in ev.nodes]
        return StopEvent(result=await self._final(ctx, str(response), sources))

    # 5b. answer from structured items
    @step
    async def answer_from_items(self, ctx: Context, ev: StructuredResultEvent) -> StopEvent:
        await add_trace(ctx, "answer_from_items")
        question = await ctx.store.get("question")
        answer = await config.llm.apredict(
            ANSWER_PROMPT,
            question=question,
            today=date.today().isoformat(),
            query=json.dumps(ev.query, ensure_ascii=False),
            items=json.dumps(ev.found[:40], ensure_ascii=False, indent=1),
        )
        sources = sorted({f"{i['source']['tool']} · {i['source']['file']}" for i in ev.found})
        return StopEvent(result=await self._final(ctx, answer, sources))