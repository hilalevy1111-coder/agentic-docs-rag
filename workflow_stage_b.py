from llama_index.core import PromptTemplate
from llama_index.core.schema import NodeWithScore
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step

import config
from search import postprocess, retriever, synthesizer

MIN_SCORE = 0.1
MAX_ATTEMPTS = 2

REWRITE_PROMPT = PromptTemplate(
    "Rewrite the question as a short search query for technical markdown docs "
    "written by AI coding tools. Include key terms in Hebrew AND English. "
    "Attempt #{attempt}: use different wording. Return ONE plain line, no markdown, no explanations.\n"
    "Question: {question}"
)


class SearchEvent(Event):
    query: str

class RetrievedEvent(Event):
    nodes: list[NodeWithScore]

class RetryEvent(Event):
    reason: str


class DocsAgentB(Workflow):

    @step
    async def validate(self, ctx: Context, ev: StartEvent) -> SearchEvent | StopEvent:
        question = (getattr(ev, "question", "") or "").strip()
        await ctx.store.set("question", question)
        await ctx.store.set("attempts", 0)
        if len(question) < 3:
            return StopEvent(result="השאלה ריקה או קצרה מדי.")
        return SearchEvent(query=question)

    @step
    async def search(self, ctx: Context, ev: SearchEvent) -> RetrievedEvent | RetryEvent:
        nodes = postprocess(await retriever.aretrieve(ev.query), ev.query)
        if not nodes:
            return RetryEvent(reason="no_results")
        if (nodes[0].score or 0) < MIN_SCORE:
            return RetryEvent(reason="low_confidence")
        return RetrievedEvent(nodes=nodes)

    @step
    async def rewrite(self, ctx: Context, ev: RetryEvent) -> SearchEvent | StopEvent:
        attempts = await ctx.store.get("attempts") + 1
        await ctx.store.set("attempts", attempts)
        if attempts > MAX_ATTEMPTS:
            return StopEvent(result="לא מצאתי מידע מספיק במסמכים.")
        question = await ctx.store.get("question")
        new_query = await config.llm.apredict(REWRITE_PROMPT, question=question, attempt=attempts)
        return SearchEvent(query=new_query.strip())
    @step
    async def answer(self, ctx: Context, ev: RetrievedEvent) -> StopEvent:
        question = await ctx.store.get("question")
        response = await synthesizer.asynthesize(question, nodes=ev.nodes)
        return StopEvent(result=str(response))
