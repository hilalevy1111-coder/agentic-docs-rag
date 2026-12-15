import asyncio
import sys

from workflow_stage_b import DocsAgentB


async def main(question: str):
    agent = DocsAgentB(timeout=120, verbose=True)
    result = await agent.run(question=question)
    print("\n=== Answer ===")
    print(result)


asyncio.run(main(sys.argv[1]))