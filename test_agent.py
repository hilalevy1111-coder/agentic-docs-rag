import asyncio
import sys

from workflow import DocsAgent


async def main(question: str):
    agent = DocsAgent(timeout=180, verbose=True)
    r = await agent.run(question=question)
    print("\n=== Route:", r["route"])
    print("=== Trace:", " -> ".join(r["trace"]))
    print("=== Answer ===")
    print(r["answer"])
    print("=== Sources ===")
    for s in r["sources"]:
        print("-", s)


asyncio.run(main(sys.argv[1]))