import asyncio
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from workflow import DocsAgent  # noqa: E402


async def main():
    cases = json.loads(Path(__file__).with_name("questions.json").read_text(encoding="utf-8"))
    agent = DocsAgent(timeout=180)
    route_ok = content_ok = 0
    for c in cases:
        r = await agent.run(question=c["question"])
        r_ok = r["route"] == c["expected_route"]
        k_ok = all(k.lower() in r["answer"].lower() for k in c.get("must_include", []))
        route_ok += r_ok
        content_ok += k_ok
        print(f"{'OK ' if r_ok else 'BAD'} route={r['route']:<10} {'OK ' if k_ok else 'BAD'} content | {c['question']}")
        print("    trace:", " -> ".join(r["trace"]))
        await asyncio.sleep(5)  # trial key: stay under the per-minute limit
    n = len(cases)
    print(f"\nRouting accuracy: {route_ok}/{n} = {route_ok / n:.0%}")
    print(f"Content checks:   {content_ok}/{n} = {content_ok / n:.0%}")


if __name__ == "__main__":
    asyncio.run(main())