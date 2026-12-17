from pathlib import Path

from llama_index.utils.workflow import draw_all_possible_flows

from workflow import DocsAgent

Path("docs").mkdir(exist_ok=True)
draw_all_possible_flows(DocsAgent, filename="docs/workflow.html")
print("Saved docs/workflow.html")