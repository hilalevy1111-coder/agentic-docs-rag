import gradio as gr

from search import postprocess, retriever, synthesizer


def chat(message, history):
    if not message.strip():
        return "נא לכתוב שאלה."
    nodes = postprocess(retriever.retrieve(message), message)
    if not nodes:
        return "לא נמצא מידע רלוונטי במסמכים."
    response = synthesizer.synthesize(message, nodes=nodes)
    sources = "\n".join(
        f"- {n.node.metadata.get('tool')} · {n.node.metadata.get('file')} ({n.score:.2f})"
        for n in nodes
    )
    return f"{response}\n\n**מקורות:**\n{sources}"


if __name__ == "__main__":
    gr.ChatInterface(fn=chat, title="RAG על תיעוד כלי הקידוד").launch()
