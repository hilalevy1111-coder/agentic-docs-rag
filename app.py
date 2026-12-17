import gradio as gr

from workflow import DocsAgent

agent = DocsAgent(timeout=180, verbose=True)

ROUTE_LABEL = {"semantic": "חיפוש סמנטי", "structured": "שליפה מובנית", "none": "-"}

EXAMPLES = [
    "מה הצבע הראשי של העיצוב?",
    "אילו תחומי לימוד יש באפליקציה?",
    "אילו שדות נוספו או הוסרו ממבנה המשימה?",
    "מה ההנחיה העדכנית לגבי כיוון ימין לשמאל בממשק?",
    "איזה רכיב במערכת הוגדר כרגיש במיוחד?",
    "תן לי רשימה של כל ההחלטות שהתקבלו בפרויקט",
    "מה השתנה בפרויקט בשבוע האחרון?",
]


async def chat(message, history):
    result = await agent.run(question=message)
    sources = "\n".join(f"- {s}" for s in result["sources"]) or "-"
    return (
        f"{result['answer']}\n\n---\n"
        f"**מסלול:** {ROUTE_LABEL.get(result['route'], result['route'])}\n\n"
        f"**מקורות:**\n{sources}\n\n"
        f"<sub>{' → '.join(result['trace'])}</sub>"
    )


demo = gr.ChatInterface(
    fn=chat,
    title="סוכן התיעוד של כלי הקידוד",
    description="שאלי על החלטות, כללים, אזהרות ושינויים שתועדו בקבצי התיעוד של כלי הקידוד.",
    examples=EXAMPLES,
    chatbot=gr.Chatbot(rtl=True, height=520),
)

if __name__ == "__main__":
    demo.launch()