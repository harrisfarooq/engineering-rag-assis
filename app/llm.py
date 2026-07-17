from ollama import chat


class LocalLLM:

    def __init__(self, model="qwen3:8b"):
        self.model = model

    def generate(self, context: str, question: str):

        prompt = f"""
You are an engineering assistant.

Answer ONLY using the supplied context.

If the answer cannot be found in the context, say:

"I cannot find that information in the supplied documents."

Context:

{context}

Question:

{question}

Answer:
"""

        response = chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        return response.message.content
