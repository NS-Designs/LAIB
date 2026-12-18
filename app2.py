import os
import gradio as gr
from google import genai
from google.genai import types

client = genai.Client(api_key=os.getenv("PUT UR GEMINI_API_KEY HERE"))
MODEL_ID = "gemini-3.5-flash-lite"

def chat(message, history):
    contents = []
    for turn in history:
        role = "model" if turn["role"] == "assistant" else "user"
        text = turn["content"] if isinstance(turn["content"], str) else turn["content"][0]["text"]
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))

    partial_reply = ""
    response = client.models.generate_content_stream(
        model=MODEL_ID,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful, friendly assistant.",
            temperature=0.7,
        ),
    )
    for chunk in response:
        if chunk.text:
            partial_reply += chunk.text
            yield partial_reply

demo = gr.ChatInterface(
    fn=chat,
    title="Neel Free Gemini Chatbot",
    description="Powered by Google AI Studio + Gradio",
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 8080)),
    )
