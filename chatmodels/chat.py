from dotenv import load_dotenv

load_dotenv()

from langchain_ollama import ChatOllama

from langchain_groq import ChatGroq

from langchain.chat_models import init_chat_model

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
)

model = ChatHuggingFace(llm=llm)
#model = ChatOllama(model ="gemma3:1b")
#model = init_chat_model("google_genai:gemini-3.7-flash")
#model = ChatGroq (model= "openai/gpt-oss-120b",temperature = 0.9)

response = model.invoke("who are you?")

print(response.content)

