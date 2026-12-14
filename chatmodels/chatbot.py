from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

model = ChatGroq(
    model_name="openai/gpt-oss-20b",temperature=0.7)

messages = [
    SystemMessage(content="You are a funny ai agent."),
    HumanMessage(content="Hello! How are you?"),
]
print("=====================welcome to the Chatbot=====================")
while True:

    prompt = input ("Enter your prompt: ")
    messages.append(HumanMessage(content=prompt))
    if prompt == "exit":
        break
    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print("Bot ", response.content)
   
   # print(result.content)
print(messages)