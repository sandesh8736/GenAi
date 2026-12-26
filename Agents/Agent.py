from dotenv import load_dotenv
load_dotenv()

import os
import requests 

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.messages import HumanMessage,ToolMessage
from tavily import TavilyClient 

#Now lets create a some tool

#Weather tool

@tool
def get_weather(city :str) -> str:
    """Get current weather of a city"""

    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={api_key}&units=metric"
    
    response = requests.get(url)
    data = response.json()
    
    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'Could not fetch weather')}"
    
    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]
    
    return f"Weather in {city}: {desc}, {temp}°C"

print(get_weather.invoke("pune"))



#tavily search

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city: str) -> str:
    """Get latest news about a city"""
    
    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth="basic",
        max_results=3
    )
    
    results = response.get("results", [])
    
    if not results:
        return f"No news found for {city}"
    
    news_list = []
    
    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")
        
        news_list.append(
            f"- {title}\n  🔗 {url}\n  📝 {snippet[:100]}..."
        )
    
    return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)

#print(get_news.invoke("pune"))

tools = [get_weather, get_news]

llm = ChatGroq(model ="openai/gpt-oss-20b")

llm_with_tool = llm.bind_tools(tools)

tools = {tool.name: tool for tool in tools}

#Agent LOOP - Very imp

messsage = []

print("City intelligence System")
print("type Exit to quit")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    messsage.append(HumanMessage(content = user_input))

    while True:
        result = llm_with_tool.invoke(messsage)

        messsage.append(result)

        if result.tool_calls:
            for tool_call in result.tool_calls:
                tool_name = tool_call["name"]

                #human in the loop
                confirm = input(f"Agents wants to call {tool_name} Approve (yes/no)")

                if confirm.lower() == "no":
                    print("tool call deniend and i cannot get the latest information ")
                    break

                #excute tool
                tool_result = tools[tool_name].invoke(tool_call)

                messsage.append(ToolMessage(
                    content=tool_result,
                    tool_call_id = tool_call['id']
                ))

            continue
        
        else:
            print("\n Final Answer:\n")
            print(result.content)
            print("\n"+"="*50 + "\n")
            break