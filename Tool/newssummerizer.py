from dotenv import load_dotenv
load_dotenv()

from langchain_tavily import TavilySearch
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

search_tool = TavilySearch(max_results=5)

llm = ChatGroq(model = "openai/gpt-oss-20b")

prompt = ChatPromptTemplate.from_template(
    """ you are a helpful assisetent
    
    summarize the following news into clear bullet points
    {news}
    """
)

chain = prompt | llm | StrOutputParser()

news_result = search_tool.run("latest AI news of 2026")

result = chain.invoke({"news" : news_result})

print(result)
