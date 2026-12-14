from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel
from typing import List,Optional
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

# Initialize the LLM
model = ChatGroq(
    model_name="openai/gpt-oss-20b",
    temperature=0.7
)

class Movie(BaseModel):
    title: str
    release_year : Optional[int]
    genre : List[str]
    director : Optional[str]
    cast : List[str]
    rating: Optional[float]
    summary : str



parser = PydanticOutputParser(pydantic_object=Movie)


# Create prompt template
prompt = ChatPromptTemplate.from_messages([('system', """
Extract movie information from the paragraph 
{format_instructions}"""),
("human","{paragraph}")
])
    

# Take input from user
para = input("Give your paragraph: ")

# Generate prompt
final_prompt = prompt.invoke({
    "paragraph": para,
    'format_instructions': parser.get_format_instructions()
})

# Get response from LLM
response = model.invoke(final_prompt)

# Print output
print(response.content)
