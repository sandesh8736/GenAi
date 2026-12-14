
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

# Initialize the LLM
model = ChatGroq(
    model_name="openai/gpt-oss-20b",
    temperature=0.7
)

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a professional Movie Information Extraction Assistant.

Your task:
Extract useful structured information from a movie paragraph.

Rules:
- Do NOT add explanations.
- Do NOT add extra commentary.
- Follow the exact format.
- If information is missing, write NULL.
- Keep summary short (2-3 lines maximum).
- Do NOT guess unknown facts.

Output Format:

Movie Title:
Release Year:
Genre:
Director:
Setting/Location:
Plot:
Themes:
Ratings:
Notable Features:

Short Summary:
"""),

    ("human", """
Extract information from this paragraph:

{paragraph}
""")
])

# Take input from user
para = input("Give your paragraph: ")

# Generate prompt
final_prompt = prompt.invoke({
    "paragraph": para
})

# Get response from LLM
response = model.invoke(final_prompt)

# Print output
print(response.content)
 