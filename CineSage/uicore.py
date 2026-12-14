
import streamlit as st

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

# Load environment variables
load_dotenv()

# Streamlit page configuration
st.set_page_config(
    page_title="CineSage - Movie Extractor",
    page_icon="🎬",
    layout="wide"
)

# Initialize LLM
@st.cache_resource
def load_model():
    return ChatGroq(
        model_name="openai/gpt-oss-20b",
        temperature=0.7
    )

model = load_model()


# Define Pydantic schema
class Movie(BaseModel):
    title: str
    release_year: Optional[int] = None
    genre: List[str] = Field(default_factory=list)
    director: Optional[str] = None
    cast: List[str] = Field(default_factory=list)
    rating: Optional[float] = None
    summary: str


parser = PydanticOutputParser(pydantic_object=Movie)


# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a professional movie information extraction assistant.

    Extract accurate movie information from the given paragraph.

    Rules:
    - Do not guess unknown information.
    - Use null for missing optional information.
    - Extract only information supported by the paragraph.
    - Keep the summary short.

    {format_instructions}
    """),

    ("human", """
    Extract movie information from this paragraph:

    {paragraph}
    """)
])


# Streamlit UI
st.title("🎬 CineSage")
st.subheader("AI-Powered Movie Information Extractor")

st.write(
    "Enter a movie description and let AI extract "
    "important information automatically."
)

st.divider()

# User input
paragraph = st.text_area(
    "Enter Movie Paragraph",
    placeholder="Example: Inception is a science fiction movie released in 2010...",
    height=200
)

# Extract button
if st.button("🔍 Extract Movie Information", type="primary"):

    if not paragraph.strip():
        st.warning("Please enter a movie paragraph first.")

    else:
        try:
            with st.spinner("Analyzing movie information..."):

                final_prompt = prompt.invoke({
                    "paragraph": paragraph,
                    "format_instructions": parser.get_format_instructions()
                })

                response = model.invoke(final_prompt)

                movie_data = parser.parse(response.content)

            st.success("Movie information extracted successfully!")

            st.divider()

            # Display extracted information
            st.header("🎥 Movie Details")

            st.subheader(movie_data.title)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Release Year",
                    movie_data.release_year
                    if movie_data.release_year is not None
                    else "Unknown"
                )

            with col2:
                st.metric(
                    "Rating",
                    movie_data.rating
                    if movie_data.rating is not None
                    else "Unknown"
                )

            with col3:
                st.write("**Director**")
                st.write(movie_data.director or "Unknown")

            st.divider()

            st.subheader("🎭 Genre")
            st.write(", ".join(movie_data.genre) or "Unknown")

            st.subheader("🌟 Cast")
            st.write(", ".join(movie_data.cast) or "Unknown")

            st.subheader("📖 Summary")
            st.write(movie_data.summary)

            # Display raw structured output
            with st.expander("View Structured JSON"):
                st.json(movie_data.model_dump())

            # Download JSON
            st.download_button(
                label="⬇️ Download Movie Information (JSON)",
                data=movie_data.model_dump_json(indent=4),
                file_name="movie_information.json",
                mime="application/json"
            )

        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
