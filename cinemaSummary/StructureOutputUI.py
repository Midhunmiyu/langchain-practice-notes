
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from pydantic import BaseModel, Field
from typing import Optional, List


# Load environment variables
load_dotenv()


# -------------------------------
# Pydantic Model
# -------------------------------

class MovieInfo(BaseModel):

    movie_name: str
    release_year: Optional[int] = None
    director: Optional[str] = None
    genre: List[str] = Field(default_factory=list)
    main_actors: Optional[List[str]] = None
    rating: Optional[float] = None
    summary: Optional[str] = None


# -------------------------------
# LangChain Configuration
# -------------------------------

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

parser = PydanticOutputParser(
    pydantic_object=MovieInfo
)


prompt = ChatPromptTemplate.from_messages([

    ("system", """
You are a movie information extraction assistant.

Extract movie information from the provided paragraph.

Follow these instructions:

1. Extract information only from the given paragraph.
2. Do not invent or assume missing information.
3. If information is missing, return null.
4. Extract all available main actors.
5. Extract all available movie genres.
6. Keep the summary concise.
7. Follow the required output format strictly.

{system_instructions}
"""),

    ("human", """
Movie Paragraph:

{user_input}
""")

])


# -------------------------------
# Streamlit Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Movie Information Extractor",
    page_icon="🎬",
    layout="centered"
)


# -------------------------------
# Application UI
# -------------------------------

st.title("🎬 Movie Information Extractor")

st.write(
    "Extract structured movie information from "
    "a paragraph using LangChain, Groq and Pydantic."
)


paragraph = st.text_area(
    "Enter a movie-related paragraph:",
    placeholder="Enter your movie paragraph here...",
    height=200
)


# -------------------------------
# Extract Movie Information
# -------------------------------

if st.button("Extract Movie Information", type="primary"):

    if not paragraph.strip():

        st.warning("Please enter a movie paragraph first.")

    else:

        try:

            with st.spinner("Extracting movie information..."):

                # Create prompt
                final_prompt = prompt.invoke({

                    "user_input": paragraph,

                    "system_instructions":
                    parser.get_format_instructions()

                })

                # Invoke LLM
                response = model.invoke(final_prompt)

                # Parse LLM response
                movie = parser.parse(response.content)


            # -------------------------------
            # Display Extracted Information
            # -------------------------------

            st.success("Movie information extracted successfully!")

            st.subheader("🎬 Extracted Movie Information")

            st.markdown(f"**Movie Name:** {movie.movie_name}")

            st.markdown(
                f"**Release Year:** "
                f"{movie.release_year if movie.release_year is not None else 'Not mentioned'}"
            )

            st.markdown(
                f"**Director:** "
                f"{movie.director or 'Not mentioned'}"
            )

            st.markdown(
                f"**Genre:** "
                f"{', '.join(movie.genre) if movie.genre else 'Not mentioned'}"
            )

            st.markdown(
                f"**Main Actors:** "
                f"{', '.join(movie.main_actors) if movie.main_actors else 'Not mentioned'}"
            )

            st.markdown(
                f"**IMDb Rating:** "
                f"{movie.rating if movie.rating is not None else 'Not mentioned'}"
            )

            st.markdown(
                f"**Description:** "
                f"{movie.summary or 'Not mentioned'}"
            )

            # Optional: Display raw structured data
            with st.expander("View structured output"):

                st.json(movie.model_dump())

        except Exception as e:

            st.error(f"Error extracting movie information: {str(e)}")
