
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Movie Information Extractor",
    page_icon="🎬",
    layout="centered"
)

# Application title
st.title("🎬 Movie Information Extractor")
st.write("Extract movie details from a paragraph using AI and LangChain.")

# Movie paragraph input
paragraph = st.text_area(
    "Enter a movie-related paragraph:",
    placeholder="Enter your movie paragraph here...",
    height=200
)

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a movie information extraction assistant.

Analyze the movie-related paragraph provided by the user
and extract the following information:

1. Movie Name
2. Release Year
3. Director
4. Genre
5. Main Actors
6. Language
7. Country
8. Description
9. IMDb Rating

Instructions:
- Extract information only from the given paragraph.
- Do not invent or assume missing information.
- If any information is missing, return "Not mentioned".
- Keep the description concise.
- Return the extracted information in the exact format below.
- Do not include additional explanations.

Output Format:

Movie Name:
Release Year:
Director:
Genre:
Main Actors:
Language:
Country:
Description:
IMDb Rating:
"""),

    ("human", """
Movie Paragraph:
{user_input}

Extract the movie information:
""")
])

# Extract button
if st.button("Extract Movie Information", type="primary"):

    if not paragraph.strip():
        st.warning("Please enter a movie paragraph first.")

    else:
        try:
            with st.spinner("Analyzing movie information..."):

                # Initialize Groq model
                model = ChatGroq(
                    model="openai/gpt-oss-120b",
                    temperature=0
                )

                # Create final prompt
                final_prompt = prompt.invoke({
                    "user_input": paragraph
                })

                # Invoke model
                response = model.invoke(final_prompt)

            # Display result
            st.success("Movie information extracted successfully!")

            st.subheader("Extracted Movie Information")

            st.text(response.content)

        except Exception as e:
            st.error(f"Something went wrong: {str(e)}")
