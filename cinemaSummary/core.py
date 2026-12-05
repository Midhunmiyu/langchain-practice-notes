from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

paragraph = input("Enter a movie-related paragraph: \n")

prompt = ChatPromptTemplate.from_messages([
    ("system","""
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
("human","""
Movie Paragraph:
{user_input}

Extract the movie information:
""")
])

#-----note: we are using ChatPromptTemplate to create a structured prompt for the model. The prompt consists of system and human messages, guiding the model to extract specific movie information from the provided paragraph.
final_prompt = prompt.invoke({"user_input":paragraph})

response = model.invoke(final_prompt)

print("\n \n"+response.content)