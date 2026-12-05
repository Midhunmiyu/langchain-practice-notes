from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import Optional,List
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

class MovieInfo(BaseModel):
    movie_name: str
    release_year: Optional[int]
    director: Optional[str]
    genre: List[str]
    main_actors: Optional[List[str]]
    rating: Optional[float]
    summary: Optional[str]

#----note: The MovieInfo class is a Pydantic model that defines the structure of the extracted movie information. It includes fields for movie name, release year, director, genre, main actors, rating, and summary. The Optional type indicates that some fields may not be present in the input paragraph.

model = ChatGroq(model="openai/gpt-oss-120b")

parser = PydanticOutputParser(pydantic_object=MovieInfo)
#-----note: We are using PydanticOutputParser to parse the model's output into a structured format defined by the MovieInfo class. This allows us to easily access and manipulate the extracted movie information.

paragraph = input("Enter a movie-related paragraph: \n")

prompt = ChatPromptTemplate.from_messages([
    ("system","""
Extract movie information from the provided paragraph
{system_instructions}

"""),
("human","""
{user_input}
""")
])

#-----note: we are using ChatPromptTemplate to create a structured prompt for the model. The prompt consists of system and human messages, guiding the model to extract specific movie information from the provided paragraph.

final_prompt = prompt.invoke({"user_input":paragraph,"system_instructions":parser.get_format_instructions()})
#-----note: parser.get_format_instructions() provides the model with instructions on how to format its output according to the MovieInfo structure.

response = model.invoke(final_prompt)

movie_data = parser.parse(response.content)

print(movie_data.model_dump_json(indent=4))