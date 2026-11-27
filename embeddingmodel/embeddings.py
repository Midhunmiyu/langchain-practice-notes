from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings

load_dotenv()

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434",
    dimensions=64 #---Notes: The dimensions parameter specifies the size of the embedding vector. In this case, it is set to 64, meaning that each input text will be represented as a 64-dimensional vector.
    )
#------method:1-------
#---Notes: The embed_query method is used to generate embeddings for a single query or text input. It takes a string as input and returns a vector representation of that input.
# vector = embeddings.embed_query("What is the capital of France?")

#------method:2-------
#---Notes: The embed_documents method is used to generate embeddings for a list of documents or text inputs. It takes a list of strings as input and returns a list of vector representations corresponding to each document.
vector = embeddings.embed_documents(["What is the capital of France?", "What is the largest ocean on Earth?"])


print(vector)