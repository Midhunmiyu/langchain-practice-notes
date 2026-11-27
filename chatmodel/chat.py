from dotenv import load_dotenv
# ----method:1-------
# from langchain.chat_models import init_chat_model

# ----method:2-------
from langchain_groq import ChatGroq



load_dotenv()

# model = init_chat_model("groq:openai/gpt-oss-120b")
model = ChatGroq(model="openai/gpt-oss-120b",temperature=0.7, max_tokens=100)

#---notes :: temperature (0 - 1) controls the randomness of the model's output, with higher values leading to more diverse responses. max_tokens limits the length of the generated response.


response = model.invoke("What is the capital of France?")

print(response.content)