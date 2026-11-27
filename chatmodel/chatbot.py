from dotenv import load_dotenv
from langchain_groq import ChatGroq


load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b",temperature=0.7, max_tokens=100)

messages = []

#----notes:: messages is a list of dictionaries that stores the conversation history. Each dictionary contains two keys: "role" (either "user" or "assistant") and "content" (the text of the message). This structure allows the model to maintain context and generate more relevant responses based on the entire conversation history.

print("----------Type 0 to exit----------")
while True:
    prompt = input("You : ")
    messages.append({"role": "user", "content": prompt})
    if prompt == "0":
        break

    response = model.invoke(messages)
    messages.append({"role": "assistant", "content": response.content})
    print("Bot : ", response.content)

print("----------Conversation Ended----------")
print("----------Conversation History----------")
print(messages)