from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage,SystemMessage,HumanMessage


load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b",temperature=0.7, max_tokens=100)

print("------- Choose a mode of conversation -------")
print("1. Angry")
print("2. Funny")
print("3. Sad")

choice = input("Enter your choice (1-3): ")


if choice == "1":
    mode = "You are an angry assistant."
elif choice == "2":
    mode = "You are a funny assistant."
elif choice == "3":
    mode = "You are a sad assistant."
else:
    print("Invalid choice. Using formal mode.")
    mode = "You are a formal assistant."

messages = [
    SystemMessage(content=mode),
]


print("----------Type 0 to exit----------")
while True:
    prompt = input("You : ")
    messages.append(HumanMessage(content=prompt))
    if prompt == "0":
        break

    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print("Bot : ", response.content)

print("----------Conversation Ended----------")
print("----------Conversation History----------")
print(messages)