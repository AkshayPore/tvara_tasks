from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI

model=ChatGoogleGenerativeAI(
    model='gemini-2.5-flash'
)

query=input("Ask Gemini: ")

result=model.invoke(query).content

print(result)