import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()


llm = ChatOpenAI(
    model="gpt-4o-mini",  # pick any model that GitHub Models exposes to you
    api_key=os.environ["GITHUB_TOKEN"],
    base_url="https://models.inference.ai.azure.com",
    temperature=0.2,
)

resp = llm.invoke("Explain tokenization in one paragraph.")
print(resp.content)
