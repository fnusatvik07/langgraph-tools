
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
load_dotenv()

tool=TavilySearch(max_results=3)

tools=[tool]

# print(tool.invoke("What are the top trending movies in 2025"))

