from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile")

# Test LLM
res = llm.invoke("what can you do")
print(res.content)

# Test search tool
search_tool = DuckDuckGoSearchRun()
results = search_tool.invoke("top news in nepal")
print(results)

# Create agent
agent = create_react_agent(
    model=llm,
    tools=[search_tool],
)

response = agent.invoke({
    "messages": [{"role": "user", "content": "3 ways to travel from kathmandu to dharan"}]
})

print(response["messages"][-1].content)