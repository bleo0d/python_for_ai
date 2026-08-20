from datetime import datetime

from langchain_core.tools import Tool

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.tools.tavily_search import TavilySearchResults

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from langgraph.checkpoint.memory import MemorySaver

from langgraph.prebuilt import create_react_agent

from dotenv import load_dotenv

import os

load_dotenv()

os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash")

memory = MemorySaver()

search = TavilySearchResults(max_results=2)

def get_current_date(*args, **kwargs):
    return datetime.now().isoformat()


date_tool = Tool(
    name='get_current_time',
    func=get_current_date,
    description="Returns the current date and time. Use this tool when you need to know today's date or the current time."
)

tools = [date_tool, search]

agent_executor = create_react_agent(llm, tools, checkpointer=memory)

config = {"configurable": {"thread_id": "abc1234"}}

def print_messages(messages):
    if  isinstance(messages, HumanMessage):
        print(f"User: {messages.content}")
    elif isinstance(messages, AIMessage):
        if messages.content:
            print(f"AI: {messages.content}")
    elif isinstance(messages, ToolMessage):
        print(f"Tool: {messages.content}")

for step in agent_executor.stream(
        {"messages": [HumanMessage(content="Find me restaurants in Berlin that are open today. "
                                           "Give me 5 good options with their names, cuisines, addresses, "
                                           "ratings, and opening hours.")]},
        config,
        stream_mode="values",
):
    print_messages(step["messages"][-1])

for step in agent_executor.stream(
        {"messages": [HumanMessage(content="Which one would you recommend for dinner tonight? "
                                           "Compare the options you found and choose the best one based on ratings, "
                                           "reviews, cuisine, and location.")]},
        config,
        stream_mode="values",
):
    print_messages(step["messages"][-1])


