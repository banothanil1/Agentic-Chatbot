from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition

from typing import TypedDict, Annotated, Literal
from pydantic import BaseModel, Field
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage

from dotenv import load_dotenv

import math
import requests
import operator
import os

from rich import print

# Load environment variables
load_dotenv()

# Retrieve Tavily API key
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")
os.environ["WEATHER_API_KEY"] = os.getenv("WEATHER_API_KEY")

model = ChatOllama(
        model="qwen3.5:0.8b",
        base_url="http://localhost:11434",
        temperature=0,
        num_ctx=8192,
        num_predict=300,
        reasoning=False,                   # same as "think": false
    )

#tools
search_tool = TavilySearch(
    max_results = 5,
    topic = "general",
    search_depth = "advanced"
)

#get stock price tool
@tool
def get_stock_price(symbol:str)->dict:
    """fetch latest stock price for a given symbol (e.g. 'AAPL'.'TSLA')
    using alpha vantage with api key in the url.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=WXKVSIJCWZC4NPVR"
    
    response = requests.get(url, timeout=15)

    response.raise_for_status()

    return response.json()

#get whether tool
@tool
def get_weather(city: str) -> dict:
    """
    Get the current weather information for a given city.
    Input should be a city name, for example Hyderabad or Mumbai.
    """

    api_key = os.getenv("WEATHER_API_KEY")

    if not api_key:
        return {"error": "Weather API key is missing"}

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": city,
        "appid": api_key,
        "units": "metric"
    }

    try:
        response = requests.get(url, params=params, timeout=10)

        if response.status_code != 200:
            return {
                "error": response.json(),
                "status_code": response.status_code
            }

        data = response.json()

        return {
            "city": data["name"],
            "temperature": data["main"]["temp"],
            "feels_like": data["main"]["feels_like"],
            "humidity": data["main"]["humidity"],
            "weather": data["weather"][0]["description"],
            "wind_speed": data["wind"]["speed"]
        }

    except requests.exceptions.RequestException as e:
        return {"error": str(e)}

#calculator tool
@tool
def calculator(expression: str) -> str:
    """
    Perform mathematical calculations.
    Supports addition, subtraction, multiplication, division,
    power, square root and other basic mathematical operations.

    Example: 25 * 4 + 100
    """

    try:
        allowed_names = {
            "sqrt": math.sqrt,
            "pow": math.pow,
            "ceil": math.ceil,
            "floor": math.floor,
            "abs": abs,
            "round": round,
            "pi": math.pi,
            "e": math.e
        }

        result = eval(
            expression,
            {"__builtins__": {}},
            allowed_names
        )

        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"

#bind the tools
tools = [get_weather,calculator,search_tool,get_stock_price]
#binding the tools with llm model
model_with_tools = model.bind_tools(tools)


#creating the state
class ChatState(TypedDict):
    messages:str
    messages: Annotated[list[BaseMessage],add_messages]

#creating the chat node
def chat(state:ChatState):
    input = state['messages']
    result = model_with_tools.invoke(input)
    return {
        "messages" : [result] 
    }

tool_node = ToolNode(tools=tools)

#creating the database server connection
connection = sqlite3.connect(database='chatbot_conversation.db', check_same_thread=False)
checkpointer =  SqliteSaver(connection)

#creating the graph
graph = StateGraph(ChatState)

#creating the node
graph.add_node('chat', chat)
graph.add_node('tools',tool_node)

#adding the edges
graph.add_edge(START,'chat')
graph.add_conditional_edges('chat',tools_condition)
graph.add_edge('tools','chat')
# graph.add_edge('chat',END)

#now compile the graph
workflow = graph.compile(checkpointer=checkpointer)

def get_all_threads()->list:
    thread_ids = set()
    for ckp in checkpointer.list(None):
        thread_ids.add(ckp.config['configurable']['thread_id'])

    return list(thread_ids)
