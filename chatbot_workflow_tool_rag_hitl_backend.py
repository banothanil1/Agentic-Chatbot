from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt, Command

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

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

embeddings = OllamaEmbeddings(
            model="nomic-embed-text",          # run `ollama pull nomic-embed-text` once
            base_url="http://localhost:11434",
        )

#tools
search_tool = TavilySearch(
    max_results = 5,
    topic = "general",
    search_depth = "advanced"
)

def ingest_rag_document(file_path):
    DB_PATH = "faiss_db"
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(DB_PATH)
    
def get_retriever():
    DB_PATH = "faiss_db"
    vector_store = FAISS.load_local(
            folder_path=DB_PATH,
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )
    
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    return retriever

#purchase stock
@tool
def purchase_stock(symbol: str, quantity: int, price: float):
    """
    Purchase stocks after getting human approval.

    Args:
        symbol:symbol of the stock.
        quantity: Number of shares to purchase.
        price: Price per share.
    """

    total_amount = quantity * price

    # Prepare purchase details for human approval
    purchase_details = {
        "symbol": symbol,
        "quantity": quantity,
        "price_per_share": price,
        "total_amount": total_amount
    }

    # Pause execution and request human approval
    human_review = interrupt({
        "message": "Approval required for stock purchase!",
        "purchase_details": purchase_details
    })

    # Check human decision
    if human_review.lower() == "approved":

        # Dummy purchase execution
        return {
            "status": "SUCCESS",
            "message": f"Successfully purchased {quantity} shares of {symbol}.",
            "total_amount": total_amount
        }

    else:
        return {
            "status": "CANCELLED",
            "message": f"Purchase of {symbol} was rejected by human."
        }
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
def get_current_weather(city: str) -> dict:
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


# rag tool
@tool
def rag_tool(query: str) -> str:
    """
    Retrieve relevant information from the PDF document.

    Use this tool when the user asks factual or conceptual questions
    that may be answered using the stored PDF documents.

    Args:
        query: The question or search query used to retrieve PDF content.
    """
    retriever = get_retriever()
    documents = retriever.invoke(query)

    if not documents:
        return "No relevant information was found in the PDF."

    formatted_documents = []

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page", "Unknown page")

        formatted_documents.append(
            f"Document {index}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {document.page_content}"
        )

    return "\n\n".join(formatted_documents)

#bind the tools
tools = [get_current_weather,calculator,search_tool,get_stock_price, rag_tool, purchase_stock]
#binding the tools with llm model
model_with_tools = model.bind_tools(tools)


#creating the state
class ChatState(TypedDict):
    messages:str
    messages: Annotated[list[BaseMessage],add_messages]

#creating the chat node
# Nodes 1
def chat(state: ChatState):
    """LLM node that can answer directly or call an appropriate tool."""

    system_message = SystemMessage(
        content=(
            "You are a helpful Agentic Chatbot with access to several tools.\n\n"

            "Tool usage instructions:\n"
            "- Use `rag_tool` for questions about the uploaded PDF or document. "
            "Always retrieve relevant document content before answering PDF-related questions.\n"
            "- Use `search_tool` for current events, recent information, or information "
            "that requires an internet search.\n"
            "- Use `calculator` for mathematical calculations. Do not calculate complex "
            "expressions manually when the calculator is available.\n"
            "- Use `get_stock_price` when the user asks for the current price of a stock.\n"
            "- Use `get_current_weather` when the user asks about current weather for a location.\n\n"

            "Answer general questions directly when no tool is required. "
            "Do not invent information from the uploaded document. "
            "If the user asks about a PDF but no document is available, ask them to upload a PDF. "
            "After receiving a tool result, provide a clear and helpful final answer."
        )
    )

    messages = [
        system_message,
        *state["messages"]
    ]

    response = model_with_tools.invoke(messages)

    return {"messages": [response]}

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
