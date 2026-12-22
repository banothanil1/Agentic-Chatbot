from langgraph.graph import StateGraph,START,END,add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from typing import TypedDict, Annotated,Literal
from pydantic import BaseModel,Field
from langchain_ollama import ChatOllama, OllamaEmbeddings
from dotenv import load_dotenv
from rich import print
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
import operator
import sqlite3
load_dotenv()

model = ChatOllama(
        model="qwen3.5:0.8b",
        base_url="http://localhost:11434",
        temperature=0,
        num_ctx=8192,
        num_predict=300,
        reasoning=False,                   # same as "think": false
    )

#creating the state
class ChatState(TypedDict):
    messages:str
    messages: Annotated[list[BaseMessage],add_messages]

#creating the chat node
def chat(state:ChatState):
    input = state['messages']
    result = model.invoke(input)
    return {
        "messages" : [result] 
    }

#creating the database server connection
connection = sqlite3.connect(database='chatbot_conversation.db', check_same_thread=False)
checkpointer =  SqliteSaver(connection)

#creating the graph
graph = StateGraph(ChatState)

#creating the node
graph.add_node('chat', chat)

#adding the edges
graph.add_edge(START,'chat')
graph.add_edge('chat',END)

#now compile the graph
workflow = graph.compile(checkpointer)

def get_all_threads()->list:
    thread_ids = set()
    for ckp in checkpointer.list(None):
        thread_ids.add(ckp.config['configurable']['thread_id'])

    return list(thread_ids)
