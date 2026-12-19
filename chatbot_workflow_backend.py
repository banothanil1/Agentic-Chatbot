from langgraph.graph import StateGraph,START,END,add_messages
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated,Literal
from pydantic import BaseModel,Field
from langchain_ollama import ChatOllama, OllamaEmbeddings
from dotenv import load_dotenv
from rich import print
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
import operator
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

checkpointer = MemorySaver()
#creating the graph
graph = StateGraph(ChatState)

#creating the node
graph.add_node('chat', chat)

#adding the edges
graph.add_edge(START,'chat')
graph.add_edge('chat',END)

#now compile the graph
workflow = graph.compile(checkpointer)
