from chatbot_workflow_backend_database import workflow as chatbot , get_all_threads
from langchain_core.messages import HumanMessage, AIMessage
import streamlit as st
import uuid
from dotenv import load_dotenv
import os
load_dotenv()
print(os.getenv("LANGSMITH_API_KEY", "")[:8], os.getenv("LANGSMITH_ENDPOINT"))


# ========================= Thread Management =========================

# Generate a unique thread ID for each new conversation
def generate_thread_id():
    return str(uuid.uuid4())


# Add a new thread ID to the conversation list
def add_thread(thread_id):

    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


# Create a completely new chat conversation
def reset_chat():

    st.session_state["thread_id"] = generate_thread_id()

    st.session_state["message_history"] = []

    add_thread(st.session_state["thread_id"])


# Load a previous conversation from LangGraph checkpointer
def load_conversation(thread_id):

    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return state.values.get("messages", [])


# Generate conversation title from the first user message
def get_thread_title(thread_id):

    messages = load_conversation(thread_id)

    for message in messages:

        if isinstance(message, HumanMessage):
             
            title = message.content

            if len(title) > 30:
                title = title[:30] + "..."

            return title

    return "New Conversation"


# Convert LangChain messages into Streamlit format
def format_messages(messages):

    temp_messages = []

    for message in messages:

        if isinstance(message, HumanMessage):
            role = "user"

        elif isinstance(message, AIMessage):
            role = "assistant"

        else:
            continue

        temp_messages.append({
            "role": role,
            "content": message.content
        })

    return temp_messages


# ========================= Application UI =========================

st.title("Agentic Chatbot with LangGraph")


# Initialize message history
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# Initialize current thread ID
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()


# Initialize conversation thread list
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()


# Add current thread to conversation list
add_thread(st.session_state["thread_id"])


# ========================= Sidebar =========================

st.sidebar.title("My Conversations")


# New Chat button
if st.sidebar.button("New Chat", use_container_width=True):

    reset_chat()

    st.rerun()


# Display all conversations in reverse order
for thread_id in st.session_state["chat_threads"][::-1]:

    # Get conversation title
    title = get_thread_title(thread_id)

    # Display title instead of UUID
    if st.sidebar.button(
        title,
        key=thread_id,
        use_container_width=True
    ):

        # Set selected thread as current thread
        st.session_state["thread_id"] = thread_id

        # Load selected conversation
        messages = load_conversation(thread_id)

        # Update message history
        st.session_state["message_history"] = format_messages(messages)

        st.rerun()


# ========================= Main Chat Interface =========================

# Display previous messages
for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.text(message["content"])


# Chat input
user_input = st.chat_input("Type here")


# ========================= Chatbot Execution =========================

if user_input:

    # Save user message in session state
    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })


    # Display user message
    with st.chat_message("user"):

        st.text(user_input)


    # LangGraph configuration
    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        }
    }


    # Generate assistant response
    with st.chat_message("assistant"):

        ai_message = st.write_stream(

            # Stream AI response token by token
            message_chunk.content

            for message_chunk, metadata in chatbot.stream(
                {
                    "messages": [
                        HumanMessage(content=user_input)
                    ]
                },

                config=CONFIG,

                stream_mode="messages"
            )

            # Display only AI messages
            if isinstance(message_chunk, AIMessage)

            # Ignore empty content chunks
            if isinstance(message_chunk.content, str)
            and message_chunk.content
        )


    # Save assistant response in session state
    st.session_state["message_history"].append({
        "role": "assistant",
        "content": ai_message
    })