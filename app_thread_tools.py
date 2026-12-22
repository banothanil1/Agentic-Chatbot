from chatbot_workflow_tool_backend import workflow as chatbot, get_all_threads

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    AIMessageChunk,
    ToolMessage
)

import streamlit as st
import uuid


# ========================= Thread Management =========================

# Generate a unique thread ID
def generate_thread_id():
    return str(uuid.uuid4())


# Add a new thread ID
def add_thread(thread_id):

    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


# Create a new conversation
def reset_chat():

    st.session_state["thread_id"] = generate_thread_id()

    st.session_state["message_history"] = []

    add_thread(st.session_state["thread_id"])


# Load conversation from LangGraph checkpointer
def load_conversation(thread_id):

    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    if not state.values:
        return []

    return state.values.get("messages", [])


# Generate conversation title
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

        content = message.content

        # Handle non-string message content
        if not isinstance(content, str):
            content = str(content)

        temp_messages.append({
            "role": role,
            "content": content
        })

    return temp_messages


# ========================= Initialize Application =========================

st.set_page_config(
    page_title="Agentic Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Agentic Chatbot with LangGraph")

st.caption(
    "An AI chatbot powered by LangGraph, Ollama and custom tools."
)


# Initialize message history
if "message_history" not in st.session_state:

    st.session_state["message_history"] = []


# Initialize current thread ID
if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = generate_thread_id()


# Initialize conversation threads
if "chat_threads" not in st.session_state:

    st.session_state["chat_threads"] = get_all_threads()


# Add current thread
add_thread(st.session_state["thread_id"])


# ========================= Sidebar =========================

st.sidebar.title("💬 My Conversations")


# New Chat button
if st.sidebar.button(
    "➕ New Chat",
    use_container_width=True
):

    reset_chat()

    st.rerun()


st.sidebar.divider()

st.sidebar.subheader("Conversation History")


# Display previous conversations
for thread_id in st.session_state["chat_threads"][::-1]:

    title = get_thread_title(thread_id)

    if st.sidebar.button(
        title,
        key=thread_id,
        use_container_width=True
    ):

        st.session_state["thread_id"] = thread_id

        messages = load_conversation(thread_id)

        st.session_state["message_history"] = format_messages(
            messages
        )

        st.rerun()


# ========================= Main Chat Interface =========================

# Display previous messages
for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Chat input
user_input = st.chat_input("Ask me anything...")


# ========================= Chatbot Execution =========================

if user_input:

    # Save user message in session state
    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })


    # Display user message
    with st.chat_message("user"):

        st.markdown(user_input)


    # LangGraph configuration
    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        }
    }


    # Generate assistant response
    with st.chat_message("assistant"):

        # Status component
        status = st.status(
            "🧠 AI is thinking...",
            expanded=True
        )


        # Track tool calls
        called_tools = set()

        # Track whether tools were executed
        tool_executed = False


        # Streaming generator
        def generate_response():

            for message_chunk, metadata in chatbot.stream(

                {
                    "messages": [
                        HumanMessage(content=user_input)
                    ]
                },

                config=CONFIG,

                stream_mode="messages"

            ):

                # Identify LangGraph node
                node = metadata.get("langgraph_node", "")


                # ================= CHAT NODE =================

                if node == "chat":

                    # Detect tool calls
                    tool_calls = getattr(
                        message_chunk,
                        "tool_call_chunks",
                        []
                    )

                    for tool_call in tool_calls:

                        tool_name = tool_call.get("name")

                        if tool_name and tool_name not in called_tools:

                            called_tools.add(tool_name)

                            status.update(
                                label=f"🔧 Calling Tool: {tool_name}",
                                state="running"
                            )

                            status.write(
                                f"🛠️ Selected Tool: **{tool_name}**"
                            )


                    # Handle normal AI response
                    if isinstance(
                        message_chunk,
                        (AIMessage, AIMessageChunk)
                    ):

                        content = message_chunk.content

                        if isinstance(content, str) and content:

                            status.update(
                                label="💬 Generating AI Response...",
                                state="running"
                            )

                            yield content


                # ================= TOOLS NODE =================

                elif node == "tools":

                    status.update(
                        label="⚙️ Executing Tool...",
                        state="running"
                    )

                    if isinstance(message_chunk, ToolMessage):

                        tool_executed = True

                        status.write(
                            f"✅ Tool **{message_chunk.name}** executed successfully."
                        )

                        with st.expander(
                            f"🔍 {message_chunk.name} Output"
                        ):

                            st.write(message_chunk.content)


            # ================= COMPLETION =================

            status.update(
                label="✅ Execution Completed",
                state="complete",
                expanded=False
            )


        # Stream AI response
        ai_message = st.write_stream(
            generate_response()
        )


    # Save assistant response
    st.session_state["message_history"].append({

        "role": "assistant",

        "content": ai_message

    })