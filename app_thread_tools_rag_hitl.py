from chatbot_workflow_tool_rag_hitl_backend import (
    workflow as chatbot,
    get_all_threads,
    ingest_rag_document
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.types import Command

import streamlit as st
import uuid
import tempfile
import os


# ============================================================
# Thread Management
# ============================================================

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id):

    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():

    st.session_state["thread_id"] = generate_thread_id()

    st.session_state["message_history"] = []

    add_thread(st.session_state["thread_id"])


# ============================================================
# Load Previous Conversation
# ============================================================

def load_conversation(thread_id):

    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return state.values.get("messages", [])


# ============================================================
# Generate Conversation Title
# ============================================================

def get_thread_title(thread_id):

    messages = load_conversation(thread_id)

    for message in messages:

        if isinstance(message, HumanMessage):

            title = message.content

            if not isinstance(title, str):
                title = str(title)

            title = title.strip().replace("\n", " ")

            if len(title) > 35:
                title = title[:35] + "..."

            return title

    return "New Conversation"


# ============================================================
# HITL - Check Pending Interruptions
# ============================================================

def get_pending_interrupt():

    config = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        }
    }

    state = chatbot.get_state(config)

    for task in state.tasks:

        if task.interrupts:

            return task.interrupts[0].value

    return None


# ============================================================
# Stream AI Responses
# ============================================================

def stream_ai_response(input_data, config):

    status_holder = {"box": None}

    def ai_only_stream():

        for message_chunk, metadata in chatbot.stream(
            input_data,
            config=config,
            stream_mode="messages"
        ):

            # Tool execution status
            if isinstance(message_chunk, ToolMessage):

                tool_name = getattr(
                    message_chunk,
                    "name",
                    "tool"
                )

                if status_holder["box"] is None:

                    status_holder["box"] = st.status(
                        f"🔧 Using {tool_name}...",
                        expanded=True
                    )

                else:

                    status_holder["box"].update(
                        label=f"🔧 Using {tool_name}...",
                        state="running",
                        expanded=True
                    )

            # Stream AI response
            if isinstance(message_chunk, AIMessage):

                if message_chunk.content:

                    yield message_chunk.content

    with st.chat_message("assistant"):

        ai_message = st.write_stream(
            ai_only_stream()
        )

        if status_holder["box"] is not None:

            status_holder["box"].update(
                label="✅ Tool finished",
                state="complete",
                expanded=False
            )

    return ai_message


# ============================================================
# HITL - Resume LangGraph Workflow
# ============================================================

def resume_workflow(human_decision):

    config = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        },
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_trace"
    }

    with st.spinner(
        f"Resuming workflow: {human_decision}"
    ):

        try:

            with st.chat_message("assistant"):

                status_holder = {"box": None}

                def resume_stream():

                    for message_chunk, metadata in chatbot.stream(
                        Command(
                            resume=human_decision
                        ),
                        config=config,
                        stream_mode="messages"
                    ):

                        # Tool execution status
                        if isinstance(message_chunk, ToolMessage):

                            tool_name = getattr(
                                message_chunk,
                                "name",
                                "tool"
                            )

                            if status_holder["box"] is None:

                                status_holder["box"] = st.status(
                                    f"🔧 Executing {tool_name}...",
                                    expanded=True
                                )

                            else:

                                status_holder["box"].update(
                                    label=f"🔧 Executing {tool_name}...",
                                    state="running"
                                )

                        # Stream AI response
                        if isinstance(message_chunk, AIMessage):

                            if message_chunk.content:

                                yield message_chunk.content

                ai_message = st.write_stream(
                    resume_stream()
                )

                if status_holder["box"] is not None:

                    status_holder["box"].update(
                        label="✅ Workflow completed",
                        state="complete",
                        expanded=False
                    )

            # Save assistant response
            if ai_message:

                st.session_state["message_history"].append({
                    "role": "assistant",
                    "content": ai_message
                })

            st.rerun()

        except Exception as error:

            st.error(
                f"Error while resuming workflow: {error}"
            )


# ============================================================
# HITL - Approval Interface
# ============================================================

def display_hitl_approval():

    pending_interrupt = get_pending_interrupt()

    if pending_interrupt is None:
        return

    st.warning("⏸️ Human Approval Required")

    # Display interruption message
    st.info(pending_interrupt)

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "✅ Approve",
            key="hitl_approve",
            use_container_width=True
        ):

            resume_workflow("approved")

    with col2:

        if st.button(
            "❌ Reject",
            key="hitl_reject",
            use_container_width=True
        ):

            resume_workflow("rejected")


# ============================================================
# Streamlit Page Configuration
# ============================================================

st.set_page_config(
    page_title="Agentic Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Agentic Chatbot with LangGraph")


# ============================================================
# Initialize Session State
# ============================================================

if "message_history" not in st.session_state:

    st.session_state["message_history"] = []


if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = generate_thread_id()


if "chat_threads" not in st.session_state:

    st.session_state["chat_threads"] = get_all_threads()


add_thread(
    st.session_state["thread_id"]
)


# ============================================================
# Sidebar - Conversation History
# ============================================================

st.sidebar.title("Conversation History")


# New Chat Button
if st.sidebar.button(
    "➕ New Chat",
    use_container_width=True
):

    reset_chat()

    st.rerun()


# Display conversation titles instead of thread IDs
for thread_id in st.session_state["chat_threads"][::-1]:

    conversation_title = get_thread_title(thread_id)

    is_selected = (
        thread_id == st.session_state["thread_id"]
    )

    button_label = (
        f"📌 {conversation_title}"
        if is_selected
        else f"💬 {conversation_title}"
    )

    if st.sidebar.button(
        button_label,
        key=f"conversation_{thread_id}",
        use_container_width=True,
        help=f"Thread ID: {thread_id}"
    ):

        # Select conversation
        st.session_state["thread_id"] = thread_id

        # Load saved messages
        messages = load_conversation(thread_id)

        temp_messages = []

        for message in messages:

            if isinstance(message, HumanMessage):

                role = "user"

            elif isinstance(message, AIMessage):

                role = "assistant"

            else:

                continue

            if message.content:

                temp_messages.append({
                    "role": role,
                    "content": message.content
                })

        st.session_state["message_history"] = temp_messages

        st.rerun()


# ============================================================
# Main Chat Interface
# ============================================================

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.text(message["content"])


# ============================================================
# HITL Approval Interface
# ============================================================

display_hitl_approval()


# ============================================================
# Chat Input with PDF Upload
# ============================================================

# Disable chat input when HITL approval is pending
is_interrupted = (
    get_pending_interrupt() is not None
)

submission = st.chat_input(
    "Type here",
    accept_file=True,
    file_type=["pdf"],
    disabled=is_interrupted
)


user_input = None


# ============================================================
# Process PDF Upload
# ============================================================

if submission:

    user_input = submission.text

    uploaded_files = submission.files

    if uploaded_files:

        uploaded_pdf = uploaded_files[0]

        temporary_file_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temporary_file:

                temporary_file.write(
                    uploaded_pdf.getvalue()
                )

                temporary_file_path = temporary_file.name

            with st.spinner(
                f"Processing {uploaded_pdf.name}..."
            ):

                ingest_rag_document(
                    temporary_file_path
                )

            st.toast(
                f"{uploaded_pdf.name} processed successfully.",
                icon="✅"
            )

        except Exception as error:

            st.error(
                f"PDF processing failed: {error}"
            )

        finally:

            if (
                temporary_file_path
                and os.path.exists(temporary_file_path)
            ):

                os.remove(temporary_file_path)


# ============================================================
# Execute User Query
# ============================================================

if user_input:

    # Save user message
    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):

        st.text(user_input)


    # LangGraph configuration
    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        },
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_trace"
    }


    # Execute workflow
    ai_message = stream_ai_response(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        CONFIG
    )


    # Save assistant response
    if ai_message:

        st.session_state["message_history"].append({
            "role": "assistant",
            "content": ai_message
        })


    # Check for pending HITL interruption
    if get_pending_interrupt() is not None:

        st.rerun()