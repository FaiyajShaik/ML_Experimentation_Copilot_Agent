import hashlib
from io import BytesIO

import pandas as pd
import streamlit as st
from langchain_core.messages import HumanMessage

from backend.app.agents.llm_config import get_gemini_model
from backend.app.agents.ml_agent import build_ml_agent


st.set_page_config(
    page_title="ML Experimentation Copilot",
    page_icon="🤖",
    layout="wide",
)

MAX_FILE_SIZE = 25 * 1024 * 1024
MAX_CHAT_REQUESTS = 10

if "uploader_version" not in st.session_state:
    st.session_state["uploader_version"] = 0


def reset_session():
    """Clear dataset-specific agent and conversation state."""

    st.session_state["agent"] = None
    st.session_state["messages"] = []
    st.session_state["agent_messages"] = []
    st.session_state["request_count"] = 0


def start_new_dataset():
    """Reset the current dataset and start a fresh experiment."""

    reset_session()

    st.session_state["dataset"] = None
    st.session_state["dataset_hash"] = None
    st.session_state["uploader_version"] += 1


def load_dataset(uploaded_file):
    """Read an uploaded dataset without saving it to disk."""

    if uploaded_file.size > MAX_FILE_SIZE:
        raise ValueError("Dataset must be smaller than 25 MB.")

    file_content = BytesIO(uploaded_file.getvalue())

    if uploaded_file.name.lower().endswith(".csv"):
        df = pd.read_csv(file_content)

    elif uploaded_file.name.lower().endswith(".parquet"):
        df = pd.read_parquet(file_content)

    else:
        raise ValueError("Only CSV and Parquet files are supported.")

    if df.empty:
        raise ValueError("The dataset is empty.")

    if df.shape[1] < 2:
        raise ValueError("The dataset must contain at least two columns.")

    return df


def extract_response_text(content):
    """Extract readable text from LangChain response content."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = [
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]

        if text_parts:
            return "\\n".join(text_parts)

    return str(content)


def get_agent(df):
    """Initialize the agent using the cloud secret."""

    if st.session_state["agent"] is None:
        api_key = st.secrets["GOOGLE_API_KEY"]

        model = get_gemini_model(api_key=api_key)

        st.session_state["agent"] = build_ml_agent(
            model=model,
            df=df,
        )

    return st.session_state["agent"]


if "messages" not in st.session_state:
    reset_session()

if "dataset_hash" not in st.session_state:
    st.session_state["dataset_hash"] = None

if "dataset" not in st.session_state:
    st.session_state["dataset"] = None


st.title("🤖 ML Experimentation Copilot")

st.markdown(
    "An AI-powered machine learning experimentation agent "
    "built with LangChain, Gemini and Scikit-learn."
)

st.info(
    "Currently supported: Classification experiments. "
    "Regression support will be added later."
)

st.warning(
    "This is a public demonstration. "
    "Do not upload confidential or sensitive datasets."
)


with st.sidebar:
    st.header("Dataset Upload")

    st.button(
        "New Dataset",
        on_click=start_new_dataset,
        use_container_width=True,
    )

    uploaded_file = st.file_uploader(
        "Upload a CSV or Parquet file",
        type=["csv", "parquet"],
        key=f"dataset_uploader_{st.session_state['uploader_version']}",
    )

    st.caption("Maximum dataset size: 25 MB")

    st.divider()

    st.subheader("Supported Models")

    st.markdown(
        """
        - Logistic Regression
        - Decision Tree
        - Random Forest
        - XGBoost
        - LightGBM
        """
    )

    st.divider()

    if st.button("Clear Conversation"):
        st.session_state["messages"] = []
        st.session_state["agent_messages"] = []
        st.session_state["request_count"] = 0
        st.rerun()


if uploaded_file is None:
    st.session_state["dataset"] = None
    st.session_state["dataset_hash"] = None
    reset_session()

    st.info("Upload a dataset from the sidebar to begin.")
    st.stop()


file_hash = hashlib.sha256(
    uploaded_file.getvalue()
).hexdigest()

if file_hash != st.session_state["dataset_hash"]:
    try:
        df = load_dataset(uploaded_file)

        reset_session()

        st.session_state["dataset"] = df
        st.session_state["dataset_hash"] = file_hash

    except Exception:
        st.error(
            "Unable to read this dataset. "
            "Check the file format and size."
        )
        st.stop()


df = st.session_state["dataset"]

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Rows", f"{df.shape[0]:,}")
col2.metric("Columns", f"{df.shape[1]:,}")
col3.metric("Missing Values", f"{df.isna().sum().sum():,}")

with st.expander("Dataset Preview", expanded=True):
    st.dataframe(
        df.head(20),
        use_container_width=True,
    )

with st.expander("Column Information"):
    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isna().sum().values,
    })

    st.dataframe(
        column_info,
        use_container_width=True,
    )

st.divider()

st.subheader("Agent Chat")

st.caption(
    "Ask the agent to run a classification experiment. "
    "Specify the target column and any identifier columns."
)

with st.expander("Example prompts"):
    st.markdown(
        """
        - Run a classification experiment using churn as the target.
        - Exclude customer_id and compare all five models.
        - Which model achieved the highest F1-score?
        - Explain the difference between accuracy and recall.
        """
    )

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

remaining = MAX_CHAT_REQUESTS - st.session_state["request_count"]

st.caption(f"Requests remaining in this session: {remaining}")

prompt = st.chat_input(
    "Ask the ML Experimentation Copilot...",
    disabled=remaining <= 0,
)

if prompt:
    st.session_state["messages"].append({
        "role": "user",
        "content": prompt,
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Agent is processing your request..."):
                agent = get_agent(df)

                columns = ", ".join(str(c) for c in df.columns)

                agent_input = HumanMessage(
                    content=(
                        f"Available dataset columns: {columns}\n\n"
                        f"User request: {prompt}"
                    )
                )

                st.session_state["request_count"] += 1

                print("[AGENT DEBUG] Invocation started", flush=True)

                result = agent.invoke(
                    {
                        "messages": (
                            st.session_state["agent_messages"]
                            + [agent_input]
                        )
                    },
                    config={"recursion_limit": 20},
                )

                print("[AGENT DEBUG] Invocation completed", flush=True)
                print(
                    f"[AGENT DEBUG] Result keys: {list(result.keys())}",
                    flush=True,
                )

                updated_messages = result["messages"]

                print(
                    f"[AGENT DEBUG] Message count: {len(updated_messages)}",
                    flush=True,
                )

                for index, message in enumerate(updated_messages[-5:]):
                    print(
                        f"[AGENT DEBUG] Message {index}: "
                        f"type={type(message).__name__}, "
                        f"content_type={type(message.content).__name__}, "
                        f"tool_calls={getattr(message, 'tool_calls', None)}",
                        flush=True,
                    )

                response = extract_response_text(
                    updated_messages[-1].content
                ).strip()

                # Fallback: preserve actual tool output if the final
                # AI message is empty after tool execution.
                if not response or response == "[]":
                    for message in reversed(updated_messages):
                        if getattr(message, "type", "") != "tool":
                            continue

                        tool_response = extract_response_text(
                            message.content
                        ).strip()

                        if tool_response and tool_response != "[]":
                            response = (
                                "### Actual tool execution result\\n\\n"
                                + "```json\\n"
                                + tool_response
                                + "\\n```"
                            )
                            print(
                                "[AGENT DEBUG] Using tool-result fallback",
                                flush=True,
                            )
                            break

                print(
                    f"[AGENT DEBUG] Extracted response length: {len(response)}",
                    flush=True,
                )


                st.session_state["agent_messages"] = updated_messages

            st.markdown(response)

            st.session_state["messages"].append({
                "role": "assistant",
                "content": response,
            })

        except Exception as exc:
            st.error(
                f"Request failed: {type(exc).__name__}: {str(exc)[:1000]}"
            )
            print(f"Agent execution error: {type(exc).__name__}: {exc}")

if remaining <= 0:
    st.warning("Session request limit reached.")
