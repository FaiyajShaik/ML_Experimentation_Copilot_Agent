import json

import numpy as np
import pandas as pd

from backend.app.agents.ml_agent import build_ml_agent
from backend.app.agents.llm_config import get_gemini_model


def create_sample_dataset():
    """Create a sample customer churn dataset."""

    rng = np.random.default_rng(42)
    rows = 200

    age = rng.integers(18, 70, rows)
    monthly_charges = rng.uniform(20, 120, rows)
    tenure = rng.integers(1, 72, rows)

    churn_probability = (
        0.3
        + (monthly_charges > 80) * 0.25
        - (tenure > 36) * 0.2
    )

    churn_probability = np.clip(
        churn_probability,
        0.05,
        0.9,
    )

    churn = rng.binomial(1, churn_probability)

    return pd.DataFrame({
        "customer_id": range(1, rows + 1),
        "age": age,
        "monthly_charges": monthly_charges,
        "tenure": tenure,
        "churn": churn,
    })


def format_content(content):
    """Convert message content into readable text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, dict) and "text" in block:
                text_parts.append(block["text"])
            else:
                text_parts.append(str(block))

        return "\n".join(text_parts)

    return json.dumps(content, indent=2, default=str)


def display_agent_trace(messages):
    """Display observable agent and tool execution events."""

    for index, message in enumerate(messages, start=1):
        message_type = getattr(message, "type", "unknown")

        if message_type == "ai":
            tool_calls = getattr(message, "tool_calls", [])

            for tool_call in tool_calls:
                print(f"\n[AGENT SELECTED TOOL]")
                print("Tool:", tool_call["name"])
                print("Arguments:")
                print(
                    json.dumps(
                        tool_call["args"],
                        indent=2,
                        default=str,
                    )
                )

        elif message_type == "tool":
            print("\n[TOOL EXECUTION RESULT]")
            print("Tool:", getattr(message, "name", "unknown"))
            print(format_content(message.content))


def get_final_response(messages):
    """Find the latest assistant message without tool calls."""

    for message in reversed(messages):
        if (
            getattr(message, "type", None) == "ai"
            and not getattr(message, "tool_calls", [])
        ):
            return format_content(message.content)

    return "No final assistant response was returned."


def main():
    print("=" * 60)
    print("ML EXPERIMENTATION COPILOT")
    print("=" * 60)

    print("\nCreating sample customer dataset...")

    df = create_sample_dataset()

    print("Dataset shape:", df.shape)
    print("Dataset columns:", list(df.columns))

    print("\nInitializing Gemini Flash-Lite...")

    model = get_gemini_model()

    print("Building LangChain agent...")

    agent = build_ml_agent(
        model=model,
        df=df,
    )

    # Conversation history is maintained throughout the session.
    messages = []

    print("\nAgent initialized successfully.")
    print("\nYou can now ask questions about your dataset.")
    print("Type 'exit' to end the conversation.")

    while True:
        print("\n" + "-" * 60)

        user_input = input("You: ").strip()

        if not user_input:
            print("Please enter a question.")
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("\nEnding conversation.")
            break

        # Remember how many messages existed before this turn.
        previous_message_count = len(messages)

        # Add the new user message to the conversation.
        messages.append({
            "role": "user",
            "content": user_input,
        })

        print("\nAgent is processing your request...")

        try:
            response = agent.invoke({
                "messages": messages,
            })

            # Preserve the complete conversation history,
            # including assistant and tool messages.
            messages = response["messages"]

            # Display only events generated during this turn.
            new_messages = messages[previous_message_count:]

            print("\n" + "=" * 60)
            print("EXECUTION TRACE")
            print("=" * 60)

            display_agent_trace(new_messages)

            print("\n" + "=" * 60)
            print("AGENT RESPONSE")
            print("=" * 60)

            print(get_final_response(messages))

        except Exception as error:
            print("\nAgent execution failed.")
            print("Error:", str(error))

            # Remove the unanswered user message so that
            # the next request does not use an incomplete turn.
            messages = messages[:previous_message_count]


if __name__ == "__main__":
    main()
