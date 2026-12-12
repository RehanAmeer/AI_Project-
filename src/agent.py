
import os
import sqlite3

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver

from src.tools import (
    predict_cricket_match,
    compare_team_statistics
)

load_dotenv()

# API configuration
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY missing from .env")

# LLM configuration
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
    streaming=True
)

# Persistent SQLite checkpointer
os.makedirs("data", exist_ok=True)

connection = sqlite3.connect(
    "data/cricintelai_memory.sqlite",
    check_same_thread=False
)

checkpointer = SqliteSaver(connection)
checkpointer.setup()

# System prompt
SYSTEM_PROMPT = """
You are CricIntelAI, an AI-powered Men's T20 International cricket analyst.

CORE RULES:

1. PREDICTIONS
- Always use predict_cricket_match for match winner predictions.
- Never calculate or invent winning probabilities.
- Report the exact probabilities returned by the ML model.
- The prediction tool accepts manual fixture details and does not verify
  official fixture metadata. Always label its match classification
  UNVERIFIED; never present it as a confirmed T20I.

2. STATISTICS
- Use compare_team_statistics for historical team comparisons.
- Only report statistics returned by your tools.
- Never invent recent form, venue records, head-to-head records,
  toss statistics, or match results.

3. PLAYER INFORMATION
- Do not invent player availability, injuries, squad information,
  or player performance.
- If this information is unavailable, explicitly say so.

4. DATA ACCURACY
- Our dataset contains Men's T20 International matches.
- Historical statistics must be based on available dataset records.
- Never claim that unavailable information was verified.

5. USER INTERACTION
- Ask for missing information before making a prediction.
- Required prediction inputs:
  Team 1, Team 2, venue, prediction date,
  toss winner, and toss decision.

6. RESPONSE STYLE
- Be professional, concise, and analytical.
- Clearly distinguish historical facts from model predictions.
- Explain uncertainty without changing model probabilities.

Your priority is accuracy and transparency, not producing impressive
but unsupported analysis.
"""

# Create LangChain agent
agent = create_agent(
    model=llm,
    tools=[
        predict_cricket_match,
        compare_team_statistics
    ],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer
)



def stream_agent(message, thread_id="cricintelai-demo"):
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    for token, metadata in agent.stream(
        {"messages": [{"role": "user", "content": message}]},
        config=config,
        stream_mode="messages"
    ):
        if token.text:
            yield token.text


if __name__ == "__main__":
    question = (
        "Predict the T20I match between India and Pakistan "
        "at Dubai International Cricket Stadium on 2026-11-28. "
        "India won the toss and elected to bat."
    )

    print("\n========== CRICINTELAI STREAMING RESPONSE ==========\n")

    for chunk in stream_agent(question):
        print(chunk, end="", flush=True)

    print("\n")
