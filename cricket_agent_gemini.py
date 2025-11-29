from phi.agent import Agent, RunResponse # type: ignore
from phi.tools.duckduckgo import DuckDuckGo # type: ignore
from phi.model.google import Gemini # type: ignore
from dotenv import load_dotenv # type: ignore
import os

# ------------------------------------
# Load API Key
# ------------------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Add Google API Key to environment
if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

print("DEBUG: GEMINI_API_KEY loaded?:", bool(api_key))
print("DEBUG: GOOGLE_API_KEY present?:", bool(os.getenv("GOOGLE_API_KEY")))

# Base agent for testing
agent = Agent(
    model=Gemini(id="gemini-2.0-flash"),
    markdown=True,
)

# ------------------------------------
# Live Cricket Match Agent
# ------------------------------------
match_agent = Agent(
    name="Live Match Agent",
    model=Gemini(id="gemini-2.0-flash"),
    tools=[DuckDuckGo()],
    instructions=[
        "Search for live cricket match scores.",
        "Summarize the score, top players, and match situation.",
        "Use markdown tables for clarity."
    ],
    show_tool_calls=True,
    markdown=True,
    debug_mode=True,
)

# ------------------------------------
# Player Stats Agent
# ------------------------------------
player_agent = Agent(
    name="Player Stats Agent",
    model=Gemini(id="gemini-2.0-flash"),
    tools=[DuckDuckGo()],
    instructions=[
        "Find recent cricket player statistics.",
        "Include batting and bowling stats for the last 5 matches.",
        "Use tables for formatting."
    ],
    show_tool_calls=True,
    markdown=True,
    debug_mode=True,
)

# ------------------------------------
# Cricket News Agent
# ------------------------------------
news_agent = Agent(
    name="Cricket News Agent",
    model=Gemini(id="gemini-2.0-flash"),
    tools=[DuckDuckGo()],
    instructions=[
        "Find and summarize the latest cricket news.",
        "Highlight upcoming matches, injuries, and tournament updates.",
        "List headlines with sources."
    ],
    show_tool_calls=True,
    markdown=True,
    debug_mode=True,
)

# ------------------------------------
# Main Cricket Team (Team of agents)
# ------------------------------------
cricket_team = Agent(
    name="Cricket Analysis Team",
    model=Gemini(id="gemini-2.0-flash"),
    team=[match_agent, player_agent, news_agent],
    instructions=[
        "Provide live match scores, player statistics, and news updates.",
        "Use structured formatting and markdown tables."
    ],
    show_tool_calls=True,
    markdown=True,
    debug_mode=True,
)

# ------------------------------------
# Run Combined Cricket Query
# ------------------------------------
cricket_team.print_response(
    """
Act as a cricket analyst and deliver a combined report:
• Current score and match situation of Pakistan vs Sri Lanka
• Fresh updates from global cricket news
""",
    stream=True
)
