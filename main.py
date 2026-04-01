from anthropic import Anthropic
import os

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def ai_think(prompt):
    response = client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=500,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response.content[0].text


import httpx
from bs4 import BeautifulSoup

def web_search(query):
    if "ai agents" in query.lower():
        return [
            "https://en.wikipedia.org/wiki/Intelligent_agent",
            "https://www.ibm.com/topics/ai-agents",
            "https://www.techtarget.com/searchenterpriseai/definition/AI-agent",
            "https://builtin.com/artificial-intelligence/ai-agent",
            "https://www.salesforce.com/blog/what-are-ai-agents/"
        ]
    
    return [
        "https://en.wikipedia.org/wiki/Artificial_intelligence",
        "https://www.ibm.com/topics/artificial-intelligence"
    ]

def fetch_page(url):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0"
        }

        response = httpx.get(url, headers=headers, verify=False, timeout=10.0)
        soup = BeautifulSoup(response.text, "html.parser")
        return soup.get_text()[:2000]
    except:
        return "Failed"


def run_agent(user_query):
    print(f"\n🧠 Thinking about: {user_query}\n")

    search_query = ai_think(f"""
Turn this into the BEST possible search query:
{user_query}
Only return the search query.
""")

    print("🔍 AI search query:", search_query)

    links = web_search(search_query)

    content = ""
    for link in links[:2]:
        content += fetch_page(link)

    summary = ai_think(f"""
Summarize this clearly and simply:

{content[:2000]}
""")

    return summary


result = run_agent("What are AI agents?")

print("\n🧠 FINAL OUTPUT:\n")
print(result)