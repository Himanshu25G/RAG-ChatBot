"""Local utility and RAG tools for the LangGraph agent."""

from datetime import datetime
from urllib.parse import quote

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
import requests

from backend.config import ALPHA_VANTAGE_KEY
from backend.rag.pdf_store import get_retriever, thread_document_metadata

search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div.
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed."}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'."}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as exc:
        return {"error": str(exc)}


@tool
def get_stock_price(symbol: str) -> dict:
    """Fetch the latest stock quote for a ticker symbol (e.g., 'AAPL', 'TSLA') via Alpha Vantage."""
    if not ALPHA_VANTAGE_KEY:
        return {"error": "ALPHA_VANTAGE_KEY is not configured in .env."}

    clean_symbol = symbol.strip().upper()
    if not clean_symbol:
        return {"error": "Stock symbol cannot be empty."}

    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={quote(clean_symbol)}&apikey={quote(ALPHA_VANTAGE_KEY)}"
    )
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        return {"error": str(exc)}

    for err_key in ("Error Message", "Note", "Information"):
        if err_key in data:
            return {"error": data[err_key], "symbol": clean_symbol}

    quote_data = data.get("Global Quote")
    if not quote_data:
        return {"error": f"No quote data found for symbol '{clean_symbol}'."}

    return {
        "symbol": quote_data.get("01. symbol", clean_symbol),
        "price": quote_data.get("05. price"),
        "change": quote_data.get("09. change"),
        "change_percent": quote_data.get("10. change percent"),
        "latest_trading_day": quote_data.get("07. latest trading day"),
    }


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """
    Search the indexed documents/data sources (PDF, DOCX, XLSX, CSV, TXT, JSON, URLs, notes)
    in the current chat thread and return relevant passages.
    Only pass `query`; the current thread context is provided automatically.
    """
    thread_id = config.get("configurable", {}).get("thread_id")
    retriever = get_retriever(thread_id)

    if retriever is None:
        return {
            "error": "No documents or data sources are indexed for this chat. Ask the user to add one in the sidebar.",
            "query": query,
        }

    docs = retriever.invoke(query)
    passages = []
    for doc in docs:
        entry = {
            "content": doc.page_content,
            "source": doc.metadata.get("source_filename") or doc.metadata.get("source"),
        }
        page_num = doc.metadata.get("page")
        if isinstance(page_num, int):
            entry["page"] = page_num + 1
        if "sheet" in doc.metadata:
            entry["sheet"] = doc.metadata["sheet"]
        if "row_start" in doc.metadata:
            entry["rows"] = f"{doc.metadata['row_start']}-{doc.metadata['row_end']}"
        passages.append(entry)

    meta = thread_document_metadata(str(thread_id))
    return {
        "query": query,
        "source_files": meta.get("files", []),
        "passages": passages,
    }


@tool
def get_current_weather(location: str) -> dict:
    """Fetch concise current weather conditions for a city or location via wttr.in."""
    clean_location = location.strip()
    if not clean_location:
        return {"error": "Location cannot be empty."}

    url = f"https://wttr.in/{quote(clean_location)}?format=j1"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        return {"error": str(exc)}

    current = (data.get("current_condition") or [{}])[0]
    today = (data.get("weather") or [{}])[0]
    area = (data.get("nearest_area") or [{}])[0]
    area_name = ((area.get("areaName") or [{}])[0]).get("value", clean_location)
    desc = ((current.get("weatherDesc") or [{}])[0]).get("value")

    return {
        "location": area_name,
        "condition": desc,
        "temp_c": current.get("temp_C"),
        "feels_like_c": current.get("FeelsLikeC"),
        "humidity_pct": current.get("humidity"),
        "wind_kmph": current.get("windspeedKmph"),
        "today_min_c": today.get("mintempC"),
        "today_max_c": today.get("maxtempC"),
    }


@tool
def get_current_date_time() -> dict:
    """Fetch the current local date and time."""
    now = datetime.now()
    return {"current_date_time": now.strftime("%Y-%m-%d %H:%M:%S")}
