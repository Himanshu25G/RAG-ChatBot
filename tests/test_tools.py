"""Unit tests for backend tools and MCP wrapper helpers."""

import asyncio
import unittest
from unittest.mock import Mock, patch

from langchain_core.tools import BaseTool, StructuredTool

from backend.tools import ALL_TOOLS
from backend.tools.local_tools import calculator, get_current_weather, get_stock_price
from backend.tools.mcp_client import make_sync_compatible, run_async_safely


class TestTools(unittest.TestCase):
    def test_all_tools_flat_list(self):
        self.assertGreaterEqual(len(ALL_TOOLS), 6)
        for item in ALL_TOOLS:
            self.assertIsInstance(item, BaseTool)

    def test_calculator_operations_and_zero_division(self):
        self.assertEqual(
            calculator.invoke({"first_num": 6, "second_num": 3, "operation": "add"})["result"],
            9,
        )
        self.assertEqual(
            calculator.invoke({"first_num": 6, "second_num": 3, "operation": "sub"})["result"],
            3,
        )
        self.assertEqual(
            calculator.invoke({"first_num": 6, "second_num": 3, "operation": "mul"})["result"],
            18,
        )
        self.assertEqual(
            calculator.invoke({"first_num": 6, "second_num": 3, "operation": "div"})["result"],
            2,
        )
        self.assertIn(
            "error",
            calculator.invoke({"first_num": 6, "second_num": 0, "operation": "div"}),
        )

    def test_stock_price_missing_key(self):
        with patch("backend.tools.local_tools.ALPHA_VANTAGE_KEY", None):
            res = get_stock_price.invoke({"symbol": "AAPL"})
            self.assertIn("error", res)

    def test_weather_parses_concise_fields(self):
        mock_resp = Mock()
        mock_resp.raise_for_status = Mock()
        mock_resp.json.return_value = {
            "nearest_area": [{"areaName": [{"value": "Pune"}]}],
            "current_condition": [
                {
                    "temp_C": "28",
                    "FeelsLikeC": "29",
                    "humidity": "45",
                    "windspeedKmph": "12",
                    "weatherDesc": [{"value": "Clear"}],
                }
            ],
            "weather": [{"mintempC": "19", "maxtempC": "31"}],
        }
        with patch("backend.tools.local_tools.requests.get", return_value=mock_resp) as mocked:
            res = get_current_weather.invoke({"location": "Pune"})
            self.assertTrue(mocked.call_args[0][0].startswith("https://wttr.in/"))
            self.assertEqual(res["location"], "Pune")
            self.assertEqual(res["temp_c"], "28")
            self.assertEqual(res["condition"], "Clear")

    def test_mcp_sync_compatibility_and_active_loop(self):
        async def dummy(x: int):
            return f"ok:{x}", None

        tool_obj = StructuredTool(
            name="dummy",
            description="dummy",
            args_schema={"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
            coroutine=dummy,
            response_format="content_and_artifact",
        )
        wrapped = make_sync_compatible(tool_obj)
        self.assertEqual(wrapped.invoke({"x": 7}), "ok:7")

        async def inside_loop():
            return run_async_safely(dummy(9))

        self.assertEqual(asyncio.run(inside_loop()), ("ok:9", None))


if __name__ == "__main__":
    unittest.main()
