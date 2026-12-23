"""Streamlit AppTest checks for session state, thread switching, and thread deletion."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "frontend" / "rag_stream.py")


class TestFrontendApp(unittest.TestCase):
    def test_thread_init_switch_and_delete(self):
        fake_threads = [
            {"thread_id": "thread-abc", "title": "Math Question", "updated_at": "2026-01-01T00:00:00Z"},
        ]
        fake_messages = [
            HumanMessage(content="What is 2+2?"),
            AIMessage(
                content="",
                tool_calls=[{"name": "calculator", "args": {"first_num": 2, "second_num": 2, "operation": "add"}, "id": "tc1", "type": "tool_call"}],
            ),
            ToolMessage(content='{"result": 4}', name="calculator", tool_call_id="tc1"),
            AIMessage(content="2 + 2 is 4."),
        ]

        with patch("backend.rag_chat.list_threads", return_value=fake_threads), \
             patch("backend.rag_chat.upsert_thread"), \
             patch("backend.rag_chat.chatbot.get_state", return_value=SimpleNamespace(values={"messages": fake_messages})), \
             patch("backend.rag_chat.delete_thread") as mock_del, \
             patch("backend.rag_chat.delete_thread_documents") as mock_del_docs:

            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            self.assertFalse(at.exception, f"Unexpected exception: {at.exception}")
            self.assertIsInstance(at.session_state["thread_id"], str)

            # Switch to mocked thread and verify only HumanMessage + non-empty AIMessage appear
            open_btn = next(b for b in at.sidebar.button if b.key == "side-thread-thread-abc")
            open_btn.click().run()
            self.assertFalse(at.exception)
            self.assertEqual(
                at.session_state["message_history"],
                [
                    {"role": "user", "content": "What is 2+2?"},
                    {"role": "assistant", "content": "2 + 2 is 4."},
                ],
            )

            # Delete mocked thread
            del_btn = next(b for b in at.sidebar.button if b.key == "delete-thread-thread-abc")
            del_btn.click().run()
            self.assertFalse(at.exception)
            mock_del.assert_called_once_with("thread-abc")
            mock_del_docs.assert_called_once_with("thread-abc")


if __name__ == "__main__":
    unittest.main()
