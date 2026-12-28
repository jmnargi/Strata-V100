"""Muse-Glimmer channel dialect, ATEM tool calls, history tool messages and template caps."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from serve.frontend import ChatTemplate, GlimmerOutputParser, openai_to_messages  # noqa: E402

TOKENIZER = Path("K:/AIModels/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tokenizer")
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def feed(parser, text, size=4):
    out = []
    for i in range(0, len(text), size):
        out += parser.feed(text[i:i + size])
    return out


class GlimmerDialectTests(unittest.TestCase):
    @unittest.skipUnless((TOKENIZER / "chat_template.jinja").exists(), "Muse-Glimmer tokenizer not present")
    def test_template_caps_and_tool_history(self):
        tpl = ChatTemplate(TOKENIZER / "chat_template.jinja")
        self.assertTrue(tpl.glimmer)
        self.assertTrue(tpl.caps["supports_tools"])
        self.assertTrue(tpl.caps["supports_tool_calls"])
        msgs, tools, kwargs = openai_to_messages({
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "20C sunny"},
                {"role": "user", "content": "Summarize."}],
            "tools": TOOLS})
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(msgs[2]["tool_call_id"], "call_1")
        self.assertEqual(msgs[2]["name"], "get_weather")
        rendered = tpl.render(msgs, tools=tools, **kwargs)
        self.assertIn('<atem:invoke name="get_weather">', rendered)
        self.assertIn("20C sunny", rendered)

    def test_reasoning_and_answer_channels(self):
        raw = (" to=self<|message|>think about it<|eom|>"
               " to=user<|message|>The answer is 391.<|eot|>")
        p = GlimmerOutputParser(tools=None)
        events = feed(p, raw)
        events += p.finish("stop")
        reasoning = "".join(e.text for e in events if e.kind == "reasoning")
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(reasoning, "think about it")
        self.assertEqual(content, "The answer is 391.")
        self.assertFalse(any(e.kind == "tool_call" for e in events))

    def test_atem_tool_call_arguments(self):
        raw = (" to=self<|message|>need weather<|eom|>"
               " to=commentary<|message|>Checking Paris.<|eom|>"
               " to=get_weather<|message|>"
               "<atem:function_calls>\n"
               "<atem:invoke name=\"get_weather\">\n"
               "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
               "</atem:invoke>\n"
               "</atem:function_calls><|eot|>")
        p = GlimmerOutputParser(tools=TOOLS)
        events = feed(p, raw, size=7)
        events += p.finish("stop")
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.name, "get_weather")
        self.assertEqual(calls[0].call.arguments, {"city": "Paris"})
        reasoning = "".join(e.text for e in events if e.kind == "reasoning")
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(reasoning, "need weather")
        self.assertEqual(content, "Checking Paris.")

    def test_tool_call_without_commentary(self):
        raw = (" to=get_weather<|message|>"
               "<atem:function_calls>\n"
               "<atem:invoke name=\"get_weather\">\n"
               "<atem:parameter name=\"city\">Berlin</atem:parameter>\n"
               "</atem:invoke>\n"
               "</atem:function_calls><|eot|>")
        p = GlimmerOutputParser(tools=TOOLS)
        events = feed(p, raw, size=3)
        events += p.finish("stop")
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call.arguments, {"city": "Berlin"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
