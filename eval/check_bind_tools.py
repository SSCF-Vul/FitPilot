"""Verify gpt-6-luna native bind_tools (Function Calling) support on APIYI."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fitpilot_app.config import settings


class BenchInput(BaseModel):
    exercise: str = Field(description="健身动作名称，如 卧推、深蹲")


@tool("mock_get_progress", args_schema=BenchInput)
def mock_get_progress(exercise: str) -> str:
    """查询指定动作的近期训练进步趋势和 PR。"""
    return json.dumps(
        {"exercise": exercise, "pr_kg": 65, "recent": ["60kg 10/9/8", "65kg 10/10/9"]},
        ensure_ascii=False,
    )


@tool("mock_search_kb")
def mock_search_kb(query: str) -> str:
    """检索健身科学知识库（动作纠错、热身、渐进超负荷）。"""
    return json.dumps(
        [{"section": "渐进超负荷与下次训练重量建议", "content": "连续完成目标次数上限可加 2.5kg"}],
        ensure_ascii=False,
    )


def main() -> None:
    kwargs = {
        "model": settings.openai_model,
        "base_url": settings.openai_base_url,
        "api_key": settings.openai_api_key,
        "timeout": 40,
        "max_retries": 1,
    }
    llm = ChatOpenAI(**kwargs).bind_tools([mock_get_progress, mock_search_kb])
    t0 = time.perf_counter()
    ai1 = llm.invoke(
        [
            SystemMessage(content="你是健身助手，请根据用户问题按需调用工具。"),
            HumanMessage(content="参考我最近几次卧推，下一次适合加重量吗？"),
        ]
    )
    t1 = time.perf_counter()
    print(f"ROUND 1 ({(t1-t0)*1000:.0f}ms) tool_calls={ai1.tool_calls}")
    print(f"ROUND 1 usage_metadata={getattr(ai1, 'usage_metadata', None)}")
    if not ai1.tool_calls:
        print("NO TOOL CALLS RETURNED; content=", ai1.content[:200])
        return

    tool_msgs = []
    for tc in ai1.tool_calls:
        fn = mock_get_progress if tc["name"] == "mock_get_progress" else mock_search_kb
        out = fn.invoke(tc["args"])
        tool_msgs.append(ToolMessage(content=out, tool_call_id=tc["id"], name=tc["name"]))

    ai2 = llm.invoke(
        [
            SystemMessage(content="你是健身助手，结合工具结果给出简短中文建议。"),
            HumanMessage(content="参考我最近几次卧推，下一次适合加重量吗？"),
            ai1,
            *tool_msgs,
        ]
    )
    t2 = time.perf_counter()
    print(f"ROUND 2 ({(t2-t1)*1000:.0f}ms) tool_calls={ai2.tool_calls}")
    print(f"ROUND 2 usage_metadata={getattr(ai2, 'usage_metadata', None)}")
    print("ROUND 2 content:", str(ai2.content)[:220])


if __name__ == "__main__":
    main()
