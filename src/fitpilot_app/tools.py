from __future__ import annotations

import json

from langchain_core.tools import tool

from fitpilot_app.rag import HybridFitnessRAG
from fitpilot_app.schemas import (
    ConsultKBInput,
    ConsultLastWorkoutInput,
    ConsultProgressInput,
    DeleteWorkoutToolInput,
    GetLastWorkoutToolInput,
    GetWorkoutProgressToolInput,
    SaveWorkoutToolInput,
    UpdateWorkoutToolInput,
    WorkoutSet,
)
from fitpilot_app.storage import FitPilotRepository

_RAG_ENGINE: HybridFitnessRAG | None = None


def get_rag_engine() -> HybridFitnessRAG:
    global _RAG_ENGINE
    if _RAG_ENGINE is None:
        _RAG_ENGINE = HybridFitnessRAG()
    return _RAG_ENGINE


@tool("save_workout_log", args_schema=SaveWorkoutToolInput)
def save_workout_log(
    user_id: str,
    draft_id: str,
    exercise: str,
    workout_date: str,
    sets: list[WorkoutSet],
    thread_id: str = "",
    notes: str = "",
) -> str:
    """将用户已人工确认的训练记录幂等持久化到长期 SQLite 业务库。"""
    repo = FitPilotRepository()
    validated_sets = [
        s if isinstance(s, WorkoutSet) else WorkoutSet.model_validate(s) for s in sets
    ]
    res = repo.save_workout_idempotent(
        user_id=user_id,
        draft_id=draft_id,
        thread_id=thread_id,
        exercise=exercise,
        workout_date=workout_date,
        sets=validated_sets,
        notes=notes,
    )
    return json.dumps(res.model_dump(), ensure_ascii=False)


@tool("update_workout_log", args_schema=UpdateWorkoutToolInput)
def update_workout_log(
    user_id: str,
    record_id: int,
    exercise: str,
    workout_date: str,
    sets: list[WorkoutSet],
    notes: str = "",
) -> str:
    """在用户 HITL 确认 Diff 后，按 (record_id, user_id) 更新长期 SQLite 业务库中已保存的训练记录。"""
    repo = FitPilotRepository()
    validated_sets = [
        s if isinstance(s, WorkoutSet) else WorkoutSet.model_validate(s) for s in sets
    ]
    res = repo.update_workout_record(
        user_id=user_id,
        record_id=record_id,
        exercise=exercise,
        workout_date=workout_date,
        sets=validated_sets,
        notes=notes,
    )
    return json.dumps(res.model_dump(), ensure_ascii=False)


@tool("soft_delete_workout_log", args_schema=DeleteWorkoutToolInput)
def soft_delete_workout_log(user_id: str, record_id: int) -> str:
    """在用户 HITL 确认后，通过 UPDATE is_deleted=1 逻辑作废指定训练记录（绝不物理删库）。"""
    repo = FitPilotRepository()
    res = repo.soft_delete_workout_record(user_id=user_id, record_id=record_id)
    return json.dumps(res.model_dump(), ensure_ascii=False)


@tool("get_last_workout", args_schema=GetLastWorkoutToolInput)
def get_last_workout(user_id: str, exercise: str) -> str:
    """跨会话查询指定用户在长期业务库中某动作最近一次已保存的训练记录。"""
    repo = FitPilotRepository()
    res = repo.get_last_workout(user_id=user_id, exercise=exercise)
    return json.dumps(res.model_dump(), ensure_ascii=False)


@tool("get_workout_progress", args_schema=GetWorkoutProgressToolInput)
def get_workout_progress(user_id: str, exercise: str, limit: int = 5) -> str:
    """查询指定动作的个人最高重量/容量 PR 及最近 N 次训练变化趋势。"""
    repo = FitPilotRepository()
    res = repo.get_workout_progress(user_id=user_id, exercise=exercise, limit=limit)
    return json.dumps(res.model_dump(), ensure_ascii=False)


@tool("search_fitness_kb")
def search_fitness_kb(query: str, top_k: int = 3) -> str:
    """使用 BM25 + text-embedding-3-small (1536维) 语义向量双路混合检索与 RRF 融合检索健身知识库。"""
    chunks = get_rag_engine().search(query=query, top_k=top_k)
    return json.dumps([c.model_dump() for c in chunks], ensure_ascii=False)


# ========= 只读咨询专用 Schema 绑定工具（不含 user_id，杜绝模型越权与未确认写库） =========
@tool("get_last_workout", args_schema=ConsultLastWorkoutInput)
def _consult_get_last_workout_spec(exercise: str) -> str:
    """查询当前用户某具体健身动作最近一次的训练重量、组数和次数。仅当用户明确提到具体动作且需要上次明细时调用。"""
    return ""


@tool("get_workout_progress", args_schema=ConsultProgressInput)
def _consult_get_workout_progress_spec(exercise: str, limit: int = 5) -> str:
    """查询当前用户某具体健身动作的历史 PR（最高重量/容量）及最近几次训练容量变化趋势。仅当用户明确提到具体动作且询问进步或加重建议时调用。"""
    return ""


@tool("search_fitness_kb", args_schema=ConsultKBInput)
def _consult_search_fitness_kb_spec(query: str, top_k: int = 3) -> str:
    """检索 FitPilot 科学健身知识库（动作要领、伤痛纠错、渐进超负荷加重规则、热身恢复、四分化计划）。仅当需要运动科学依据时调用。"""
    return ""


CONSULT_READONLY_TOOLS = [
    _consult_get_last_workout_spec,
    _consult_get_workout_progress_spec,
    _consult_search_fitness_kb_spec,
]

FITPILOT_TOOLS = [
    save_workout_log,
    update_workout_log,
    soft_delete_workout_log,
    get_last_workout,
    get_workout_progress,
    search_fitness_kb,
]
