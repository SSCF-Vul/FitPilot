from __future__ import annotations

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

LB_TO_KG = 0.45359237

# 常见健身动作同义词归一映射表：确保跨会话“平板卧推/杠铃卧推/卧推”精准命中同一动作
EXERCISE_ALIASES: dict[str, str] = {
    "卧推": "卧推",
    "平板卧推": "卧推",
    "杠铃卧推": "卧推",
    "平板杠铃卧推": "卧推",
    "bench press": "卧推",
    "上斜卧推": "上斜卧推",
    "杠铃上斜卧推": "上斜卧推",
    "上斜杠铃卧推": "上斜卧推",
    "上斜哑铃卧推": "上斜哑铃卧推",
    "哑铃上斜卧推": "上斜哑铃卧推",
    "哑铃卧推": "哑铃卧推",
    "平板哑铃卧推": "哑铃卧推",
    "坐姿推胸": "坐姿推胸",
    "器械推胸": "坐姿推胸",
    "龙门架夹胸": "绳索夹胸",
    "绳索夹胸": "绳索夹胸",
    "蝴蝶机夹胸": "蝴蝶机夹胸",
    "夹胸": "绳索夹胸",
    "深蹲": "深蹲",
    "杠铃深蹲": "深蹲",
    "颈后深蹲": "深蹲",
    "squat": "深蹲",
    "颈前深蹲": "颈前深蹲",
    "哈克深蹲": "哈克深蹲",
    "保加利亚蹲": "保加利亚分腿蹲",
    "保加利亚分腿蹲": "保加利亚分腿蹲",
    "分腿蹲": "保加利亚分腿蹲",
    "硬拉": "硬拉",
    "传统硬拉": "硬拉",
    "杠铃硬拉": "硬拉",
    "deadlift": "硬拉",
    "罗马尼亚硬拉": "罗马尼亚硬拉",
    "rdl": "罗马尼亚硬拉",
    "相扑硬拉": "相扑硬拉",
    "划船": "划船",
    "杠铃划船": "划船",
    "俯身划船": "划船",
    "俯身杠铃划船": "划船",
    "哑铃划船": "哑铃划船",
    "单臂哑铃划船": "哑铃划船",
    "坐姿划船": "坐姿划船",
    "高位下拉": "高位下拉",
    "引体向上": "引体向上",
    "引体": "引体向上",
    "负重引体": "引体向上",
    "负重引体向上": "引体向上",
    "推举": "推举",
    "杠铃推举": "推举",
    "站姿推举": "推举",
    "哑铃推举": "哑铃推举",
    "坐姿哑铃推举": "哑铃推举",
    "肩推": "推举",
    "哑铃侧平举": "侧平举",
    "侧平举": "侧平举",
    "面拉": "面拉",
    "face pull": "面拉",
    "双杠臂屈伸": "双杠臂屈伸",
    "臂屈伸": "双杠臂屈伸",
    "绳索下压": "绳索下压",
    "三头下压": "绳索下压",
    "二头弯举": "二头弯举",
    "哑铃弯举": "二头弯举",
    "杠铃弯举": "二头弯举",
    "弯举": "二头弯举",
    "锤式弯举": "锤式弯举",
    "腿举": "腿举",
    "倒蹬": "腿举",
    "腿屈伸": "腿屈伸",
    "坐姿腿屈伸": "腿屈伸",
    "腿弯举": "腿弯举",
    "俯卧腿弯举": "腿弯举",
    "臀推": "臀推",
    "杠铃臀推": "臀推",
}


def normalize_exercise_name(raw_name: str) -> str:
    """归一化常见健身动作名称（精确命中优先 + 长词优先子串匹配，避免“杠铃上斜卧推”误归为“卧推”）。"""
    cleaned = re.sub(r"\s+", " ", raw_name.strip())
    lowered = cleaned.lower()
    if lowered in EXERCISE_ALIASES:
        return EXERCISE_ALIASES[lowered]
    for alias in sorted(EXERCISE_ALIASES.keys(), key=len, reverse=True):
        if alias in lowered:
            return EXERCISE_ALIASES[alias]
    return cleaned


class WorkoutSet(BaseModel):
    """单组训练记录。"""

    set_index: int = Field(ge=1, description="第几组（从 1 开始）")
    weight: float = Field(gt=0, le=1000, description="重量数值")
    unit: Literal["kg", "lb"] = Field(default="kg", description="重量单位")
    reps: int = Field(ge=1, le=500, description="完成次数")

    @property
    def weight_kg(self) -> float:
        return round(self.weight * LB_TO_KG, 2) if self.unit == "lb" else round(self.weight, 2)


class WorkoutDraft(BaseModel):
    """待人工确认（HITL）的结构化训练草稿（支持新建入库与修改已入库记录 Diff 确认）。"""

    draft_id: str = Field(min_length=4, description="幂等防重唯一草稿 ID")
    exercise: str = Field(min_length=1, description="用户输入动作名")
    exercise_canonical: str = Field(min_length=1, description="归一化标准动作名")
    workout_date: str = Field(description="训练日期 YYYY-MM-DD")
    sets: list[WorkoutSet] = Field(min_length=1, description="每组训练明细")
    notes: str = Field(default="", description="备注")
    target_record_id: int | None = Field(default=None, description="修改或软删除已入库记录时的目标记录 ID")
    previous_summary: str | None = Field(default=None, description="修改/作废前的原记录摘要，用于 Diff 或风险确认展示")
    pending_action: Literal["save", "update", "delete"] = Field(
        default="save", description="确认后执行的写操作类型：save=新建入库，update=原地修改，delete=逻辑软删除"
    )

    @field_validator("workout_date")
    @classmethod
    def validate_iso_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value

    @property
    def total_sets(self) -> int:
        return len(self.sets)

    @property
    def top_weight_kg(self) -> float:
        return round(max(s.weight_kg for s in self.sets), 2)

    @property
    def total_volume_kg(self) -> float:
        return round(sum(s.weight_kg * s.reps for s in self.sets), 2)

    def format_card(self) -> str:
        reps_display = " / ".join(str(s.reps) for s in self.sets)
        weights = {f"{s.weight:g} {s.unit}" for s in self.sets}
        weight_display = (
            next(iter(weights))
            if len(weights) == 1
            else ", ".join(f"第{s.set_index}组 {s.weight:g}{s.unit}" for s in self.sets)
        )
        if self.pending_action == "delete" and self.target_record_id is not None:
            lines = [
                f"请确认是否作废（逻辑软删除）以下训练记录（编号 #{self.target_record_id}，确认后仅标记弃用、保留审计留痕，不会物理删库）：",
                f"- 待作废记录：{self.previous_summary or f'{self.exercise}（{self.workout_date}）{weight_display} × {self.total_sets}组 [{reps_display}]'}",
                "",
                "请回复：**确认删除**（标记作废，不再计入看板与 PR），或 **取消**（保留原记录不变）。",
            ]
            return "\n".join(lines)
        if self.target_record_id is not None:
            lines = [
                f"请确认修改已保存的训练记录（编号 #{self.target_record_id}，确认后才会更新数据库）：",
            ]
            if self.previous_summary:
                lines.append(f"- 修改前：{self.previous_summary}")
            lines.extend(
                [
                    f"- 修改后：{self.exercise}（{self.workout_date}）｜重量 {weight_display}｜共 {self.total_sets} 组 [{reps_display}]｜总容量 {self.total_volume_kg:g} kg",
                    "",
                    "请回复：**确认**（覆盖更新）、**修改**（继续调整参数），或 **取消**（保留原记录不变）。",
                ]
            )
            return "\n".join(lines)
        return "\n".join(
            [
                "请确认以下训练记录（确认后才会正式入库）：",
                f"- 动作：{self.exercise}（标准归类：{self.exercise_canonical}）",
                f"- 日期：{self.workout_date}",
                f"- 重量：{weight_display}",
                f"- 组数与次数：共 {self.total_sets} 组，每组次数 [{reps_display}]",
                f"- 总容量：{self.total_volume_kg:g} kg",
                f"- 草稿编号：`{self.draft_id}`",
                "",
                "请回复：**确认**（保存）、**修改**（例如：把重量改成 65 公斤 / 次数改成 10 10 8），或 **取消**。",
            ]
        )


def build_clarification_question(
    missing_fields: list[str],
    exercise: str | None = None,
    weight: float | None = None,
    sets_count: int | None = None,
    reps_per_set: list[int] | None = None,
) -> str:
    prompts: list[str] = []
    if "exercise" in missing_fields:
        prompts.append("训练动作名称（例如：卧推、深蹲、硬拉）")
    if "weight" in missing_fields:
        prompts.append("训练重量数值")
    if "unit" in missing_fields:
        if weight is not None:
            prompts.append(f"重量 {weight:g} 的单位（公斤 kg 还是磅 lb）")
        else:
            prompts.append("重量单位（公斤 kg 还是磅 lb）")
    if "reps_per_set" in missing_fields:
        prompts.append("每组分别做了几次（例如：3 组分别 10、9、8 次）")
    if "sets_reps_mismatch" in missing_fields:
        prompts.append(
            f"组数与次数不匹配（提到 {sets_count} 组，但给出了 {len(reps_per_set or [])} 个次数）"
        )
    subject = f"本次「{exercise}」" if exercise else "本次训练"
    return f"为了避免误记，我不会替你猜测缺失数据。请补充{subject}的：" + "；".join(prompts) + "。"


class WorkoutParseResult(BaseModel):
    """LLM Structured Output 意图分类 + 槽位抽取 Schema。"""

    intent: Literal[
        "log_workout",
        "update_workout",
        "delete_workout",
        "query_last_workout",
        "query_progress",
        "agentic_rag",
        "fitness_qa",
        "duplicate_confirm",
        "general_chat",
    ] = Field(
        description=(
            "意图路由："
            "log_workout=新建记录或补充未完成草稿的训练数据；"
            "update_workout=修改刚刚已经保存入库的那条训练记录（例如“刚才重量算错了，实际是100kg”“把刚才记的次数改一下”）；"
            "delete_workout=删除/作废多记或误记的已保存训练记录（例如“刚才那条卧推多记了，帮我删掉”“把我上次深蹲记录作废”）；"
            "query_last_workout=单纯查询某动作上次训练记录；"
            "query_progress=单纯查询某动作的个人最高重量PR或近期进步趋势（不涉及动作纠错/知识库建议）；"
            "agentic_rag=复合任务（既要结合用户上次训练历史/进步趋势，又要检索健身知识库给出下次加重量/伤痛调整建议）；"
            "fitness_qa=单纯咨询健身动作要领、伤痛纠错、计划或营养恢复知识；"
            "duplicate_confirm=在无待确认草稿时用户再次回复确认/保存；"
            "general_chat=普通打招呼或与健身无关的域外闲聊。"
        )
    )
    exercise: str | None = Field(default=None, description="涉及的健身动作名，如 卧推、深蹲、硬拉")
    workout_date: str | None = Field(default=None, description="YYYY-MM-DD 格式日期")
    weight: float | None = Field(default=None, description="重量数值，用户未提及必须为 None，禁止猜测")
    unit: Literal["kg", "lb"] | None = Field(
        default=None, description="重量单位 kg 或 lb，用户未明确说出单位时必须为 None，禁止猜测"
    )
    sets_count: int | None = Field(default=None, description="组数")
    reps_per_set: list[int] | None = Field(default=None, description="每组次数列表，长度应等于组数")
    notes: str = Field(default="", description="备注信息")
    search_query: str | None = Field(
        default=None, description="当意图为 fitness_qa 或 agentic_rag 时，提炼改写后的清晰检索词"
    )
    missing_fields: list[str] = Field(default_factory=list, description="缺失字段列表")
    clarification_question: str | None = Field(default=None, description="缺失字段时的追问")

    @model_validator(mode="after")
    def enforce_strict_completeness(self) -> WorkoutParseResult:
        """代码层硬校验：绝不允许模型猜测缺失的动作、重量、单位或每组次数。"""
        if self.intent != "log_workout":
            return self
        missing: list[str] = list(dict.fromkeys(self.missing_fields))
        if not self.exercise:
            missing.append("exercise")
        if self.weight is None or self.weight <= 0:
            missing.append("weight")
        if self.unit is None:
            missing.append("unit")
        if not self.reps_per_set or any(r <= 0 for r in self.reps_per_set):
            missing.append("reps_per_set")
        if self.sets_count is not None and self.reps_per_set and self.sets_count != len(self.reps_per_set):
            missing.append("sets_reps_mismatch")
        self.missing_fields = list(dict.fromkeys(missing))
        if self.missing_fields:
            self.clarification_question = build_clarification_question(
                self.missing_fields, self.exercise, self.weight, self.sets_count, self.reps_per_set
            )
        return self


class ConfirmationDecision(BaseModel):
    """HITL 人工确认环节决策 Schema。"""

    action: Literal["confirm", "modify", "cancel", "unclear"] = Field(
        description="confirm=确认保存；modify=修改重量/次数/日期/动作；cancel=取消不保存；unclear=无法判断"
    )
    new_exercise: str | None = Field(default=None, description="修改后的动作名（若未修改则为 None）")
    new_workout_date: str | None = Field(default=None, description="修改后的日期 YYYY-MM-DD（若未修改则为 None）")
    new_weight: float | None = Field(default=None, description="修改后的重量数值（若未修改则为 None）")
    new_unit: Literal["kg", "lb"] | None = Field(default=None, description="修改后的单位（若未修改则为 None）")
    new_reps_per_set: list[int] | None = Field(default=None, description="修改后的每组次数列表（若未修改则为 None）")


class ConsultLastWorkoutInput(BaseModel):
    """只读咨询工具入参：仅允许模型传动作名，user_id 由服务端强制注入，杜绝跨用户越权。"""

    exercise: str = Field(min_length=1, max_length=40, description="具体的健身动作名，例如 卧推、深蹲、硬拉、引体向上")


class ConsultProgressInput(BaseModel):
    """只读进步趋势工具入参：user_id 由服务端注入。"""

    exercise: str = Field(min_length=1, max_length=40, description="具体的健身动作名，例如 卧推、深蹲、硬拉")
    limit: int = Field(default=5, ge=1, le=10, description="查询最近几次训练记录用于分析趋势")


class ConsultKBInput(BaseModel):
    """只读健身知识库混合检索入参。"""

    query: str = Field(min_length=2, max_length=120, description="用于检索健身科学知识库的清晰中文检索词")
    top_k: int = Field(default=3, ge=1, le=5, description="返回最相关的知识片段数量")


class SaveWorkoutToolInput(BaseModel):
    user_id: str = Field(min_length=1)
    draft_id: str = Field(min_length=4)
    thread_id: str = Field(default="")
    exercise: str = Field(min_length=1)
    workout_date: str = Field(description="YYYY-MM-DD")
    sets: list[WorkoutSet] = Field(min_length=1)
    notes: str = Field(default="")


class UpdateWorkoutToolInput(BaseModel):
    user_id: str = Field(min_length=1)
    record_id: int = Field(ge=1)
    exercise: str = Field(min_length=1)
    workout_date: str = Field(description="YYYY-MM-DD")
    sets: list[WorkoutSet] = Field(min_length=1)
    notes: str = Field(default="")


class DeleteWorkoutToolInput(BaseModel):
    user_id: str = Field(min_length=1)
    record_id: int = Field(ge=1)


class GetLastWorkoutToolInput(BaseModel):
    user_id: str = Field(min_length=1)
    exercise: str = Field(min_length=1)


class GetWorkoutProgressToolInput(BaseModel):
    user_id: str = Field(min_length=1)
    exercise: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=20)


class UserProfile(BaseModel):
    user_id: str = Field(min_length=1)
    goal: str = Field(default="力量与增肌结合")
    split_plan: str = Field(default="胸背肩腿四分化 + 有氧")
    body_weight_kg: float | None = Field(default=None, gt=20, le=300)
    injury_notes: str = Field(default="无特殊伤病")


class WorkoutProgressResult(BaseModel):
    found: bool
    user_id: str
    exercise_canonical: str
    sessions_count: int = 0
    pr_weight_kg: float = 0.0
    pr_volume_kg: float = 0.0
    recent_sessions: list[dict] = Field(default_factory=list)
    volume_change_pct: float | None = None
    message: str


class SaveWorkoutResult(BaseModel):
    status: Literal["saved", "duplicate_ignored"]
    record_id: int
    draft_id: str
    exercise: str
    exercise_canonical: str
    workout_date: str
    total_sets: int
    top_weight_kg: float
    total_volume_kg: float
    message: str


class UpdateWorkoutResult(BaseModel):
    status: Literal["updated", "not_found"]
    record_id: int
    exercise: str
    exercise_canonical: str
    workout_date: str
    total_sets: int
    top_weight_kg: float
    total_volume_kg: float
    previous_summary: str = ""
    message: str


class DeleteWorkoutResult(BaseModel):
    status: Literal["soft_deleted", "not_found"]
    record_id: int
    exercise: str = ""
    previous_summary: str = ""
    deleted_at: str = ""
    message: str


class LastWorkoutResult(BaseModel):
    found: bool
    user_id: str
    query_exercise: str
    exercise_canonical: str
    record: dict | None = None
    message: str


class RagChunk(BaseModel):
    chunk_id: str
    source: str
    section: str
    content: str
    bm25_rank: int | None = None
    semantic_rank: int | None = None
    rrf_score: float = 0.0
