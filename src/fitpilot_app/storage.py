from __future__ import annotations

import json
import sqlite3
import time
from datetime import date, datetime, timezone
from pathlib import Path

from fitpilot_app.config import settings
from fitpilot_app.schemas import (
    DeleteWorkoutResult,
    LastWorkoutResult,
    SaveWorkoutResult,
    UpdateWorkoutResult,
    UserProfile,
    WorkoutProgressResult,
    WorkoutSet,
    normalize_exercise_name,
)


class FitPilotRepository:
    """
    长期结构化业务仓储（独立 SQLite 库，与 LangGraph 会话 checkpoints.db 显式分离）：
    1. workout_logs：训练记录表 + UNIQUE(user_id, draft_id) 幂等防重约束
    2. user_profiles：个人健身档案（目标、分化计划、体重、伤病备注）
    3. agent_traces：可观测执行链路追踪表（意图、检索来源、工具调用、TTFT 与总耗时）
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else settings.workout_db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workout_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    draft_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL DEFAULT '',
                    exercise TEXT NOT NULL,
                    exercise_canonical TEXT NOT NULL,
                    workout_date TEXT NOT NULL,
                    sets_json TEXT NOT NULL,
                    total_sets INTEGER NOT NULL,
                    top_weight_kg REAL NOT NULL,
                    total_volume_kg REAL NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    is_deleted INTEGER NOT NULL DEFAULT 0,
                    deleted_at TEXT NOT NULL DEFAULT '',
                    UNIQUE(user_id, draft_id)
                )
                """
            )
            # 平滑迁移老库：自动补齐逻辑软删除列（不丢历史数据）
            existing_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(workout_logs)").fetchall()
            }
            if "is_deleted" not in existing_cols:
                conn.execute("ALTER TABLE workout_logs ADD COLUMN is_deleted INTEGER NOT NULL DEFAULT 0")
            if "deleted_at" not in existing_cols:
                conn.execute("ALTER TABLE workout_logs ADD COLUMN deleted_at TEXT NOT NULL DEFAULT ''")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_workout_user_exercise_date
                ON workout_logs(user_id, exercise_canonical, workout_date DESC, id DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL DEFAULT '力量与增肌结合',
                    split_plan TEXT NOT NULL DEFAULT '胸背肩腿四分化 + 有氧',
                    body_weight_kg REAL,
                    injury_notes TEXT NOT NULL DEFAULT '无特殊伤病',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS thread_owners (
                    thread_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    retrieved_sources_json TEXT NOT NULL DEFAULT '[]',
                    tool_calls_json TEXT NOT NULL DEFAULT '[]',
                    latency_ms REAL NOT NULL,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'ok',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_tasks (
                    thread_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    exercise TEXT NOT NULL DEFAULT '',
                    weight REAL,
                    unit TEXT NOT NULL DEFAULT '',
                    missing_fields_json TEXT NOT NULL DEFAULT '[]',
                    summary TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL,
                    updated_date TEXT NOT NULL,
                    dismissed INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_pending_tasks_user
                ON pending_tasks(user_id, dismissed, updated_at DESC)
                """
            )
            conn.commit()

    def ensure_thread_owner(self, *, thread_id: str, user_id: str) -> bool:
        """
        绑定并校验 thread_id 归属，防止访客 B 传入访客 A 的 thread_id 窃取历史或恢复草稿。
        首次访问自动绑定；若已归属其他用户则返回 False。
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id FROM thread_owners WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is not None:
                return str(row["user_id"]) == user_id
            try:
                conn.execute(
                    "INSERT INTO thread_owners (thread_id, user_id, created_at) VALUES (?, ?, ?)",
                    (thread_id, user_id, now_iso),
                )
                conn.commit()
                return True
            except sqlite3.IntegrityError:
                row2 = conn.execute(
                    "SELECT user_id FROM thread_owners WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                return row2 is not None and str(row2["user_id"]) == user_id

    def check_thread_owner(self, *, thread_id: str, user_id: str) -> bool:
        """只读校验 thread_id 归属（不存在时允许空会话，存在但属于他人时拒绝）。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id FROM thread_owners WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if row is None:
            return True
        return str(row["user_id"]) == user_id

    def get_profile(self, user_id: str) -> UserProfile:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            return UserProfile(user_id=user_id)
        return UserProfile(
            user_id=str(row["user_id"]),
            goal=str(row["goal"]),
            split_plan=str(row["split_plan"]),
            body_weight_kg=float(row["body_weight_kg"]) if row["body_weight_kg"] is not None else None,
            injury_notes=str(row["injury_notes"]),
        )

    def upsert_profile(self, profile: UserProfile) -> UserProfile:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_profiles (user_id, goal, split_plan, body_weight_kg, injury_notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    goal = excluded.goal,
                    split_plan = excluded.split_plan,
                    body_weight_kg = excluded.body_weight_kg,
                    injury_notes = excluded.injury_notes,
                    updated_at = excluded.updated_at
                """,
                (
                    profile.user_id,
                    profile.goal,
                    profile.split_plan,
                    profile.body_weight_kg,
                    profile.injury_notes,
                    now_iso,
                ),
            )
            conn.commit()
        return profile

    def save_workout_idempotent(
        self,
        *,
        user_id: str,
        draft_id: str,
        exercise: str,
        workout_date: str,
        sets: list[WorkoutSet],
        thread_id: str = "",
        notes: str = "",
    ) -> SaveWorkoutResult:
        canonical = normalize_exercise_name(exercise)
        sets_payload = [s.model_dump() for s in sets]
        total_sets = len(sets)
        top_weight_kg = round(max(s.weight_kg for s in sets), 2)
        total_volume_kg = round(sum(s.weight_kg * s.reps for s in sets), 2)
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO workout_logs (
                        user_id, draft_id, thread_id, exercise, exercise_canonical,
                        workout_date, sets_json, total_sets, top_weight_kg,
                        total_volume_kg, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        draft_id,
                        thread_id,
                        exercise,
                        canonical,
                        workout_date,
                        json.dumps(sets_payload, ensure_ascii=False),
                        total_sets,
                        top_weight_kg,
                        total_volume_kg,
                        notes,
                        now_iso,
                    ),
                )
                conn.commit()
                record_id = int(cursor.lastrowid)
                return SaveWorkoutResult(
                    status="saved",
                    record_id=record_id,
                    draft_id=draft_id,
                    exercise=exercise,
                    exercise_canonical=canonical,
                    workout_date=workout_date,
                    total_sets=total_sets,
                    top_weight_kg=top_weight_kg,
                    total_volume_kg=total_volume_kg,
                    message=(
                        f"已正式保存本次「{exercise}」记录（编号 #{record_id}，草稿 `{draft_id}`）："
                        f"{workout_date}，共 {total_sets} 组，最大重量 {top_weight_kg:g} kg，"
                        f"总容量 {total_volume_kg:g} kg。"
                    ),
                )
            except sqlite3.IntegrityError:
                existing = conn.execute(
                    "SELECT * FROM workout_logs WHERE user_id = ? AND draft_id = ?",
                    (user_id, draft_id),
                ).fetchone()
                if existing is None:
                    raise
                return SaveWorkoutResult(
                    status="duplicate_ignored",
                    record_id=int(existing["id"]),
                    draft_id=str(existing["draft_id"]),
                    exercise=str(existing["exercise"]),
                    exercise_canonical=str(existing["exercise_canonical"]),
                    workout_date=str(existing["workout_date"]),
                    total_sets=int(existing["total_sets"]),
                    top_weight_kg=float(existing["top_weight_kg"]),
                    total_volume_kg=float(existing["total_volume_kg"]),
                    message=(
                        f"幂等防重已生效：草稿 `{draft_id}` 对应的「{existing['exercise']}」记录"
                        f"（编号 #{existing['id']}）之前已经保存过，本次重复确认未重复入库。"
                    ),
                )

    def delete_workout(self, *, user_id: str, record_id: int) -> bool:
        """逻辑软删除（以 UPDATE 标记弃用替代物理 DELETE，防误删且保留审计留痕）。"""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE workout_logs
                SET is_deleted = 1, deleted_at = ?
                WHERE id = ? AND user_id = ? AND is_deleted = 0
                """,
                (now_iso, record_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def soft_delete_workout_record(self, *, user_id: str, record_id: int) -> DeleteWorkoutResult:
        """经 HITL 人工确认后的逻辑软删除：绝不执行物理 DELETE，仅置 is_deleted=1 并记录 deleted_at。"""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM workout_logs WHERE id = ? AND user_id = ? AND is_deleted = 0",
                (record_id, user_id),
            ).fetchone()
            if existing is None:
                return DeleteWorkoutResult(
                    status="not_found",
                    record_id=record_id,
                    message=f"未找到编号 #{record_id} 的有效训练记录（可能已作废或无权操作），未做改动。",
                )
            old_sets = json.loads(existing["sets_json"])
            old_reps = "/".join(str(s["reps"]) for s in old_sets)
            old_weights = {f"{s['weight']:g} {s['unit']}" for s in old_sets}
            old_w_str = next(iter(old_weights)) if len(old_weights) == 1 else f"{float(existing['top_weight_kg']):g} kg"
            prev_summary = (
                f"{existing['exercise']}（{existing['workout_date']}）{old_w_str} × {existing['total_sets']}组 [{old_reps}]"
            )
            conn.execute(
                """
                UPDATE workout_logs
                SET is_deleted = 1, deleted_at = ?
                WHERE id = ? AND user_id = ? AND is_deleted = 0
                """,
                (now_iso, record_id, user_id),
            )
            conn.commit()
        return DeleteWorkoutResult(
            status="soft_deleted",
            record_id=record_id,
            exercise=str(existing["exercise"]),
            previous_summary=prev_summary,
            deleted_at=now_iso,
            message=(
                f"已作废训练记录（编号 #{record_id} · 逻辑软删除，不再计入看板与 PR）：\n"
                f"- 已弃用：{prev_summary}。"
            ),
        )

    def update_workout_record(
        self,
        *,
        user_id: str,
        record_id: int,
        exercise: str,
        workout_date: str,
        sets: list[WorkoutSet],
        notes: str = "",
    ) -> UpdateWorkoutResult:
        """按 (id, user_id) 原子更新已保存训练记录（仅限 HITL 确认后调用，严格隔离用户权限）。"""
        canonical = normalize_exercise_name(exercise)
        sets_payload = [s.model_dump() for s in sets]
        total_sets = len(sets)
        top_weight_kg = round(max(s.weight_kg for s in sets), 2)
        total_volume_kg = round(sum(s.weight_kg * s.reps for s in sets), 2)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM workout_logs WHERE id = ? AND user_id = ? AND is_deleted = 0",
                (record_id, user_id),
            ).fetchone()
            if existing is None:
                return UpdateWorkoutResult(
                    status="not_found",
                    record_id=record_id,
                    exercise=exercise,
                    exercise_canonical=canonical,
                    workout_date=workout_date,
                    total_sets=total_sets,
                    top_weight_kg=top_weight_kg,
                    total_volume_kg=total_volume_kg,
                    message=f"未找到编号 #{record_id} 的训练记录（可能已被删除或无权修改），未执行更新。",
                )

            old_sets = json.loads(existing["sets_json"])
            old_reps = "/".join(str(s["reps"]) for s in old_sets)
            old_weights = {f"{s['weight']:g} {s['unit']}" for s in old_sets}
            old_w_str = next(iter(old_weights)) if len(old_weights) == 1 else f"{float(existing['top_weight_kg']):g} kg"
            prev_summary = (
                f"{existing['exercise']}（{existing['workout_date']}）{old_w_str} × {existing['total_sets']}组 [{old_reps}]"
            )

            conn.execute(
                """
                UPDATE workout_logs
                SET exercise = ?, exercise_canonical = ?, workout_date = ?,
                    sets_json = ?, total_sets = ?, top_weight_kg = ?,
                    total_volume_kg = ?, notes = ?
                WHERE id = ? AND user_id = ? AND is_deleted = 0
                """,
                (
                    exercise,
                    canonical,
                    workout_date,
                    json.dumps(sets_payload, ensure_ascii=False),
                    total_sets,
                    top_weight_kg,
                    total_volume_kg,
                    notes,
                    record_id,
                    user_id,
                ),
            )
            conn.commit()

        new_reps = "/".join(str(s.reps) for s in sets)
        new_weights = {f"{s.weight:g} {s.unit}" for s in sets}
        new_w_str = next(iter(new_weights)) if len(new_weights) == 1 else f"{top_weight_kg:g} kg"
        return UpdateWorkoutResult(
            status="updated",
            record_id=record_id,
            exercise=exercise,
            exercise_canonical=canonical,
            workout_date=workout_date,
            total_sets=total_sets,
            top_weight_kg=top_weight_kg,
            total_volume_kg=total_volume_kg,
            previous_summary=prev_summary,
            message=(
                f"已更新训练记录（编号 #{record_id}）：\n"
                f"- 原记录：{prev_summary}\n"
                f"- 更新后：{exercise}（{workout_date}）{new_w_str} × {total_sets}组 [{new_reps}]，总容量 {total_volume_kg:g} kg。"
            ),
        )

    def get_last_workout(self, *, user_id: str, exercise: str) -> LastWorkoutResult:
        canonical = normalize_exercise_name(exercise)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM workout_logs
                WHERE user_id = ? AND exercise_canonical = ? AND is_deleted = 0
                ORDER BY workout_date DESC, id DESC
                LIMIT 1
                """,
                (user_id, canonical),
            ).fetchone()

        if row is None:
            return LastWorkoutResult(
                found=False,
                user_id=user_id,
                query_exercise=exercise,
                exercise_canonical=canonical,
                record=None,
                message=f"暂未查到你关于「{canonical}」的历史训练记录。你可以直接告诉我本次重量、单位、组数和每组次数来记录。",
            )

        sets_list = json.loads(row["sets_json"])
        reps_str = "、".join(str(s["reps"]) for s in sets_list)
        weights = {f"{s['weight']:g} {s['unit']}" for s in sets_list}
        weight_str = (
            next(iter(weights))
            if len(weights) == 1
            else " / ".join(f"第{s['set_index']}组 {s['weight']:g}{s['unit']}" for s in sets_list)
        )
        record_dict = {
            "id": int(row["id"]),
            "draft_id": str(row["draft_id"]),
            "exercise": str(row["exercise"]),
            "exercise_canonical": str(row["exercise_canonical"]),
            "workout_date": str(row["workout_date"]),
            "sets": sets_list,
            "total_sets": int(row["total_sets"]),
            "top_weight_kg": float(row["top_weight_kg"]),
            "total_volume_kg": float(row["total_volume_kg"]),
            "notes": str(row["notes"]),
            "created_at": str(row["created_at"]),
        }
        return LastWorkoutResult(
            found=True,
            user_id=user_id,
            query_exercise=exercise,
            exercise_canonical=canonical,
            record=record_dict,
            message=(
                f"你上次「{row['exercise_canonical']}」记录在 {row['workout_date']}（编号 #{row['id']}）："
                f"重量 {weight_str}，共 {row['total_sets']} 组，每组次数分别为 {reps_str} 次，"
                f"总容量 {float(row['total_volume_kg']):g} kg。"
            ),
        )

    def get_workout_progress(self, *, user_id: str, exercise: str, limit: int = 5) -> WorkoutProgressResult:
        """查询某动作的历史 PR（最高重量/最大容量）及最近 N 次训练变化趋势。"""
        canonical = normalize_exercise_name(exercise)
        with self._connect() as conn:
            pr_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt, MAX(top_weight_kg) AS pr_w, MAX(total_volume_kg) AS pr_v
                FROM workout_logs
                WHERE user_id = ? AND exercise_canonical = ? AND is_deleted = 0
                """,
                (user_id, canonical),
            ).fetchone()
            recent_rows = conn.execute(
                """
                SELECT id, workout_date, sets_json, total_sets, top_weight_kg, total_volume_kg
                FROM workout_logs
                WHERE user_id = ? AND exercise_canonical = ? AND is_deleted = 0
                ORDER BY workout_date DESC, id DESC
                LIMIT ?
                """,
                (user_id, canonical, limit),
            ).fetchall()

        cnt = int(pr_row["cnt"]) if pr_row and pr_row["cnt"] else 0
        if cnt == 0 or not recent_rows:
            return WorkoutProgressResult(
                found=False,
                user_id=user_id,
                exercise_canonical=canonical,
                message=f"暂未查到「{canonical}」的历史记录，无法计算 PR 与进步趋势。",
            )

        pr_w = round(float(pr_row["pr_w"]), 2)
        pr_v = round(float(pr_row["pr_v"]), 2)
        # 按时间正序展示（旧 -> 新）便于对比进步
        ordered = list(reversed(recent_rows))
        sessions = []
        for r in ordered:
            sets_list = json.loads(r["sets_json"])
            sessions.append(
                {
                    "id": int(r["id"]),
                    "workout_date": str(r["workout_date"]),
                    "top_weight_kg": float(r["top_weight_kg"]),
                    "total_sets": int(r["total_sets"]),
                    "reps": [int(s["reps"]) for s in sets_list],
                    "total_volume_kg": float(r["total_volume_kg"]),
                }
            )

        vol_change_pct: float | None = None
        trend_note = "目前仅 1 次记录，作为基线参考。"
        if len(sessions) >= 2:
            prev_v = sessions[-2]["total_volume_kg"]
            curr_v = sessions[-1]["total_volume_kg"]
            if prev_v > 0:
                vol_change_pct = round((curr_v - prev_v) / prev_v * 100.0, 1)
                sign = "+" if vol_change_pct >= 0 else ""
                trend_note = f"最近一次相比前一次总容量变化 {sign}{vol_change_pct}%（{prev_v:g} kg → {curr_v:g} kg）。"

        lines = [
            f"「{canonical}」历史共 {cnt} 次记录｜个人最高重量 PR：{pr_w:g} kg｜单次最高容量 PR：{pr_v:g} kg。",
            trend_note,
            "近期记录（由旧到新）：",
        ]
        for s in sessions:
            reps_s = "/".join(str(x) for x in s["reps"])
            lines.append(
                f"- {s['workout_date']}：{s['top_weight_kg']:g} kg × {s['total_sets']}组 [{reps_s}]，总容量 {s['total_volume_kg']:g} kg"
            )
        return WorkoutProgressResult(
            found=True,
            user_id=user_id,
            exercise_canonical=canonical,
            sessions_count=cnt,
            pr_weight_kg=pr_w,
            pr_volume_kg=pr_v,
            recent_sessions=sessions,
            volume_change_pct=vol_change_pct,
            message="\n".join(lines),
        )

    def list_workouts(self, *, user_id: str, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM workout_logs
                WHERE user_id = ? AND is_deleted = 0
                ORDER BY workout_date DESC, id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["sets"] = json.loads(d.pop("sets_json"))
            out.append(d)
        return out

    def get_dashboard_summary(self, *, user_id: str) -> dict:
        """汇总用户训练看板统计指标、各动作 PR 与趋势曲线数据。"""
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_sessions,
                    COALESCE(SUM(total_volume_kg), 0) AS total_volume_kg,
                    COALESCE(SUM(total_sets), 0) AS total_sets,
                    COUNT(DISTINCT workout_date) AS active_days
                FROM workout_logs
                WHERE user_id = ? AND is_deleted = 0
                """,
                (user_id,),
            ).fetchone()
            rows = conn.execute(
                """
                SELECT id, exercise_canonical, workout_date, top_weight_kg, total_volume_kg, total_sets, sets_json
                FROM workout_logs
                WHERE user_id = ? AND is_deleted = 0
                ORDER BY workout_date ASC, id ASC
                """,
                (user_id,),
            ).fetchall()

        by_ex: dict[str, dict] = {}
        for r in rows:
            ex = str(r["exercise_canonical"])
            w = float(r["top_weight_kg"])
            v = float(r["total_volume_kg"])
            d_str = str(r["workout_date"])
            sets_list = json.loads(r["sets_json"])
            if ex not in by_ex:
                by_ex[ex] = {
                    "exercise": ex,
                    "pr_weight_kg": w,
                    "pr_volume_kg": v,
                    "sessions": 0,
                    "last_date": d_str,
                    "last_weight_kg": w,
                    "trend": [],
                }
            entry = by_ex[ex]
            entry["sessions"] += 1
            entry["pr_weight_kg"] = max(entry["pr_weight_kg"], w)
            entry["pr_volume_kg"] = max(entry["pr_volume_kg"], v)
            entry["last_date"] = d_str
            entry["last_weight_kg"] = w
            entry["trend"].append(
                {
                    "id": int(r["id"]),
                    "date": d_str,
                    "weight_kg": w,
                    "volume_kg": v,
                    "sets": int(r["total_sets"]),
                    "reps": [int(s["reps"]) for s in sets_list],
                }
            )

        exercise_prs = sorted(
            by_ex.values(),
            key=lambda x: (x["sessions"], x["pr_volume_kg"]),
            reverse=True,
        )
        return {
            "user_id": user_id,
            "total_sessions": int(agg["total_sessions"]) if agg else 0,
            "total_volume_kg": round(float(agg["total_volume_kg"]), 1) if agg else 0.0,
            "total_sets": int(agg["total_sets"]) if agg else 0,
            "active_days": int(agg["active_days"]) if agg else 0,
            "exercise_prs": exercise_prs,
        }

    def count_workouts(self, *, user_id: str, exercise: str | None = None) -> int:
        with self._connect() as conn:
            if exercise:
                canonical = normalize_exercise_name(exercise)
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM workout_logs WHERE user_id = ? AND exercise_canonical = ? AND is_deleted = 0",
                    (user_id, canonical),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM workout_logs WHERE user_id = ? AND is_deleted = 0",
                    (user_id,),
                ).fetchone()
        return int(row["cnt"]) if row else 0

    def list_user_threads(self, *, user_id: str, limit: int = 15) -> list[dict]:
        """从 trace 记录汇总用户历史会话列表（带首条标题与最新更新时间）。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    t.thread_id,
                    (SELECT user_message FROM agent_traces t2
                     WHERE t2.thread_id = t.thread_id AND t2.user_id = t.user_id
                     ORDER BY t2.id ASC LIMIT 1) AS title,
                    COUNT(*) AS turns,
                    MAX(t.created_at) AS updated_at
                FROM agent_traces t
                WHERE t.user_id = ?
                GROUP BY t.thread_id
                ORDER BY MAX(t.id) DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            {
                "thread_id": str(r["thread_id"]),
                "title": str(r["title"] or "新对话")[:24],
                "turns": int(r["turns"]),
                "updated_at": str(r["updated_at"]),
            }
            for r in rows
        ]

    def record_trace(
        self,
        *,
        thread_id: str,
        user_id: str,
        user_message: str,
        intent: str,
        retrieved_sources: list[str],
        tool_calls: list[dict],
        latency_ms: float,
        fallback_used: bool = False,
        status: str = "ok",
    ) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_traces (
                    thread_id, user_id, user_message, intent,
                    retrieved_sources_json, tool_calls_json,
                    latency_ms, fallback_used, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    user_id,
                    user_message,
                    intent,
                    json.dumps(retrieved_sources, ensure_ascii=False),
                    json.dumps(tool_calls, ensure_ascii=False),
                    round(latency_ms, 2),
                    1 if fallback_used else 0,
                    status,
                    now_iso,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_traces(self, *, user_id: str | None = None, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            if user_id:
                rows = conn.execute(
                    "SELECT * FROM agent_traces WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM agent_traces ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["retrieved_sources"] = json.loads(d.pop("retrieved_sources_json"))
            d["tool_calls"] = json.loads(d.pop("tool_calls_json"))
            d["fallback_used"] = bool(d["fallback_used"])
            out.append(d)
        return out

    # ========= 用户级跨会话未完成任务索引表（补齐 Checkpointer 仅按单 thread_id 隔离的盲区） =========
    def upsert_pending_task(
        self,
        *,
        thread_id: str,
        user_id: str,
        task_type: str,
        exercise: str = "",
        weight: float | None = None,
        unit: str = "",
        missing_fields: list[str] | None = None,
        summary: str = "",
        updated_at: float | None = None,
        updated_date: str | None = None,
    ) -> None:
        if not thread_id or not user_id:
            return
        ts = updated_at if updated_at is not None else time.time()
        d_str = updated_date or date.today().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pending_tasks (
                    thread_id, user_id, task_type, exercise, weight, unit,
                    missing_fields_json, summary, updated_at, updated_date, dismissed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(thread_id) DO UPDATE SET
                    user_id = excluded.user_id,
                    task_type = excluded.task_type,
                    exercise = excluded.exercise,
                    weight = excluded.weight,
                    unit = excluded.unit,
                    missing_fields_json = excluded.missing_fields_json,
                    summary = excluded.summary,
                    updated_at = excluded.updated_at,
                    updated_date = excluded.updated_date,
                    dismissed = 0
                """,
                (
                    thread_id,
                    user_id,
                    task_type,
                    exercise,
                    weight,
                    unit,
                    json.dumps(missing_fields or [], ensure_ascii=False),
                    summary,
                    float(ts),
                    d_str,
                ),
            )
            conn.commit()

    def clear_pending_task(self, *, thread_id: str, user_id: str | None = None) -> None:
        if not thread_id:
            return
        with self._connect() as conn:
            if user_id:
                conn.execute(
                    "DELETE FROM pending_tasks WHERE thread_id = ? AND user_id = ?",
                    (thread_id, user_id),
                )
            else:
                conn.execute("DELETE FROM pending_tasks WHERE thread_id = ?", (thread_id,))
            conn.commit()

    def dismiss_pending_task(self, *, thread_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE pending_tasks SET dismissed = 1 WHERE thread_id = ? AND user_id = ?",
                (thread_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def list_expired_pending_tasks(
        self,
        *,
        user_id: str,
        now_ts: float | None = None,
        today_str: str | None = None,
        ttl_minutes: int | None = None,
    ) -> list[dict]:
        """跨会话查询当前用户所有已跨自然日或超时的未完成/未确认任务，供进入助手时全局主动提醒。"""
        now = now_ts if now_ts is not None else time.time()
        today = today_str or date.today().isoformat()
        ttl_min = ttl_minutes if ttl_minutes is not None else settings.task_ttl_minutes
        ttl_sec = ttl_min * 60

        missing_cn_map = {
            "exercise": "动作名",
            "weight": "重量数值",
            "unit": "重量单位（kg/lb）",
            "reps_per_set": "每组次数",
            "sets_reps_mismatch": "组数与次数匹配",
        }

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM pending_tasks
                WHERE user_id = ? AND dismissed = 0
                ORDER BY updated_at DESC
                LIMIT 10
                """,
                (user_id,),
            ).fetchall()

        expired: list[dict] = []
        for r in rows:
            u_date = str(r["updated_date"])
            u_ts = float(r["updated_at"])
            crossed_day = bool(u_date and u_date != today)
            timed_out = (now - u_ts) > ttl_sec
            if not (crossed_day or timed_out):
                continue

            reason_time = f"已跨日期（上次停留在 {u_date}）" if crossed_day else f"已超过 {ttl_min} 分钟未继续"
            task_type = str(r["task_type"])
            ex = str(r["exercise"] or "训练")
            w = r["weight"]
            u = str(r["unit"] or "")
            w_part = f" {float(w):g}{u}" if w is not None else ""
            missing = json.loads(str(r["missing_fields_json"] or "[]"))
            summary = str(r["summary"] or "")

            if task_type == "partial_slots":
                missing_cn = "、".join(missing_cn_map.get(m, m) for m in missing) or "必填参数"
                notice = (
                    f"你上次记录的「{ex}{w_part}」因信息不全（缺少{missing_cn}）且{reason_time}，"
                    "未成功记录（未写入数据库）；可点击「一键补记」快速补全。"
                )
            else:
                label = summary or f"{ex}{w_part}"
                action_word = (
                    "修改"
                    if task_type == "pending_update"
                    else ("作废" if task_type == "pending_delete" else "保存")
                )
                notice = (
                    f"你上次待确认{action_word}的「{label}」因未点击确认且{reason_time}，"
                    "已自动取消（未写入数据库）；如需记录可点击「一键补记」。"
                )

            expired.append(
                {
                    "thread_id": str(r["thread_id"]),
                    "task_type": task_type,
                    "exercise": ex,
                    "updated_date": u_date,
                    "notice": notice,
                }
            )
        return expired
