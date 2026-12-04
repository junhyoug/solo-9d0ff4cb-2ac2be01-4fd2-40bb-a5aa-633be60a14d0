"""训练引擎：双工位同步并行步 + 步级原子性 + 中断回滚/重试。

关键协议（与需求逐条对应）：

1. 一个会话持有两份有序清单，分别绑定工位 0/1（两个 CPU 工位）。
2. 每一步开始时拍摄同一份权重 ``W0`` 与两边取样位置 ``cursor``；
   两个工位在线程池中**并行**读取各自清单、各取不超过 ``batch_cap`` 条。
3. 每个工位只在本地计算“在 W0 下的梯度求和 + 有效样本数”；
   协调器把两边梯度和相加后除以**两批有效样本总数**，得到平均梯度并更新一次权重。
4. 某一步两批有效样本总数为 0 时，权重不变，仅把两边游标推进到本窗口末尾。
5. 任一一工位抛出 ``StationInterrupted``（故障注入或外部中断）时，本步不提交：
   权重、步数、两边游标全部保持在步前；故障为一次性时重试同一原步即可成功。
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .labels import label_name, label_name_zh
from .model import (
    INITIAL_WEIGHTS,
    bce_loss,
    gradient_sum,
    predict_proba,
    transform_features,
    weights_to_dict,
)
from .imaging import UnreadableImageError, read_gray_features
from .schemas import FaultIn, SessionCreate

# ---------------------------------------------------------------------------
# 异常与记录
# ---------------------------------------------------------------------------


class StationInterrupted(Exception):
    """某个工位在步处理过程中中断（故障注入 / 外部信号）。"""

    def __init__(
        self,
        station: int,
        attempt: int,
        reason: str,
        processed: int = 0,
        state_before: Optional[Dict[str, Any]] = None,
    ):
        self.station = station
        self.attempt = attempt
        self.reason = reason
        self.processed = processed
        # 中断发生时（仍持锁、本步从未提交）冻结的步前会话快照。
        # 路由层 409 必须回传这份冻结快照，而不是事后实时读取会话——
        # 否则另一个并发请求重试成功后，409 会带回别人的新进度。
        self.state_before = state_before
        super().__init__(
            f"工位 {station} 在第 {attempt} 次步尝试中断：{reason}（已处理 {processed} 条，"
            f"本步未提交，权重与取样位置停在步前，可重试原步）"
        )


class SessionNotFound(KeyError):
    pass


class SessionCompleted(RuntimeError):
    pass


@dataclass
class UnreadableRecord:
    station: int
    path: str
    reason: str
    label: int
    step: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "station": self.station,
            "path": self.path,
            "filename": self.path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
            "reason": self.reason,
            "label": self.label,
            "label_name": label_name(self.label),
            "label_name_zh": label_name_zh(self.label),
            "step": self.step,
        }


@dataclass
class SampleRecord:
    station: int
    path: str
    label: int
    gray_mean: float
    gray_variance: float
    z_mean: float
    z_var: float
    step: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "station": self.station,
            "path": self.path,
            "filename": self.path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
            "label": self.label,
            "label_name": label_name(self.label),
            "label_name_zh": label_name_zh(self.label),
            "gray_mean": round(self.gray_mean, 6),
            "gray_variance": round(self.gray_variance, 6),
            "feature_z_mean": round(self.z_mean, 6),
            "feature_z_var": round(self.z_var, 6),
            "step": self.step,
        }


@dataclass
class StationStepResult:
    station: int
    name: str
    cursor_before: int
    cursor_after: int
    scanned: int
    valid: int
    unreadable: List[UnreadableRecord] = field(default_factory=list)
    samples: List[SampleRecord] = field(default_factory=list)
    grad_sum: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "station": self.station,
            "name": self.name,
            "cursor_before": self.cursor_before,
            "cursor_after": self.cursor_after,
            "scanned_entries": self.scanned,
            "valid_samples": self.valid,
            "unreadable_count": len(self.unreadable),
            "unreadable": [u.to_dict() for u in self.unreadable],
            "valid_sample_details": [s.to_dict() for s in self.samples],
        }


@dataclass
class StepRecord:
    step: int
    batch_cap: int
    learning_rate: float
    weights_before: Dict[str, float]
    weights_after: Dict[str, float]
    total_valid: int
    total_unreadable: int
    skipped_update: bool
    loss_before: Optional[float]
    gradient_averaged: Optional[Dict[str, float]]
    stations: List[StationStepResult]
    committed_at: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "committed": True,
            "batch_cap": self.batch_cap,
            "learning_rate": self.learning_rate,
            "weights_before": self.weights_before,
            "weights_after": self.weights_after,
            "gradient_averaged_by_total_valid": self.gradient_averaged,
            "loss_before": None if self.loss_before is None else round(self.loss_before, 8),
            "total_valid": self.total_valid,
            "total_unreadable": self.total_unreadable,
            "skipped_update": self.skipped_update,
            "stations": [s.to_dict() for s in self.stations],
            "committed_at": self.committed_at,
        }


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------


class Session:
    """一个训练会话：两份清单、一份共享权重、两边游标、步历史。"""

    def __init__(
        self,
        manifests: List[Any],
        batch_cap: int,
        learning_rate: float,
        fault: Optional[FaultIn] = None,
        name: Optional[str] = None,
    ):
        if len(manifests) != 2:
            raise ValueError("一个会话必须恰好包含两份清单")
        self.id = uuid.uuid4().hex[:12]
        self.name = name or f"seal-qc-{self.id[:8]}"
        self.created_at = time.time()
        self.batch_cap = int(batch_cap)
        self.learning_rate = float(learning_rate)

        self.manifests: List[Dict[str, Any]] = [m.model_dump() for m in manifests]
        self.station_names: List[str] = [m.name for m in manifests]
        # entries[station] = [(path, label_code), ...]，顺序即取样顺序
        self.entries: List[List[tuple]] = [
            [(e.path, int(e.label)) for e in m.entries] for m in manifests
        ]

        # 共享的同一份逻辑回归权重 [w_mean, w_var, bias]，初始全 0
        self.weights: np.ndarray = INITIAL_WEIGHTS.copy()
        # 两边各自的取样位置（下一条待取条目下标）
        self.cursor: List[int] = [0, 0]
        # 已成功提交的步数（中断的尝试不计数）
        self.step: int = 0
        # ready | running | interrupted | completed
        self.status: str = "ready"

        self.history: List[StepRecord] = []
        self.unreadable_log: List[UnreadableRecord] = []
        self.sample_log: List[SampleRecord] = []

        self.fault: Optional[Dict[str, Any]] = self._fault_to_dict(fault)
        self.last_error: Optional[Dict[str, Any]] = None

        # 串行化同一会话的步执行；两个工位在步内用线程池并行
        self.lock = threading.RLock()

    @staticmethod
    def _fault_to_dict(fault: Optional[FaultIn]) -> Optional[Dict[str, Any]]:
        if fault is None:
            return None
        return {
            "station": fault.station,
            "at_attempt": fault.at_attempt,  # None 表示创建时按下一步解释
            "reason": fault.reason or "工位中断故障注入",
            "fire_once": fault.fire_once,
            "fired": False,
        }

    # -- 状态快照 -----------------------------------------------------------

    def core_state(self) -> Dict[str, Any]:
        """回滚核对用的核心状态：步数、权重、两边游标。"""
        with self.lock:
            return {
                "step": self.step,
                "weights": weights_to_dict(self.weights),
                "cursors": [
                    {"station": i, "name": self.station_names[i], "position": self.cursor[i]}
                    for i in range(2)
                ],
            }

    def fault_view(self) -> Optional[Dict[str, Any]]:
        with self.lock:
            return dict(self.fault) if self.fault else None

    def to_dict(self, include_history: bool = True) -> Dict[str, Any]:
        # 持锁取一致快照：并发请求正在提交别的步时，GET/响应里的权重、游标、
        # 步数、历史必须来自同一个时刻，不能拼出“新游标 + 旧权重”之类的混合态。
        with self.lock:
            cursors = []
            for i in range(2):
                total = len(self.entries[i])
                pos = self.cursor[i]
                cursors.append(
                    {
                        "station": i,
                        "name": self.station_names[i],
                        "position": pos,
                        "total_entries": total,
                        "remaining": max(0, total - pos),
                    }
                )
            return {
                "session_id": self.id,
                "name": self.name,
                "created_at": self.created_at,
                "status": self.status,
                "step": self.step,
                "batch_cap": self.batch_cap,
                "learning_rate": self.learning_rate,
                "weights": weights_to_dict(self.weights),
                "cursors": cursors,
                "totals": {
                    "valid_samples": len(self.sample_log),
                    "unreadable_images": len(self.unreadable_log),
                    "steps_committed": len(self.history),
                },
                "manifests": self.manifests,
                "fault": self.fault_view(),
                "last_error": (dict(self.last_error) if self.last_error else None),
                "unreadable": [u.to_dict() for u in self.unreadable_log],
                "history": [h.to_dict() for h in self.history] if include_history else [],
            }


# 进程内会话注册表（演示/单机足够；重启丢失属于已知边界）
_SESSIONS: Dict[str, Session] = {}
_REGISTRY_LOCK = threading.Lock()


def create_session(req: SessionCreate) -> Session:
    assert req.manifests is not None
    fault = req.fault
    if fault is not None and fault.at_attempt is None:
        # 创建时预置的故障默认在第 1 次步尝试触发
        fault = fault.model_copy(update={"at_attempt": 1})
    session = Session(
        manifests=req.manifests,
        batch_cap=req.batch_cap,
        learning_rate=req.learning_rate,
        fault=fault,
        name=req.name,
    )
    with _REGISTRY_LOCK:
        _SESSIONS[session.id] = session
    return session


def get_session(session_id: str) -> Session:
    session = _SESSIONS.get(session_id)
    if session is None:
        raise SessionNotFound(session_id)
    return session


def list_sessions() -> List[Dict[str, Any]]:
    with _REGISTRY_LOCK:
        sessions = list(_SESSIONS.values())
    summaries: List[Dict[str, Any]] = []
    for s in sessions:
        # 每个会话各自持锁取一致摘要，避免与并发步提交读到半更新状态
        with s.lock:
            summaries.append(
                {
                    "session_id": s.id,
                    "name": s.name,
                    "status": s.status,
                    "step": s.step,
                    "weights": weights_to_dict(s.weights),
                    "cursors": [s.cursor[i] for i in range(2)],
                    "totals": {
                        "valid_samples": len(s.sample_log),
                        "unreadable_images": len(s.unreadable_log),
                    },
                    "fault": s.fault_view(),
                }
            )
    return summaries


def arm_fault(
    session: Session,
    station: int,
    at_attempt: Optional[int] = None,
    reason: Optional[str] = None,
    fire_once: bool = True,
) -> Dict[str, Any]:
    if station not in (0, 1):
        raise ValueError("station 只能是 0 或 1")
    # 与并发步提交互斥：武装故障时读取的步数/游标必须是一致状态
    with session.lock:
        if session.status == "completed":
            raise SessionCompleted(session.id)
        if at_attempt is None:
            at_attempt = session.step + 1
        if at_attempt < session.step + 1:
            raise ValueError(
                f"at_attempt={at_attempt} 已过去：当前已提交 {session.step} 步，"
                f"最早只能在第 {session.step + 1} 次尝试触发"
            )
        # 目标工位当前必须还有条目（故障触发的窗口非空才有演示意义）
        if session.cursor[station] >= len(session.entries[station]):
            raise ValueError(f"工位 {station} 的清单已取样完毕，无法再注入中断")
        session.fault = {
            "station": station,
            "at_attempt": int(at_attempt),
            "reason": reason or f"工位 {station} 中断（API 注入）",
            "fire_once": bool(fire_once),
            "fired": False,
        }
        return session.fault_view()  # type: ignore[return-value]


def clear_fault(session: Session) -> None:
    with session.lock:
        session.fault = None


# ---------------------------------------------------------------------------
# 工位任务（线程池中并行执行）
# ---------------------------------------------------------------------------


def _run_station(session: Session, station: int, attempt: int, w0: np.ndarray) -> StationStepResult:
    """单个工位的一个步批次：取窗口 → 逐张读图提特征 → 本地梯度求和。

    本函数**不修改**会话的权重、游标、历史等提交状态；只返回结果。
    """
    name = session.station_names[station]
    entries = session.entries[station]
    cursor_before = session.cursor[station]
    cursor_after = min(len(entries), cursor_before + session.batch_cap)
    window = entries[cursor_before:cursor_after]

    unreadable: List[UnreadableRecord] = []
    samples: List[SampleRecord] = []
    grad_sum = np.zeros(3, dtype=np.float64)

    for processed, (path, label_code) in enumerate(window):
        # 故障注入：在该工位批次处理过程中触发中断
        fault = session.fault
        if (
            fault is not None
            and fault["station"] == station
            and fault["at_attempt"] == attempt
            and (not fault["fire_once"] or not fault["fired"])
        ):
            if fault["fire_once"]:
                fault["fired"] = True  # 一次性：中断事件已发生，重试不再触发
            raise StationInterrupted(
                station=station,
                attempt=attempt,
                reason=str(fault.get("reason") or "工位中断"),
                processed=processed,
            )

        try:
            feat = read_gray_features(path)
        except UnreadableImageError as exc:
            # 读不出的图：记录文件名与原因，继续处理同批其余照片
            unreadable.append(
                UnreadableRecord(
                    station=station,
                    path=exc.path,
                    reason=exc.reason,
                    label=label_code,
                    step=attempt,
                )
            )
            continue

        z = transform_features(feat.gray_mean, feat.gray_variance)
        x_row = np.array([z[0], z[1]], dtype=np.float64)
        # 两边都从同一份快照权重 W0 出发计算
        p = float(predict_proba(w0, x_row.reshape(1, 2))[0])
        error = p - float(label_code)
        grad_sum += error * np.array([z[0], z[1], 1.0], dtype=np.float64)

        samples.append(
            SampleRecord(
                station=station,
                path=feat.path,
                label=label_code,
                gray_mean=feat.gray_mean,
                gray_variance=feat.gray_variance,
                z_mean=float(z[0]),
                z_var=float(z[1]),
                step=attempt,
            )
        )

    return StationStepResult(
        station=station,
        name=name,
        cursor_before=cursor_before,
        cursor_after=cursor_after,
        scanned=len(window),
        valid=len(samples),
        unreadable=unreadable,
        samples=samples,
        grad_sum=grad_sum,
    )


def _step_loss_before(w0: np.ndarray, results: List[StationStepResult]) -> Optional[float]:
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for r in results:
        for s in r.samples:
            xs.append([s.z_mean, s.z_var])
            ys.append(s.label)
    if not xs:
        return None
    return bce_loss(w0, np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))


# ---------------------------------------------------------------------------
# 步协调器（原子提交）
# ---------------------------------------------------------------------------


def execute_step(session: Session) -> StepRecord:
    """执行一个同步步：两边并行各取一批 → 汇总梯度 → 一次提交。

    成功返回 StepRecord；任一工位中断则抛出 StationInterrupted，
    且会话的权重/步数/两边游标保持在步前。
    """
    with session.lock:
        if session.status == "completed":
            raise SessionCompleted(session.id)

        attempt = session.step + 1
        session.status = "running"
        w0 = session.weights.copy()  # 两边共同的步前权重快照
        cursors_before = list(session.cursor)

        # 两个 CPU 工位并行各读一份清单、各取一个相同上限的批次
        try:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="station") as pool:
                futures = [
                    pool.submit(_run_station, session, station, attempt, w0)
                    for station in range(2)
                ]
                # 按工位顺序收集；任一工位抛错都会在 shutdown(wait=True) 后传播
                results = [fut.result() for fut in futures]
        except StationInterrupted as exc:
            # —— 中断：不提交任何训练/取样状态，完整保留步前快照 ——
            session.status = "interrupted"
            session.last_error = {
                "type": "station_interrupted",
                "station": exc.station,
                "attempt_step": exc.attempt,
                "reason": exc.reason,
                "processed_before_interrupt": exc.processed,
                "state_before_step": {
                    "step": session.step,
                    "weights": weights_to_dict(w0),
                    "cursors": [
                        {"station": i, "position": cursors_before[i]} for i in range(2)
                    ],
                },
                "retry": f"POST /sessions/{session.id}/steps 重试第 {attempt} 步原批次",
            }
            # 仍在持锁：冻结一份完整会话快照给 409 响应。即便随后另一个并发
            # 请求把同一原步重试成功，本响应也只反映“这次中断停下时”的步前状态。
            exc.state_before = session.to_dict(include_history=False)
            raise

        # —— 两边都成功：汇总并提交 ——
        total_valid = sum(r.valid for r in results)
        total_unreadable = sum(len(r.unreadable) for r in results)
        loss_before = _step_loss_before(w0, results)

        if total_valid > 0:
            # 梯度按两批有效样本总数求平均（而非各批先平均）
            grad_sum_total = sum((r.grad_sum for r in results), start=np.zeros(3))
            grad_avg = grad_sum_total / float(total_valid)
            w1 = w0 - session.learning_rate * grad_avg
            gradient_dict = weights_to_dict(grad_avg)
            skipped_update = False
        else:
            # 两批都没有有效样本：权重不动，只推进取样位置
            w1 = w0.copy()
            grad_avg = None
            gradient_dict = None
            skipped_update = True

        # 提交权重与两边游标（唯一的状态提交点）
        session.weights = w1
        for i, result in enumerate(results):
            session.cursor[i] = result.cursor_after
        session.step = attempt
        for result in results:
            session.unreadable_log.extend(result.unreadable)
            session.sample_log.extend(result.samples)

        remaining = any(
            session.cursor[i] < len(session.entries[i]) for i in range(2)
        )
        session.status = "ready" if remaining else "completed"
        session.last_error = None

        record = StepRecord(
            step=attempt,
            batch_cap=session.batch_cap,
            learning_rate=session.learning_rate,
            weights_before=weights_to_dict(w0),
            weights_after=weights_to_dict(w1),
            total_valid=total_valid,
            total_unreadable=total_unreadable,
            skipped_update=skipped_update,
            loss_before=loss_before,
            gradient_averaged=gradient_dict,
            stations=results,
            committed_at=time.time(),
        )
        session.history.append(record)
        return record


def run_until_done(session: Session, max_steps: int = 1000) -> Dict[str, Any]:
    """连续执行步直到两份清单都取样完或达到上限；中断则立即停止并上报。

    并发语义（同一会话可被多个请求同时驱动）：

    - ``steps_executed`` **只统计本次调用实际提交的步**；别的请求提交的步不计入；
    - 发现清单已被取完（含被并发请求抢先取完最后一批）时**正常结束**，
      不再把 :class:`SessionCompleted` 抛成 500；
    - 中断立即停在中断步前，返回 409 语义的中断信息；
    - 返回里的完成标志、权重、游标、历史与回代评估，全部对应**本次连跑停下那一刻**
      在锁内冻结的会话快照；快照取完即释放锁，因此回代评估期间同一会话仍可继续提交训练步。
    """
    executed = 0
    interrupted: Optional[Dict[str, Any]] = None
    stop_reason = "completed"

    while executed < max_steps:
        try:
            execute_step(session)
        except StationInterrupted as exc:
            interrupted = {
                "station": exc.station,
                "attempt_step": exc.attempt,
                "reason": exc.reason,
            }
            stop_reason = "interrupted"
            break
        except SessionCompleted:
            # 清单已取完：可能是本调用刚提交完最后一批，也可能是并发请求抢先取完。
            # 两种情况都属于正常结束，而不是服务端错误。
            stop_reason = "completed"
            break
        executed += 1
    else:
        # while 条件耗尽 = 达到本次调用的 max_steps 上限
        stop_reason = "max_steps"

    # 在锁内冻结“本次连跑停下时”的完整进度快照（权重/游标/历史/坏图/样本日志），
    # 之后释放锁：回代评估不阻塞同一会话的后续训练步。
    with session.lock:
        snapshot = session.to_dict()
        weights_copy = session.weights.copy()
        samples_copy = list(session.sample_log)
        completed_now = session.status == "completed"
        if stop_reason == "max_steps" and completed_now:
            stop_reason = "completed"

    evaluation = _evaluate_samples(weights_copy, samples_copy)

    return {
        "steps_executed": executed,
        "completed": completed_now,
        "interrupted": interrupted is not None,
        "interruption": interrupted,
        "max_steps_reached": stop_reason == "max_steps",
        "session": snapshot,
        "evaluation": evaluation,
    }


def evaluate_session(session: Session) -> Optional[Dict[str, Any]]:
    """用当前权重在所有已提交的可读样本上做一次回代评估（演示模型是否学到）。

    只在取权重/样本快照时短暂持锁；numpy 计算在锁外进行，
    因此评估期间同一会话仍可由其他请求继续提交训练步。
    """
    with session.lock:
        weights_copy = session.weights.copy()
        samples_copy = list(session.sample_log)
    return _evaluate_samples(weights_copy, samples_copy)


def _evaluate_samples(
    weights: np.ndarray, samples: List[SampleRecord]
) -> Optional[Dict[str, Any]]:
    """对给定权重与样本快照做回代评估（纯计算，不触碰会话状态、不持锁）。"""
    if not samples:
        return None
    x = np.array([[s.z_mean, s.z_var] for s in samples], dtype=np.float64)
    y = np.array([s.label for s in samples], dtype=np.int64)
    p = predict_proba(weights, x)
    pred = (p >= 0.5).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    errors = [
        {
            "path": s.path,
            "filename": s.path.rsplit("/", 1)[-1],
            "label": int(s.label),
            "predicted": int(pred[i]),
            "probability_broken": round(float(p[i]), 6),
        }
        for i, s in enumerate(samples)
        if int(pred[i]) != int(y[i])
    ]
    return {
        "n_readable_samples": int(len(y)),
        "accuracy": round(float((pred == y).mean()), 6),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "misclassified": errors,
    }
