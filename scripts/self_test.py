#!/usr/bin/env python3
"""端到端自测：坏图处理 + 中断回滚重试 + FastAPI 路由（含 /docs 与 OpenAPI）。

直接运行（仓库根目录）：
    python scripts/self_test.py
依赖：fastapi uvicorn numpy pillow httpx（见 requirements.txt）。
可通过环境变量 SEAL_QC_DATA_DIR 指定样例目录；默认使用临时目录。

退出码 0 = 全部通过；非 0 = 有用例失败。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

# 让脚本无论从哪里启动都能 import 到仓库内的 app 包
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# 自测一律使用独立临时数据目录，避免污染仓库 ./data（除非外部已指定）
_DATA_DIR = os.environ.get("SEAL_QC_DATA_DIR") or tempfile.mkdtemp(prefix="sealqc-selftest-")
os.environ["SEAL_QC_DATA_DIR"] = _DATA_DIR


def main() -> int:
    failures: list[tuple[str, str]] = []
    passed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed
        if cond:
            passed += 1
            print(f"  PASS  {name}")
        else:
            failures.append((name, detail))
            print(f"  FAIL  {name}  :: {detail}")

    print(f"== 数据目录: {_DATA_DIR}")

    # 延迟导入，确保上面的环境变量先生效
    from app.demo import run_bad_images_demo, run_interrupt_retry_demo
    from app.engine import StationInterrupted, arm_fault, create_session, execute_step
    from app.model import weights_to_dict
    from app.imaging import UnreadableImageError, read_gray_features
    from app.samples import ensure_scenario
    from app.schemas import SessionCreate

    # ------------------------------------------------------------------
    # 1) 坏图内置场景（引擎编排，与 HTTP demo 同一代码路径）
    # ------------------------------------------------------------------
    print("\n[1] 坏图场景 run_bad_images_demo")
    bad = run_bad_images_demo(_DATA_DIR)

    pvc = [(item["step"], item["total_valid"]) for item in bad["per_step_valid_counts"]]
    check("各步有效样本数 = [(1,8),(2,4),(3,0),(4,8)]",
          pvc == [(1, 8), (2, 4), (3, 0), (4, 8)], f"实际 {pvc}")

    check("共 4 个提交步且最终 completed",
          bad["status"] == "completed" and bad["summary"]["committed_steps"] == 4,
          f"status={bad['status']} steps={bad['summary']['committed_steps']}")

    check("读不出的图共 12 张（每工位 6 张）并全部回传",
          len(bad["unreadable"]) == 12 and len(bad["unreadable_filenames"]) == 12,
          f"实际 {len(bad['unreadable'])}")

    expected_names = {
        "a_unread_notpng_01.png", "a_unread_trunc_01.png", "a_unread_empty_01.png",
        "a_unread_notpng_02.png", "a_unread_trunc_02.png", "a_unread_notpng_03.png",
        "b_unread_notpng_01.png", "b_unread_trunc_01.png", "b_unread_empty_01.png",
        "b_unread_trunc_02.png", "b_unread_notpng_02.png", "b_unread_trunc_03.png",
    }
    actual_names = set(bad["unreadable_filenames"])
    check("坏图文件名覆盖全部植入样例", expected_names.issubset(actual_names),
          f"缺少 {sorted(expected_names - actual_names)}")

    check("每条坏图记录都有非空原因且路径以 .png 结尾",
          all(u["reason"] and u["path"].endswith(".png") for u in bad["unreadable"]),
          str([(u["filename"], u["reason"]) for u in bad["unreadable"]][:3]))

    step3 = bad["steps"][2]
    check("第 3 步两批均无有效样本 -> skipped_update=True",
          step3["step"] == 3 and step3["total_valid"] == 0 and step3["skipped_update"] is True,
          str(step3.get("skipped_update")))

    w2_after = bad["steps"][1]["weights_after"]
    check("零有效步不改变权重（第2步后 == 第3步前 == 第3步后）",
          step3["weights_before"] == w2_after and step3["weights_after"] == w2_after,
          f"w2={w2_after} w3before={step3['weights_before']} w3after={step3['weights_after']}")

    final_w = bad["final_weights"]
    check("权重已从全 0 初始化发生更新",
          any(abs(final_w[k]) > 1e-9 for k in ("w_mean", "w_var", "bias")),
          str(final_w))

    acc = bad["evaluation"]["accuracy"]
    check(f"最终模型在 20 张可读样本上准确率 >= 0.9（实际 {acc}）", acc >= 0.9,
          f"confusion={bad['evaluation']['confusion']} errors={bad['evaluation']['misclassified']}")

    # 直接验证坏文件确实被图像层判为不可读，且缺失路径也走同一通道
    sample_bad_path = bad["unreadable"][0]["path"]
    try:
        read_gray_features(sample_bad_path)
        check("坏图路径调用 read_gray_features 抛 UnreadableImageError", False, "未抛异常")
    except UnreadableImageError as exc:
        check("坏图路径调用 read_gray_features 抛 UnreadableImageError",
              exc.path == sample_bad_path and bool(exc.reason), str(exc))

    try:
        read_gray_features(Path(_DATA_DIR) / "does_not_exist.png")
        check("缺失 PNG 抛 UnreadableImageError", False, "未抛异常")
    except UnreadableImageError as exc:
        check("缺失 PNG 抛 UnreadableImageError 且回传路径",
              "does_not_exist.png" in exc.path, str(exc))

    # 其余照片确实继续训练：第 4 步（在全坏窗口之后）仍有 8 个有效样本
    step4 = bad["steps"][3]
    check("全坏窗口之后的第 4 步继续训练且有效样本=8",
          step4["total_valid"] == 8 and step4["skipped_update"] is False,
          f"total_valid={step4['total_valid']}")

    # ------------------------------------------------------------------
    # 2) 中断重试内置场景（编排级核对）
    # ------------------------------------------------------------------
    print("\n[2] 中断重试场景 run_interrupt_retry_demo")
    ir = run_interrupt_retry_demo(_DATA_DIR)
    v = ir["verification"]
    for key in (
        "interrupt_was_raised",
        "weights_unchanged_after_interrupt",
        "cursors_unchanged_after_interrupt",
        "step_count_unchanged_after_interrupt",
        "retry_used_same_pre_step_weights_and_windows",
        "final_status_completed",
    ):
        check(f"verification.{key} == True", v.get(key) is True, f"value={v.get(key)!r}")
    check("中断工位=1 且发生在第 2 次尝试",
          v["interrupted_station"] == 1 and v["interrupted_attempt_step"] == 2, str(v))
    ir_pvc = [(item["step"], item["total_valid"]) for item in ir["per_step_valid_counts"]]
    check("中断场景各提交步有效数 = [(1,8),(2,8),(3,8)]",
          ir_pvc == [(1, 8), (2, 8), (3, 8)], f"实际 {ir_pvc}")
    phases = [t["phase"] for t in ir["timeline"]]
    check("时间线包含 中断失败 与 重试提交 两个阶段",
          "step_2_first_attempt_interrupted" in phases and "step_2_retry_committed" in phases,
          str(phases))

    # ------------------------------------------------------------------
    # 3) 引擎级精确复现：手动武装故障 -> 中断 -> 核心状态不变 -> 重试同窗口
    # ------------------------------------------------------------------
    print("\n[3] 引擎级中断回滚/重试")
    spec_ir = ensure_scenario(_DATA_DIR, "interrupt_retry")
    session = create_session(SessionCreate(
        manifests=spec_ir["manifests"], batch_cap=4, learning_rate=1.0, name="selftest-manual"
    ))
    r1 = execute_step(session)
    core_after_step1 = {
        "step": session.step,
        "weights": weights_to_dict(session.weights),
        "cursors": list(session.cursor),
    }
    check("手动流程第 1 步提交：step=1, 游标 [4,4]",
          session.step == 1 and session.cursor == [4, 4], str(session.cursor))

    fault_view = arm_fault(session, station=1, at_attempt=2, reason="selftest 注入")
    check("故障已武装到 station=1 attempt=2",
          fault_view["station"] == 1 and fault_view["at_attempt"] == 2 and fault_view["fired"] is False,
          str(fault_view))

    raised = None
    try:
        execute_step(session)
    except StationInterrupted as exc:
        raised = exc
    check("第 2 步首次尝试抛出 StationInterrupted(station=1, attempt=2)",
          raised is not None and raised.station == 1 and raised.attempt == 2,
          str(raised))

    check("中断后步数仍为 1", session.step == 1, f"step={session.step}")
    check("中断后两边游标仍为 [4,4]", session.cursor == [4, 4], str(session.cursor))
    check("中断后权重等于第 1 步后权重",
          weights_to_dict(session.weights) == core_after_step1["weights"], "")
    check("一次性故障已消耗（fired=True），重试不再中断",
          session.fault is not None and session.fault["fired"] is True, str(session.fault))
    check("会话状态标记为 interrupted", session.status == "interrupted", session.status)

    r2 = execute_step(session)  # 重试原步
    check("重试成功提交为第 2 步", r2.step == 2 and session.status in ("ready", "completed"),
          f"step={r2.step} status={session.status}")
    check("重试使用步前同一权重（weights_before 等于第1步后权重）",
          r2.weights_before == core_after_step1["weights"],
          f"{r2.weights_before} vs {core_after_step1['weights']}")
    check("重试两边窗口起点都是 4（与失败尝试同一批）",
          [s.cursor_before for s in r2.stations] == [4, 4],
          str([s.cursor_before for s in r2.stations]))
    check("重试第 2 步两批共 8 个有效样本", r2.total_valid == 8, f"total={r2.total_valid}")

    tail = execute_step(session)
    check("第 3 步后两份清单耗尽 -> completed",
          tail.step == 3 and session.status == "completed" and session.cursor == [12, 12],
          f"step={session.step} status={session.status} cursor={session.cursor}")

    # 持久故障（fire_once=False）应能重复触发
    session2 = create_session(SessionCreate(
        manifests=spec_ir["manifests"], batch_cap=4, learning_rate=1.0
    ))
    arm_fault(session2, station=0, at_attempt=1, fire_once=False, reason="persistent")
    for _ in range(2):
        try:
            execute_step(session2)
            check("持久故障每次尝试都中断", False, "未中断")
        except StationInterrupted:
            pass
    check("持久故障连续两次尝试均中断且状态始终步前（step=0, 游标[0,0]）",
          session2.step == 0 and session2.cursor == [0, 0] and session2.status == "interrupted",
          f"step={session2.step} cursor={session2.cursor}")

    # ------------------------------------------------------------------
    # 4) FastAPI 路由 / /docs / OpenAPI（TestClient 走完整 ASGI）
    # ------------------------------------------------------------------
    print("\n[4] FastAPI HTTP 接口（TestClient）")
    try:
        from fastapi.testclient import TestClient
        from app.main import app
    except ImportError as exc:
        check("TestClient 可用（安装 httpx）", False, f"ImportError: {exc}")
        _summary(passed, failures)
        return 1

    with TestClient(app) as client:
        r = client.get("/health")
        check("GET /health -> 200 status=ok", r.status_code == 200 and r.json().get("status") == "ok",
              f"{r.status_code} {r.text[:200]}")

        r = client.get("/docs")
        check("GET /docs -> 200 HTML Swagger 页面",
              r.status_code == 200 and "text/html" in r.headers.get("content-type", "")
              and b"swagger" in r.content.lower(), f"{r.status_code}")

        r = client.get("/openapi.json")
        paths = r.json().get("paths", {}) if r.status_code == 200 else {}
        check("OpenAPI 包含全部关键路径",
              all(p in paths for p in (
                  "/sessions", "/sessions/{session_id}/steps", "/sessions/{session_id}/run",
                  "/sessions/{session_id}/faults", "/sessions/{session_id}/interrupt",
                  "/demo/bad-images", "/demo/interrupt-retry", "/demo/scenarios", "/meta")),
              str(sorted(paths)))

        r = client.get("/demo/scenarios")
        check("GET /demo/scenarios 返回两个内置场景",
              r.status_code == 200 and len(r.json().get("scenarios", [])) == 2, r.text[:200])

        r = client.post("/demo/bad-images")
        check("POST /demo/bad-images -> 200 且回传 12 个坏文件名",
              r.status_code == 200 and len(r.json().get("unreadable_filenames", [])) == 12,
              f"{r.status_code} {r.text[:300]}")

        r = client.post("/demo/interrupt-retry")
        body = r.json() if r.status_code == 200 else {}
        check("POST /demo/interrupt-retry -> 200 且回滚/重试校验全 True",
              r.status_code == 200 and all(body.get("verification", {}).get(k) is True for k in (
                  "weights_unchanged_after_interrupt",
                  "cursors_unchanged_after_interrupt",
                  "retry_used_same_pre_step_weights_and_windows",
                  "final_status_completed")),
              f"{r.status_code} {r.text[:400]}")

        # 手工 API 流程：创建 -> 武装下一步中断 -> 步返回 409 -> 状态未变 -> 重试 200 -> run 完成
        r = client.post("/sessions", json={
            "manifests": spec_ir["manifests"], "batch_cap": 4, "learning_rate": 1.0,
        })
        check("POST /sessions -> 200", r.status_code == 200, f"{r.status_code} {r.text[:300]}")
        sid = r.json()["session_id"]

        r = client.post(f"/sessions/{sid}/faults", json={"station": 1})
        check("POST /faults 武装下一步(attempt=1)工位B中断 -> 200",
              r.status_code == 200 and r.json()["fault"]["at_attempt"] == 1, r.text[:300])

        r = client.post(f"/sessions/{sid}/steps")
        check("首次 POST /steps -> 409 station_interrupted",
              r.status_code == 409 and r.json()["detail"]["error"] == "station_interrupted"
              and r.json()["detail"]["attempt_step"] == 1, f"{r.status_code} {r.text[:400]}")

        st = client.get(f"/sessions/{sid}").json()
        check("409 后 GET 会话：step=0、权重全 0、游标 [0,0]、status=interrupted",
              st["step"] == 0 and all(abs(st["weights"][k]) < 1e-12 for k in ("w_mean", "w_var", "bias"))
              and [c["position"] for c in st["cursors"]] == [0, 0]
              and st["status"] == "interrupted", str({k: st.get(k) for k in ("step", "weights", "cursors", "status")}))

        r = client.post(f"/sessions/{sid}/steps")
        check("重试 POST /steps -> 200 且提交第 1 步、有效样本 8",
              r.status_code == 200 and r.json()["step"] == 1 and r.json()["total_valid"] == 8,
              f"{r.status_code} {r.text[:400]}")

        r = client.post(f"/sessions/{sid}/run", json={"max_steps": 10})
        check("POST /run -> 200 且跑完 3 步 completed",
              r.status_code == 200 and r.json()["completed"] is True and r.json()["session"]["step"] == 3,
              f"{r.status_code} {r.text[:300]}")

        # 便捷 /interrupt 接口（新会话）
        r = client.post("/sessions", json={"manifests": spec_ir["manifests"], "batch_cap": 4})
        sid2 = r.json()["session_id"]
        r = client.post(f"/sessions/{sid2}/interrupt", json={"station": 0})
        check("POST /interrupt 武装工位0 -> 200", r.status_code == 200, r.text[:200])
        r = client.post(f"/sessions/{sid2}/steps")
        check("被中断的步 -> 409 且 station=0",
              r.status_code == 409 and r.json()["detail"]["station"] == 0, f"{r.status_code}")
        r = client.post(f"/sessions/{sid2}/steps")
        check("中断后重试 -> 200", r.status_code == 200 and r.json()["step"] == 1, f"{r.status_code} {r.text[:200]}")

        # 参数校验
        r = client.post("/sessions", json={"manifests": spec_ir["manifests"][:1]})
        check("只给一份清单 -> 422", r.status_code == 422, f"{r.status_code}")

        bad_label_body = {
            "manifests": [
                {"name": "x", "entries": [{"path": "/data/x.png", "label": "未知标签"}]},
                spec_ir["manifests"][1],
            ]
        }
        r = client.post("/sessions", json=bad_label_body)
        check("非法标签 -> 422", r.status_code == 422, f"{r.status_code}")

        r = client.get("/sessions/does-not-exist")
        check("未知会话 GET -> 404", r.status_code == 404, f"{r.status_code}")
        r = client.post("/sessions/does-not-exist/steps")
        check("未知会话 STEP -> 404", r.status_code == 404, f"{r.status_code}")
        r = client.post("/sessions/does-not-exist/faults", json={"station": 0})
        check("未知会话 FAULTS -> 404", r.status_code == 404, f"{r.status_code}")

        # station_a/station_b 别名写法也应可用
        r = client.post("/sessions", json={
            "station_a": spec_ir["manifests"][0],
            "station_b": spec_ir["manifests"][1],
            "batch_cap": 2,
        })
        check("station_a/station_b 成对别名创建 -> 200", r.status_code == 200, f"{r.status_code} {r.text[:200]}")

    # ------------------------------------------------------------------
    # 5) 同一会话并发训练（真实线程并发；引擎锁是正确性的唯一保障）
    # ------------------------------------------------------------------
    print("\n[5] 同一会话并发：/run 抢跑最后一批、409 冻结快照、评估期续训")
    import threading

    from app.engine import run_until_done

    # 5.1 手动单步取最后一批 + 并发 /run：双方都不得 500，run 正常结束
    with TestClient(app) as client:
        r = client.post("/sessions", json={
            "manifests": spec_ir["manifests"], "batch_cap": 4, "learning_rate": 1.0})
        sid = r.json()["session_id"]
        client.post(f"/sessions/{sid}/steps")
        client.post(f"/sessions/{sid}/steps")  # 剩最后一批
        conc: dict = {}
        th1 = threading.Thread(target=lambda: conc.update(
            step=client.post(f"/sessions/{sid}/steps")))
        th2 = threading.Thread(target=lambda: conc.update(
            run=client.post(f"/sessions/{sid}/run", json={"max_steps": 10})))
        th1.start(); th2.start(); th1.join(); th2.join()
        check("最后一批并发：/steps 与 /run 都不返回 500",
              conc["step"].status_code != 500 and conc["run"].status_code != 500,
              f"{conc['step'].status_code} {conc['run'].status_code} {conc['run'].text[:200]}")
        run_body = conc["run"].json()
        check("并发 /run 正常 200 结束且 completed=true",
              conc["run"].status_code == 200 and run_body["completed"] is True,
              conc["run"].text[:200])
        check("并发 /run 的 steps_executed 只计本次调用提交的步（0 或 1）",
              run_body["steps_executed"] in (0, 1), str(run_body["steps_executed"]))
        check("并发 /run 快照为最终进度 step=3/游标[12,12]，回代评估 24 样本",
              run_body["session"]["step"] == 3
              and [c["position"] for c in run_body["session"]["cursors"]] == [12, 12]
              and run_body["evaluation"]["n_readable_samples"] == 24,
              str({k: run_body["session"][k] for k in ("step", "cursors")}))

        # 5.2 两个 /run 并发：不 500、步数分摊、停下快照一致
        r = client.post("/sessions", json={
            "manifests": spec_ir["manifests"], "batch_cap": 4})
        sid = r.json()["session_id"]
        conc = {}
        th1 = threading.Thread(target=lambda: conc.update(
            a=client.post(f"/sessions/{sid}/run", json={"max_steps": 10})))
        th2 = threading.Thread(target=lambda: conc.update(
            b=client.post(f"/sessions/{sid}/run", json={"max_steps": 10})))
        th1.start(); th2.start(); th1.join(); th2.join()
        ja, jb = conc["a"].json(), conc["b"].json()
        check("两个并发 /run 均为 200 且 steps_executed 之和=3",
              conc["a"].status_code == 200 and conc["b"].status_code == 200
              and ja["steps_executed"] + jb["steps_executed"] == 3,
              f"{ja.get('steps_executed')}+{jb.get('steps_executed')}")
        check("两个并发 /run 的完成标志/权重/游标/回代评估完全一致",
              ja["completed"] is True and jb["completed"] is True
              and ja["session"]["weights"] == jb["session"]["weights"]
              and ja["session"]["cursors"] == jb["session"]["cursors"]
              and ja["evaluation"] == jb["evaluation"], "快照不一致")

        # 5.3 中断 409 冻结步前快照：并发重试成功也不污染 409 内容
        r = client.post("/sessions", json={
            "manifests": spec_ir["manifests"], "batch_cap": 4})
        sid = r.json()["session_id"]
        client.post(f"/sessions/{sid}/faults", json={"station": 1, "at_attempt": 1})
        conc = {}
        first_done = threading.Event()

        def _first() -> None:
            conc["first"] = client.post(f"/sessions/{sid}/steps")
            first_done.set()

        def _retry() -> None:
            first_done.wait(timeout=15)
            time.sleep(0.05)
            conc["retry"] = client.post(f"/sessions/{sid}/steps")

        th1 = threading.Thread(target=_first)
        th2 = threading.Thread(target=_retry)
        th1.start(); th2.start(); th1.join(); th2.join()
        first, retry = conc["first"], conc["retry"]
        check("并发中断/重试：首次 409、重试 200",
              first.status_code == 409 and retry.status_code == 200
              and retry.json()["step"] == 1,
              f"{first.status_code} {retry.status_code}")
        frozen = first.json()["detail"]["session_state"]
        check("409 冻结快照停在中断步前（step=0/游标[0,0]/权重全 0），不受重试影响",
              frozen["step"] == 0
              and [c["position"] for c in frozen["cursors"]] == [0, 0]
              and all(abs(frozen["weights"][k]) < 1e-12
                      for k in ("w_mean", "w_var", "bias")),
              json.dumps({k: frozen.get(k) for k in ("step", "cursors", "weights")}))
        live = client.get(f"/sessions/{sid}").json()
        check("实时会话已被重试推进到 step=1/游标[4,4]（与冻结快照并存）",
              live["step"] == 1
              and [c["position"] for c in live["cursors"]] == [4, 4],
              f"step={live['step']} cursors={[c['position'] for c in live['cursors']]}")

    # 5.4 引擎级：回代评估在锁外，评估期间同一会话可继续提交训练步
    import app.engine as engine_mod
    session_c = create_session(SessionCreate(
        manifests=spec_ir["manifests"], batch_cap=4, learning_rate=1.0, name="selftest-conc-eval"))
    execute_step(session_c)  # 先有 1 步样本
    eval_started = threading.Event()
    release_eval = threading.Event()
    _orig_eval = engine_mod._evaluate_samples

    def _slow_eval(weights, samples):
        eval_started.set()
        release_eval.wait(timeout=15)
        return _orig_eval(weights, samples)

    engine_mod._evaluate_samples = _slow_eval
    run_holder: dict = {}
    try:
        th = threading.Thread(target=lambda: run_holder.update(
            body=run_until_done(session_c, max_steps=1)))
        th.start()
        check("等待 /run 进入回代评估", eval_started.wait(timeout=15), "评估未开始")
        rec = execute_step(session_c)  # 评估期间抢锁续训
        check("回代评估期间另一请求成功提交后续训练步（step=3 并 completed）",
              rec.step == 3 and session_c.status == "completed",
              f"step={rec.step} status={session_c.status}")
        release_eval.set()
        th.join(timeout=15)
        check("评估中的 /run 线程正常结束", not th.is_alive(), "线程卡住")
    finally:
        engine_mod._evaluate_samples = _orig_eval
    body_c = run_holder["body"]
    check("/run 快照停在评估前 step=2，评估基于停下时权重/样本",
          body_c["session"]["step"] == 2
          and body_c["evaluation"]["n_readable_samples"]
          == body_c["session"]["totals"]["valid_samples"]
          and body_c["steps_executed"] == 1,
          f"snapshot_step={body_c['session']['step']} executed={body_c['steps_executed']}")

    return _summary(passed, failures)


def _summary(passed: int, failures: list[tuple[str, str]]) -> int:
    print("\n" + "=" * 72)
    if failures:
        print(f"自测未通过：{passed} passed, {len(failures)} failed")
        for name, detail in failures:
            print(f"  - {name} :: {detail}")
        return 1
    print(f"自测全部通过：{passed} 项检查 OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
