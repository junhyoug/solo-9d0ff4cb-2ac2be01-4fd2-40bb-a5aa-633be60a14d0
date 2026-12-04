#!/usr/bin/env python3
"""并发回归测试（真实 uvicorn + httpx 线程并发 + 引擎级并发）。

覆盖本次修复的三类缺陷：

A. 手动单步恰好取完最后一批时，并发 ``/run`` 不再 500：
   清单取完即正常结束；``steps_executed`` 只计本次调用自己提交的步。
B. ``/steps`` 中断的 409 回传中断瞬间锁内冻结的步前快照：
   即使另一个请求已把同一原步重试成功，409 里的权重/游标仍停在中断步前。
C. ``/run`` 的结束标志、权重、游标、历史、回代评估都对应本次连跑停下时的进度；
   回代评估在锁外进行，评估期间同一会话仍可提交后续训练步。

直接运行（仓库根目录，依赖已装在 /tmp/pylibs 时）：
    PYTHONPATH=/tmp/pylibs python3 scripts/concurrency_test.py
退出码 0 = 全部通过。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = os.environ.get("SEAL_QC_DATA_DIR") or tempfile.mkdtemp(prefix="sealqc-conc-")
os.environ["SEAL_QC_DATA_DIR"] = DATA_DIR
PORT = int(os.environ.get("SEAL_QC_CONC_PORT", "8765"))
BASE_URL = f"http://127.0.0.1:{PORT}"

failures: list[tuple[str, str]] = []
passed = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global passed
    if cond:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failures.append((name, detail))
        print(f"  FAIL  {name}  :: {detail}")


def wait_health(client: httpx.Client, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if client.get("/health").status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise RuntimeError("服务未在规定时间内就绪")


def start_server() -> subprocess.Popen:
    env = dict(os.environ)
    env["SEAL_QC_DATA_DIR"] = DATA_DIR
    env["PYTHONPATH"] = "/tmp/pylibs"
    log = open("/tmp/sealqc-conc-uvicorn.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    return proc


def main() -> int:
    # 先准备好内置样例清单（容器外本机路径）
    from app.samples import ensure_scenario
    spec = ensure_scenario(DATA_DIR, "interrupt_retry")  # 12 条/工位, cap=4 -> 3 步
    manifests = spec["manifests"]

    proc = start_server()
    try:
        with httpx.Client(base_url=BASE_URL, timeout=30.0) as client:
            wait_health(client)
            print(f"== 数据目录: {DATA_DIR}  服务: {BASE_URL}")

            # ----------------------------------------------------------
            # A1) 最后一批：/steps 与 /run 并发，均不得 500
            # ----------------------------------------------------------
            print("\n[A1] 手动单步取最后一批 + 并发 /run")
            sid = client.post("/sessions", json={
                "manifests": manifests, "batch_cap": 4}).json()["session_id"]
            client.post(f"/sessions/{sid}/steps")
            client.post(f"/sessions/{sid}/steps")  # 已提交 2 步，只剩最后一批
            out: dict[str, httpx.Response] = {}
            t1 = threading.Thread(target=lambda: out.update(
                step=client.post(f"/sessions/{sid}/steps")))
            t2 = threading.Thread(target=lambda: out.update(
                run=client.post(f"/sessions/{sid}/run", json={"max_steps": 10})))
            t1.start(); t2.start(); t1.join(); t2.join()
            step_resp, run_resp = out["step"], out["run"]
            print(f"  /steps={step_resp.status_code} /run={run_resp.status_code}")
            check("并发结束时两个请求都不返回 500",
                  step_resp.status_code != 500 and run_resp.status_code != 500,
                  f"step={step_resp.status_code} run={run_resp.status_code} {run_resp.text[:200]}")
            check("/run 为 200 且 completed=true",
                  run_resp.status_code == 200 and run_resp.json()["completed"] is True,
                  run_resp.text[:200])
            rb = run_resp.json()
            check("/run steps_executed 只计本次调用提交的步（0 或 1）",
                  rb["steps_executed"] in (0, 1), str(rb["steps_executed"]))
            check("/run 快照停在 completed：step=3、游标 [12,12]",
                  rb["session"]["step"] == 3
                  and [c["position"] for c in rb["session"]["cursors"]] == [12, 12]
                  and rb["session"]["status"] == "completed",
                  json.dumps({k: rb["session"][k] for k in ("step", "cursors", "status")}))
            check("/run 回代评估与快照一致（24 个可读样本）",
                  rb["evaluation"] is not None
                  and rb["evaluation"]["n_readable_samples"] == 24
                  and len(rb["session"]["history"]) == 3,
                  json.dumps(rb.get("evaluation"))[:200])
            final_state = client.get(f"/sessions/{sid}").json()
            check("会话最终 step=3、历史 3 条、权重非初始值",
                  final_state["step"] == 3 and len(final_state["history"]) == 3
                  and any(abs(v) > 1e-9 for v in final_state["weights"].values()),
                  json.dumps({k: final_state[k] for k in ("step", "weights")}))

            # ----------------------------------------------------------
            # A2) 两个 /run 并发：步数分摊、合计 3、都不 500
            # ----------------------------------------------------------
            print("\n[A2] 两个并发 /run 跑到完成")
            sid = client.post("/sessions", json={
                "manifests": manifests, "batch_cap": 4}).json()["session_id"]
            out = {}
            t1 = threading.Thread(target=lambda: out.update(
                a=client.post(f"/sessions/{sid}/run", json={"max_steps": 10})))
            t2 = threading.Thread(target=lambda: out.update(
                b=client.post(f"/sessions/{sid}/run", json={"max_steps": 10})))
            t1.start(); t2.start(); t1.join(); t2.join()
            ra, rb2 = out["a"], out["b"]
            check("两个 /run 均为 200（无 500）",
                  ra.status_code == 200 and rb2.status_code == 200,
                  f"{ra.status_code} {rb2.status_code} {ra.text[:150]} {rb2.text[:150]}")
            ja, jb = ra.json(), rb2.json()
            check("两个 /run 的 steps_executed 之和 = 总会话步数 3",
                  ja["steps_executed"] + jb["steps_executed"] == 3,
                  f"{ja['steps_executed']} + {jb['steps_executed']}")
            check("两个 /run 都报告 completed=true 且快照 step=3/游标[12,12]",
                  ja["completed"] is True and jb["completed"] is True
                  and ja["session"]["step"] == jb["session"]["step"] == 3
                  and [c["position"] for c in ja["session"]["cursors"]] == [12, 12]
                  and [c["position"] for c in jb["session"]["cursors"]] == [12, 12],
                  f"{ja['session']['step']} {jb['session']['step']}")
            check("两个 /run 快照中的最终权重完全一致",
                  ja["session"]["weights"] == jb["session"]["weights"],
                  f"{ja['session']['weights']} vs {jb['session']['weights']}")
            check("两个 /run 的回代评估一致（同一份停下时权重/样本）",
                  ja["evaluation"] == jb["evaluation"],
                  f"{ja.get('evaluation')} vs {jb.get('evaluation')}")

            # 已完成会话上再调 /run：正常 200 结束，steps_executed=0
            r = client.post(f"/sessions/{sid}/run", json={"max_steps": 10})
            check("已完成会话再 /run -> 200、steps_executed=0、completed=true",
                  r.status_code == 200 and r.json()["steps_executed"] == 0
                  and r.json()["completed"] is True, r.text[:200])

            # ----------------------------------------------------------
            # B) 中断 409 的冻结快照：并发重试成功后，409 仍是步前状态
            # ----------------------------------------------------------
            print("\n[B] /steps 409 冻结步前快照（并发重试已成功）")
            sid = client.post("/sessions", json={
                "manifests": manifests, "batch_cap": 4}).json()["session_id"]
            client.post(f"/sessions/{sid}/faults", json={"station": 1, "at_attempt": 1})
            out = {}
            first_done = threading.Event()

            def first_call() -> None:
                out["first"] = client.post(f"/sessions/{sid}/steps")
                first_done.set()

            def retry_call() -> None:
                first_done.wait(timeout=15)  # 等 409 已产生、一次性故障已消耗
                # 再稍微等一会，确保 409 响应体的构建与重试在时间上交叠
                time.sleep(0.05)
                out["retry"] = client.post(f"/sessions/{sid}/steps")

            t1 = threading.Thread(target=first_call)
            t2 = threading.Thread(target=retry_call)
            t1.start(); t2.start(); t1.join(); t2.join()
            first, retry = out["first"], out["retry"]
            check("首次尝试 -> 409 station_interrupted",
                  first.status_code == 409
                  and first.json()["detail"]["error"] == "station_interrupted",
                  f"{first.status_code} {first.text[:200]}")
            check("并发重试 -> 200 且提交第 1 步",
                  retry.status_code == 200 and retry.json()["step"] == 1,
                  f"{retry.status_code} {retry.text[:200]}")
            frozen = first.json()["detail"]["session_state"]
            check("409 冻结快照停在中断步前：step=0、游标[0,0]、status=interrupted",
                  frozen["step"] == 0
                  and [c["position"] for c in frozen["cursors"]] == [0, 0]
                  and frozen["status"] == "interrupted",
                  json.dumps({k: frozen.get(k) for k in ("step", "cursors", "status")}))
            check("409 冻结快照的权重仍是步前全 0（未被重试污染）",
                  all(abs(frozen["weights"][k]) < 1e-12
                      for k in ("w_mean", "w_var", "bias")),
                  json.dumps(frozen["weights"]))
            live = client.get(f"/sessions/{sid}").json()
            check("实时会话已前进到重试后的 step=1、游标[4,4]（与 409 冻结快照并存）",
                  live["step"] == 1
                  and [c["position"] for c in live["cursors"]] == [4, 4],
                  json.dumps({k: live.get(k) for k in ("step", "cursors")}))

            # 持久故障（fire_once=false）下，连续两次中断的 409 都应冻结各自的步前状态
            sid = client.post("/sessions", json={
                "manifests": manifests, "batch_cap": 4}).json()["session_id"]
            client.post(f"/sessions/{sid}/faults",
                        json={"station": 0, "at_attempt": 1, "fire_once": False})
            r1 = client.post(f"/sessions/{sid}/steps")
            r2 = client.post(f"/sessions/{sid}/steps")
            check("持久故障两次尝试都返回 409",
                  r1.status_code == 409 and r2.status_code == 409,
                  f"{r1.status_code} {r2.status_code}")
            check("两次 409 的冻结快照均为 step=0/游标[0,0]",
                  all(r.json()["detail"]["session_state"]["step"] == 0
                      and [c["position"] for c in
                           r.json()["detail"]["session_state"]["cursors"]] == [0, 0]
                      for r in (r1, r2)),
                  "快照被后续尝试污染")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    # ----------------------------------------------------------
    # C) 引擎级：回代评估在锁外，评估期间同一会话可继续提交训练步
    # ----------------------------------------------------------
    print("\n[C] 引擎级：/run 回代评估期间可并发续训")
    import app.engine as engine
    from app.engine import create_session, execute_step, weights_to_dict
    from app.schemas import SessionCreate

    session = create_session(SessionCreate(
        manifests=manifests, batch_cap=4, learning_rate=1.0, name="conc-eval"))
    # 先提交 1 步，让样本日志非空
    execute_step(session)
    step_at_start = session.step
    assert session.status == "ready"  # 12 条/工位、cap=4，共 3 步，还剩 2 步

    eval_started = threading.Event()
    release_eval = threading.Event()
    original_evaluate = engine._evaluate_samples

    def slow_evaluate(weights, samples):  # type: ignore[no-untyped-def]
        eval_started.set()
        release_eval.wait(timeout=15)
        return original_evaluate(weights, samples)

    engine._evaluate_samples = slow_evaluate
    try:
        run_result: dict = {}

        def run_call() -> None:
            # 只让本次连跑提交 1 步就停下（清单尚未耗尽），随即进入被放慢的回代评估
            run_result["body"] = engine.run_until_done(session, max_steps=1)

        t = threading.Thread(target=run_call)
        t.start()
        check("等待 /run 进入回代评估阶段", eval_started.wait(timeout=15), "评估未开始")
        # 评估期间尝试再提交一个训练步：必须能拿到锁并成功
        # （/run 自己已在评估前提交了第 2 步，所以这里提交的是第 3 步）
        record = execute_step(session)
        check("回代评估期间另一请求成功提交后续训练步",
              record.step == step_at_start + 2 and session.status == "completed",
              f"record.step={record.step} status={session.status}")
        release_eval.set()
        t.join(timeout=15)
        check("/run 线程正常结束", not t.is_alive(), "线程仍卡住")
    finally:
        engine._evaluate_samples = original_evaluate

    body = run_result["body"]
    check("/run 本次只提交 1 步（max_steps=1）且尚未 completed",
          body["steps_executed"] == 1 and body["completed"] is False
          and body["max_steps_reached"] is True,
          f"executed={body['steps_executed']} completed={body['completed']}")
    check("/run 评估基于停下时快照：样本数与快照 totals 一致",
          body["evaluation"]["n_readable_samples"]
          == body["session"]["totals"]["valid_samples"],
          f"eval={body['evaluation']['n_readable_samples']} "
          f"snapshot={body['session']['totals']['valid_samples']}")
    check("/run 快照停在 step=2；实时会话已被评估期间的并发步推进到 step=3",
          body["session"]["step"] == 2 and session.step == 3,
          f"snapshot={body['session']['step']} live={session.step}")
    check("/run 快照权重是停下时的权重，与并发续训后的实时权重不同",
          body["session"]["weights"] != engine.weights_to_dict(session.weights),
          "快照意外等于实时权重")
    check("实时会话最终 completed、游标 [12,12]",
          session.status == "completed" and session.cursor == [12, 12],
          f"status={session.status} cursor={session.cursor}")

    print("\n" + "=" * 72)
    if failures:
        print(f"并发回归未通过：{passed} passed, {len(failures)} failed")
        for name, detail in failures:
            print(f"  - {name} :: {detail}")
        return 1
    print(f"并发回归全部通过：{passed} 项检查 OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
