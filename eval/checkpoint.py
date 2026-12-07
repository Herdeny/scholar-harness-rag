"""持久化 JSONL 检查点：预测行为提交依据，恢复时重建对应轨迹并复用预算账本。"""

import json
import os
from pathlib import Path
import uuid

from scholar_harness.contracts import EvalPrediction


def append_jsonl(handle, record):
    """写入一条完整记录并刷新到磁盘，使已完成题可在进程中断后保留。"""
    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def load_predictions(path):
    """加载已提交预测；丢弃末尾未完成的写入，完整坏行或重复 qid 则报错。"""
    if not path.exists():
        return []
    predictions = []
    # 换行符是单条预测写完的标记；只截去最后一条未完成的记录。
    with path.open("rb+") as handle:
        while line := handle.readline():
            if not line.endswith(b"\n"):
                handle.truncate(handle.tell() - len(line))
                break
            predictions.append(EvalPrediction.model_validate_json(line))
    if len({p.qid for p in predictions}) != len(predictions):
        raise ValueError("Duplicate qids in prediction checkpoint")
    return predictions


def prepare_run(output_dir, manifest, client):
    """检查运行参数一致性，恢复 guard_run_id、预测与一题一条的已提交轨迹。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "run.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["settings"] != manifest:
            raise ValueError("Resume settings differ from run.json; choose a new output directory")
    else:
        if (output_dir / "predictions.jsonl").exists():
            raise ValueError("Prediction checkpoint has no run.json manifest")
        saved = {"settings": manifest, "guard_run_id": uuid.uuid4().hex}
        path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    # 复用同一 guard_run_id，使崩溃前的花费和未结算预留继续占用运行预算。
    client.guard.run_id = saved["guard_run_id"]
    predictions = load_predictions(output_dir / "predictions.jsonl")
    # 预测内也保存轨迹，因此可重建轨迹文件，清除崩溃留下的孤立或半条轨迹。
    with (output_dir / "traces.jsonl").open("w", encoding="utf-8") as handle:
        for p in predictions:
            append_jsonl(handle, {"qid": p.qid, "steps": p.metadata.get("trace", [])})
    return predictions
