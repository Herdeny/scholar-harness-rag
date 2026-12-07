"""持久化 JSONL 检查点：以预测记录为提交依据，恢复轨迹并跳过已完成题目。"""

import json
import os
from pathlib import Path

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


def prediction_trace(prediction):
    """优先保存完整 TurnTrace；旧 B1/B2 检查点仍可按原始步骤恢复。"""
    return prediction.metadata.get("turn_trace") or {
        "qid": prediction.qid, "steps": prediction.metadata.get("trace", [])}


def prepare_run(output_dir, manifest):
    """检查运行参数一致性，恢复预测与一题一条的已提交轨迹。"""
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
        saved = {"settings": manifest}
        path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    predictions = load_predictions(output_dir / "predictions.jsonl")
    # 预测内也保存轨迹，因此可重建轨迹文件，清除崩溃留下的孤立或半条轨迹。
    with (output_dir / "traces.jsonl").open("w", encoding="utf-8") as handle:
        for p in predictions:
            append_jsonl(handle, prediction_trace(p))
    return predictions
