"""
Phase5 正式实验执行脚本（分批运行）。

功能：
1) 修复当前仓库目录结构与导入路径（config/model/experiments）不一致的问题；
2) 按批次执行正式实验（A/B）；
3) 生成每批 run_manifest.json；
4) 合并跨批次 cross_scenario_summary.csv；
5) 生成运行日志摘要。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType
import importlib.util

import pandas as pd


# 正式实验固定参数
T_STEPS = 1000
N_AGENTS = 200
N_RUNS = 30
BASE_SEED = 42
N_JOBS = 4

BATCH_SCENARIOS = {
    "batchA": ["baseline", "algo_alpha_0.2", "algo_alpha_0.5", "algo_alpha_0.8"],
    "batchB": ["aigc_shock", "dec_intervention"],
}


def _ensure_package(name: str, package_path: Path) -> None:
    """在sys.modules注册一个轻量包对象。"""
    if name in sys.modules:
        return
    module = ModuleType(name)
    module.__path__ = [str(package_path)]  # type: ignore[attr-defined]
    sys.modules[name] = module


def _load_module(module_name: str, file_path: Path) -> None:
    """从指定文件路径加载模块到sys.modules。"""
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法为 {module_name} 创建模块规格: {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)


def bootstrap_import_aliases(project_root: Path) -> None:
    """
    将 phaseX 目录桥接为 config/model/experiments 命名空间。
    """
    _ensure_package("config", project_root / "config")
    _ensure_package("model", project_root / "model")
    _ensure_package("experiments", project_root / "experiments")

    # config
    _load_module(
        "config.simulation_config",
        project_root / "phase1-phase2" / "simulation_config.py",
    )

    # model: 基础模块（阶段1-2）
    _load_module("model.utils", project_root / "phase1-phase2" / "utils.py")
    _load_module("model.human_agent", project_root / "phase1-phase2" / "human_agent.py")
    _load_module("model.network", project_root / "phase1-phase2" / "network.py")
    _load_module("model.content", project_root / "phase1-phase2" / "content.py")

    # model: 核心交互与引擎（阶段3-4）
    _load_module("model.platform_actant", project_root / "phase3-4" / "platform_actant.py")
    _load_module("model.metrics", project_root / "phase3-4" / "metrics.py")
    _load_module("model.data_recorder", project_root / "phase3-4" / "data_recorder.py")
    _load_module("model.interactions", project_root / "phase3-4" / "interactions.py")
    _load_module("model.engine", project_root / "phase3-4" / "engine.py")

    # experiments（阶段5）
    _load_module("experiments.scenarios", project_root / "phase5" / "scenarios.py")
    _load_module("experiments.batch_runner", project_root / "phase5" / "batch_runner.py")


def _validate_batch_output(batch_dir: Path, expected_scenarios: list[str]) -> None:
    """校验批次最小输出完整性。"""
    cross = batch_dir / "cross_scenario_summary.csv"
    if not cross.exists():
        raise FileNotFoundError(f"缺少跨场景汇总文件: {cross}")

    cross_df = pd.read_csv(cross)
    if len(cross_df) != len(expected_scenarios):
        raise ValueError(
            f"{cross.name} 行数异常: 期望 {len(expected_scenarios)}，实际 {len(cross_df)}"
        )

    required = {
        "scenario_name",
        "n_runs",
        "T",
        "N",
        "alpha",
        "smi_final_mean",
        "smi_onset_median",
        "mean_elapsed_s",
    }
    missing_cols = sorted(required - set(cross_df.columns))
    if missing_cols:
        raise ValueError(f"{cross.name} 缺少核心列: {missing_cols}")

    for s in expected_scenarios:
        scenario_dir = batch_dir / s
        for rel in ("aggregated_metrics.csv", "summary.json"):
            p = scenario_dir / rel
            if not p.exists():
                raise FileNotFoundError(f"缺少场景文件: {p}")


def _write_manifest(
    batch_dir: Path,
    batch_name: str,
    scenario_names: list[str],
    started_at: str,
    ended_at: str,
    elapsed_seconds: float,
) -> Path:
    """写入 run_manifest.json。"""
    manifest = {
        "batch_name": batch_name,
        "scenario_names": scenario_names,
        "started_at": started_at,
        "ended_at": ended_at,
        "elapsed_seconds": elapsed_seconds,
        "parameters": {
            "T": T_STEPS,
            "N": N_AGENTS,
            "n_runs": N_RUNS,
            "seed": BASE_SEED,
            "n_jobs": N_JOBS,
        },
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
    }
    path = batch_dir / "run_manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return path


def _run_single_batch(
    all_scenarios: list,
    batch_name: str,
    scenario_names: list[str],
    output_root: Path,
) -> dict:
    """执行单个批次并落盘。"""
    from experiments.batch_runner import BatchRunner

    scenario_map = {s.name: s for s in all_scenarios}
    scenarios = [scenario_map[name] for name in scenario_names]

    batch_dir = output_root / batch_name
    runner = BatchRunner(output_dir=str(batch_dir), snapshot_interval=100)

    started_dt = datetime.now()
    started_at = started_dt.isoformat(timespec="seconds")
    print(f"\n{'=' * 70}")
    print(f"[{batch_name}] 开始: {started_at} | 场景数={len(scenarios)} | n_jobs={N_JOBS}")
    print(f"{'=' * 70}")

    all_results = runner.run_all(scenarios, n_jobs=N_JOBS, verbose=True)
    runner.save_results(all_results)
    runner.save_pickle(all_results, filename="all_results.pkl")

    ended_dt = datetime.now()
    ended_at = ended_dt.isoformat(timespec="seconds")
    elapsed_seconds = (ended_dt - started_dt).total_seconds()

    _validate_batch_output(batch_dir, scenario_names)
    manifest_path = _write_manifest(
        batch_dir=batch_dir,
        batch_name=batch_name,
        scenario_names=scenario_names,
        started_at=started_at,
        ended_at=ended_at,
        elapsed_seconds=elapsed_seconds,
    )

    print(
        f"[{batch_name}] 完成: {elapsed_seconds:.1f}s, "
        f"输出目录: {batch_dir}, manifest: {manifest_path.name}"
    )
    return {
        "batch_name": batch_name,
        "batch_dir": batch_dir,
        "started_at": started_at,
        "ended_at": ended_at,
        "elapsed_seconds": elapsed_seconds,
        "scenario_names": scenario_names,
    }


def _merge_cross_batch_summaries(output_root: Path, batch_dirs: list[Path], run_tag: str) -> Path:
    """合并批次A/B的跨场景汇总。"""
    frames = []
    for d in batch_dirs:
        csv_path = d / "cross_scenario_summary.csv"
        df = pd.read_csv(csv_path)
        df.insert(0, "batch_name", d.name)
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    merged_path = output_root / f"{run_tag}_all_cross_scenario_summary.csv"
    merged.to_csv(merged_path, index=False)
    return merged_path


def _write_run_log(output_root: Path, run_tag: str, batch_records: list[dict], merged_path: Path) -> Path:
    """写入运行日志摘要。"""
    total_elapsed = sum(r["elapsed_seconds"] for r in batch_records)
    log_path = output_root / f"{run_tag}_run_log.md"

    lines = [
        "# Phase5 正式实验运行日志",
        "",
        f"- run_tag: `{run_tag}`",
        f"- 总耗时（秒）: `{total_elapsed:.1f}`",
        f"- 合并汇总文件: `{merged_path}`",
        "",
        "## 批次记录",
    ]
    for r in batch_records:
        lines.extend(
            [
                f"- `{r['batch_name']}`",
                f"  - started_at: `{r['started_at']}`",
                f"  - ended_at: `{r['ended_at']}`",
                f"  - elapsed_seconds: `{r['elapsed_seconds']:.1f}`",
                f"  - scenarios: `{', '.join(r['scenario_names'])}`",
                f"  - output_dir: `{r['batch_dir']}`",
            ]
        )

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return log_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase5 正式实验批量执行")
    parser.add_argument(
        "--output-root",
        default="output/phase5_official",
        help="正式实验根目录（默认：output/phase5_official）",
    )
    parser.add_argument(
        "--batches",
        default="batchA,batchB",
        help="要执行的批次，逗号分隔（batchA,batchB）",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="指定运行标签（用于分批续跑同一批次目录）",
    )
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="执行完成后强制合并跨批次汇总并写运行日志",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    bootstrap_import_aliases(project_root)

    from experiments.scenarios import build_all_scenarios

    run_tag = args.run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = (project_root / args.output_root / run_tag).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    print("Phase5 正式实验启动")
    print(f"run_tag={run_tag}")
    print(f"output_root={output_root}")
    print(
        f"global_params: T={T_STEPS}, N={N_AGENTS}, n_runs={N_RUNS}, "
        f"seed={BASE_SEED}, n_jobs={N_JOBS}"
    )

    selected_batches = [b.strip() for b in args.batches.split(",") if b.strip()]
    invalid = [b for b in selected_batches if b not in BATCH_SCENARIOS]
    if invalid:
        raise ValueError(f"未知批次: {invalid}，可选: {list(BATCH_SCENARIOS.keys())}")

    all_scenarios = build_all_scenarios(T=T_STEPS, N=N_AGENTS, seed=BASE_SEED, n_runs=N_RUNS)

    batch_records: list[dict] = []
    for batch_name in selected_batches:
        rec = _run_single_batch(
            all_scenarios=all_scenarios,
            batch_name=batch_name,
            scenario_names=BATCH_SCENARIOS[batch_name],
            output_root=output_root,
        )
        batch_records.append(rec)

    should_finalize = args.finalize or set(selected_batches) == set(BATCH_SCENARIOS.keys())
    if should_finalize:
        all_batch_dirs = [output_root / name for name in BATCH_SCENARIOS.keys()]
        for d in all_batch_dirs:
            if not (d / "cross_scenario_summary.csv").exists():
                raise FileNotFoundError(
                    f"无法finalize：缺少批次结果 {d / 'cross_scenario_summary.csv'}"
                )

        merged_path = _merge_cross_batch_summaries(
            output_root=output_root,
            batch_dirs=all_batch_dirs,
            run_tag=run_tag,
        )

        # 补齐日志所需的批次记录（兼容分批执行）
        if len(batch_records) < len(BATCH_SCENARIOS):
            for name in BATCH_SCENARIOS:
                if name in {r["batch_name"] for r in batch_records}:
                    continue
                batch_records.append(
                    {
                        "batch_name": name,
                        "batch_dir": output_root / name,
                        "started_at": "N/A",
                        "ended_at": "N/A",
                        "elapsed_seconds": 0.0,
                        "scenario_names": BATCH_SCENARIOS[name],
                    }
                )

        log_path = _write_run_log(
            output_root=output_root,
            run_tag=run_tag,
            batch_records=batch_records,
            merged_path=merged_path,
        )

        print("\n" + "█" * 70)
        print("Phase5 正式实验全部完成")
        print(f"合并汇总: {merged_path}")
        print(f"运行日志: {log_path}")
        print("█" * 70)
    else:
        print("\n" + "█" * 70)
        print("阶段批次执行完成（未finalize）")
        print(f"run_tag: {run_tag}")
        print("█" * 70)


if __name__ == "__main__":
    main()
