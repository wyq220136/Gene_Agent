# 真机与仿真统一失败报告

## 使用入口

真机默认运行入口已经自动接入，无需增加参数。先读本轮 `summary.json` 的 `failure`，再沿 `failure_index.json` 的 `primary_error_id` 查原始证据。旧 `task_result.json`、`first_failure`、规划结果和执行报告保留，不改写旧接口或操作结论。

实现位于 `gene_agent/feedback/failure_contract.py`、`failure_archive.py`，由 `realworld_diagnostics.py` 和 `curobo_log_policy.py` 调用。标准契约为 `gene_agent.sim_real_failure.v1`。同一适配器可只读解析已有仿真 raw cuRobo、公共 MotionResult 和阶段嵌套 JSON；不需要修改正在运行的仿真实验。

## 固定输出

```text
<run>/
  summary.json                    # 与仿真相同的任务摘要入口及 failure.code/stage/report_ref
  failure_index.json              # 主失败、候选失败、错误身份和 Viser 引用
  request_failures.jsonl           # 所有失败请求的轻量记录，包括被成功分支替代的请求
  failure_reports/<error_id>.json  # 已落盘完整 MotionResult 对应的标准报告
  motion_results/                 # 原始公共结果，保留 backend status 和 details
  failure_analysis.json / .md      # 原有入口，增加标准 failure/index 引用
  initial_scene/                  # 原现场、机器人和规划请求归档
  visualizations/viser/
    *.png / *.json / index.jsonl  # 浏览器实际渲染图片、来源和 error_id
```

`request_failures.jsonl` 保留轻量错误和请求，不增加 FK/IK 求解。完整 cuRobo 诊断仍遵循原有终态失败策略，因此候选失败未保存完整种子时，Viser 只显示已记录目标与起点，不补造候选或路径。请求数、独立候选数、操作失败数和失败轮次数必须分开理解。

## 分类一致性的含义

沿用现有 `MotionFailureKind` 和 `failure_detail.reason_code`，不另创一套 cuRobo 码。

| 问题 | 公共粗分类 | 区分依据 |
|---|---|---|
| 目标 IK 没有产生可接受解 | `goal_ik_no_solution` | 细分未收敛、有限搜索失败，以及有充分证据的目标约束 |
| 起点检查失败 | `start_collision` | 起点证据，不能写成目标 IK 失败 |
| 目标碰撞 | `goal_collision` | 与路径碰撞分开；自碰撞/场景碰撞看细分原因 |
| 未返回完整可行路径 | `path_not_found` | 不直接推断为碰撞或不可达 |
| 已返回路径未过碰撞检查 | `path_collision` | 保存首个无效点与来源；未指明目标/路径的后检不猜测 |
| 实际执行终态误差 | `endpoint_tracking_error` 等执行码 | `failure_owner=execution`，不是 cuRobo 无解 |
| CUDA OOM 等明确资源故障 | `backend_error` | `failure_owner=infrastructure`；保留原始异常类型 |

每条标准错误都含 `code/failure_category`、`reason_code`、`failure_owner`、`evidence_strength`、`native_phase`、规范 `phase`、请求/快照身份及源引用。`summary` 的公共字段与现有仿真 MotionFailureSummary 对齐，真机扩展证据放在 `environment_details`。未知保持 null/insufficient_evidence，不能由失败 seed 的碰撞推断目标必然碰撞。

`request_format=motion_request` 表示保存了公共请求字段；旧门宏仅能恢复部分目标/起点时为 `saved_phase_context`，不冒充可直接重放的完整请求。实际重放仍需要匹配的冻结场景和机器人配置。

真实历史包的标准字段节选如下，其原始目标、16 个 seed 及原始 plan.json 仍由引用提供：

```json
{
  "contract": "gene_agent.sim_real_failure.v1",
  "code": "goal_ik_no_solution",
  "failure_category": "goal_ik_no_solution",
  "reason_code": "goal_pose_unreachable_within_search",
  "failure_owner": "curobo_ik",
  "phase": "handle_pull/grasp",
  "native_phase": "handle_pull/02_grasp",
  "execution_status": "not_executed",
  "source_ref": "open_door_first/handle_pull/macro_plans/pull/02/plan.json"
}
```

规范 phase 只用于消除编号/候选身份等格式差异，原 phase 完整保留；固定七阶段图仍是 `docs/01-task-skills.svg`。任务过渡不冒充下一阶段，重复开关门只有在 step 已知时才填写阶段号。

## 跨环境对照

```bash
PY=/data1/yuquan/miniconda3/envs/gene_agent/bin/python
"$PY" tools/diagnostics/compare_sim_real_failures.py \
  --real-run "$REAL_RUN" \
  --simulation-root "$SIM_RUN_OR_BATCH" \
  --output "$NEW_COMPARISON_JSON"
```

对照工具只读取日志，不连接设备、不重规划，不修改仿真或真机原始记录。结果区分：

- `matched_failure_class`：同错误类别、同规范阶段；细分原因是否相同另列，不据此断言目标/物理根因完全相同。
- `not_observed`：所检索日志未记录同类同阶段问题，不能解释为仿真已经证明它可行。
- `insufficient_simulation_evidence`：已有相关拒绝，但历史仿真日志只保存汇总信息，无法精确对应。例如把手预筛仅存 `keypoint_ik_success=false`，没有保存四个关键点各自的 phase、raw category/status 和目标。工具保留源位置并列出缺失字段，不能把这个布尔值伪造成具体 grasp IK 结果。

因此，“同类问题报告一致”与“这次真机目标已在仿真中实际复现”分开记录。感知、SDK 等平台特有故障也不能强行套成仿真的 IK/碰撞问题。

## 真机相机无法提供的视图

```bash
"$PY" tools/viewers/view_realworld_scene.py --run "$REAL_RUN"
```

浏览器连接后，默认针对失败记录补充全景、目标/TCP、夹爪侧面三视图；也可使用“补充当前失败的全景 / 目标 / 夹爪侧视图”按钮。`--no-auto-capture-failures` 关闭自动补充，`--capture-output` 可指定保存目录。

Viser 同时支持门 raw plan 和非门公共 MotionResult：保存的失败目标、单个 IK 候选、后端确实返回的失败路径和无效点。没有返回路径就不插值生成路径；未保存候选就只显示请求起点/目标。规划碰撞代理与真实接触仍分开，执行/任务后验故障所需的实际观测不会被重建图替代。

截图直接通过已连接浏览器渲染，不调用设备、感知或规划。自动图像带保存状态/未执行标签，JSON 记录 error_id、camera、frame/snapshot 和源报告，并回链至 failure_index。空白图不登记为可用；没有浏览器时明确为 `viewer_required`。

失败视图优先恢复与请求 SHA 一致的完整阶段 qpos，再替换该臂的保存 IK 候选；夹爪及另一机械臂不沿用错误的初始状态。阶段快照缺失时明确标注其限制，不能把这种重绘作为碰撞确认。

下面是用户真实失败包的 Viser 补充图：保存的 IK 候选，未执行；不是相机照片。完整机位和快照身份见同名 JSON。

![失败目标与机器人全景](images/sim_real_failure_overview.png)

![失败候选与夹爪侧面](images/sim_real_failure_gripper_side.png)

## 验证范围

回归覆盖两种原生 JSON 的同类错误字段一致性、包装追溯、候选与终态分离、资源/辅助错误分离、前缀预检的非失败语义、原始 Viser 失败路径，以及历史日志只读对照。使用用户提供的真实失败包核验 IK 16/0 与原 plan.json 引用；使用真实 Viser 服务和独立无界面浏览器实际生成、打开检查三视图。验证记录见同目录 `sim_real_failure_reporting_validation.json`。

本次未执行机器人动作、未修改操作目标/碰撞/规划预算/控制器/后置条件，也未修改 Gene_Agent_new 的运行逻辑。旧 Skill/Task 报告保留原意，统一层只提供可比较的诊断入口。
