# Native submission mount consistency — independent read-only review

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Independently reviewed the specified production diff and actual-SDK tests; recorded source identities, local evidence, and verification limits. |

## 结论

**无 P1/P2 发现。独立最小 probe：两种顺序通过、十三种非法 mount inventory 全部拒绝、旧 budget 拒绝新 plan。真实 SDK 五项采用已核对的本地既有日志。**

Reviewer: Codex，独立本地只读审阅。范围仅为 native submission 的 mount 一致性；不评审旧 Dense flags/residual。唯一允许写入的文件为本报告。不改变源码、预算、批准表、平台状态或 Git，不读取云卷。

已读 `requirements.md:52-175` 的 2026-12-07 决策、`plan.md:152-219`、Tickets09/10、指定 agent test report，以及当前 HEAD 到工作文件的生产 diff。Git 仅以 `GIT_OPTIONAL_LOCKS=0 git diff HEAD -- <指定文件>` 读取；未执行状态修改、提交或推送。按 code-review 的 Standards/Spec 两轴检查；在本审阅内完成 check-progress 范围自检，不另建文件或委派外部 reviewer。

## 固定的审阅对象

| 文件 | 实际 SHA256 | 核对 |
| --- | --- | --- |
| `tests/integration/megatron_fidelity/submit_target_native_timing.py` | `0a5bf705b514de1cf234dc29876b6869a370472d0b1c1969d3dcb9d123b284a1` | 与指定 executor hash 一致 |
| `tests/integration/megatron_fidelity/target_timing_admission.py` | `875db72ace241e84064c258a31d37726557c4c77082e0497c0d87bda0bb3f03e` | 与指定 admission hash 一致 |
| `tests/unit_tests/profiler/test_target_native_submission_mounts.py` | `26464a99cf98603672a06f8cf3e8e2d7acceedbb9988b9bebc4f31cf2df44c04` | 完整读取新测试，未修改 |

本地依赖与 agent 报告中的 hash 逐一一致：

- `/data/ycfeng/steptron/steptron/exp/base_exp.py`: `0fc88ea9fd70ad08f69d76637f4e05c65309f80ce81b4ff933c3b0d0320d4d37`。
- `/data/ycfeng/steptron/steptron/utils/stepmind.py`: `bb691868e93b85748af02e5255204f3706ec56382457beb9612e66189574f647`。
- `/data/ycfeng/tmp/stepmind-env/lib/python3.10/site-packages/brainpp/rjob/struct.py`: `4c4047357e36b671c3f754e7c0c6080f784ccd0aff72ce5259935a856a91912b`。

## 按要求的审阅依据

| 要求 | 代码及实际调用链 | 判断 |
| --- | --- | --- |
| 真实 ResourceConfig 迭代与 spawn 一致 | executor:177-182 在 `for task_name, task_config in config` 的 yield 作用域内序列化并检查。StepTron `base_exp.py:4383-4465` 在此作用域应用 task overrides 和 mandatory tenant mount；实际 `RJob.submit_rjob` 在 `stepmind.py:697-727` 走同一迭代及 `RJob.add`。`spawn_tasks:898-921` 的 RJob 分支额外设置 NFS annotation、环境和工作目录，不新增 cloud mount URI。当前 executor 创建的是单个 default task；不把实际不可达的空迭代/重复 default 当作缺陷。 | 满足 |
| list 隔离 | executor:169 使用 `list(plan['mounts'])`。`plan_resource_identity:50-52` 的 authorization mounts 会引用 plan list，因此此处复制是必要的；SDK 对 config list 的 tenant append 不会改变 plan/authorization。当前 task_specs 仅覆盖 `is_critical`，迭代退出后的再次 spawn 保留相同 mount inventory。 | 满足 |
| budget 精确 mount set/cardinality | admission:387-401 仅接受非空、不含分号的 `juicefs+s3://` 条目；批准 inventory 禁止重复。serialized annotation 必须恰好只有 JuiceFS mount 类型，值须为字符串；按真实 SDK 的分号编码拆开后同时比较数量和完整 set。不同顺序可接受；缺失、额外、重复、外来 URI 和额外 mount 类型均拒绝。非 mount annotation 保持原有处理。 | 满足 |
| 提交前拒绝 | executor:171-182 检查初始及迭代后 config；194 检查 serialized payload，之后才到195 reservation、198 plan publication、204 receipt publication、218 spawn。单 mount 旧批准会因实际 tenant mount 在上述前置检查被拒绝。资源盘点 `account_gpus` 的平台读取仍位于其中，但没有在 mount 验证前创建 job 或消耗预算。 | 满足 |
| 旧 budget 不可升级 | admission:191-196 以完整 canonical plan hash 选择既有注册预算；101、104、124、139 再约束 plan/source/resource/allocations。为 plan 追加 tenant 或更新 source hash 都会改变 identity，旧 budget 不匹配。新 verifier 没有隐式 tenant 白名单、预算重写或重封旧 receipt 的逻辑。双 mount 必须由新 plan 与其匹配的批准提供。 | 满足 |

Standards 轴：当前 diff 复用既有 SDK iterator、schema、registry 和验证入口；未发现需按 P1/P2 报告的规范问题。Spec 轴：上述五项要求均有对应的代码路径与本地证据；不把 CPU 控制器结果计为 Tickets09/10、MG 或 GPU timing fidelity 完成。

新测试的五项方法确实执行真实 ResourceConfig、iterator、RJob.add、BrainPP serializer；两个 mockspawn 方法还经过真实 `spawn_tasks -> RJob.submit_rjob`，只替换平台 controller 和 wait/backend handoff。非法单 mount 的 executor 测试明确断言 reserve/spawn 均未调用且最终 plan/receipt 不存在。双 mount 测试使用新的 synthetic fixture；它不修改或升级生产预算。另读取 `test_target_timing_budget.py:225-275` 的两种成功顺序和十二种拒绝，及两个原有 fake ResourceConfig 的 iterator fixture 更新。

## 本地验证和既有证据

工作目录：`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`。本次不安装依赖、不激活 conda、不启动 GPU/平台 client、不运行长全套。

| 检查 | 预期 | 实际 | 状态 |
| --- | --- | --- | --- |
| 生产及 SDK SHA256 | 与指定 snapshot 及 agent 证据相同 | 上述五个生产/依赖 hash 全部一致 | PASS |
| 本次真实 SDK 重跑 | 仅在不写额外文件的条件下执行 | 三次尝试均在 dependency import 阶段被禁止的 I/O 拦截，0 tests；停止继续适配 | SKIPPED；非生产测试失败 |
| serialized inventory 最小矩阵 | 两种顺序通过，十三种错误拒绝，包含数量相同但 URI 重复 | 2/2 正例通过；13/13 负例拒绝 | PASS |
| 旧 budget 身份 | 追加 mount 后旧 plan hash 无法授权新 plan | 1/1 拒绝，错误为 No unique registered staged budget | PASS |
| agent 实际 SDK 日志 | 五项通过 | 读取本地 `extension-green.log`：5 passed，3.672s | PASS（已有证据，非本次原 fixture 重跑） |
| agent focused JUnit | 32 tests，0 failure/error/skip | `extension-junit.xml`：32/0/0/0，10.179s | PASS（已有证据） |
| agent 最终 admission 重验 | 1 test，0 failure/error/skip | `final-admission.log`：1 passed in65.51s；JUnit：1/0/0/0，65.512s | PASS（已有证据） |

上述已有日志均在本地 `/data/ycfeng/tmp/native-submission-mount-consistency-20261207/`，未从云读取。指定 agent 报告的末尾仍把最终 admission 标为 TODO；本次直接读取现存终态日志/JUnit，确认它已经通过，不改写该报告。

独立 SDK 探针的三次启动均在导入阶段被防写/无 subprocess audit hook 阻止，0 tests：第一次 `dill` 为识别文件类型以写模式打开 `/dev/null`；第二次 `tempfile.gettempdir()` 试图创建可写性探测文件；第三次 PyTorch 导入尝试启动本地 `hipconfig --rocmpath`。这些事件均在执行前被拦截，未创建文件或启动子进程，不计为生产代码失败。第三次之后按 check-progress 自检停止 SDK harness 适配，直接采用已确认的五项实际 SDK 既有执行证据。一次读取 JUnit 时裸 `python` 不在 PATH，随后用明确解释器读取成功。

下列最终独立探针只导入本地 admission/executor 与 test module 的常量，不加载 StepTron/BrainPP。它验证两种 serialized 顺序、十三种 mount 错误及旧 budget 的 plan-hash 拒绝。文件写入、目录修改、subprocess 和网络连接持续禁止；`/dev/null` 字符设备可打开，`tempfile.tempdir` 预设为已知目录。本次不声称重新执行了 SDK 五项方法或原测试 fixture 的磁盘持久性；源码审阅、相同 source hashes 与已有实际执行日志支持这部分判断。

精确执行命令（直接从本报告读取下列 Python block；不创建脚本或日志文件）：

```bash
env TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/ycfeng/steptron SIMULATOR_HARDWARE_TYPE=H800_SXM CUDA_VISIBLE_DEVICES= /data/ycfeng/tmp/stepmind-env/bin/python -B -c 'from pathlib import Path; p = Path("task_memory/task_2026-11-12_megatron_trace_fidelity_migration/review_2026-12-07_native_submission_mount_consistency.md"); code = p.read_text().split("<!-- readonly-probe -->\n```python\n", 1)[1].split("\n```", 1)[0]; exec(compile(code, "<readonly-review-probe>", "exec"))'
```

实际 exit0，Python3.10.6，无 conda activation，输出：

```text
REVIEW_RESULT mount_positive=2/2 mount_refusals=13/13 old_budget_refusal=1/1 persistent_filesystem_writes=0 platform_calls=0
Python 3.10.6
```

<!-- readonly-probe -->
```python
import copy
import importlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import patch

tempfile.tempdir = "/data/ycfeng/tmp"
def readonly_audit(event, args):
    if event == "open":
        path, mode, flags = args
        writing = (isinstance(mode, str) and any(value in mode for value in "wax+")) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing and path != os.devnull:
            raise AssertionError("Filesystem writes are forbidden during review: " + str(path))
    if event in {"os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.chmod", "os.link", "os.symlink", "os.truncate", "socket.connect", "socket.connect_ex", "socket.sendto", "subprocess.Popen"}:
        raise AssertionError("Forbidden review side effect: " + event)
sys.addaudithook(readonly_audit)
root = Path.cwd()
sys.path.insert(0, str(root / "tests/unit_tests/profiler"))
sys.path.insert(0, str(root / "tests/integration/megatron_fidelity"))
module = importlib.import_module("test_target_native_submission_mounts")
native = importlib.import_module("submit_target_native_timing")
admission = native.resource_admission
resources = {"cpu": 8, "gpu": 1, "memory_gb": 128, "replicas": 1, "image": native.IMAGE, "positive_tags": ["H800"], "mounts": [module.CODESIGN, module.TENANT]}
key = "mount.brainpp.cn/juicefs"
values = [mount.removeprefix("juicefs+") for mount in resources["mounts"]]
base = {"replicas": 1, "positiveTags": ["H800"], "template": {"metadata": {"annotations": {key: ";".join(values), "review.example/info": "kept"}}, "spec": {"containers": [{"image": native.IMAGE, "resources": {"limits": {"cpu": 8, "nvidia.com/gpu": 1, "memory": "128000Mi"}}}]}}}
for order in (values, list(reversed(values))):
    payload = copy.deepcopy(base)
    payload["template"]["metadata"]["annotations"][key] = ";".join(order)
    admission.verify_staged_serialized_resources(payload, {"resources": copy.deepcopy(resources)})
changes = ("missing", "extra", "duplicate", "same_count_duplicate", "wrong_uri", "missing_annotation", "extra_type", "unsupported_type", "non_string", "empty", "approved_duplicate", "approved_unsupported", "approved_separator")
for change in changes:
    payload, approved = copy.deepcopy(base), copy.deepcopy(resources)
    annotations = payload["template"]["metadata"]["annotations"]
    if change == "missing": annotations[key] = values[0]
    elif change == "extra": annotations[key] += ";s3://foreign:/mnt/foreign"
    elif change == "duplicate": annotations[key] += ";" + values[0]
    elif change == "same_count_duplicate": annotations[key] = ";".join([values[0], values[0]])
    elif change == "wrong_uri": annotations[key] = ";".join([values[0], "s3://foreign:/mnt/foreign"])
    elif change == "missing_annotation": del annotations[key]
    elif change == "extra_type": annotations["mount.brainpp.cn/config"] = "foreign"
    elif change == "unsupported_type": annotations["mount.brainpp.cn/token"] = annotations.pop(key)
    elif change == "non_string": annotations[key] = values
    elif change == "empty": annotations[key] = ""
    elif change == "approved_duplicate": approved["mounts"].append(module.TENANT)
    elif change == "approved_unsupported": approved["mounts"][1] = "token://tenant"
    elif change == "approved_separator": approved["mounts"][1] += ";" + values[0]
    try:
        admission.verify_staged_serialized_resources(payload, {"resources": approved})
    except ValueError as error:
        assert "cloud mount" in str(error), (change, str(error))
    else:
        raise AssertionError("Accepted invalid mount inventory: " + change)
old_plan = {"case": "dense", "marker": "review", "resource_stage": "native_timing", "resource_allocation_id": "whole", "mounts": [module.CODESIGN]}
old_document = {"plan_sha256": admission.canonical_sha256(old_plan)}
new_plan = copy.deepcopy(old_plan)
new_plan["mounts"].append(module.TENANT)
assert admission.canonical_sha256(new_plan) != old_document["plan_sha256"]
with patch.object(admission, "_registered_budgets", return_value=[("a" * 64, root / "not_created_budget.json", old_document)]):
    try:
        admission.require_staged_budget(new_plan, "native_timing", "whole", 0, root)
    except ValueError as error:
        assert "No unique registered staged budget" in str(error)
    else:
        raise AssertionError("Old single-mount budget accepted a changed plan")
print("REVIEW_RESULT mount_positive=2/2 mount_refusals=13/13 old_budget_refusal=1/1 persistent_filesystem_writes=0 platform_calls=0")
print("Python", sys.version.split()[0])
```

## 验证限制

本 review 只裁定指定变更是否存在具体 P1/P2。真实平台 client、controller submit、预算 reservation 和 worker 业务运行均未执行；原测试的既有日志不是本次重跑的结果；本次 SDK 探针在导入阶段结束，0 tests。未重跑耗时65秒的 all-rank admission，也未重跑历史缺失 CP1 receipt 的 overlap 节点。没有读取云卷、审阅旧 Dense flags/residual、升级旧预算或判断 Phase M/MG 数值验收通过。GPU 实测/预测值不存在，绝对/相对 timing error 不适用。


Lead 在本次交付前补充：Dense fullfile **24/24 PASS，159.13s**，生产 hash 保持不变。此项明确作为用户提供的 Lead 证据记录，本 reviewer 未再运行或独立读取其日志，不扩大本次验证结论。

## 1. 规划完成情况

**汇总：** PASS 4｜BLOCKED/FAILED/SKIPPED 1｜TODO 0

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 固定需求、scope 和 source identities | PASS | 已读当日决策及09/10tickets，指定 hash 一致。 |
| 审阅当前 diff、实际 SDK 调用链及新测试 | PASS | 五项要求逐条检查；无 P1/P2。 |
| 完成最小本地验证及证据核对 | PASS | 2正例、13负例、1旧预算拒绝；已读既有5/32/1结果。 |
| 交付唯一 review 文件 | PASS | 本报告已记录终态、来源和限制。 |
| 独立重新执行真实 SDK 五项测试 | SKIPPED | 三次 dependency import 被防副作用钩子拦截，0 tests；不再适配。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D1，已执行纠正。
**检测窗口：** 本次独立 review 至交付｜**当前前沿：** 交付已有充分证据支持的 review。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | HIT | 防写 SDK harness 的导入适配超过本 review 必要验证范围；第三次后已停止，最终仅执行不加载 SDK 的最小 probe。 |
| D2 细节反复重试 | CLEAR | 每次导入失败定位到不同的具体副作用；未循环修改生产逻辑或重复平台尝试。 |
| D3 支线问题修补 | CLEAR | 未修改旧 Dense flags/residual 或其他源码。 |
| D4 可并行任务停滞 | CLEAR | 本切片为指定同一 diff 的独立 review；未阻塞其他 tickets。 |
| D5 超范围镀金 | CLEAR | 生产交付物未增长，唯一写入本报告。 |
| D6 分析空转 | CLEAR | 静态审阅和最终最小 probe 已形成明确交付结论。 |
| D7 路线违背 | CLEAR | 无额外文件写入、cloud read、平台操作或 Git 修改；采纳用户停止扩展指令。 |

**文档检查：** S1–S6 在本 review 范围内未发现需修订的 spec/ticket 缺陷；不扩展为整项目进度审计。
**归因：** D1 执行偏离，已纠正。

## 3. 纠正建议

**分支：** A：本切片 spec/tickets 合理，无需改动。

**需停止的偏离行为：** D1：停止扩展防写 harness、SDK 导入适配和测试矩阵；已停止。

**接下去的路线：** 立即交付本报告。完成标志：无待执行的 review 验证；只陈述已观察的证据与限制，不触发新 suite、平台操作或预算变化。

## 4. 最值得关注的 3 点

1. 指定 executor/admission hash 一致；五项 mount 一致性要求未发现 P1/P2。
2. 独立最小 probe 为2/2正例、13/13拒绝、1/1旧预算拒绝；持久文件写入和平台调用均为0。
3. SDK五项、focused32项、最终admission1项为已核对的既有本地证据；Dense24/24为Lead提供的证据；本次不声称独立重跑这些suite。
