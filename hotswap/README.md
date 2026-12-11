# vllm-hotswap：vLLM 代码热更新

不重启 vLLM，把改过的 Python 代码（模型 forward、调度器、采样、注意力后端等）换进正在服务的引擎。权重、KV cache、NCCL 通信组、正在生成的请求都保持不动。

整套功能以插件形式实现，vllm/ 下没有改任何一行代码。以后同步上游只需要 rebase，不会有合并冲突。

## 安装

```
~/miniconda3/envs/vllmsrc/bin/python -m pip install -e hotswap
```

安装后会注册两个入口：

- vllm.general_plugins / hotswap：在 engine core 上挂 hot_reload 工具方法；在 worker 上记录 Dynamo 追踪过的文件。
- vllm.endpoint_plugins / hotswap：提供 HTTP 接口 POST /hot_reload，需要 VLLM_PLUGINS 显式放行。

## 使用

离线 LLM：

```
from vllm import LLM
from vllm_hotswap import hot_reload

llm = LLM("Qwen/Qwen3-0.6B")
# ……编辑 vllm/model_executor/models/qwen3.py……
report = hot_reload(llm)          # report["status"]: committed / noop / rejected / rolled_back
```

AsyncLLM（DP 时每个引擎返回一份报告）：await hot_reload_async(engine)

在线服务：

```
VLLM_PLUGINS=hotswap vllm serve Qwen/Qwen3-0.6B \
    --enforce-eager
curl -X POST localhost:8000/hot_reload -d '{}'
```

- VLLM_PLUGINS=hotswap：放行这个插件的 HTTP 接口。注意这个变量同时是 general plugin 的白名单，列出的名字之外的插件都不会加载。
- --enforce-eager：可选。在 compile 模式下，被编译进图的文件不能热换（见后文），所以频繁修改模型代码时建议打开它，或者使用 -O0。

### 自动模式：保存即生效，不用调用 /hot_reload

```
VLLM_HOTSWAP_AUTO=1 VLLM_PLUGINS=hotswap vllm serve Qwen/Qwen3-0.6B \
    --enforce-eager
```

- VLLM_HOTSWAP_AUTO=1：打开自动模式。engine core 里会起一个后台线程，每 0.2 s 检查一次已加载的源文件的修改时间（约 800 个文件，耗时约 1 ms）。
- VLLM_HOTSWAP_POLL_S：可选，检查间隔，默认 0.2 s。

发现文件被改过之后，下一个到达的普通请求在被调度之前，会先执行一次热更新（和 POST /hot_reload 用的是同一套事务），然后用新代码处理这个请求。所以只需要：改代码，保存，正常发请求。

注意：保存后 0.2 s 内发出的请求，可能还没被检测到，会跑旧代码。另外，被拒绝的改动（例如编译区代码）只会尝试一次，并在日志里打印原因，直到文件再次改动。

接口返回 200 表示 committed / noop / dry_run，409 表示被拒绝或已回滚，400 表示参数错误。

可选参数（vllm_hotswap/txn.py 中的 Options）：

| 参数 | 含义 |
|---|---|
| modules | 只重载这些模块（支持前缀和通配）；默认自动检测 |
| include | 自动检测的范围，默认 ["vllm"] |
| dry_run | 只做 prepare 阶段，报告会改动哪些内容，不真正提交 |
| allow_init_change | 允许 \_\_init\_\_ 有变化（已有实例不会重新执行 \_\_init\_\_） |
| timeout | 每次 collective_rpc 的超时时间 |
| fault | 测试用：在指定阶段故意制造失败，例如 "finalize"、"prepare:worker0" |

## 原理（对应 RSInfer 的 6 条原则）

**1. 状态与逻辑分离：原地补丁**（vllm_hotswap/patcher.py）

把改过的模块重新执行到一个临时命名空间（暂存），然后逐个对比函数和类，把新代码"写进"旧对象：
- 函数直接替换 \_\_code\_\_，默认参数和闭包里的单元也一并更新。
- 类原地加入、更新方法，property、staticmethod、classmethod 和嵌套类都会处理。

对象身份始终不变。所以下面这些引用都不需要改动，下一次调用就会执行新代码：其他模块里 from x import y 拿到的副本、CustomOp 缓存的 \_forward\_method、torch.library 注册的实现函数、已经创建的层实例。

除了函数、类和不可变常量，模块级的其他对象（dict、缓存、logger、实例）一律视为状态，保留原值。

**2. 显式依赖图：只重建受影响的部分**（vllm_hotswap/worker_ops.py）

每个改动文件按 GPU 影响分为三类：

| 类别 | 判断方法 | 处理 |
|---|---|---|
| live | 不在下面两类里，例如调度器、采样器、输入准备 | 补丁即生效 |
| captured | 存在 CUDA Graph，并且该文件在一次 eager forward 中被执行过（用 sys.setprofile 追踪） | 释放旧图并重录 |
| traced | 被 Dynamo 编译进了 torch.compile 图 | 拒绝，要求重启 |

traced 这一类的文件列表来自 Dynamo 本身。vLLM 算完编译缓存的哈希后会清空 traced_files（vllm/compilation/backends.py:1036），所以插件在清空前包装 VllmBackend.\_\_call\_\_ 留了一份；AOT 缓存加载的情况则从产物的 source_info 里读取。如果模型已经编译却拿不到文件列表，就直接拒绝，不冒险。

只动了注释或行号的模块属于语义无变化：只更新代码对象（保证报错时的行号正确），不做任何 GPU 侧的工作。

**3. 安全点**（vllm_hotswap/engine.py）

复用 vLLM 现成的 pause_scheduler(mode="keep")。调度停下以后，engine core 会等 batch_queue 中仍在执行的批次跑完，进入空闲回调，在这个时间点换代码。正在生成的请求和它们的 KV block 都留在原地。DP 下这个暂停本来就带有多引擎之间的一致性协商。

**4. 事务：要么全成，要么全不成**

| 阶段 | 内容 | 失败时 |
|---|---|---|
| prepare | 所有进程暂存新代码，做一次"补丁后立即回滚"的试运行，worker 判断 GPU 影响；检查各 rank 的源码哈希是否一致 | 什么都没改，状态为 rejected |
| commit | 所有进程原地打补丁（只用 CPU，不做集合通信） | 所有进程回滚 |
| finalize | worker 按需重录 CUDA Graph，然后跑一次 probe_forward（包含 TP/PP 的集合通信） | 所有进程回滚；已经重录过的图用旧代码再录一遍 |
| finish | 新代码成为新的基线，恢复调度 | 新代码第一次执行 schedule() 如果抛异常，回滚 engine 侧改动并用旧代码重跑这一步 |

把 GPU 校验单独放到最后一个阶段，是为了防止某个 rank 在进入集合通信之前就失败了，其他 rank 卡死在 NCCL 里。

**5. 版本化并存**（vllm_hotswap/native.py）

C++/CUDA 源码改动后，用源码哈希生成新的扩展名和 torch.library 命名空间（宏 HOTSWAP_NS），编译出新的 .so，和旧版本一起加载。调用方通过 native.ops(name) 在调用时取当前版本。abort 时切回旧版本。示例见 tests/native_demo/。

**6. 冷验证**（vllm_hotswap/coldcheck.py）

另起一个全新进程，从零导入当前代码，用贪心解码跑同一组 prompt，和热更新后的结果逐 token 比对。

## 测试结果（H100 单卡，Qwen3-0.6B，2026-12-10）

| 测试 | 结果 |
|---|---|
| tests/test_patcher.py：CPU 单测 16 项 | 全部通过 |
| tests/test_native.py：.cu 改动后编出新版本并加载，旧版本依然可用，abort 后切回旧版本 | 通过 |
| tests/e2e_llm.py eager：9 项 | 全部通过，单次热换约 0.045 s；热缓存下冷启动 12 s，首次冷启动 60 s |
| tests/e2e_llm.py graph（FULL_DECODE_ONLY 图，不编译） | 全部通过。改模型触发重录，1.45 s；改调度器不重录，0.04 s |
| tests/e2e_llm.py graph+mp（worker 在独立进程，走跨进程 RPC 路径） | 全部通过 |
| tests/e2e_llm.py compile（默认 -O，测了缓存加载和全新编译两种情况） | 全部通过。改编译区内的代码被正确拒绝；调度器代码照常热换 |
| tests/e2e_graph_mem.py：连续热换并重录 8 次 | 空闲显存没有变化，无泄漏 |
| tests/e2e_async.py graph：8 个请求生成到第 44 到 45 个 token 时热换 | 无请求失败，从第 47 到 48 个 token 起换成新行为；客户端最大停顿 0.77 s（含重录） |
| 冷验证：MLP 输出乘 1.5 | 热更新输出和冷启动输出逐 token 完全一致 |
| 吞吐（64 个请求 × 128 token） | 热换前 23288 tok/s，热换后 23934 tok/s |
| HTTP：POST /hot_reload | 提交成功，用时 0.027 s；参数错误返回 400 |

每个 e2e 测试都会临时改动真实的 vllm 源文件，结束时一定恢复原样。

## 限制

- 已经在编译图里的代码不能热换：vLLM 没有增量重编译，只能重启，或者开发时使用 --enforce-eager / -O0。
- \_\_init\_\_ 的改动（新增参数、子模块等结构变化）默认拒绝：已经存在的实例不会重新执行 \_\_init\_\_。
- Enum 成员变化、\_\_slots\_\_ 变化、基类无法替换的情况会被拒绝。
- TP/PP > 1 只在单卡上用独立 worker 进程验证过协议路径，没有在真正的多卡上跑过（这个 job 只分到 1 张卡）。
- DP 下每个引擎各自独立完成事务，跨 DP 引擎不保证原子性。EP + DP 的 MoE 模型可能出现短暂的新旧代码混跑。
- 原生扩展在 prepare 阶段编译，编译期间引擎处于暂停状态。
- 首步守护只覆盖 engine 侧的 schedule()；worker 侧的问题由 finalize 阶段的 probe_forward 兜底。

## 同步上游

```
git fetch upstream
git rebase upstream/main
```

热更新代码全部在 hotswap/ 目录下，rebase 不会产生冲突。rebase 后先跑一遍 tests/e2e_llm.py eager 做冒烟测试，可以及早发现 vLLM 内部接口的变化，例如 pause_scheduler、probe_forward、cudagraph_manager.release_graphs、VllmBackend.\_\_call\_\_、compilation_config.traced_files。

## 重启 vs 热更新：耗时对比

脚本：bench/restart_vs_hot.py；原始数据：bench/results_2026-12-10.json。环境：H100 单卡，Qwen3-0.6B，取中位数。

- 重启：重启 3 次（之前先预热 1 次，不计入）。
- 热更新：每种改动 5 轮，每轮改一次再改回，共 10 次。

"服务中断"的定义：

- 重启：旧进程退出，再加上新进程从启动到能处理请求，也就是 import + 引擎初始化 + 第一个请求。
- 热更新：hot_reload() 调用本身的耗时。这段时间里调度暂停，正在生成的请求不会丢。

| 模式 | 改动 | 重启：服务中断 | 热更新：服务中断 | 加速 |
|---|---|---|---|---|
| eager | 调度器（check_stop） | 27.7 s | 0.027 s | 约 1000 倍 |
| eager | 模型 forward | 27.7 s | 0.029 s | 约 950 倍 |
| CUDA Graph（不编译） | 调度器 | 30.8 s | 0.035 s | 约 880 倍 |
| CUDA Graph（不编译） | 模型 forward（需要重录图） | 30.8 s | 1.82 s | 约 17 倍 |
| torch.compile（默认） | 调度器（编译缓存命中） | 33.0 s | 0.033 s | 约 1000 倍 |
| torch.compile（默认） | 模型 forward | 52.8 s（缓存失效，全量重新编译） | 不支持，拒绝耗时 0.02 s | — |

重启时间的组成（中位数）：

| 模式 | 进程退出 | import vllm | 引擎初始化 | 第一个请求 |
|---|---|---|---|---|
| eager | 2.4 s | 13.9 s | 11.4 s | 0.015 s |
| CUDA Graph | 2.4 s | 13.9 s | 14.4 s | 0.015 s |
| compile（缓存命中） | 2.5 s | 14.2 s | 16.3 s | 0.009 s |
| compile（重新编译） | 2.6 s | 14.3 s | 36.0 s | 0.010 s |

热更新之后的第一个请求延迟和热更新之前一样（eager 和 graph 都是 0.011 到 0.013 s，compile 是 0.006 s），新代码没有带来额外开销。

注意：import 慢主要是因为 home 目录在 NFS 上。模型越大，引擎初始化里加载权重、分配 KV cache、编译和录图的时间越长，重启成本会随之增加；而热更新的耗时基本不随模型变大（需要重录图时除外）。这里用的是 0.6B 的小模型，对重启来说是最有利的情况。
