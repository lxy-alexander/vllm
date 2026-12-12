# vllm-hotswap：vLLM 代码热更新

主要用途是 RSI / 自动优化循环：在一个常驻引擎上快速试候选改动（见"RSI 试验运行时"）。下面的底层接口也可以直接用。

不重启 vLLM，把改过的 Python 代码（模型 forward、调度器、采样、注意力后端等）换进正在服务的引擎。权重和 NCCL 通信组保持不动。

定位是开发工具：改代码后不用重启就能看结果。真正改到代码时，已经用旧代码跑过的请求默认会被中止，前缀缓存、KV 和 encoder cache 会清空，之后的请求从头用新代码计算，结果和重启后一致。

整套功能以插件形式实现，vllm/ 下没有改任何一行代码。以后同步上游只需要 rebase，不会有合并冲突。

## 安装

```
~/miniconda3/envs/vllmsrc/bin/python -m pip install -e hotswap
```

安装后会注册两个入口：

- vllm.general_plugins / hotswap：在 engine core 上挂 hot_reload 工具方法；在 worker 上记录 Dynamo 追踪过的文件。
- vllm.endpoint_plugins / hotswap：提供 HTTP 接口 POST /hot_reload，需要 VLLM_PLUGINS 显式放行。

## RSI 试验运行时（推荐入口）

给自动优化循环（agent、搜索）用：每一轮提交一个候选改动，一次调用完成"应用、评估、退回"，返回结构化结果。实现在 vllm_hotswap/rsi.py。

```
python -m vllm_hotswap.rsi --model Qwen/Qwen3-0.6B \
    --llm '{"enforce_eager": true, "gpu_memory_utilization": 0.4}' \
    --eval '{"repeats": 5}' \
    --journal rsi_journal.jsonl \
    --port 8765
```

- --llm：传给 LLM(...) 的参数，JSON。
- --eval：评估设置，JSON 或 @文件，字段见下表。
- --allow / --deny：候选可以改的文件（相对源码根目录的通配符），默认只允许 vllm/**.py；vllm_hotswap 自身总是禁止改。
- --journal：每次试验和接受追加一行 JSON，带开始时间 started、结束时间 ended，以及距上一次调用结束的空闲时间 idle_s（也就是 agent 思考的时间）。
- --timeout：单次试验（以及接受、分析）的时限，秒。超时就杀掉引擎进程和 worker，按基线代码重启，结论为 timeout。默认按启动耗时估算：max(300, 3 × 启动 + 10 × 测速)。
- --commit：源码根目录是 git 仓库时，每次接受自动提交被改的文件，提交信息里有试验 id、label 和速度比。
- --budget：调用方（agent）的时间预算，秒。每个结果里带 elapsed_s 和 budget_left_s。
- --refresh：基线速度的有效期，秒，默认 300。基线比这更旧时，通过正确性检查的试验在测自己之前先换回基线代码重测一遍，再换回候选（结果的 timings.rebaseline_s）；没通过正确性的试验不重测，省下一次测速（8B 上约 50 s）。A5000 上实测基线 10 分钟漂移约 1.7%，和默认噪声带 2% 差不多，不重测的话漂移会被当成候选的效果。引擎重启后下一次试验也会重测。

启动时先生成参考输出（贪心，固定长度），再测一遍基线速度和留出负载，然后打印 RSI_READY。之后的接口：

| 接口 | 作用 |
|---|---|
| POST /trial | 试一个候选：{"diff": "git diff 的内容"} 或 {"files": {"相对路径": "新内容"}}；可带 expect、perf、label |
| POST /preview | 只预估代价（dry run），不改任何东西：返回 predicted_action（python / graphs / compile / rebuild / restart） |
| POST /accept | {"id": 试验 id}，先跑留出负载，没有变慢才把候选定为新基线（status 为 accepted；变慢为 rejected_holdout，可带 "force": true 强制接受）；可带 "cold": true，用新进程冷启动再核对一遍 |
| POST /profile | 跑一遍试验负载并分析时间花在哪：引擎进程和 worker 里的 Python 函数（自身时间、累计时间），每个 worker 的 GPU 内核（占 GPU 时间的比例，launched_by 是发出它的算子和位置，同一个内核被多处调用时列出前 3 处和各自占比。位置写成"Qwen3Attention.forward > QKVParallelLinear | 代码帧"：先是哪个模型模块的 forward、调用了哪个子模块，再是 vLLM 代码帧（模型文件在前）。torch profiler 只记录每一帧所在函数的定义行，不记录调用行，所以同一个 forward 里的几次投影要靠子模块名区分）、按内核时间排的算子表 ops，以及 GPU 忙碌时间 gpu_busy_s。wall_s 是开着分析器的耗时（cProfile 让 Python 慢约一倍），unprofiled_s 是同一负载不开分析器的耗时，和 gpu_busy_s 比才能看出 GPU 有没有在等 CPU。不带候选分析基线，带 diff 或 files 分析候选；可带 workload、rows |
| POST /rebaseline | 退回基线代码，重测基线速度和留出负载（GPU 频率漂移时用） |
| GET /status | 当前基线、参考噪声、启动耗时、评估设置、负载名、时限、基线提交 |

Python 里也可以直接用：

```
from vllm_hotswap.rsi import Runtime

rt = Runtime("Qwen/Qwen3-0.6B", {"enforce_eager": True})
res = rt.trial({"diff": diff_text})
if res["verdict"] == "better":
    rt.accept(res["id"])
```

一次试验做的事：

1. 检查路径是否在白名单里，把候选写到磁盘上。
2. 热更新进引擎（和 hot_reload 是同一套事务）。代价按改动类型从低到高：只换 Python 代码、重录 CUDA Graph、重新编译、重建模型；只能重启才生效的改动（例如改了调度器 \_\_init\_\_），自动按磁盘上的代码重启引擎。
3. 正确性：把参考输出接在 prompt 后面，用 prompt_logprobs 一次算出每个位置上参考 token 的 logprob（teacher forcing），和启动时的参考比较。不受"前面生成的 token 已经不同"影响，每个位置都能比到。
4. 速度：正确性通过后，跑固定的合成负载（默认一组 decode 为主、一组 prefill 为主），每次前清空前缀缓存，重复多次取中位数，和基线比较。变化小于噪声带（基线和候选各自重复测量的半极差的 2 倍，且不小于 min_effect）就算"不变"。
5. 把磁盘上的文件恢复成基线。引擎里仍然跑着候选代码，直到下一次试验（"延迟退回"）：下一次热更新从这个候选直接换到下一个候选，每轮只换一次代码；刚测过的候选被接受时也不用再换。
   结论是 incorrect 或 crashed（引擎没重启）时例外：马上换回基线代码再做一次正确性检查。热更新只换代码，候选在运行时改掉的状态（例如 torch.backends.cuda.preferred_blas_library 这种进程级设置、对别的模块里的类打的补丁、挂在活对象上的属性）换回代码后还在。基线对不上参考时，说明候选留下了状态，引擎按基线代码重启，结果里有 leaked_state。
6. 写日志，返回结果。

返回结果的 verdict：

| verdict | 含义 |
|---|---|
| better | 正确，至少一组负载变快，没有变慢的 |
| worse | 正确，至少一组变慢，没有变快的 |
| mixed | 正确，有快有慢 |
| same | 正确，速度变化都在噪声内 |
| incorrect | logprob 偏差超过 logprob_tol，或 top-1 翻转（不算近似平局）超过 max_flips；不再测速度 |
| unmeasured | perf=false 时，正确性通过（或 expect="any"） |
| rejected | 热更新被拒绝（语法错误、结构性改动等），errors 里是原因 |
| crashed | 新代码在热更新的预演、探测前向或评估中抛异常（已回滚，引擎继续用），或让进程退出（自动重启到基线代码）。traceback 字段是完整的报错位置：热更新各阶段每个进程的 traceback，评估中抛异常时是出错那一步的 traceback；进程退出时 error 里有退出码 |
| timeout | 超过时限没有结果（死循环、死锁），引擎被杀掉后按基线重启 |

expect="any" 表示这次改动本来就会改变数值（例如换采样算法），正确性照样算出来写进结果，但不作为是否通过的条件。

评估设置（--eval，vllm_hotswap/rsi.py 中的 EvalSpec）：

| 字段 | 默认 | 含义 |
|---|---|---|
| prompts | 8 条不同类型的 prompt | 正确性检查用 |
| max_tokens | 32 | 每条参考输出的长度，也就是每条 prompt 比较多少个位置 |
| logprob_tol | 0.1 | 容差的下限。实际容差是 max(logprob_tol, noise_mult × 参考噪声)，写在 status 的 tolerance 里 |
| noise_mult | 3 | 参考噪声的倍数 |
| reference_runs | 4 | 启动时参考算几遍，两两比较取最大差作为参考噪声 |
| recompile_noise | true | torch.compile 模式下，启动时不用缓存再编译一遍基线，和参考的差也算进参考噪声（每次重新编译都会有这份差别） |
| max_flips | 0 | top-1 翻转的最多个数；候选的 top-1 和参考 token 的 logprob 差在 logprob_tol 以内的算近似平局，不计 |
| workloads | decode：64 条 × 输入 64 × 输出 128；prefill：64 条 × 输入 1024 × 输出 1 | 速度负载，可以换成和优化目标一致的负载 |
| repeats / warmup | 5 / 1 | 每组负载重复次数 / 预热次数 |
| min_effect | 0.02 | 速度变化至少要超过这个比例才算数 |
| holdout | holdout_mixed：48 条，输入 16–1536，输出 16–256；holdout_chat：96 条，输入 128–512，输出 32–128（长度逐条随机） | 留出负载，只在接受时测，试验结果里看不到；用 [] 关闭 |

留出负载和试验负载的请求形状、token 都不同（随机种子不同，长度逐条抽取）。agent 只看得到试验负载的结果，如果它的改动只对试验负载有效，接受时会在留出负载上暴露出来。接受结果里的 holdout_vs_start 是当前代码相对启动时代码的留出负载时间比，连起来就是整个优化过程的进展曲线。

参考输出固定在启动时的代码上。接受一个候选后，速度基线换成新的，但正确性参考不变，避免一次次接受小偏差、累积漂移。

和事务相关的设置（Runtime 的 reload_options，默认值见 rsi.TRIAL_RELOAD）：不做后台编译（试验之间引擎空闲，总耗时比暂停时间重要）；试用期一直延续到下一次热更新，评估中新代码抛异常就回滚，不会让引擎挂掉。

限制：

- 只覆盖引擎进程和 worker 里的代码。前端进程（LLM 对象所在的进程）里的代码，例如输入预处理、输出处理，不会被热更新；改这些要重启。
- 正确性检查的前提是参考输出能复现。启动时会把参考连算两遍，结果写在 status 的 reference_noise 里；不为 0 时会打警告。在 4 张 RTX A5000（PCIe）上实测：单卡时贪心输出取决于批次组成（同一条 prompt 单独跑和三条一起跑，第 12 个 token 就不同）；TP=2 时同一批输入连跑 6 次出现 2 种结果，关掉 custom all-reduce 也一样；PP=2 时参考两遍的 logprob 最大差 0.117，超过默认容差。设置 VLLM_BATCH_INVARIANT=1 后，TP=2 连跑 6 次完全一致。这类硬件上做 RSI 请打开它（速度会变慢，但候选和基线在同一条件下比较）。
- 评估是在一个引擎上串行跑的，不能同时试多个候选。
- 超时只能杀掉引擎进程。引擎跑在调用方进程里时（VLLM_ENABLE_V1_MULTIPROCESSING=0）没有办法中断，只打日志。
- 正确性检查只覆盖贪心解码下的这些 prompt；采样、结构化输出、多模态等路径要自己加 prompt 或负载。
- torch.compile 模式下，同一份代码在同一进程里编译过一次后会被记住（按被追踪文件的代码指纹，最多 4 个版本；多卡时所有 rank 都有才复用），换回来时只需要重录图。但每个新版本仍要编译一次，单次试验 7 到 10 s（0.6B）。频繁改模型代码时建议用 eager 或 CUDA Graph（-O0）模式做试验，最后再在编译模式下确认。

### 接入 agent（MCP）

vllm_hotswap/mcp_server.py 是一个 MCP 服务（stdio，只用标准库），把上面的 HTTP 接口包成 7 个工具：status、profile、preview、trial、accept、rebaseline、sync。initialize 时把使用说明（每个结论的含义、推荐流程、规则）作为 instructions 发给 agent；python -m vllm_hotswap.mcp_server --guide 打印同一份说明，可以放进系统提示。

推荐的布置：试验运行时用的源码目录是一个 git 仓库，agent 在它的一个 worktree 里改代码。

```
git -C /path/to/src worktree add --detach /path/to/agent-wt HEAD
python -m vllm_hotswap.rsi --model Qwen/Qwen3-8B --commit --port 8765 ...
```

Claude Code 的 .mcp.json：

```
{"mcpServers": {"vllm-rsi": {
  "command": "/path/to/python",
  "args": ["-m", "vllm_hotswap.mcp_server"],
  "env": {"RSI_URL": "http://127.0.0.1:8765", "RSI_WORKTREE": "/path/to/agent-wt"}}}}
```

- trial、preview、profile 不带 diff 时，候选就是 worktree 相对基线提交的改动（只取 allow 覆盖的目录，agent 在 worktree 里记的笔记不会被当成候选；新文件也算）。
- worktree 不包含当前基线提交时（别的候选已经被接受）拒绝试验，提示先 sync，避免把已接受的改动退回去。
- sync 把 worktree 切到基线提交，丢掉未提交的改动。
- preview 和 trial 的结果里有 notes：改了只在启动时读的文件（vllm/config/、arg_utils.py、envs.py），或改了前端进程的代码（entrypoints、LLM、输入输出处理）时提示 agent 这些改动到不了正在跑的引擎。
- 没有配置 RSI_WORKTREE 或运行时没开 --commit 时，agent 直接传 diff。

实验结束后用 python -m vllm_hotswap.journal_report rsi_journal.jsonl 汇总记录：试验数、每小时试验数、各结论的个数、等待时间（试验和接受内部）和空闲时间（两次调用之间，即 agent 思考和改代码）及等待占比、试验耗时中位数、接受结果，以及每次接受后的 holdout_vs_start（时间, 比值），也就是进展曲线。

RSI 用不到的部分：自动模式（VLLM_HOTSWAP_AUTO）、DP 两阶段提交、通信轨迹预演和 finalize 看门狗（多卡）、supervisor 和版本库、后台编译、verify 的 dummy 输入检查。它们是给"一边服务一边改代码"准备的，默认都不打开或在单卡试验里不起作用，试验运行时不依赖它们。

## 底层接口：hot_reload

离线 LLM：

```
from vllm import LLM
from vllm_hotswap import hot_reload

llm = LLM("Qwen/Qwen3-0.6B")
# ……编辑 vllm/model_executor/models/qwen3.py……
report = hot_reload(llm)          # report["status"]: committed / noop / rejected / rolled_back
```

AsyncLLM：await hot_reload_async(engine)，每个 DP 引擎返回一份报告。

DP > 1 时：

1. 先问所有引擎（包括各自的 worker）哪些模块改了，取并集，作为显式模块列表交给后面的事务，按文件内容判断。某个引擎因为 NFS 属性缓存没看到改动时，也会和其他引擎一起换；MoE 下也不会出现一个引擎在跨引擎通信里等另一个的情况。
2. 两阶段提交：每个引擎都跑到 finalize 后停住（调度保持暂停，状态 prepared，新请求排队），等所有引擎都成功后一起 finish；只要有一个引擎失败，已经停住的引擎全部回滚。
3. 停住的引擎在 hold_timeout 秒（默认 120）内没等到决定（例如 API server 挂了），会自己回滚并恢复调度。

POST /hot_reload 走的也是这条路径。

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

- VLLM_HOTSWAP_AUTO=1：打开自动模式。只支持多进程引擎（vllm serve、AsyncLLM）；离线 LLM 请直接调用 hot_reload(llm)。

每个新请求进入 engine core 时，都会检查一遍已加载源文件的修改时间（约 800 个文件，约 1 ms），没有轮询间隔，保存后立刻发的请求也能看到改动。发现改动后先执行一次热更新（和 POST /hot_reload 是同一套事务）。如果当前还有批次在 GPU 上执行，热更新会等这一批结束，触发它的请求先排队，热更新完成后才被调度，所以一定跑在新代码上。

热更新被拒绝、回滚或抛异常时，这个请求以错误结束（错误信息里带原因），不会改用旧代码生成。之后的请求也会带着同样的错误失败，直到源文件再次被修改（改好或改回），或者手动调用 /hot_reload 成功。

接口返回 200 表示 committed / noop / dry_run，409 表示被拒绝、已回滚或冷验证不一致，400 表示参数错误。

POST /hot_reload 可以带 coldcheck，热更新成功后自动做一次冷验证：

```
curl -X POST localhost:8000/hot_reload \
    -d '{"coldcheck": {"prompts": ["The capital of France is"], "max_tokens": 16}}'
```

- prompts：用贪心解码分别在当前服务上和一个全新进程里跑，逐 token 比对，结果放在返回的 coldcheck 字段里。
- max_tokens：可选，默认 16。
- llm_kwargs：可选，覆盖新进程的 LLM 参数。默认沿用当前服务的 max_model_len、dtype、enforce_eager、compilation mode、cudagraph_mode、gpu_memory_utilization 和 TP。新进程要在同一张卡上再占一份显存，显存不够时把 gpu_memory_utilization 调小。

- async：可选，默认 false。为 true 时接口立即返回，冷验证在后台跑，结果在 GET /hot_reload/coldcheck 查看（保留最近 20 条，running 表示是否还在跑）。

自动模式下的热更新没有人调用接口，可以用环境变量让每次提交都在后台做冷验证：

```
VLLM_HOTSWAP_AUTO=1 VLLM_PLUGINS=hotswap \
VLLM_HOTSWAP_COLDCHECK='{"prompts": ["The capital of France is"], "max_tokens": 8}' \
    vllm serve Qwen/Qwen3-0.6B --enforce-eager
```

- VLLM_HOTSWAP_COLDCHECK：内容和上面的 coldcheck 相同。API server 每隔 VLLM_HOTSWAP_COLDCHECK_POLL_S 秒（默认 2）查询各引擎的提交次数，发现新的提交就做一次冷验证。不一致时打 ERROR 日志，结果同样在 GET /hot_reload/coldcheck。

冷验证需要启动一个完整的 vLLM 进程，耗时几十秒（Qwen3-0.6B 约 60 s），所以默认不开，同一时间只跑一个。服务上同时有其他请求时，批次组成不同可能带来极小的数值差异，导致误报不一致。冷验证跑的过程中如果又提交了一次热更新，热端输出来自新代码，冷端进程导入的可能是两次之间的代码，结果不可信；下一次提交会再验证一次。

可选参数（vllm_hotswap/txn.py 中的 Options）：

| 参数 | 含义 |
|---|---|
| modules | 只重载这些模块（支持前缀和通配）；默认自动检测 |
| include | 自动检测的范围，默认 ["vllm"] |
| dry_run | 只做 prepare 阶段，报告会改动哪些内容，不真正提交 |
| allow_init_change | 允许 \_\_init\_\_ 有变化（已有实例不会重新执行 \_\_init\_\_） |
| timeout | 每次 collective_rpc 的超时时间 |
| inflight | 已经用旧代码跑过的请求怎么处理。"abort"（默认）：中止。"recompute"：保留，用新代码重算 KV 后继续生成；已经生成的 token 仍是旧代码产生的，所以这类请求的输出新旧混合 |
| hold | 跑到 finalize 后停住，调度保持暂停，状态为 prepared，等 EngineCore 工具方法 hot_reload_decide(txn_ids, commit) 决定提交还是回滚。DP 两阶段提交用的就是它，一般不用手动设 |
| hold_timeout | 停住后等决定的最长时间，默认 120 s，超时自己回滚 |
| rehearse_shapes | rehearse 用的形状，{"tokens": n}（prefill）或 {"reqs": r, "context": c}（decode）的列表；默认由引擎按上面的规则选 |
| verify | 提交前后各跑一次固定的 decode 步，比较耗时和输出，写进报告的 verify。设了 max_slowdown 或 same_output 时自动打开。不支持 DP |
| max_slowdown | 新代码的 decode 步耗时超过旧代码的这个倍数（例如 1.2）就回滚 |
| same_output | 新代码不应改变数值时设为 true（重构、优化）：固定 decode 步的输出变化超过 output_tol（最大绝对差除以最大绝对值，默认 1e-3）就回滚 |
| watchdog_s, watchdog_grace_s, on_hang | 通信看门狗：默认 300 s、10 s、"exit"；on_hang="log" 只记日志不退出 |
| probation_steps, probation_s | 试用期：默认 100 个模型步、300 s；probation_steps=0 关闭 |
| restart | 遇到只能重启才能生效的改动时，在 supervisor 下自动重启，默认 false |
| recompile | 改动落在 torch.compile 编译区里时，在 finalize 里用新代码重新编译并重录图，默认 true；false 时报 restart_required |
| background_compile | 编译区改动先在旁路进程里编译（服务照常跑旧代码），编完才暂停、加载产物、重录图，默认 true；只用于单卡引擎，多卡自动退回前台重编译 |
| background_timeout | 旁路编译的超时，默认 1800 s；超时或失败时退回前台重编译 |
| refresh_state | 要按新源码重新取值的模块级状态，"模块.名字" 列表，支持通配符；默认空（状态全部保留旧值） |
| fault | 测试用：在指定阶段故意制造失败，例如 "finalize"、"prepare:worker0" |
| fault_dp | 测试用：fault 只在这个 DP rank 的引擎上生效。DP 下 fault 还可以是 "scan"（这个引擎漏检改动）和 "decide"（客户端不发决定，模拟 API server 挂掉） |

## 原理（对应 RSInfer 的 6 条原则）

**1. 状态与逻辑分离：原地补丁**（vllm_hotswap/patcher.py）

把改过的模块重新执行到一个临时命名空间（暂存），然后逐个对比函数和类，把新代码"写进"旧对象：
- 函数直接替换 \_\_code\_\_，默认参数和闭包里的单元也一并更新。
- 类原地加入、更新方法，property、staticmethod、classmethod 和嵌套类都会处理。

对象身份始终不变。所以下面这些引用都不需要改动，下一次调用就会执行新代码：其他模块里 from x import y 拿到的副本、CustomOp 缓存的 \_forward\_method、torch.library 注册的实现函数、已经创建的层实例。

还有三类对象会原地更新，不能简单当成状态保留：

- Triton 内核（@triton.jit，以及 autotune、heuristics 包装）：源码变了时，把新内核的状态写进旧的 JITFunction 对象，清掉它的编译缓存和 autotune 结果，下一次 launch 重新编译。调用了它的其他内核（例如 @triton.jit 的辅助函数被改了）也会被找出来，一并清缓存。源码没变的内核保留编译缓存。改过的内核记在报告的 kernels_changed 里，并且一定触发 CUDA Graph 重录：已录好的图里是旧内核的二进制，单测 test_triton.py 验证过图回放还是旧结果。
- functools.lru_cache 包装的函数：更新被包装的函数，然后清空缓存，避免返回旧代码算出的结果。
- functools.partial：更新它指向的函数和绑定的参数，回滚时恢复。

除了函数、类、内核和不可变常量，模块级的其他对象（dict、缓存、logger、实例）一律视为状态，保留原值。如果其中某个由纯数据组成的非空字面量（例如一张常量映射表）在源码里改了，它的新值默认不生效，报告的 warnings 和日志里会列出它的名字。要让某个状态按新源码重新取值，用 refresh_state 选项列出它（"模块.名字"，支持通配符，例如 "vllm.model_executor.models.qwen3._TABLE"），提交时用新源码执行出的值替换旧值，回滚时恢复。

删除：源码里删掉的顶层函数、类、变量，以及类里删掉的方法，热更新后也会从旧模块和旧类上删掉（回滚时恢复）。"原来有哪些名字"来自导入时记录的模块字节码（插件注册时挂在 SourceFileLoader.get_code 上，只记录 vllm 下的模块）或上一次热更新的新源码，所以不会把运行时动态加进模块的名字、导入的子模块当成"被删了"；新源码里仍然出现的名字也不删。被删的函数如果还被别处引用（from x import y 的副本、注册表），它的代码会被换成一个抛 RuntimeError 的桩，调用时报错，而不是悄悄跑旧代码。报告的 removed 列出删掉的名字。

运行时闭包：函数里定义的内部函数（闭包、装饰器返回的 wrapper、注册进回调表的 lambda）在调用时才创建，模块对象上找不到它们。热更新时用 gc 找出由被改文件创建、qualname 对应被改内部函数的函数对象：参数和捕获变量不变时直接换 \_\_code\_\_（报告 closures_patched）；捕获变量或签名变了的不能原地换，列在 stale_closures 里并打警告，要重新创建它们的外层对象才生效。

**2. 显式依赖图：只重建受影响的部分**（vllm_hotswap/worker_ops.py）

每个改动文件按 GPU 影响分为三类：

| 类别 | 判断方法 | 处理 |
|---|---|---|
| live | 不在下面两类里，例如调度器、采样器、输入准备 | 补丁即生效 |
| captured | 存在 CUDA Graph，并且满足其中一条：该文件在 eager 的 prefill 或 decode forward 中被执行过（用 sys.setprofile 追踪，包括 Triton 内核 launch 的源文件）；该文件定义了模型里某个层或其 attention impl 的类；改动里有 Triton 内核 | 释放旧图并重录（FULL 图和分段图都会清） |
| traced | 被 Dynamo 编译进了 torch.compile 图 | 拒绝，要求重启 |

traced 这一类的文件列表来自 Dynamo 本身。vLLM 算完编译缓存的哈希后会清空 traced_files（vllm/compilation/backends.py:1036），所以插件在清空前包装 VllmBackend.\_\_call\_\_ 留了一份；AOT 缓存加载的情况则从产物的 source_info 里读取。如果模型已经编译却拿不到文件列表，就直接拒绝，不冒险。

只动了注释或行号的模块属于语义无变化：只更新代码对象（保证报错时的行号正确），不做任何 GPU 侧的工作。

**3. 安全点**（vllm_hotswap/engine.py）

复用 vLLM 现成的 pause_scheduler(mode="keep")。调度停下以后，engine core 会等 batch_queue 中仍在执行的批次跑完，进入空闲回调，在这个时间点换代码。finalize 成功之后，中止已经用旧代码跑过的请求（inflight="recompute" 时改为抢占重算），然后清空前缀缓存、KV 和 encoder cache，避免旧代码算出的缓存被新代码接着用。还没开始的请求保留。改动被拒绝或回滚时，请求和缓存都不动。

**4. 事务：要么全成，要么全不成**

| 阶段 | 内容 | 失败时 |
|---|---|---|
| prepare | 所有进程暂存新代码，做一次"补丁后立即回滚"的试运行；检查各 rank 的源码哈希是否一致，以及各 worker 检测到的改动是否相同。不相同时（例如另一个节点通过 NFS 属性缓存读到旧的 mtime）用并集作为显式模块列表重做一次，按文件内容算哈希；仍不相同则拒绝。这个阶段不做任何跨卡通信 | 什么都没改，状态为 rejected |
| baseline（verify 时） | 用旧代码跑一个 8 请求的 decode 步（和服务时一样，有图就走图），记下中位耗时和输出。旧代码本来就在所有 rank 上跑这些通信，所以是安全的 | 什么都没改，rejected |
| commit | 所有进程原地打补丁（只用 CPU，不做集合通信） | 所有进程回滚 |
| build | worker 做只涉及本卡的 GPU 工作，例如 \_\_init\_\_ 改动时重建模型 | 所有进程回滚 |
| rehearse | 改动涉及模型 forward 时，每个 worker 用新代码单独跑 eager dummy forward，形状默认取三种：8 个 token 的 prefill、满 token 预算（max_num_batched_tokens）的 prefill、和当前正在服务的 decode 批次一样多的请求（至少 8 个）带同样长的已有上下文（至少 256）。decode 只读已有 KV 块，写入落在 PAD slot，不改任何请求的 KV。期间把 TP 的集合通信（all_reduce、all_gather、reduce_scatter、broadcast 等）换成本地的假实现，不和其他 rank 通信，同时记录每次通信的组、操作、形状和 dtype | 所有进程回滚。新代码只在某个 rank 上抛异常时在这里就能发现；同一个组里各 rank 记录的通信序列（顺序、操作、形状、dtype）不完全一样时也回滚，报错里写出第一处不同 |
| finalize | worker 判断要不要重录 CUDA Graph（需要跑一次 forward），按需重录，然后跑一次 probe_forward；verify 时再跑一遍 baseline 的 decode 步，和旧代码比耗时和输出。这些都包含 TP/PP 的集合通信，期间有看门狗 | 所有进程回滚；已经进入 finalize 的 rank 用旧代码再录一遍图。某个 rank 在这里失败而其他 rank 卡在通信里时，看门狗让卡住的 worker 退出，引擎报 failed，需要重启 |
| finish | 恢复调度，进入试用期（见第 7 节）：事务不关闭、回滚记录保留，直到新代码跑满 probation_steps 个模型步（默认 100）或 probation_s 秒（默认 300），才把新代码设为基线 | 试用期内任何一步（调度、任意 worker 的模型执行、输出处理）抛异常：所有进程回滚，已经在新代码上跑过的请求以 error 结束，引擎继续服务 |

把 GPU 校验单独放到最后一个阶段、并在前面加一次 rehearse，是为了防止某个 rank 在进入集合通信之前就失败了，其他 rank 卡死在 NCCL 里。

每次事务都会留下可核对的记录：

- code_id：每个进程把已经提交的模块按"文件路径 + 源码哈希"做哈希。提交后报告里有每个进程的 code_id，worker 之间不一致时打 ERROR 日志。
- rollback_clean：回滚后逐个比较被改模块里每个函数、类、Triton 内核当前实际在跑的代码（code 对象的字节码、常量、名字、行号表；Triton 用源码），和 prepare 时记下的是否相同；再比较每张卡的 torch.cuda.memory_allocated() 和事务开始前的差值（容差 16 MiB）。没恢复的对象列在 not_restored 里，显存差值在 hbm_residual_bytes 里，不干净时打 ERROR 日志。注意这里不能用 marshal.dumps 做哈希：它的输出受引用计数影响，同一个 code 对象在录图前后会得到不同结果，最初的实现因此误报过。
- 回滚不干净就冻结：只要有一个进程回滚失败或 rollback_clean 为假，之后的 /hot_reload 一律返回 rejected、frozen=true，不再在半恢复的状态上叠加改动，只能重启。RSI 运行时遇到 frozen 会直接重启引擎，再接着跑这次试验。

分布式一致性的检查。哪些代码会触发通信、各 rank 会不会走到同一条通信路径，有些看源码就能知道，有些（例如 if hidden_size > 4096: all_reduce(x) 里各 rank 的 hidden_size 是否一致）只有运行时才知道。所以每次热更新都由引擎自己做下面这些检查，结果写进报告：

| 检查 | 做法 | 报告字段 | 不通过时 |
|---|---|---|---|
| 静态分析 | 比较每个被改函数新旧字节码（含内部函数）里引用的通信相关名字（all_reduce、all_gather、reduce_scatter、broadcast、send/recv、barrier 等），列出新增和删除的；函数里同时出现通信和 rank 相关的名字（rank、is_first_rank 等）时单独标出 | comm.static | 只报告（是过近似，不拦） |
| rank 通信轨迹 | prepare 时用旧代码、rehearse 时用新代码，在同样的形状上各跑一遍，本地假通信记录每次调用的组、操作、形状、dtype。新旧之差写进报告；同一组内各 rank 的新轨迹必须完全一致 | comm.rehearsal | 回滚（真实通信下这种情况会卡死或者混数据） |
| 版本检查 | 每个进程的 code_id；prepare 检查各 rank 源码哈希一致 | code_id | 拒绝 / ERROR 日志 |
| 真实形状预演 | rehearse 的形状包括满预算 prefill 和当前服务中的 decode 批次（请求数、上下文长度），也可以用 rehearse_shapes 指定 | — | 回滚 |
| 通信看门狗 | finalize 时每个 rank 把进度写进 torch.distributed 的 store，后台线程盯着：某个 rank 失败后，还停在 finalize 里超过 watchdog_grace_s（默认 10 s）的 rank 认为卡在通信里；finalize 总时长超过 watchdog_s（默认 300 s）也算。日志写出每个 rank 的状态，on_hang="exit"（默认）时退出卡住的 worker | engine_failed、status failed | 引擎几秒内失败而不是永远卡住，需要重启 |
| 数值和性能 | verify（或 max_slowdown、same_output）时，提交前用旧代码跑一个固定的 decode 步记下耗时和输出，finalize 后用新代码再跑一遍比较 | verify | 超过 max_slowdown 或 output_tol 时回滚 |

只有 rank 0 和 rank 1 输入相同、代码相同时，通信轨迹才应该相同，所以这个比较在 TP 和 PP 的每一个组里做；DP（MoE）和 EP 下没有本地假通信，跳过 rehearse 和轨迹比较，verify 也不支持 DP。

**5. 版本化并存**（vllm_hotswap/native.py）

C++/CUDA 源码改动后，用源码哈希生成新的扩展名和 torch.library 命名空间（宏 HOTSWAP_NS），编译出新的 .so，和旧版本一起加载。调用方通过 native.ops(name) 在调用时取当前版本。abort 时切回旧版本。示例见 tests/native_demo/。

**5b. 编译区的前台重编译**（worker_ops.py _recompile）

改动的文件被追踪进 torch.compile 图时：prepare 标记 recompile；rehearse 临时让编译模块走 Python forward（否则跑的还是旧编译图）；finalize 释放 CUDA 图，把每个编译模块的状态（编译好的函数、字节码、缓存目录）存一份在内存里，用 reset_compile_wrapper 清掉，按 vLLM 启动时的方式跑 dummy forward 重新编译（包括 compile_sizes 和各编译区间），再录图、跑 probe。失败时从内存恢复旧的编译状态再录图。测试结果：单卡 MLP 改动重编译 9.3 s；只在编译时失败的改动（graph_break）4.8 s 回滚干净；跨节点 TP=2 重编译 10.8 s，两个 rank 同时进行。

**5c. 后台编译**（bgcompile.py）

单卡引擎（没有 TP、PP、DP）上，编译区的改动不先暂停：hot_reload 先问 worker 改动是否落在编译图里（compile_targets，不暂停、不改任何东西），是的话另起一个进程：拿服务的 VllmConfig（去掉运行时登记的层、计数器、缓存目录）、假权重、私有编译缓存目录，从磁盘冷导入新代码，跑一次和 vLLM 启动时一样的 profile forward（skip_attn，不需要 KV cache），生成 AOT 产物。这段时间服务照常用旧代码处理请求。编完以后在引擎线程上跑正常的事务，finalize 里用 vLLM 的 _try_load_aot_compiled_fn 加载产物（它按磁盘源码校验：编译期间文件又被改过就加载失败），再重录图。产物是冷进程编出来的，记录的源码正确，所以这里可以用 AOT。加载失败、旁路编译失败或超时，都退回前台重编译；前台也失败就回滚到旧编译产物。

测试结果（tests/e2e_bgcompile.py，Qwen3-0.6B 单卡，compile 模式，热更新期间另一个线程不停发请求）：旁路编译 27 到 30 s，期间完成约 690 个请求、请求之间没有停顿、输出都是旧代码的；之后服务暂停 4.0 s（加载产物 0.06 s，重录图 3.0 s），前台重编译是 7.4 s。改回原代码同样 4.2 s。编译不过的改动（graph_break）：旁路编译失败，退回前台，再失败，回滚干净，输出不变。

限制：只支持单卡引擎；旁路进程要装下一份模型（假权重也占显存）；supervisor 的 overlay 生效时不走后台（旁路进程会从磁盘导入，和服务进程的代码不一致）。

**6. 冷验证**（vllm_hotswap/coldcheck.py）

另起一个全新进程，从零导入当前代码，用贪心解码跑同一组 prompt，和热更新后的结果逐 token 比对。

**7. 试用期、动作等级、重启和版本**（probation.py、supervisor.py、versions.py）

试用期。rehearse 和 probe 跑的都是 dummy 批次，有些错误只在真实请求上出现（某个输入、某个批大小、某个长度）。所以提交后事务先不关闭：engine 包住 step_fn，新代码跑满 probation_steps 个模型步或 probation_s 秒之前，任何一步抛异常都会：

1. 等还在执行的批次跑完（结果丢弃），保证回滚时没有 worker 在忙；
2. 所有进程回滚到旧代码（需要时重录图；重建过的模型用旧代码再重建一次）；
3. 已经在新代码上跑过的请求以 finish_reason error 结束（错误码 hot_reload_rolled_back），还在排队的请求之后用旧代码跑；清空缓存；
4. 引擎继续服务。报告和 hotswap_state 里有 probation_rollbacks、last_probation_failure（含失败请求的 id）。

试用期内某一步出现 RPC 超时或 worker 已死（例如 PP 下只有第一段抛异常，第二段一直等它的中间结果），不尝试回滚，直接让引擎失败，交给 supervisor。下一次热更新开始时，上一个还在试用期的更新直接转正。试用期救不了的两种情况：worker 进程已经死了（例如 CUDA illegal memory access 会破坏 CUDA context），或者只有某个 rank 失败、其他 rank 卡在集合通信里。这两种由外部 supervisor 处理。

动作等级。报告的 action 写出这次更新实际做了什么，从便宜到贵：none（没改或被拒绝）、python（只换 Python 代码）、graphs（重录了 CUDA 图）、compile（重新编译了 torch.compile 图并重录）、rebuild（重建了模型）、restart（只能重启才能生效）。判定为 restart 的情况，报告里还有 restart_required=true：

- KV cache 布局变了：prepare 时按旧代码、build 时按新代码各算一遍每层的 KV cache 配置（spec 的形状、dtype、page size、对齐），不同就回滚。KV cache 是按旧布局分配的，新代码按新布局读写会越界或读错。
- 非模型类的 \_\_init\_\_ 改了，而这个类在进程里有活的实例（用 gc 找，例如调度器、model runner、通信器）：这些实例是旧 \_\_init\_\_ 建的，新代码可能依赖新加的属性。engine 进程和 worker 进程各自检查。allow_init_change=true 可以跳过。
- 模型类的 \_\_init\_\_ 改了但模型不能原地重建（LoRA、投机解码等）。

restart=true 且服务跑在 supervisor 下时，遇到 restart_required 会在日志里记一条 restart，2 秒后（先把这次的回复发出去）停掉服务，supervisor 用磁盘上的代码重新拉起，这次不算崩溃。不在 supervisor 下时只报告 restarting=false。

supervisor。用法：

```
python -m vllm_hotswap.supervisor --state-dir ~/.cache/vllm_hotswap -- \
    vllm serve Qwen/Qwen3-0.6B --port 8000
```

- --state-dir：版本库和日志的目录。
- --window：崩溃发生在某次更新生效后这么多秒以内，就算它的责任，默认 600。
- --max-restarts：window 内最多重启几次，超过就放弃，默认 5。
- --health-url、--health-timeout：可选，/health 超过这么多秒不响应也当成崩溃（卡死）。

supervisor 给子进程设置 VLLM_HOTSWAP_STATE_DIR，每个进程在导入时记下 vllm 各模块的源码，每次提交把新旧源码按内容哈希存进 <state dir>/src/，engine 在日志 journal-N.jsonl 里记 attempt、live（带 parent code_id、code_id、action、verify、mem_delta_bytes）、settled、rolled_back、restart。服务意外退出时（vllm serve 引擎死掉后退出码是 0，所以只要不是 supervisor 自己要停的都算），supervisor 读日志：最后一次生效且没回滚的更新，如果还在试用期、或者生效不到 window 秒，就怪它，用它之前的代码重启（这些文件从版本库导入，不读磁盘），并把它的版本隔离：磁盘上还是这个内容时，/hot_reload 不会再应用它（返回 noop），改一次文件才会。崩溃记录在 crashes.jsonl。磁盘上的文件始终不动，保留你的改动。

版本历史。hotswap_state 的 history 是最近 64 次生效的更新：txn、code_id、parent、action、生效时间、结局（probation、settled、rolled_back）。某个请求的输出来自它执行时在线的代码，可以按时间对上。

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

### 2026-12-11 补测（自动模式、中止旧请求、清缓存、冷验证接口）

| 测试 | 结果 |
|---|---|
| tests/test_patcher.py：17 项（新增常量表改动告警） | 全部通过 |
| tests/e2e_auto.py eager / graph（AsyncLLM，多进程引擎，async scheduling 开启） | 4 项全部通过 |
| ├ 4 个长请求生成中，改模型 forward 后发新请求 | 热更新等当前批次结束才执行（走 Future 路径）；4 个旧请求以 abort 结束；新请求从第一个 token 起就是新行为；eager 0.2 s，graph 0.8 s（含重录） |
| ├ 改回后同样的 prompt | 和改动前逐 token 一致 |
| ├ 长 prompt 先进前缀缓存，再改 MLP | 热更新后的输出和冷启动逐 token 一致。对照：去掉清缓存后这项不一致（第 1 个 token 起） |
| └ 改出语法错误 | 连续两个请求都以 GenerationError 失败，错误里带 SyntaxError；改回后恢复正常 |
| 对照：自动模式在 engine 线程里阻塞等待热更新 | 120 s 超时，确认会死锁（当前实现不阻塞） |
| tests/e2e_async.py graph（inflight="recompute"） | 通过：8 个请求无失败，第 48 到 49 个 token 起换成新行为；冷验证一致 |
| tests/e2e_llm.py eager / graph / compile | 全部通过 |
| tests/e2e_rebuild.py graph | 6 项全部通过 |
| vllm serve + POST /hot_reload 带 coldcheck（MLP 乘 1.5） | committed，冷验证一致，整个请求 56 s；缺少 prompts 返回 400 |

### 2026-12-11 跨节点 TP=2（ghpc007 GPU 2 + ghpc008 GPU 2，NCCL 走 IB）

脚本：tests/mn_run.sh {eager,graph} tests/e2e_llm.py。在 008 上用 --headless 起 rank 1，在 007 上跑测试。两边从 NFS 上同一份 vllm 拷贝导入，测试改的文件两边都能看到。两边要显式设成相同的 max_num_batched_tokens 和 max_num_seqs：离线 LLM 和 vllm serve 的默认值不同，不设的话 profile 时 dummy forward 的形状不一样，启动阶段就会卡在 all-reduce。

修复前发现的问题：

| 问题 | 现象 | 修复 |
|---|---|---|
| 008 上的 worker1 通过 NFS 属性缓存读到旧的 mtime，没检测到 qwen3.py 的改动 | 返回 committed，但只有 rank 0 换了代码，输出错误且不报错（" Bordeaux Champagne Champagne…"） | prepare 比较各 worker 的改动集合，不一致就用并集按内容重做 |
| finalize 阶段开头只有 worker1 失败 | worker0 卡在 probe_forward 的 all-reduce 里 | 把只涉及本卡的工作拆到 build 阶段；finalize 中途失败仍会卡住，见限制 |
| graph 模式下 prepare 里为判断是否重录图跑了一次 forward，只有检测到改动的 rank 会跑 | worker0 卡在 all-reduce，1200 s 后超时 | 这个判断挪到 finalize，此时各 rank 的改动集合已经保证一致 |

修复后：

| 测试 | 结果 |
|---|---|
| e2e_llm eager，TP=2 | 12 项全部通过。其中一次 worker1 又漏检了改动，被重新 prepare 修正，两个 rank 哈希一致，输出正确 |
| e2e_llm graph，TP=2 | 12 项全部通过。改模型 forward 时两边一起重录图，1.5 s；\_\_init\_\_ 改动重建模型 3.2 s |
| worker1 在 commit 或 build 阶段故意失败 | 两个 rank 都回滚，没有卡住 |
| 单卡回归：e2e_llm eager/graph、e2e_auto eager/graph、e2e_rebuild graph、e2e_async graph | 全部通过 |

每个 e2e 测试都会临时改动真实的 vllm 源文件，结束时一定恢复原样。补测是在一份 vllm 包的拷贝上跑的（PYTHONPATH 指向 /local 下的拷贝），没有改动仓库里的文件。

### 2026-12-11 第二轮（Triton 内核、rehearse、可核对记录、异步冷验证、DP）

全部在 vllm 包的拷贝上跑（PYTHONPATH=~/lxy/hsx-mn），不改仓库里的文件。

| 测试 | 结果 |
|---|---|
| tests/test_patcher.py 19 项 + tests/test_triton.py 4 项 | 全部通过。test_triton：改内核后生效且可回滚；源码没变的内核保留编译缓存；改被调用的 @triton.jit 辅助函数后调用方重新编译；已录好的图回放仍是旧内核 |
| tests/e2e_kernel.py eager / graph / compile：运行中只改 Triton 内核文件（qwen3 forward 末尾 launch 它） | 全部通过，graph 下自动重录，热更新输出和冷启动逐 token 一致 |
| tests/e2e_llm.py eager / graph / compile | 全部通过。每个回滚都满足 rollback_clean（代码对象全部恢复，显存差值 0），每个提交各 worker 的 code_id 一致 |
| tests/e2e_auto.py eager / graph、e2e_async.py graph、e2e_rebuild.py graph | 全部通过 |
| tests/e2e_http.py eager：vllm serve + 自动模式 + VLLM_HOTSWAP_COLDCHECK | 3 项通过：保存后下一个请求触发热更新，后台冷验证一致（冷验证 56 s）；async 冷验证 0.04 s 返回；故意让冷端不同（hf_overrides）时返回 409 并给出第一个不同的 token |
| tests/mn_run.sh eager / graph：跨节点 TP=2 | 全部通过，包括"只有 worker1 在 rehearse 阶段出错时两个 rank 都回滚、没有卡住" |
| tests/dp_run.sh eager / graph：跨节点 DP=2（API server + DP0 在 007，DP1 headless 在 008） | 3 项通过：两个引擎一起提交；只让 DP1 在 finalize 失败时，已经停住的 DP0 也回滚，两边 rollback_clean；改回后输出恢复 |
| Qwen3-8B graph / compile（e2e_llm 全套） | 全部通过 |

DP 第一次跑时有一次失败：008 上的引擎通过 NFS 读到旧的 mtime，没检测到改动，报 noop；DP0 按规则回滚，两边都还是旧代码（安全，但热更新没生效）。已经补上和 TP 相同的处理：有引擎 noop 而别的引擎检测到改动时，用并集作为显式模块列表按内容重做一次。重跑 eager 和 graph 都通过，但这两次 008 第一次就检测到了改动，重做这条路径还没有在实际环境里被触发过。

Qwen3-8B（H100 单卡）耗时：LLM() 构造（加载权重、分配 KV、录图，不含 import 和进程启动）graph 31.7 s、compile 29.6 s（编译缓存命中）；同一测试里 0.6B graph 是 14.8 s。热更新：改调度器 0.07 s，改模型 forward 并重录图 1.8 s，\_\_init\_\_ 改动重建模型并重新加载 8B 权重 5.4 s。0.6B 对应是 0.05 s、1.5 s、3.5 s，热更新耗时只随要重录的图和要重载的权重增加。

### 2026-12-11 第三轮（删除、首步一致性、闭包、refresh_state、自动模式、PP）

新增检查：

- 单测 test_patcher.py（25 个）：删函数、删类方法、包的子模块不误删、新源码里仍出现的名字不删、回滚恢复被删的名字、运行时闭包换代码、捕获变量变了的闭包进 stale_closures、refresh_state 取新值并能回滚。另外在一个装满 vllm 的进程里扫了 770 个模块，误删 0 个。
- test_auto.py：懒加载的新模块不触发热更新；偶发失败只让一个请求失败，下一个请求重试。
- e2e_llm.py：deleted_function_removed（删掉的函数从模块上消失，旧引用调用时报错）；first_step_failure_rolls_back_all（engine 侧代码让第一次 schedule() 抛异常，engine 和 worker 一起回滚，之后再热更新是 noop）；long_context_error_in_rehearse（只在 decode 带长上下文时出错的代码在 rehearse 被拦下）。
- PP=2：pp_last_stage_error_in_rehearse，只在最后一个 stage 出错的代码在 rehearse 被拦下，另一个 stage 没有卡住。
- DP=2：dp_engine_fails_before_finalize（一个引擎在 build 失败，两边都回滚，MoE 下也不卡）。

全量回归（21 项全部 all_ok）：

| 项 | 结果 |
|---|---|
| 单测（patcher、auto、triton） | 通过 |
| e2e_llm eager / graph / compile（0.6B） | 通过 |
| e2e_llm graph / compile（8B） | 通过 |
| e2e_auto eager / graph、e2e_async graph、rebuild graph、e2e_http eager | 通过 |
| e2e_kernel eager / graph / compile | 通过 |
| 跨节点 TP=2 eager / graph | 通过 |
| 跨节点 PP=2 eager / graph | 通过 |
| 跨节点 DP=2 eager / graph（稠密） | 通过 |
| 跨节点 DP=2 eager（Qwen3-30B-A3B-GPTQ-Int4，MoE） | 通过 |

### 2026-12-11 第四轮（分布式一致性反馈：通信分析、rank 轨迹、真实形状、看门狗、verify）

新增检查：

- 单测：test_comm_change_reports_collectives（静态分析报出新增的通信，以及和 rank 相关名字同时出现的通信）。
- e2e_llm：comm_change_reported（加一个结果不用的 all_gather：静态分析报出，TP=2 时 rehearsal 轨迹差异里有 "+1 x all_gather (1, 1024):bfloat16"，正常提交）；verify_same_output_commits（数值不变的改动，same_output=True 下提交，输出差 0）；verify_output_change_rolled_back（输出置零，same_output=True 下回滚）；verify_slowdown_rolled_back（eager 下 forward 里 sleep 50 ms，decode 步 9.4 ms → 59.6 ms，max_slowdown=1.5 回滚）。
- 跨节点 TP=2：rank_dependent_collective（只有 rank 1 多做一次 all_gather）和 rank_dependent_shape（各 rank all_gather 的形状不同），都在 rehearse 后因为轨迹不一致回滚，报错写出第一处不同（例如 call #57: worker0 all_gather (1, 1024)，worker1 all_gather (2, 1024)）。没有这项检查时，这两种改动会在 finalize 的真实通信里卡死。
- e2e_watchdog.py（跨节点 TP=2）：worker1 在 finalize 开头失败，worker0 卡在 probe 的 all_reduce 里。看门狗 5 s 宽限后让 worker0 退出，hot_reload 6.9 s 返回 status failed、engine_failed=True，之后的 generate 立刻抛 EngineDeadError，不会一直卡住。

过程中修掉的问题：

- prepare 里判断"改动是否涉及 forward"的 dummy decode 在 graph 模式下回放了 CUDA 图，图里是真实的 NCCL 通信，本地假通信替换不到；另一个 rank 没检测到改动、没跑这一步，于是卡住（TP=2 graph 首次跑时 prepare 超时）。改为强制 eager。
- PP 下最后一个 stage 的 dummy 输入是接收缓冲区，会被前面的 forward 原地改写，导致 verify 前后输入不同。比较前用固定种子填充。
- 冷验证监视器把第一次轮询时的提交数当基线，服务起来后马上发生的提交会被漏掉；改为从 0 开始计。

全量回归 22 项（第三轮的 21 项加 watchdog_tp2）全部 all_ok。

### 2026-12-12 RSI 试验运行时（H100 单卡，Qwen3-0.6B）

tests/e2e_rsi.py {eager,graph,compile}、tests/e2e_rsi_http.py，全部通过。每次试验的总耗时（带速度测量的试验里，速度测量约占 1 到 3 s）：

| 场景 | eager | CUDA Graph | torch.compile |
|---|---|---|---|
| 启动（含参考输出和基线速度） | 23 s + 4 s | 25 s + 1.5 s | 42 s + 1.3 s |
| 改模型 forward，只查正确性 | 0.24 s | 2.0 s | 7.7 s；换回编译过的版本 4.5 s |
| 改模型 forward，查正确性和速度 | 3.5 s | 2.9 s | 8.7 s |
| 改调度器 | 0.7 s | 2.0 s | 6.2 s |
| 新代码抛异常（回滚） | 0.8 s | 4.2 s | 12 s |
| 新代码让进程退出（重启引擎） | 8.9–9.6 s | — | — |
| 需要重启才能生效（改调度器 \_\_init\_\_） | 12.8 s | — | — |
| 接受并冷启动核对 | 40 s | — | — |

- 参考输出两次 teacher forcing 完全一致（max_abs 0）；eager 和 CUDA Graph 下数值不变的改动 max_abs 也是 0。torch.compile 下两次编译同一份代码可能选到不同内核（Inductor 会实测挑选），差异最大见过 0.048，在默认容差 0.1 以内。
- 速度：decode 负载重复测量的差异在 0.6% 以内；在 schedule() 里每次 sleep 3 ms，decode 慢 30%，判为变慢；同时 prefill 快了约 4%（请求攒成更大的批次），所以整体判为 mixed。
- 连续 30 次试验（CUDA Graph）：显存不变，每次耗时不增长。修复前改调度器的试验每次多 0.05 s：闭包扫描记住的旧代码对象只增不减。
- 引擎进程退出时，vLLM 的同步客户端只标记 engine_dead，正在等待的 LLM.generate 和 call_utility 会一直卡住（上游问题）。插件里起一个线程，发现引擎死掉就往输出队列里放 EngineDeadError，并让等待中的 utility 调用失败。
- 在同一个进程里重启引擎约 8.5 s（不用重新 import vllm），比从头启动的 23 s 快。
- 回滚不干净（测试里在 abort 阶段注入故障）之后，下一次 reload 被拒绝并标记 frozen，下一次试验自动重启引擎，正确性通过。

### 2026-12-12 多卡（ghpc000，4 张 RTX A5000，Qwen3-0.6B，VLLM_BATCH_INVARIANT=1）

| 配置 | 通过的测试 |
|---|---|
| TP=1 | e2e_llm eager |
| TP=2 | e2e_llm eager / graph / compile，e2e_rsi graph / compile，e2e_kernel graph |
| PP=2 | e2e_llm eager / graph / compile，e2e_rsi eager / graph / compile |
| DP=2（单节点） | e2e_dp eager / graph |
| TP=4 | e2e_llm eager / graph，e2e_rsi graph |
| TP=2×PP=2 | e2e_llm eager / graph |

- 多卡下编译版本的复用：每个 rank 先查自己的缓存，再用 world 组做一次 MIN all_reduce，所有 rank 都有才复用，否则一起重新编译。TP=2 换回编译过的版本 5.5 s，重新编译 13–16 s。DP>1 时不复用（MoE 的各引擎 forward 是联动的，不能各自决定）。
- PP=2 时 forward 前面的 stage 返回 IntermediateTensors，测试里的改动只对 Tensor 生效。PP 流水线会掩盖调度器里的短 sleep，测试用 30 ms。
- 同时跑两组测速会互相抢 CPU，出现假的"变慢"。测速类测试要单独跑。

### 2026-12-12 接入 agent（超时、MCP、分析、留出负载、时间戳、自动提交）

tests/e2e_rsi.py eager / graph / compile（H100 单卡）、tests/e2e_rsi.py eager / graph（A5000 TP=2，VLLM_BATCH_INVARIANT=1）、tests/e2e_mcp.py（H100 和 A5000 单卡）、tests/e2e_rsi_http.py、tests/e2e_llm.py eager、单元测试 38 个，全部通过。

- 超时：候选在 schedule() 里死循环，时限 60 s。到时杀掉引擎进程和 worker，按基线重启，结论 timeout，整次试验 69–72 s（重启 9–12 s）；下一次试验正确性通过。TP=2 时两个 worker 进程一起被杀掉。
- 留出负载：在调度器里 sleep 30 ms 的候选，接受时留出负载慢 3.6 倍，被拒绝，磁盘上的代码不变；force 后接受；之后把原调度器作为候选，判为 better，接受，holdout_vs_start 回到 1.00。数值不变的改动接受时留出负载判为不变。H100 上默认留出负载每次测量约 17 s（启动时一次，每次接受一次）；A5000 TP=2 约 44 s。
- 分析：H100 上 decode 负载一遍 1.2 s，返回各内核占 GPU 时间的比例（FlashAttention 22%，两个 GEMM 10% 和 8%）和各进程的 Python 函数。A5000 TP=2、开 batch invariance 时，custom all-reduce 内核占 GPU 时间的 83%。
- 分析的副作用：torch.profiler 停止后 CUPTI 默认不卸载，之后每次内核启动都变慢，同一引擎上的试验和留出负载因此慢了 5–14%（A5000 和 H100 都测到），一个数值不变的改动被判成 worse、接受被拒。现在开始分析前设置 TEARDOWN_CUPTI=1：分析前后速度不变，再分析一次也正常，CUDA Graph 模式下也没问题。
- 报错位置：单卡时 worker 和引擎在同一个进程，异常的 traceback 直接可用。TP=2 时 worker 在别的进程，执行器只把异常消息传给引擎（"Worker failed with error 'boom'"）。现在插件在 worker 进程里记下异常的完整 traceback，试用期回滚时收集起来，试验结果里能看到出错的文件和行（qwen3.py 第 506 行）。
- MCP：initialize、tools/list、status、profile、没有改动时的提示、preview、trial、accept（留出负载通过，生成提交，源码目录 HEAD 指向它）、worktree 落后于基线时拒绝、sync（切到新基线，worktree 里的笔记保留）、不在白名单的 diff 被拒，11 项通过。分析之后的试验速度变化 0.4%，判为不变。
- H100 eager 下出现过一次：数值不变的改动在启动后的第一次试验里 max_abs 0.084，之后同一份代码的试验都是 0。可能是同一形状的 GEMM 在不同内存对齐下选了不同内核（启动时多跑了留出负载，显存分配位置变了）。在默认容差 0.1 以内，判为 same；真正改错的候选（hidden states 减半）偏差 3.7。

### 2026-12-12 agent 试点（Claude Code 无头模式，A5000 单卡）

布置：试验运行时用 --commit 和 --budget，源码目录是 git 仓库，agent 在 worktree 里改代码，只给 7 个 MCP 工具和读写文件的工具（不给 shell）。transcript 用 stream-json 记录，结束后用 journal_report 汇总。

试点 1（Qwen3-8B，CUDA Graph，默认负载缩小后每次试验 19 s）：agent 连上了，调了 status 和两次 profile，判断 decode 的 GEMM 已经用到带宽的 85–90%、prefill 到峰值的 82%。它试着改 arg_utils 里 max_num_batched_tokens 的默认值，preview 显示 python（实际上这个改动到不了正在跑的引擎），它又改回去了。0 次试验，173 s 后停下，20 轮，1.03 美元。它反馈的困惑有 3 个：分析里不知道内核是哪行代码发出的；改配置为什么看起来能生效；2% 的阈值是什么意思。

针对这些问题的修改：
- 分析里加了内核归因（launched_by、ops）：另跑一小段 eager 负载（64 条请求，每条 4 个 token），开 with_stack 和 _ExperimentalConfig(verbose=True)，内核挂到前端算子上，沿 cpu_parent 往上找到 vLLM 代码行。两次分析之间不能卸载 CUPTI（卸载后再开的 profiler 记录到 0 个 GPU 事件），所以计时那次停止时 TEARDOWN_CUPTI=0，归因那次停止时 TEARDOWN_CUPTI=1。
- preview 和 trial 结果里加了 notes，说明只在启动时读的配置和前端代码不会生效。
- 说明里写清了快慢的判定规则（噪声带 = max(min_effect, 2 × 重复测量的半极差)），以及要用完整个预算。
- 修了 vllm.envs 热更新的问题：vLLM 运行时用 functools.cache 包了 envs 的 \_\_getattr\_\_（enable_envs_cache），热更新把包装换成了新函数，缓存丢了，decode 慢了约 5.5%，一个空改动接受时被留出负载拒绝。现在 patcher 遇到被 functools 缓存包住的函数时，原地替换里面的函数、清空缓存，包装本身不换（tests/test_patcher.py 有对应的单元测试）。

试点 2（Qwen3-0.6B，CUDA Graph，短请求负载：256 × 32→32 和 64 × 256→128，预算 25 分钟）：9 次试验，用时 536 s，每小时 60 次；试验耗时中位数 10.3 s；等待占 16%，其余是 agent 读代码和思考。结论：same 5 次、incorrect 3 次、unmeasured 1 次，没有 better，没有接受。86 轮，4.11 美元。agent 还剩 740 s 时就停了，理由是剩下的想法要么改数值，要么针对的 CPU 工作已经证明不在关键路径上。它试过的：allocate_slots 的 decode 快速路径（不变，调度器 CPU 和 GPU 是重叠的）；cuBLASLt（max_abs 0.12，超容差）；Qwen3 里改用已有的 fused_qk_norm_rope 算子（max_abs 0.12，1 个翻转）；每步内暂停 GC（不变）。

试点 2 暴露的工具问题和修改：
- 候选改了进程级状态（preferred_blas_library("cublaslt")），换回代码后设置还在，下一次试验在被污染的引擎上测，agent 只好自己写一个候选把设置改回去。现在 incorrect 或 crashed 后马上换回基线再查一遍正确性，对不上就重启引擎，结果里标 leaked_state。干净的情况下这一步约 0.2 s。
- 候选挂在活对象上的属性换回代码后也还在：第一版里缓存的"不适用"标志让第二版的快速路径一直不生效。这一点工具没法自动发现，说明里写明了（同一个想法的新版本换个属性名）。
- 基线 10 分钟漂移约 1.7%，候选一直比存的基线慢 1% 左右。现在基线超过 --refresh（默认 300 s）就在试验前重测。
- cProfile 让 Python 慢约一倍，agent 一开始以为引擎是 CPU 瓶颈。分析结果加了 unprofiled_s。
- agent 忘了 sync，上一个想法的改动混进了下一次试验。结果里一直有 files，说明里提醒它核对。

验证（H100 单卡，Qwen3-0.6B）：tests/e2e_rsi.py eager 和 graph 全部通过，新增 3 项检查：
- leaked_state：候选在模块里给 LogitsProcessor._get_logits 打补丁，结论 incorrect，带 leaked_state，引擎重启一次，下一次试验数值完全一致。
- baseline_refresh：试验前重测基线 4.3 s。
- profile_unprofiled。

tests/e2e_mcp.py 的 11 项和单元测试也都通过。test_native 需要 ninja，登录节点上没有，跳过。

试点 3（Qwen3-8B，A5000 单卡，CUDA Graph，短请求负载：256 × 32→32 和 64 × 256→64，预算 30 分钟）：
- 8B 在这张卡上参考输出不能完全复现：启动时参考连算两遍，最大差 0.061（0.6B 是 0），在容差 0.1 以内。一次测速约 47 s。
- 14 次试验，用时 893 s，试验耗时中位数 48 s，等待占 58%。结论：incorrect 6 次、same 5 次、crashed 2 次、rejected 1 次，没有 better，没有接受。89 轮，3.95 美元。又是提前停下，还剩约 10 分钟。
- agent 这次主攻 GPU 端：
  - 用已有的 fused_qk_norm_rope 算子，以及自己写的 4 版 Triton 融合内核（qk-norm+RoPE、只融合 qk-norm，尽量对齐 bf16 舍入）。偏差都在 0.10–0.13，刚好超过容差；参考自身的噪声就有 0.061。
  - 引擎空闲后先攒一小段到达的请求再调度：不变。
  - 中等 M 的 GEMM 按行拆分：不变，分析显示还是同一个内核。
  - cuBLASLt：incorrect，留下了进程级设置。leaked_state 检查发现后自动重启了引擎（重启 21 s，检查共 27 s），之后的试验正常。
- 它的判断：两组负载都是 GPU 瓶颈，GEMM 约 76–79 TFLOPS，decode 接近带宽上限，CPU 时间被异步调度盖住。剩下约 2% 的非 GEMM 内核只要换实现就会改变 bf16 舍入，36 层累积下来超过 0.1。

试点 3 暴露的问题和修改：
- 过期基线的重测原来放在试验开头，没通过正确性的试验也要先花 47–54 s 重测，3 次重测里 2 次浪费在 incorrect 的试验上。现在只在正确性通过、要测速时才重测。
- 分析的位置不够细：torch profiler 记录的是每一帧所在函数的定义行，同一个 forward 里的 q/k/v、o_proj 两次 GEMM 都落在同一行（qwen3.py:214），agent 反馈"归因是近似的"。现在位置里带上模块名（profiler 的 with_stack 本来就会记录 nn.Module 边界），例如 Qwen3Attention.forward > QKVParallelLinear、Qwen3Attention.forward > RowParallelLinear、Qwen3MLP.forward > MergedColumnParallelLinear。同一个内核被多处调用时，launched_by 列出前 3 处和各自占比。
- 没改的：
  - 容差 0.1 对 8B 偏紧（参考自身噪声 0.061，融合内核 0.10–0.13）。是放宽容差，还是改用"不超过参考噪声的若干倍"，属于评估策略，需要使用者决定。
  - agent 没有 shell，没法先离线验证内核是否逐位一致，每次数值实验都要占一次试验。

验证（H100 单卡）：tests/e2e_rsi.py eager 和 graph 通过；分析检查现在要求位置里出现 Qwen3Attention.forward > 或 Qwen3MLP.forward > 加 Linear 子模块。

### 2026-12-12 第四次试点（8B，默认 torch.compile，允许改配置）

为这次试点加的功能：
- 容差按参考噪声的倍数算：max(0.1, 3 × 参考噪声)，参考启动时算 4 遍。
- 候选可以改引擎参数（trial 的 llm={...}），或者用 restart=true 让只在启动时读的代码生效。这类候选在新启动的引擎上评估。用过某个候选配置的引擎进程不会给别的候选或基线再用，下一次试验先重启回基线配置。接受后，它的引擎参数成为基线的参数。模型、dtype、量化、显存比例等不允许改（FIXED_ARGS）。
- 基线用 vLLM 默认的编译模式（torch.compile + FULL_AND_PIECEWISE CUDA Graph）。

结果：11 次试验（3 次改配置或重启），1195 s，没有 better，没有接受。等待占 84%：改配置的试验一次 50–200 s。53 轮，2.41 美元，还剩 17 分钟时停下。agent 主攻窄投影上中等 M 的 decode GEMM（手写 Triton GEMM、split-K、转置），也试了 cuBLASLt 和 max_num_batched_tokens=16384。

暴露的问题（都已修复）：
- 热更新会吞掉候选新注册的 torch.library 算子。暂存模块时，为了避免重复定义，所有注册都被跳过了，新算子在进程里根本不存在，编译时报 AttributeError（3 次试验 crashed）。现在只跳过已经存在的算子；新算子照常注册，并保持它的 Library 对象存活；同一个新算子再次暂存时重新注册实现。tests/test_patcher.py 和 tests/e2e_rsi.py（new_op，编译模式下在 Qwen3Attention.forward 里调用新算子）覆盖了这种情况。
- 改了代码的候选重启时用到了编译缓存，agent 改的编译区代码没有生效（输出逐位相同，分析里也没有新内核），浪费了约 8 分钟。现在改了代码的候选重启时设置 VLLM_DISABLE_COMPILE_CACHE=1，从头编译，也不写缓存。
- 在这张卡上，8B 每次重新编译后 logprob 都差 0.11725，没改代码也一样，超过 0.1，所以编译区的任何改动都过不了正确性。启动时的参考噪声为 0，因为比较的是同一份编译产物。现在编译模式下，启动时不用缓存再编译一遍基线并比较，结果计入参考噪声（recompile_max_abs）。实测 8B 为 0.11725，容差变成约 0.35；H100 上 0.6B 为 0。
- 编译模式下分析看不出模块结构：内核都归到 Qwen3ForCausalLM.forward。现在归因那一遍对被编译的模块设置 do_not_compile，按未编译的模型跑；Inductor 生成的融合内核没有 launched_by。
- 改配置的试验每次都先重测基线（重启一次就把基线标成过期），一次要多两次启动。现在只有引擎崩溃或超时重启后才重测。
- 接受时的留出负载基线只在启动时测过，过了很久再接受一个空改动，也可能因为漂移被拒（H100 上测到 1.35%，测试偶尔失败）。现在留出负载基线超过 --refresh 时，接受前先重测。

## 限制

- 编译图里的代码改动走前台重编译（recompile，默认打开）：服务在重编译期间暂停，0.6B 单卡约 9 到 10 s（重启是 52.8 s）。只要文件被追踪进编译图就整份重编译，哪怕改的函数本身不在编译区。投机解码、多模态模型不支持，报 restart_required。重编译不使用 AOT 产物（vLLM 的 AOT 缓存路径不含源码哈希，加载时只按产物里记录的源码校验，原地热换过的代码会让它加载到错误的图：改回原代码时加载了改动版本的图，原因没有查清），改用 vLLM 按被追踪文件内容哈希的编译缓存；冷启动不受影响。
- 模型类的 \_\_init\_\_ 改动：eager 和 CUDA Graph（不编译）下会用新代码重建整个模型并重新加载权重，KV cache 复用，耗时约 1 到 3 s。LoRA、投机解码、多模态、EPLB、torch.compile 下不支持重建，直接拒绝。非模型类的 \_\_init\_\_ 改动：有活实例时报 restart_required 并拒绝（allow_init_change=true 时放行，已有实例不会重新执行 \_\_init\_\_）；只检查进程里能用 gc 找到的实例。
- 模块级状态（缓存、注册表、已经创建的实例）默认保留旧值。纯数据的常量表改了会给出警告；需要按新源码重新取值时用 refresh_state 显式指定。其他状态（例如由函数调用算出的注册表）的变化检测不到。
- 删除：类上纯数据属性的删除不处理；插件注册前就已经导入的模块没有导入时的记录，只删函数和类，不删变量。
- 捕获了新变量的闭包、已经交给 C++ 的回调（torch hook 等）无法原地更新，前者列在 stale_closures 里，后者检测不到。
- Enum 成员变化、\_\_slots\_\_ 变化、基类无法替换的情况会被拒绝。
- TP=2、PP=2、DP=2（稠密和 MoE）只在跨节点（ghpc007 + ghpc008，各 1 张卡，NCCL 走 IB）上验证过，没有在单机多卡（NVLink）上跑过；TP > 2、DP 和 TP 同时开没有测。
- 通信轨迹只覆盖 rehearse 的形状。只在别的形状（例如某个更大的批次）下才分叉的通信，仍然会在真实请求里卡住；看门狗只管 finalize，服务过程中的通信卡死不归它管（vLLM 自己的超时和 NCCL watchdog 负责）。看门狗的处理是让卡住的 worker 退出，引擎随之失败，需要重启：NCCL 通信器一旦有 rank 卡在半个集合通信里，就没有办法安全地取消后继续用。
- verify 的数值比较用的是固定的 dummy 输入，只能发现"这个输入上输出变了"，不能证明所有输入上都一样；性能比较是一个 8 请求 decode 步的中位耗时，图模式下 Python 层的开销不体现。
- rehearse 在开了 EP 或 MoE 的 DP 时跳过（EP 的 all-to-all 和 DP 引擎之间的同步没有本地替身）。PP 下照常运行：dummy forward 不做 PP 的 send/recv，每个 stage 用假的中间张量单独跑。DP 下所有引擎先都到 ready（build 和 rehearse 都通过）才一起进入 finalize，一个引擎在 build 或 rehearse 失败时其他引擎不会进入 finalize 的通信。rehearse 的通信结果是假的（all_reduce 只返回本卡的值）。新代码只在 rehearse 没覆盖的形状下、或者依赖真实通信结果时才在某个 rank 上出错，会在 finalize 里让其他 rank 卡在通信中：看门狗会让它们在 watchdog_grace_s 秒后退出，引擎报 failed，需要重启，但不会一直卡着。这一条从原理上无法完全消除：要在不通信的情况下预演所有通信路径，就得把真实的跨卡计算在本卡重做一遍。
- 两阶段提交的经典缺口：某个引擎的 hold 恰好在客户端发出"提交"的同时超时，它会回滚而其他引擎提交，引擎之间的代码不一致。客户端发现这种情况会打 ERROR 日志（"data-parallel engines diverged"），需要再热更新一次或重启。默认超时 120 s，而决定通常在毫秒级内到达，所以实际很难碰到。
- 自动模式在 DP 下没有协调：每个引擎由自己收到的请求触发热更新，换代码的时间点不同，也不走两阶段提交。DP 时请用 POST /hot_reload。
- 自动模式只把"上次检查时已经加载、之后 mtime 变了"的文件当作改动，懒加载的新模块不会触发热更新。代码导致的失败会让之后的请求一直失败，直到文件再变或热更新成功；executor 出错、RPC 超时这类偶发失败只让触发它的那个请求失败，下一个请求重试。
- 冷验证要另起一个进程，每次几十秒；同一时间只跑一个，期间又有提交时结果不可信（见上文）。
- Triton 内核改动必须重录图，这一点在 vLLM 里也验证过：graph 模式下改内核后故意不重录（把 _recapture 换成空函数，同时统计内核 launch 和图回放次数），每次 generate 有 1 次 eager prefill 的 launch 和 15 次图回放，结果第 1 个 token 是新内核算出的 0，之后 decode 的 token 全部来自旧内核。之前记录的"不重录也和冷启动一致"复现不出来，应该是那次强制不重录的方法没有生效。
- 原生扩展在 prepare 阶段编译，编译期间引擎处于暂停状态。
- 后台编译不知道新代码是否在本进程里编译过：换回编译过的版本时，旁路进程照样编译一遍，结果最后用不上（重用内存里的编译结果更快）。只浪费后台的时间，不影响暂停时长。
- 试用期只能接住抛出 Python 异常的错误。数值错了但不报错的新代码试用期发现不了，要靠 verify、same_output 和冷验证。进程直接退出（os._exit、CUDA 非法访存、段错误）、只有部分 rank 失败导致的通信卡死，试用期都救不了，要靠 supervisor 重启；重启要 1 分钟左右（小模型），期间服务不可用。rehearse 和 probe_forward 只说明 dummy forward 没有抛异常，不说明数值正确。
- KV cache 布局检测比较的是每层 KV cache 配置的 repr、page size 和对齐。直接改分配或访问 KV cache 的代码（例如 attention 后端里的索引方式）而不改配置，检测不到。
- 自动模式每个请求多一次文件状态检查，约 1 ms，在 engine core 线程里执行。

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
- 热更新：hot_reload() 调用本身的耗时。这段时间里调度暂停。（这组数据测于 2026-12-10，当时正在生成的请求会保留；现在默认会中止已经用旧代码跑过的请求，见上文 inflight。）

| 模式 | 改动 | 重启：服务中断 | 热更新：服务中断 | 加速 |
|---|---|---|---|---|
| eager | 调度器（check_stop） | 27.7 s | 0.027 s | 约 1000 倍 |
| eager | 模型 forward | 27.7 s | 0.029 s | 约 950 倍 |
| CUDA Graph（不编译） | 调度器 | 30.8 s | 0.035 s | 约 880 倍 |
| CUDA Graph（不编译） | 模型 forward（需要重录图） | 30.8 s | 1.82 s | 约 17 倍 |
| torch.compile（默认） | 调度器（编译缓存命中） | 33.0 s | 0.033 s | 约 1000 倍 |
| torch.compile（默认） | 模型 forward | 52.8 s（缓存失效，全量重新编译） | 当时不支持；现在原地重编译约 7–9 s，换回本进程编译过的版本约 4.4 s（2026-12-12 补测） | 约 6–12 倍 |

重启时间的组成（中位数）：

| 模式 | 进程退出 | import vllm | 引擎初始化 | 第一个请求 |
|---|---|---|---|---|
| eager | 2.4 s | 13.9 s | 11.4 s | 0.015 s |
| CUDA Graph | 2.4 s | 13.9 s | 14.4 s | 0.015 s |
| compile（缓存命中） | 2.5 s | 14.2 s | 16.3 s | 0.009 s |
| compile（重新编译） | 2.6 s | 14.3 s | 36.0 s | 0.010 s |

热更新之后的第一个请求延迟和热更新之前一样（eager 和 graph 都是 0.011 到 0.013 s，compile 是 0.006 s），新代码没有带来额外开销。

注意：import 慢主要是因为 home 目录在 NFS 上。模型越大，引擎初始化里加载权重、分配 KV cache、编译和录图的时间越长，重启成本会随之增加；而热更新的耗时基本不随模型变大（需要重录图时除外）。这里用的是 0.6B 的小模型，对重启来说是最有利的情况。
