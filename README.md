# Stretch Harness

在 MuJoCo 中评测 Stretch 3 移动操作。机器人通过头部和腕部 RGB-D 相机观察场景，结合语义地图、底盘导航与夹爪控制完成自然语言任务。可以让视觉语言模型（VLM）自主操作，也可以从浏览器逐步发出指令。独立的物理裁判记录接触、位姿、操作顺序和最终得分。

**126 个任务**包括 100 个厨房任务和 26 个桌面任务。每次启动都会重新创建物理世界、地图和模型会话。项目仅用于仿真，不控制真实机器人，也不跨任务训练或检索历史经验。

[安装与资源下载](docs/INSTALL.md) · [操作台与手腕规划](docs/OPERATIONS.md) · [本地配置模板](gpu.env.example) · [测试与复现](#测试与复现)

![C12-01 的 MuJoCo 场景，左侧是外部视角，右侧是机器人头部相机](docs/C12-01.png)

**示例 C12-01**　把黄色海绵完整移入绿色框，松开夹爪并撤离。物体需在桌面稳定停留 0.5 秒。左图是外部视角，右图是机器人头部相机的初始画面。可用 `preview` 在本机重建这张图。

## 第一次使用

从仓库根目录执行。只查看任务和参考步骤时，用 Python 3.10 和标准库即可，无需 GPU、模型或下载网格。

```bash
git clone https://github.com/LihaoboECE/stretch_harness.git
cd stretch_harness
python3 -m stretch_benchmark list --suite curriculum
python3 -m stretch_benchmark plan C12-01
python3 -m stretch_benchmark plan T01 --out T01-plan.json
```

`plan` 生成参考工具步骤，不会启动仿真或执行动作。若只想验证命令行，运行 `python3 -m stretch_benchmark list` 应看到 126 行。

| 想做什么 | 需要准备 | 示例命令 |
| --- | --- | --- |
| 看任务和参考方案 | 仓库与 Python | `python3 -m stretch_benchmark list --suite original` |
| 检查桌面物理、生成预览 | [主环境和机器人模型](docs/INSTALL.md#1-主环境与仿真资源)，预览还需 OpenGL | `bash stretch_benchmark/run.sh check curriculum` |
| 检查厨房场景 | 另加 [RoboCasa 资源](docs/INSTALL.md#2-厨房资源) | `bash stretch_benchmark/run.sh check all` |
| 在浏览器手动操作 | 另加 [GPU 建图、面板和 Blender](docs/INSTALL.md#3-完整运行环境) | `bash stretch_benchmark/run.sh run C12-01 --skydive` |
| 自主运行 | 另加[模型服务配置](docs/INSTALL.md#5-配置与启动) | `bash stretch_benchmark/run.sh run T01 --rounds 40 --viewer` |
| 生成学习式抓取候选 | 另加独立的 [GraspGen-X 环境与权重](docs/INSTALL.md#4-可选的-graspgen-x) | 由手腕规划器按需调用 |

**克隆后请先看安装指南。** 仓库包含任务、场景定义、物体 XML、适配补丁和校验脚本。机器人网格、RoboCasa 原始资产、SAM3 和 GraspGen-X 权重需另行下载。完整运行还需要另一个私有仓库 [stretch_VLM](https://github.com/LihaoboECE/stretch_VLM) 的读取权限。只查看任务、做物理检查或生成桌面预览无需该权限。

## 任务与评分

| 任务 ID | 数量 | 主要考察能力 |
| --- | ---: | --- |
| `R01–R50`、`T01–T50` | 100 | 厨房导航、取放、相对位置、多物体顺序、保护其他物体 |
| `C11-01–05` | 5 | 用指定夹指或胶垫触碰标记，限制目标位移与转动 |
| `C12-01–04` | 4 | 不同距离、精度和物体的桌面转移 |
| `C13-01–06` | 6 | 直立、水平或对准指定方向 |
| `C14-01–05` | 5 | 按指定部位推移或抓住标记带 |
| `C15-01–06` | 6 | 途经点、姿态约束、路径走廊与避障 |

厨房任务由 [tasks.jsonl](stretch_benchmark/tasks.jsonl) 定义。[物体索引](stretch_benchmark/assets.json) 给出各类物体使用的 XML、初始朝向和高度。桌面任务由 [curriculum.py](stretch_benchmark/curriculum.py) 生成。`fixed` 是默认布局，`train` 和 `test` 各有 10 个确定性位置变体，编号为 0–9。这些名称只选择布局。

```bash
bash stretch_benchmark/run.sh preview C12-01 --out stretch_benchmark/previews/C12-01.png
bash stretch_benchmark/run.sh plan C14-02 --split train --variant 3
bash stretch_benchmark/run.sh check curriculum --split test --all-variants
```

- [厨房裁判](stretch_benchmark/judge.py) 将放置成功的目标和未被扰动的保护物体计入 `final_fraction`。需要连续稳定 0.30 秒才能确认放置，后续移出会失去该项。无顺序要求时得分为最终比例乘 100。有顺序要求时最终比例占 70%，阶段顺序通过率占 30%。提前操作后续物体会留下违规记录。
- [桌面裁判](stretch_benchmark/curriculum_judge.py) 按物理步检查条件。`score` 是通过检查项的百分比，`checks` 和 `violations` 解释具体失分。任务完成还要求释放后稳定、全部条件通过且无违规。
- 汇总成功率请读取 `result.json` 的 `success`，同时报告 `score`。`status=finished` 表示运行结束，任务仍可能失败。将自主、人工干预和 `operator_mode=skydive` 的结果分开统计，记录模型、轮数、布局与初始扫描设置。

## 一次运行如何工作

1. [场景构建](stretch_benchmark/world.py) 组合机器人、厨房或桌面场景。[仿真桥](harness_sim/bridge.py) 发布关节状态和两路 RGB-D 观测。
2. [建图服务](stretch3_harness/gpu.py) 在子进程中加载 SAM3，用 [DynaMem 地图](stretch3_harness/mapping.py) 融合点云。[text_dynamem](text_dynamem/) 处理语义标记和实例命名。厨房默认开场转向扫描，可用 `--no-startup-scan` 改为单帧。桌面任务使用固定视角。
3. [主控](stretch_benchmark/dual_agent.py) 或浏览器操作员根据观测选择工具。[导航](stretch_benchmark/navigation.py) 先检查直达路线，再用八邻域 A* 搜索并平滑路径，检查机身和机械臂的扫掠空间。导航期间允许等待、查询和请求停车。
4. 主控可直接移动夹爪，或委托[手腕规划器](stretch_benchmark/wrist_search.py) 搜索逆运动学和路径。Blender 渲染候选姿态，GraspGen-X 可提供抓取参考。虚拟预览和实际执行分开记录。
5. [任务调度](stretch_benchmark/episode.py) 管理仿真、地图、模型和面板的生命周期。物理裁判独立读取仿真状态，分数不注入模型。

## 运行、观察与回放

完整安装后，任选一条启动命令。默认上限为 200 轮，`--viewer` 需要图形桌面。每台主机同时运行一个实例，修改面板端口不会改变仿真通信端口。

```bash
# 手动操作。未配置 VLM 时可直接使用相机、分割、导航和夹爪
bash stretch_benchmark/run.sh run C12-01 --skydive

# 自主操作。配置模型后会发出请求，可能计费
bash stretch_benchmark/run.sh run T01 --rounds 40 --panel-port 18766
```

打开[本机面板](http://127.0.0.1:18766/)。在 Skydive 模式下每轮提交一个动作，等待回执后再继续。关闭浏览器不会终止任务。详见[操作指南](docs/OPERATIONS.md)。

每次运行写入 `stretch_benchmark/runs/<任务 ID>-<时间戳>/`。先看 `result.json` 和 `task.json`，再按需要查阅下列文件。部分记录只在对应功能运行后生成。

| 文件或目录 | 内容 |
| --- | --- |
| `scene.xml`、`base_path.jsonl`、`object_path.jsonl` | 场景快照、底盘轨迹与桌面目标轨迹 |
| `tool_history.json`、`calls.jsonl`、`agent_events.jsonl` | 逐轮工具历史、执行回执和事件 |
| `map.log`、`map/`、`navigation/` | 建图启动、局部观测、导航与停车诊断 |
| `vlm_io/`、`blender/` | 模型请求与响应、手腕规划、候选渲染和日志 |

```bash
bash stretch_benchmark/run.sh panel
# 回看指定记录，替换路径为已有目录
bash stretch_benchmark/run.sh panel --run "stretch_benchmark/runs/任务目录" --port 18767
```

## 测试与复现

```bash
bash stretch_benchmark/run.sh check all
bash stretch_benchmark/run.sh check-order
bash stretch_benchmark/run.sh check-curriculum
bash tests/run.sh

# 需要完整本地环境，脚本模型不访问外部 VLM
source stretch_benchmark/env.sh
"$SIM_PYTHON" tests/navigation_smoke.py
```

本机 WSL 验证覆盖 126 个默认场景的加载、复位和初始评分，4 个顺序回归测试、21 个桌面回归测试和 177 个单元测试。T01 脚本联调检查开场扫描、行驶中等待、停车、再次到达和面板响应。它不执行完整搬运，不能用来估算模型成功率。以上结果来自已有环境，未在全新系统上重装全部依赖。

## 数据与发布范围

- `gpu.env` 由 Bash 执行，只加载可信配置。请保留本地密钥，发布时仅提交 `gpu.env.example`。自主模型和委托手腕可能向配置的服务发送图像、指令、工具参数和结果。
- 运行记录、缓存、权重和本地配置由 [.gitignore](.gitignore) 排除。分享日志前自行检查图像、服务地址与指令。示例图来自本仓库的离线预览命令。
- 第三方代码、模型和素材按各自上游条款获取。物体 XML 引用 RoboCasa 的 Objaverse 资源。上游链接、版本及本地补丁见[安装指南](docs/INSTALL.md)。本仓库未指定新的开源许可证。
