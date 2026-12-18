# 安装与资源下载

[返回项目首页](../README.md) · [操作指南](OPERATIONS.md) · [环境自检脚本](../scripts/check_env.py)

以下命令在 **Linux 或 WSL2 的 Bash** 中运行，从本仓库根目录开始。除了特别标注的子目录，始终留在该目录。示例将第三方资源放在 `$HOME/stretch_resources`，主环境放在仓库的 `.venv`。如果资源盘空间更大，可以修改 `R` 和 `gpu.env` 中的 `STRETCH_RESOURCES`，两者需指向同一绝对路径。

| 使用范围 | 完成步骤 | 无需准备 |
| --- | --- | --- |
| `list`、`plan` | `python3 -m stretch_benchmark list` | 所有外部依赖与资源 |
| `check curriculum`、桌面 `preview` | 第 1 节 | 厨房网格、SAM3、Blender、VLM |
| `check all`、`check-order` | 第 1、2 节 | SAM3、Blender、VLM |
| `run C12-01 --skydive` | 第 1、3、5 节 | 外层模型密钥、厨房网格 |
| 自主厨房运行 | 第 1、2、3、5 节 | 不使用学习式抓取时可跳过第 4 节 |
| 使用 GraspGen-X 候选 | 另做第 4 节 | 训练集、TensorRT、完整抓取训练工程 |

## 1. 主环境与仿真资源

### 系统与解释器

本机验证环境为 WSL、Python 3.10.22、NVIDIA GPU、PyTorch 2.14.1+cu130、torchvision 0.29.2 和 MuJoCo 3.2.6。完整建图需要 CUDA。以下是 Ubuntu 22.04 的示例，其他发行版可用 Conda 或现有 Python 3.10 替换 `python3.10`。WSL 使用宿主机的 NVIDIA 驱动。先确认 `nvidia-smi` 能看到 GPU。

```bash
sudo apt update
sudo apt install -y git git-lfs curl unzip build-essential pkg-config python3.10-venv \
  python3.10-dev libgl1 libegl1 libglfw3 libglib2.0-0 libgomp1 \
  portaudio19-dev libasound2-dev libsndfile1 ffmpeg
git lfs install
R="$HOME/stretch_resources"
mkdir -p "$R"
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel 'setuptools<81'
```

运行 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 给出的 Linux / Pip 命令。下面以可用 CUDA 13.0 轮子的机器为例。请按驱动和 Python 版本选择同一渠道的兼容组合，避免分开升级。只做物理检查时可以换成 CPU 轮子。

```bash
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())'
python -m pip install -r requirements/simulation.txt
```

[simulation.txt](../requirements/simulation.txt) 和 [runtime.txt](../requirements/runtime.txt) 按本机实际导入的库整理，列出关键实测版本。它们不是跨系统锁文件。传递依赖由 pip 安装到同一解释器的 `site-packages`，可执行 `python -m pip show mujoco` 和 `python -m pip list` 查看实际位置与版本。某版本在当前镜像不可用时，先检查 Python 版本、平台和镜像，不要在同一个环境混装多个 CUDA 渠道。

### Stretch AI 与机器人模型

```bash
git clone https://github.com/hello-robot/stretch_ai.git "$R/stretch_ai"
git -C "$R/stretch_ai" checkout 6272b28e3ff7be482af3b427a4551d1772ebf7d7
git -C "$R/stretch_ai" apply --check "$PWD/patches/stretch-ai.patch"
git -C "$R/stretch_ai" apply "$PWD/patches/stretch-ai.patch"

git clone https://github.com/hello-robot/stretch_mujoco.git "$R/stretch_mujoco"
git -C "$R/stretch_mujoco" checkout d107e094cc295d92f7461bd233daef96e9e22fab
cp -n gpu.env.example gpu.env
source stretch_benchmark/env.sh
"$SIM_PYTHON" scripts/check_env.py
bash stretch_benchmark/run.sh check curriculum
bash stretch_benchmark/run.sh preview C12-01 --out stretch_benchmark/previews/C12-01.png
```

- [Stretch AI](https://github.com/hello-robot/stretch_ai) 通过 `$R/stretch_ai/src` 加入 `PYTHONPATH`。必须应用[本地补丁](../patches/stretch-ai.patch)，它提供仿真夹爪闭合速率 `GRIPPER_CLOSE_RATE_RAD_S = 0.45` 和导航使用的未膨胀障碍层 `unpadded_obstacles`。已有修改的工作区先用 `git -C "$R/stretch_ai" apply --reverse --check "$PWD/patches/stretch-ai.patch"` 检查。返回成功表示已应用，无需重复操作。补丁基于上面指定的版本，保留上游[许可说明](https://github.com/hello-robot/stretch_ai/blob/6272b28e3ff7be482af3b427a4551d1772ebf7d7/LICENSE)。
- 逆运动学读取 `$R/stretch_ai/src/stretch/config/urdf/stretch.urdf`。这份文件随指定提交提供，`ROBOT_URDF_DIR` 指向它的父目录。不要用 MuJoCo 的 XML 替代 URDF。
- [stretch_mujoco](https://github.com/hello-robot/stretch_mujoco) 提供 `$R/stretch_mujoco/stretch_mujoco/models/stretch.xml` 和同目录的 `assets/`。本项目直接读取文件，仿真通过 pip 的 `mujoco` 包运行。无需启动外部 MuJoCo 服务。
- 复制模板后若保留了原有 `gpu.env`，请核对其路径。每次新开终端先 `source .venv/bin/activate`。本文后续示例假定 `R="$HOME/stretch_resources"`。`source stretch_benchmark/env.sh` 仅需在直接执行 Python 脚本前运行，`run.sh` 和 `tests/run.sh` 会自动加载。

## 2. 厨房资源

[父仓库固定的 RoboCasa 子模块](https://github.com/hello-binit/robocasa/tree/336e8d98c69bcc06238ff59728c5919308923622) 提供资源目录。还需要冰箱、烤面包机以及 Objaverse 物体的网格和纹理。只克隆 Git 子模块可能缺少大文件。以下下载地址取自该版本的[资源脚本](https://github.com/hello-binit/robocasa/blob/336e8d98c69bcc06238ff59728c5919308923622/robocasa/scripts/download_kitchen_assets.py)，只取任务实际引用的两个压缩包。预留数 GB 下载及解压空间。

```bash
R="$HOME/stretch_resources"
git -C "$R/stretch_mujoco" submodule update --init third_party/robocasa
A="$R/stretch_mujoco/third_party/robocasa/robocasa/models/assets"
mkdir -p "$A/objects" "$R/downloads"
curl -fL --retry 3 https://utexas.box.com/shared/static/pobhbsjyacahg2mx8x4rm5fkz3wlmyzp.zip \
  -o "$R/downloads/fixtures.zip"
curl -fL --retry 3 https://utexas.box.com/shared/static/ejt1kc2v5vhae1rl4k5697i4xvpbjcox.zip \
  -o "$R/downloads/objaverse.zip"
unzip -n "$R/downloads/fixtures.zip" -d "$A"
unzip -n "$R/downloads/objaverse.zip" -d "$A/objects"
source stretch_benchmark/env.sh
"$SIM_PYTHON" scripts/check_env.py --kitchen
bash stretch_benchmark/run.sh check all
```

`unzip -n` 保留已有文件。链接变动时，在 [stretch_mujoco 的 RoboCasa 安装说明](https://github.com/hello-robot/stretch_mujoco#robocasa-environments) 中查找 `download_kitchen_assets.py`，按上游方法在单独环境下载。最终核对以下相对路径，避免重复套一层同名目录。

```text
$A/
├── fixtures/fridges/modern/model.xml
├── fixtures/toasters/vintage/model.xml
└── objects/objaverse/apple/apple_0/visual/model_normalized_0.obj
```

仓库里的 [objects/](../stretch_benchmark/objects/) 是场景 XML，加载时根据 `STRETCH_MUJOCO_DIR` 展开相对路径。自检会遍历全部物体与两个电器引用的文件，本机共 1,283 个不同路径。`check all` 进一步让 MuJoCo 逐个解析 126 个默认场景并验证初始状态。

## 3. 完整运行环境

### 主环境的建图、面板与模型适配

```bash
R="$HOME/stretch_resources"
source .venv/bin/activate
python -m pip install -r requirements/runtime.txt
git clone --branch interaction_gaze https://github.com/LihaoboECE/stretch_VLM.git "$R/rpent"
git -C "$R/rpent" checkout 3384ade823a989dd9b09551bba86266bef01edda
python -m pip check
```

使用 [stretch_VLM 指定版本](https://github.com/LihaoboECE/stretch_VLM/tree/3384ade823a989dd9b09551bba86266bef01edda)。这是单独的私有仓库，协作者需要另行取得读取权限。`RPENT_ROOT` 必须同时包含 `rpent/planner/request_log.py`、`rpent/planner/vlm_records.py` 和 `robots/stretch3/speech_monitor.py`。`env.sh` 直接加入源码目录，无需安装整个 RPent CLI 的可选后端。这里用到的是模型构建、记录和网页面板，即使手动操作也要能导入它们。

### SAM3

[runtime.txt](../requirements/runtime.txt) 从 [Meta 的 SAM3 源码](https://github.com/facebookresearch/sam3) 安装提交 `f92a5efc4001ebfe9d050d43e61f6fb10e02d73c`。权重单独下载。先在 [facebook/sam3 模型页](https://huggingface.co/facebook/sam3) 登录、阅读并申请访问。获准后，在本机终端登录 Hugging Face，勿将令牌写入命令或提交到仓库。

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir "$R/sam3"
ls -lh "$R/sam3/sam3.pt"
```

[建图代码](../stretch3_harness/mapping.py) 使用 `load_from_HF=False`，从 `SAM3_DIR/sam3.pt` 本地加载。参考文件为 3,450,062,241 字节。仅有 `model.safetensors` 无法满足这一读取路径。无须为本项目下载整套 Transformers 权重、训练集或 SAM2 检查点。

### Blender

从 [Blender 官网](https://www.blender.org/download/) 下载 Linux 发行包，解压后把 `BLENDER_BIN` 指向可执行文件，或将 `blender` 加入 `PATH`。在 WSL 中也可直接使用 Windows 安装的 Blender，示例为 `BLENDER_BIN="/mnt/d/blender/blender.exe"`。已有环境使用 5.3 系列。若调用 Windows 版本，确保它能访问项目和运行目录，脚本使用 `wslpath -w` 转换文件名。

[渲染脚本](../stretch_benchmark/blender_render.py) 使用 Blender 自带的 `bpy`、`mathutils` 与 NumPy，无需在主环境安装 `bpy`。所有 `run` 模式启动时都会查找 Blender。查看任务、检查初始场景和生成 MuJoCo 预览均可跳过它。

## 4. 可选的 GraspGen-X

只有请求学习式抓取候选才会拉起独立推理进程。直接夹爪控制、场景检查和常规导航不需要以下文件。使用 [NVlabs/GraspGenX](https://github.com/NVlabs/GraspGenX) 与 [GraspGenXModel 的 release 目录](https://huggingface.co/adithyamurali/GraspGenXModel/tree/main/release)。

本机复用了 Python 3.10.20、Torch 2.7.0+cu128 的独立推理环境，直接从源码导入。上游打包元数据要求 Python 3.11 或更高，新建环境示例选用 Python 3.11。需要可用的 `python3.11` 和 `venv` 支持，也可以用 Conda 创建该目录。以下命令保留主环境激活状态，用绝对路径操作第二个解释器。

```bash
R="$HOME/stretch_resources"
git clone https://github.com/NVlabs/GraspGenX.git "$R/GraspGenX"
git -C "$R/GraspGenX" checkout 16349a5c5d5cea1da6c3b0541d60c8312f0b0db6
python3.11 -m venv "$R/grasp-env"
GP="$R/grasp-env/bin/python"
PYTHONPATH= "$GP" -m pip install -U pip
PYTHONPATH= "$GP" -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
PYTHONPATH= "$GP" -m pip install -r requirements/graspgenx.txt
hf download adithyamurali/GraspGenXModel --include 'release/gen/*' 'release/dis/*' \
  --local-dir "$R/graspgenx_sim/weights"
```

[推理入口](../stretch3_harness/infer.py) 将 `$R/GraspGenX` 放到子进程的搜索路径。夹爪几何由 [sg3_graspgenx.json](../stretch3_harness/sg3_graspgenx.json) 提供。`GRASPGENX_WEIGHTS` 指向同时包含 `gen/`、`dis/` 的 `release` 目录。参考文件为 `gen/config.yaml`、`gen/epoch_736.pth`（约 1.21 GB）、`dis/config.yaml`、`dis/epoch_1056.pth`（约 484 MB）。保持相同目录结构，不需要额外下载训练数据。

[weights.sha256](weights.sha256) 记录的是本机参考文件指纹。可在下载后比对，若上游更换了文件，先核对发布版本。

```bash
manifest="$PWD/docs/weights.sha256"
(cd "$R" && sha256sum -c "$manifest")
# 只装了 SAM3 时
(cd "$R" && head -1 "$manifest" | sha256sum -c -)
```

## 5. 配置与启动

打开仓库根目录的 `gpu.env`，按实际位置修改 [gpu.env.example](../gpu.env.example) 中的默认值。换终端后重新激活环境。以下命令检查本地路径、实际导入和 CUDA，不加载大权重，不请求 VLM。只运行桌面任务时去掉 `--kitchen`，未安装抓取候选时去掉 `--grasp`。

```bash
source .venv/bin/activate
source stretch_benchmark/env.sh
"$SIM_PYTHON" scripts/check_env.py --kitchen --run --grasp
bash stretch_benchmark/run.sh run C12-01 --skydive
```

在浏览器访问 [127.0.0.1:18766](http://127.0.0.1:18766/)。首次启动会加载模型和地图，看到服务就绪后再操作。完全手动模式请保持 `VLM_MODEL` 和 `VLM_WRIST_MODEL` 为空。结束当前任务后再启动其他实例。

自主模式需要支持视觉输入与工具调用的接口。以下示例在当前终端读取密钥，模型 ID 和服务地址替换成实际值。使用默认提供商地址时可不设置 `VLM_BASE_URL`。

```bash
export VLM_MODEL='openai-chat:YOUR_VISION_MODEL'
export VLM_BASE_URL='https://YOUR_PROVIDER/v1'
read -rs -p 'API key: ' OPENAI_API_KEY
echo
export OPENAI_API_KEY
bash stretch_benchmark/run.sh run T01 --rounds 40
```

| 配置项 | 生效位置和用途 |
| --- | --- |
| `HARNESS_CONFIG` | 仅选择一个可信 Bash 文件。显式路径优先，其次是本仓库 `gpu.env`，再是 `$STRETCH_RESOURCES/gpu.env` |
| `SIM_PYTHON`、`GPU_PYTHON` | 解释器优先级依次为上述两个变量、`python3`。地图子进程复用主进程的 `sys.executable` |
| `STRETCH_RESOURCES` | 模板用 `$HOME/stretch_resources`。未使用模板时，旧脚本默认 `../stretch_harness`。目录内需要 `stretch_ai/src`，选用抓取候选时还需 `GraspGenX` |
| `STRETCH_MUJOCO_DIR`、`RPENT_ROOT` | 分别指向两个源码仓库的根目录。未指定时默认从本仓库的同级 `stretch_mujoco` 和 `rpent` 查找 |
| `SIM_RUNTIME`、`VLM_RUNTIME` | 兼容旧的 pip `--target` 目录，默认在资源根下的 `cap-policy/imitation-in-homes/.stretch-sim-runtime` 和 `harness_sim/.vlm-runtime`。新环境直接安装到主解释器即可，无需 CAP 代码或权重 |
| `SAM3_DIR`、`ROBOT_URDF_DIR`、`BLENDER_BIN` | 前两者指向目录，最后一个指向可执行文件。优先使用绝对路径 |
| `GEOMETRY_HZ`、`START_PADDING_CELLS` | 几何更新频率与起点膨胀格数，模板取 1 Hz 和 0 格 |
| `GRASPGENX_PYTHON`、`GRASPGENX_WEIGHTS` | 第二个解释器和权重目录。旧环境默认复用 `~/anaconda3/envs/Evo1/bin/python` 和 `$STRETCH_RESOURCES/graspgenx_sim/weights/release`。同级 `graspgenx_sim/.model_deps` 中的包会优先于子环境 |
| `VLM_MODEL`、`VLM_BASE_URL` | 主控模型和接口。提供商密钥通过终端导出，例如 `OPENAI_API_KEY` 或 `ANTHROPIC_API_KEY` |
| `VLM_WRIST_MODEL`、`VLM_WRIST_BASE_URL`、`VLM_WRIST_API_KEY` | 手腕可单独配置。未覆盖时沿用主控设置。独立密钥仅支持 OpenAI 与 Anthropic 适配器 |
| `VLM_MAX_TOKENS`、`VLM_REQUEST_TIMEOUT_S` | 控制生成上限和请求超时。超时值需为正数，未设置时不额外限制。超时可触发一次重试 |
| `VLM_REASONING_EFFORT`、`VLM_WRIST_REASONING_EFFORT` | 可选思考强度，后者优先用于手腕。支持值取决于实际模型 |

## 6. 第三方库安装位置速查

| 功能 | 包名或模块 | 安装方式与位置 |
| --- | --- | --- |
| 张量与 GPU | torch、torchvision、torchaudio | 第 1 节先装入 `.venv`。GraspGen-X 的 torch 单独装入 `$R/grasp-env` |
| 仿真、数值、图像 | mujoco、numpy、scipy、Pillow（PIL）、opencv-python（cv2）、imageio、trimesh、matplotlib、scikit-image、tqdm | `pip install -r requirements/simulation.txt` → `.venv` |
| 运动学和传输 | pin（pinocchio）、hpp-fcl、sophuspy、open3d、pyzmq（zmq）、pyliblzfse（liblzfse）、gymnasium | 同上。Pinocchio 的 pip 包名为 `pin` |
| 配置、日志与可视化 | hydra-core、yacs、PyYAML、termcolor、click、rerun-sdk（rerun） | 同上。默认任务不需要打开 Rerun 窗口 |
| 语义地图与感知 | sam3、hello-robot-stretch-urdf、urchin、scikit-fmm、scikit-learn、einops、transformers、qwen-vl-utils、timm、huggingface-hub、pycocotools、accelerate、sentencepiece、overrides、wget、setuptools | `pip install -r requirements/runtime.txt` → `.venv`，同时包含仿真清单 |
| Stretch AI 连带导入 | PyAudio、simpleaudio、openai-whisper、librosa、soundfile、pydub、numba | 同上。`stretch.llms` 导入语音组件，仿真无需麦克风或下载 Whisper 权重 |
| 模型与 HTTP 面板 | pydantic-ai-slim（pydantic_ai）、openai、anthropic、fastapi、starlette、uvicorn、httpx、jsonschema、python-dotenv、prompt-toolkit | 同上。RPent 另从 `$R/rpent` 导入 |
| 抓取推理 | numpy、scipy、trimesh、omegaconf、diffusers、addict、tqdm、PyYAML、Pillow、filelock | 第 4 节用独立解释器安装 [graspgenx.txt](../requirements/graspgenx.txt)，避免与主环境的 trimesh 版本冲突 |
| Blender 渲染 | bpy、mathutils、numpy | Blender 随附的 Python。由 `BLENDER_BIN` 启动 |

## 7. 常见问题

| 现象 | 先检查什么 |
| --- | --- |
| `No module named stretch` 或缺少夹爪常量 | 查看 `$STRETCH_RESOURCES/stretch_ai/src/stretch`，核对上游提交和补丁。用 `run.sh` 启动，或先加载 `env.sh` |
| `No module named robots.stretch3` | 确认使用指定的 `interaction_gaze` 提交，`RPENT_ROOT` 应指向仓库外层目录 |
| `sam3.pt` 缺失或地图超时 | 看本次 `map.log`，核对模型访问权限、文件指纹、CUDA 可见性和显存。地图进程启动等待上限为 240 秒 |
| 找不到 `pkg_resources` 或 `portaudio.h` | 前者按清单安装兼容的 setuptools，后者先安装 `portaudio19-dev` 再重试 pip |
| 渲染黑屏、GLFW 报错 | 有窗口模式检查 WSLg 或 Linux 桌面。无窗口且有可用 EGL 驱动时可尝试 `MUJOCO_GL=egl bash stretch_benchmark/run.sh preview C12-01 --out /tmp/preview.png` |
| 端口占用 | 检查回环端口 14401–14404、16557 和面板 18766。导航联调用 18789。退出旧实例后再启动。`--panel-port` 只修改面板 |
| 回放提示没有记录 | 指定包含 `vlm_io/` 的已有运行目录。全新克隆不含历史记录 |
| 版本冲突或导入到了错误的库 | 加载 `env.sh` 后运行 `"$SIM_PYTHON" -c 'import sys, stretch, mujoco; print(sys.executable, stretch.__file__, mujoco.__file__)'`，排查旧 `PYTHONPATH` 和两个运行库目录 |
