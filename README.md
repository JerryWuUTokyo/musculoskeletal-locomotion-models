# Musculoskeletal Locomotion Models

用于步行、跑步、转向和穿戴式辅助研究的肌骨模型集合。每个条目有独立的上游来源、可运行模型、动作接口和验证记录。

| 模型 | 直接来源 | 运行接口 | 验证范围 |
|---|---|---|---|
| [mfg-v11.01](models/mfg-v11.01/README.md) | MFG 课题组 exo_terrain | MuJoCo 独立人体，80 路肌肉兴奋＋26 路上身位置控制 | 与两个原生 OpenSim 模型的肌力和力臂对照、CPU 接口与动力学检查。适用姿态见条目说明 |
| [myoleg_actuators](models/myoleg_actuators/README.md) | 官方 MyoSim v0.2.5 下肢与 mfg-v11.01 上身 | 80 路肌肉兴奋＋26 路上身直接力矩。可选备用通道独立于策略 | 供体逐项对照、整机镜像、CPU/CUDA 备用关闭等效性、既有 PPO 与步行任务接口 |

### 从第一个模型开始

从仓库根目录执行。推荐使用独立 Python 环境。第一条命令仅用 Python 标准库，从固定上游提交下载并校验所需输入。

```bash
python3 models/mfg-v11.01/prepare.py --fetch
python3 -m pip install "mujoco==3.12.0" numpy
python3 models/mfg-v11.01/validation/smoke.py
python3 models/mfg-v11.01/load_model.py --viewer
```

### 新模型放在哪里

MFG 系列沿用 `mfg-v11.01`、`mfg-v11.02`、`mfg-v11.03` 的顺序编号。每次发布使用与条目同名的 Git 标签，后续版本仍可按标签取回。其他来源的模型使用各自的名称与版本序列。

每个可独立选择的模型放在 `models/<model-id>/`。例如，将 MyoLeg 的某个膝关节坐标改为独立自由度时，可以使用 `models/myolegs-independent-knee-rotation/`；待模型实现和验证后再加入上表。人体与同一人体的设备场景可以放在同一条目，用清单中的 `variants` 区分。

- `README.md` 面向使用者，给出来源、实际改动、如何运行、验证范围和已知问题。
- `model.json` 记录来源提交、输入哈希、发布模型路径与接口。可分开列出直接派生的模型和仅作数值参照的模型。
- `mjcf/` 存放可供审阅的 MuJoCo 模型。OpenSim 条目可以使用 `opensim/` 存放相应文件。
- `prepare.py` 取得固定版本的依赖或从原模型重建变体。`build/` 是本地运行目录。
- `validation/` 收录能由其他人运行的检查、数值摘要和测试工况。模型结构、坐标顺序或动作通道改变时，要注明旧策略和参考是否兼容。

新增条目可从[模型说明模板](models/TEMPLATE.md)开始。第三方素材的署名和许可按来源列在[来源声明](NOTICE.md)中。
