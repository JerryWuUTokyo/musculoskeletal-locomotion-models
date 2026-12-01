# Musculoskeletal Locomotion Models

用于步行、跑步、转向和穿戴式辅助研究的肌骨模型集合。每个条目有独立的上游来源、可运行模型、动作接口和验证记录。

| 模型 | 直接来源 | 运行接口 | 验证范围 |
|---|---|---|---|
| [MFG V11 左右对称版](models/mfg-v11-symmetric/README.md) | MFG 课题组 exo_terrain | MuJoCo。裸人体 80 路肌肉兴奋＋26 路上身位置控制，双踝设备另加 2 路 | CPU 镜像动力学、平地冻结策略、短时 CUDA 对照。慢转和深屈髋的限制见模型说明 |

### 从第一个模型开始

从仓库根目录执行。推荐使用独立 Python 环境。第一条命令仅用 Python 标准库，从固定上游提交下载并校验所需输入。

```bash
python3 models/mfg-v11-symmetric/prepare.py --fetch
python3 -m pip install "mujoco==3.12.0" numpy
python3 models/mfg-v11-symmetric/validation/smoke.py
python3 models/mfg-v11-symmetric/load_model.py --viewer
```

### 新模型放在哪里

每个可独立选择的模型放在 `models/<model-id>/`。例如，将 MyoLeg 的某个膝关节坐标改为独立自由度时，可以使用 `models/myolegs-independent-knee-rotation/`；待模型实现和验证后再加入上表。人体与同一人体的设备场景可以放在同一条目，用清单中的 `variants` 区分。

- `README.md` 面向使用者，给出来源、实际改动、如何运行、验证范围和已知问题。
- `model.json` 记录来源提交、输入哈希、发布模型路径与接口。可分开列出直接派生的模型和仅作数值参照的模型。
- `mjcf/` 存放可供审阅的 MuJoCo 模型。OpenSim 条目可以使用 `opensim/` 存放相应文件。
- `prepare.py` 取得固定版本的依赖或从原模型重建变体。`build/` 是本地运行目录。
- `validation/` 收录能由其他人运行的检查、数值摘要和测试工况。模型结构、坐标顺序或动作通道改变时，要注明旧策略和参考是否兼容。

新增条目可从[模型说明模板](models/TEMPLATE.md)开始。第三方素材的署名和许可按来源列在[来源声明](NOTICE.md)中。
