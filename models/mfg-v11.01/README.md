# mfg-v11.01

`mfg-v11.01` 是 MFG 课题组 V11 全身肌骨模型的独立人体版本。它采用左右对称的下肢，保留单转轴胫股关节、耦合髌骨和原上身关节。总质量 **76.0302 kg**。本版提供裸人体，设备电机数为 **0**。两幅图由发布的 MuJoCo 模型在同一中立姿态渲染，红线为肌肉路径。[人体 MJCF](mjcf/mfg-v11.01.xml) · [来源和输入哈希](model.json)

| 正面 | 背面 |
|:---:|:---:|
| ![人体正面，双小腿和足部裸露](images/front.png) | ![同一人体背面，红色肌肉路径可见](images/back.png) |

## 如何运行

从仓库根目录执行以下命令。准备器校验两份固定上游 XML 的 SHA-256，提取人体及其实际使用的 33 个网格。已有 `exo_terrain` 检出时可用 `--source /path/to/exo_terrain` 代替 `--fetch`。发布模型需与生成的网格 include 放在同一目录。

```bash
m=models/mfg-v11.01
python3 "$m/prepare.py" --fetch
python3 "$m/prepare.py" --check
python3 -m pip install "mujoco==3.12.0" numpy scipy
python3 "$m/validation/smoke.py"
python3 "$m/validation/check_mirror.py"
python3 "$m/load_model.py" --viewer
```

## 控制接口

肌肉模式使用 106 路控制。加载器在编译前移除原始多模式 XML 中的 14 个下肢位置伺服，并在初始化时投影 6 个髌骨从属坐标和速度。直接调用默认 XML 加载入口会得到 120 个槽位。需要 106 维接口时使用 `load_model.load_scene()`。[加载器](load_model.py) · [名称及顺序核验](validation/smoke.py)

| 零基通道 | 数量 | 控制 |
|---|---:|---|
| 0–79 | 80 | 下肢肌肉兴奋，左右各 40 路，输入 0–1 |
| 80–105 | 26 | 上身关节位置目标（rad）。腰、胸各 3 路，左右上肢各 7 路，颈、头各 3 路 |

上肢每侧依次控制肩屈伸、内收外展、内外旋，肘屈伸、前臂旋前旋后和腕部两个自由度。模型不包含小腿套、踝部缆绳、外骨骼或残余根驱动器。

## 从哪里来，改了什么

直接来源是课题组 `exo_terrain` 的 `MFG_Raj2015_V11.xml`。本条目继承前版按右侧镜像左侧肌肉和绕行点、调整左肩胛惯性主轴及髌骨初始化的工作。右侧模板是一项工程假设。原双踝设备场景及其图片可从上一公开提交取回。MFG 条目按 `mfg-v11.01`、`mfg-v11.02` 递增，每个已发布版本用同名 Git 标签定位。[完整属性修改前后值](validation/changes.json) · [来源与署名](../../NOTICE.md) · [前一公开版本](https://github.com/JerryWuUTokyo/musculoskeletal-locomotion-models/tree/3b98fdd/models/mfg-v11-symmetric)

本次在原生 **OpenSim 4.6** 中分别运行 **Rajagopal2016** 和 **RajagopalLaiUhlrich2023**，按相同解剖学角度比较路径、约束流形上的有效力臂、主动与被动张力。两份供体各自使用原有的肌腱顺应性与肌纤维平衡。MFG 使用 MuJoCo 的肌肉方程。供体对照衡量模型间一致性，绝对人体肌力仍需实验数据验证。[参考模型及版本](https://github.com/opensim-org/opensim-models/tree/d9b05d470b1a481c222372c85b75772faf8f7792/Models/Rajagopal) · [原生 OpenSim 逐点结果](validation/opensim/opensim_reference.json)

| 部位 | 实际改动与测量 |
|---|---|
| 股内侧肌 `vasmed` | 双侧只改力–长曲线的短端参数 `lmin`，由 0.682608 改为原 MFG 左侧已有的 0.412194。膝 0°、零速度、满激活时，每侧主动张力由 **88.7 升至 1367.0 N**，对应单肌伸膝力矩幅值由 **3.93 升至 60.55 N·m**。同姿态两份 OpenSim 参考分别为 **1994.5、1548.8 N**。保留了肌束几何、最大等长力和髌骨耦合。 |
| 臀大肌下束 `glmax3` | 三轴姿态对照把差异定位在力–长标定。双侧保留原路径和最大等长力 928.184 N，使用 6 个矢状面髋角联合标定长度映射与曲线形状。由此得到的 MuJoCo 有效最适长度由 **0.4081 变为 0.1816 m**，长度偏置由 **−0.2597 变为 +0.0613 m**。它们用于刚腱模型的长度换算。深屈见证姿态的被动张力由约 65 升至 233 N，而两份供体给出约 414 与 89 N。 |
| 臀大肌上束 `glmax1` | 保留前版的球形绕行。屈髋 88.52°、内收 11.56°、旋转 −25.03°附近，固定激活 0.35 和零速度，屈曲角两侧各偏移 10⁻⁶ rad，MFG 单肌屈伸力矩相差 **109.90 N·m**。两个 OpenSim 供体在同一处的差异均低于 0.00002 N·m。另试的偏轴球和双导向点在 160 个留出走跑姿态上的最大力臂误差分别为 8.75、6.37 mm/rad，均超过预设的 5 mm/rad。此处局部缺陷仍在。 |

在拟合完成后另取 7 个未参加标定的三轴姿态。相对两个 OpenSim 供体，`glmax3` 主动张力的归一化 RMSE 分别从 0.284 降至 0.123、从 0.195 降至 0.144。被动张力的同一误差对 2016 从 0.150 降至 0.081，对 2023 从 0.023 升至 0.077。另取 16 个留出膝角，`vasmed` 在激活 0.35 时的单肌膝力矩 RMSE 对两个供体分别从 10.27 降至 3.52 N·m、从 7.71 降至 3.27 N·m。[前后曲线](validation/opensim/muscle-curves.png) · [逐项对照与复现方法](validation/opensim/MFG_COMPARISON.md)

深屈髋用三个有符号髋角或原生前向运动学监测。检查“骨盆侧路径点 P2 经球心向对侧延伸的射线”至股骨侧路径点 P3 的净距。3 mm 是经验警戒距离，历史走、跑、转弯和恢复样本的最近净距为 35.43 mm。单一屈髋角不能界定适用范围。上楼、深蹲和高抬腿应先检查相应轨迹。原 MFG 圆柱和两个 OpenSim 供体在另一处约 17.12° 屈髋的姿态也各有路径跳变。[发布模型的双侧复测](validation/glmax1_wrap.json) · [两种候选的留出结果](validation/wrap_candidates.json)

```bash
python3 "$m/validation/check_wrap.py" --hip-deg 30 5 -10
python3 "$m/validation/check_wrap.py" --epsilon-rad 1e-6
```

## 本版本实测

CPU MuJoCo 3.12.0 在腾空、左右单支撑、双支撑和触地各测两个起点，**10/10** 通过镜像动力学检查。每对镜像状态接受相应的肌肉兴奋、激活、偏心外力和髋力矩，并开环步进 20 ms。最大关节角误差为 1.29×10⁻¹⁴ rad，最大足地反力误差为 2.31×10⁻¹⁰ N。[逐工况误差和容差](validation/mirror_results.json)

既有冻结策略还在前版与本版进行了同起点、无辅助对照。两版步行均走满 **18 s**（每足 16 周期），跑步均跑满 **15 s**（右足 18、左足 19 周期），均无求解器警告。步行骨盆水平位置 RMSE 从 0.312 变为 0.305 m，跑步从 0.226 变为 0.239 m。两版跑步的膝驱动力矩均达到 250 N·m 限幅，腰椎侧屈伺服限幅前的峰值从 124 升至 183 N·m。每项只评一个起点，目前可用于平地走跑的小规模试验。转弯、变相位髋助力以及楼梯的本版策略迁移表现尚未验证。[同初态逐项对照](validation/frozen_policy.json) · [需工作站权重和参考的重放脚本](validation/frozen_policy.py)

最终 XML 也在 RTX 4090 上使用训练工程实际的 CUDA Warp 后端做了同状态前向计算。在一个正常走路姿态，受检长度、力臂、肌力、力矩和加速度均通过既定容差，80 路肌力最大差为 0.000961 N。在深屈髋临界点一侧，两端肌力仍接近，但右 `glmax1` 的髋旋转力臂相差 26.86 mm/rad、单肌髋旋转力矩相差 37.48 N·m。因此目前的 CUDA 对照只支持已测的平地姿态。此次未做新版本的长时 CUDA 重放。[最终 XML 的 CPU/CUDA 数值](validation/cuda_forward.json) · [对照脚本](validation/cuda_forward.py)

前版还测过极端姿态腰大肌被动张力约 9.78 kN，慢转严格通过率较低，CPU 与 CUDA 在接触边界曾给出不同的初始足底载荷。这些结果保留为历史基线，并列明所用模型哈希。[历史验证摘要](validation/summary.json)
