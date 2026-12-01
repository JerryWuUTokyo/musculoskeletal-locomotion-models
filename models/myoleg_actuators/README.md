# myoleg_actuators

`myoleg_actuators` 是由 **官方 MyoLeg v0.2.5 的 80 肌下肢**和 **mfg-v11.01 的完整上身**组成的自由根人体。策略直接控制 80 路肌肉兴奋和 26 路上身关节力矩。发布的默认 XML 有 **106 个执行器、80 个肌肉激活状态、61 个位置坐标、60 个速度坐标、14 个膝部等式约束**。它可直接加载，所需网格随模型提供。[可直接加载的 MJCF](mjcf/myoleg_actuators.xml) · [来源及文件哈希](model.json)

| 正面 | 背面 |
|:---:|:---:|
| ![独立人体正面，显示上肢、骨盆和下肢肌肉路径](images/front.png) | ![同一姿态背面，显示上身和腿后侧肌肉路径](images/back.png) |

## 模型构成

下肢取自 `MyoHub/myo_sim@v0.2.5` 的 80 肌 `myolegs`。骨盆及双腿共 13 个刚体。两侧各有 7 个独立关节坐标，其中膝屈伸还驱动 4 个胫股和 3 个髌骨从属坐标。保留官方肌肉、肌腱路径、绕行、接触对、足部传感器及骨段物理参数。模型中的肌肉均属于下肢。[官方模型说明](https://github.com/MyoHub/myo_sim/blob/5cd36ee4d823bced6cbd7c02424458ed0fefb2b2/myo_sim/models/leg/README.md)

上身取自已对称化的 `mfg-v11.01`，从腰椎一直到胸廓、双肩臂手及头颈，共 14 个刚体。两个供体的髋中心在骨盆坐标系中一致。组装时只保留一套骨盆和一个自由根，使用 MFG 的直立世界朝向。官方完整模型质量 **74.975156 kg**，去掉其 **37.152468 kg** 被动上身，保留骨盆及下肢 **37.822687 kg**，再接入 MFG 上身 **37.385000 kg**，得到 **75.207687 kg**。逐体核对使用编译后的体坐标惯性张量。MFG 编译器对极小上身惯量所用的下限只在对应上身骨段上复现。[供体逐项检查](validation/donors.json) · [生成脚本](prepare.py) · [署名与许可](../../NOTICE.md)

## 动作与力矩上限

通道 0–79 的输入是 0–1 的兴奋，按官方肌肉顺序排列，激活由 MuJoCo 肌肉动力学推进。通道 80–105 的物理输入是有符号的 N·m。每个电机的传动比和固定增益均为 1，位置、速度反馈增益为零。关节本身保留供体的被动阻尼。下表按发布顺序给出各电机的正负对称上限。[26 路双向输入、超限和串扰实测](validation/cpu_dynamics.json)

| 通道 | 部位 | 顺序及力矩幅值上限（N·m） |
|---|---|---|
| 80–82 | 腰 | 屈伸 160、侧屈 120、旋转 80 |
| 83–85 | 胸 | 屈伸 80、侧屈 80、旋转 40 |
| 86–92、93–99 | 右、左上肢 | 肩屈伸 80、内收外展 80、内外旋 50、肘屈伸 40、前臂旋前旋后 20、腕屈伸 15、腕偏 10 |
| 100–102 | 颈 | 屈伸 50、侧屈 30、旋转 30 |
| 103–105 | 头 | 屈伸 30、侧屈 20、旋转 20 |

默认 `backups="absent"`，备用通道在物理模型中省略。选 `"disabled"` 时默认增加 14 路独立下肢关节 reserve 和 6 路自由根 residual，固定增益为零。选 `"enabled"` 后，通过独立的 `backup=` 输入施加命令。关节、根力和根力矩的默认试验上限分别为 ±10 N·m、±50 N 和 ±10 N·m，均可配置。根平移力沿世界轴，根力矩沿骨盆局部轴。若将 reserve 配到已有力矩电机的关节上，正常电机与 reserve 合力仍受原关节总驱动力矩限幅。[加载及通道路由](load_model.py)

策略只产生、存储并计算 **106 维高斯潜变量**的 log-prob 和熵。之后将 80 维经 sigmoid 映射到兴奋，26 维经 tanh 按各自力矩上限缩放。备用和设备命令独立传入。测试场景加入 1 个独立设备执行器和 20 路禁用备用后，物理通道为 127，策略维数仍为 106，log-prob 和熵逐值相同。旧版仅输出 80 路兴奋、由参考驱动上身位置伺服的策略与本模型接口不同。[策略与设备隔离实测](validation/engineering.json)

## 使用与复现

以下命令从仓库根目录执行。已包含全部模型文件，核验和可视化均可离线运行。

```bash
m=models/myoleg_actuators
python3 -m pip install "mujoco==3.12.0" numpy scipy
python3 "$m/prepare.py" --check
python3 "$m/load_model.py" --viewer
python3 "$m/validation/check_dynamics.py" --output /tmp/myoleg-cpu.json
```

从源重建可运行 `python3 "$m/prepare.py" --fetch`。从本地检出重建可运行 `python3 "$m/prepare.py" --myosim-source /path/to/myo_sim --mfg-source /path/to/exo_terrain`。两种方式均输出到本条目的 `build/`。独立供体测试需要已准备好的 `mfg-v11.01/build/` 和官方 `myo-sim==0.2.5`。[供体测试程序](validation/check_donors.py)

工作站已有的 `raj2015_walk` 通过 `walking.make_model_task("myoleg_actuators", ...)` 选择本模型。任务沿用平地步行的参考、原奖励和终止判据，另给可控上身提供 26 个角度、26 个速度和 26 个参考角误差。CUDA 使用训练工程实际的 MuJoCo Warp 加载和步进函数，包括隐式肌肉力速导数。现有工作站已接入两处加载入口。从历史工作站重建时，先按补丁说明核对版本。下列命令只做离线前向评估。[任务适配器](walking_task.py) · [参考迁移](references.py) · [CUDA 接入补丁与复现](integration/README.md) · [步行任务接入补丁](integration/walking_task.patch)

```bash
raj=/path/to/raj2015_walk
exo=/path/to/exo_terrain
py=/path/to/physics-env/bin/python
run="$raj/run_model_check.sh"
ref="$raj/inputs/Walk_Comfortable_005.npz"
src="$exo/Env/MFG_Musculoskelet_V11/MFG_Raj2015_V11.xml"

bash "$run" "$py" "$m/validation/check_engineering.py" --workstation "$raj" \
  --exo-checkout "$exo" --source-mfg "$src" --clip "$ref" --output /tmp/myoleg-engineering.json
bash "$run" "$py" "$m/validation/check_cuda.py" --workstation "$raj" --output /tmp/myoleg-cuda.json
for backend in cpu cuda; do
  bash "$run" "$py" "$m/validation/check_walking.py" --workstation "$raj" \
    --exo-checkout "$exo" --source-mfg "$src" --clip "$ref" --backend "$backend"
done
```

## 验证与适用范围

| 检查 | 实测结果 |
|---|---|
| 供体一致性 | 骨盆和腿、上身分别对照两份独立编译的供体。24 个双腿姿态下，官方 80 肌与组合模型的最大长度差为 7.47×10⁻¹⁵ m、单条肌肉主动与被动合力的最大差为 5.96×10⁻¹¹ N。[数据](validation/donors.json) |
| 整机左右镜像 | 腾空、左右单支撑、双支撑、触地各 2 个起点，10/10 通过。对状态、肌肉激活、上下身输入及偏心外载进行镜像，每组步进 20 ms。最大角误差 5.07×10⁻⁸ rad，足地反力分量最大差 0.000101 N。[各工况及容差](validation/cpu_dynamics.json) |
| CPU 备用关闭 | 106 通道与装入且禁用备用的 126 通道，在相同非零激活与正常控制下，质量和惯性、广义主动/被动力、加速度与 40 ms 轨迹逐值一致。向禁用通道交替写入正负原始控制，其实际输出始终为零。[数据](validation/cpu_dynamics.json) |
| CUDA 备用关闭 | RTX 4090、MuJoCo/MuJoCo Warp 3.12.0、Warp 1.17.0。腾空及足底接触各测 16 ms，禁用通道直接收到原始非零命令后仍严格输出零。两种模型的最大关节角差为 6.33×10⁻⁸ rad，角加速度差为 0.00882 rad/s²，均在预设 float32 容差内。另做了无备用模型自身重复及同工况 CPU/CUDA 对照。[误差、重复试验及容差](validation/cuda.json) |

平地步行任务以同一真实参考起点和同一个未训练 PPO 策略完成了 CPU、CUDA 各 3 个控制步（60 ms），均走到设定时限，0 个求解器警告。两端逐步奖励最大差 1.20×10⁻⁶。另用超出高度的起点验证了任务会提前终止。测试没有进行参数更新。[CPU 任务重放](validation/walking_cpu.json) · [CUDA 任务重放](validation/walking_cuda.json) · [纯 106 路默认模型的独立重放](validation/walking_default.json)

### 旧步态参考的限位覆盖

按关节名称迁移自由根及 40 个独立角度和速度，再按官方耦合计算 14 个从属坐标。在原始参考上逐帧检查，没有做裁剪。

| 参考 | 独立关节越界 | 从属关节越界 |
|---|---|---|
| 步行 `Walk_Comfortable_005`，3,074 帧 | 958 帧。左膝最多过伸 **2.13°**，左前臂旋转最多超限 **4.88°** | 1,280 帧。最大平移超限 **1.83 mm** |
| 跑步 `Run_Comfortable_099`，3,003 帧 | 0 帧 | 546 帧。最大角度超限 **0.014°**、平移超限 **0.038 mm** |

两类统计可能出现在同一帧。跑步的结果表明，即便独立关节都在范围内，按官方多项式计算出的从属坐标也可能略超自身限位。上述数据界定这两条参考能被精确跟踪的程度。使用整段参考前，应对相应帧做限位与耦合同时满足的重定向验证。[逐关节结果](validation/reference_ranges.json) · [检查脚本](validation/reference_ranges.py)

这些结果验证模型构成、数值响应和策略接口。长时步态稳定性、真实设备辅助效果、跑步和转弯策略表现仍需各自的策略评估。MyoLeg 上游也记录了膝下标志点、膝伸肌力臂和刚性肌腱近似等局限，供体一致性验证不能替代人体实验标定。
