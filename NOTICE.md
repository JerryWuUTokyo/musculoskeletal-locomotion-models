# 来源及署名

本仓库按模型记录来源和许可。后续条目可有不同的原作者、许可和资产分发条件。

## MFG V11 对称版

- **直接来源**为 MFG 课题组的 `jsy0323/exo_terrain`。研究基线为 `68dfda15ec96a921b7fe2d1e66313f7acccaeb72`。带有 MIT 许可证的提交 `f1f54a8c697c4d61da7e90100a9f4225108dff0b` 收录了字节相同的两个原始场景及三个所需资产。上游署名为 Copyright (c) 2026 jsy0323。[上游固定版本](https://github.com/jsy0323/exo_terrain/tree/f1f54a8c697c4d61da7e90100a9f4225108dff0b) · [MIT 许可全文](LICENSES/exo-terrain-MIT.txt)
- **下肢参数与骨段参照**来自 MyoHub 的 MyoSim v0.2.5，固定提交为 `5cd36ee4d823bced6cbd7c02424458ed0fefb2b2`。上游腿部骨段文件署名 Vikash Kumar、Vittorio Caggiano、Huawei Wang（2020），采用 Apache-2.0。可根据具体使用情况引用 MyoSim 及 Rajagopal 等人的全身肌骨模型论文。[MyoLeg 来源说明](https://github.com/MyoHub/myo_sim/blob/5cd36ee4d823bced6cbd7c02424458ed0fefb2b2/myo_sim/models/leg/README.md) · [Apache 许可全文](LICENSES/myosim-Apache-2.0.txt) · [Rajagopal 等，2016](https://doi.org/10.1109/TBME.2016.2586891)
- **本条目贡献**为左右对称化、髋部绕行和髌骨初始化修正、可重复生成及验证。两个发布 XML 在声明行下标注改动；研究版哈希见模型清单。显示网格、支具 STL 和设备场景所需高度图由准备脚本从固定上游获取。[修改明细](models/mfg-v11-symmetric/validation/changes.json)
