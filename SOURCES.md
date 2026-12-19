# 来源和加工说明

- [HOLD](https://github.com/rai-opensource/hold)，RAI Institute 和 Boston Dynamics，2026，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[固定提交 f80b04d](https://github.com/rai-opensource/hold/tree/f80b04d384d4ec8922c88deada878c88597a3cf9)。使用[官方已后处理](https://github.com/rai-opensource/hold/blob/f80b04d384d4ec8922c88deada878c88597a3cf9/docs/process.md)的人体 BVH，只纳入原比例非镜像录制。重建固定世界坐标骨架、计算导数和事件、生成匿名片段和区间索引，未改写原片。来源的后处理会影响对真实故障分布的解释。
- [Kuopio gait dataset 1.0.0](https://doi.org/10.5281/zenodo.10559504)，Jere Lavikainen、Paavo Vartiainen、Lauri Stenroth、Pasi Karjalainen、Rami Korhonen、Mimmi Liukkonen、Mika Mononen，2024，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本次未取得校验通过的压缩包。适配器按设计仅处理首包的 mocap C3D 与元数据，排除 Invalid_trials。标记和测力平台在同次 C3D 内对时，与 HOLD 无配对关系。对外仅报告匿名编号和聚合验证。
- 随附的 Motion-Curation-v3 合成示例及新增程序化用例独立标记。真实轨迹上的人工注入只用于检验已知故障。
- 数据、仓库代码、人工裁决分别管理。上游许可仅说明上游数据，未暗示作者背书。原始包、身份表和传感器原始数组不提交到云端。

## 追加的 LAFAN1 外部审计

[Ubisoft La Forge Animation Dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)，Félix G. Harvey、Mike Yurick、Derek Nowrouzezahrai、Christopher Pal，相关论文 *Robust Motion In-betweening*，2020。上游注明 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。本次按用户指定单独复核 62 已有的 LAFAN1，不并入原规范的 CC BY 4.0 样本池。没有重发原始动作、修改版动作或视频。只在服务器原地解析，按明确的根偏移约定做 FK、筛选、人工定位、消融和受控扰动。Git 保存代码、聚合统计和源文件名与帧范围等审计索引，不更改上游许可。具体输入校验和加工步骤见[复算说明](docs/lafan-replay.md)。

## 分段参数来源

[Paolo de Leva，1996](https://doi.org/10.1016/0021-9290(95)00178-6) 和 [Visual3D 参数表](https://www.has-motion.com/wiki/doku.php?id=visual3d%3Adocumentation%3Adefinitions%3Aadjusted_zatsiorsky-seluyanov_s_segment_inertia_parameters)用于分段质量和部分近端质心位置的敏感性实验。骨架映射、圆柱半径、缺失端点外推、初始质量分配和压力门槛都是[当前实现的近似](motionclean/segment_model.py)。没有演员个体测量或身份属性推断。
