# 来源和加工说明

- [HOLD](https://github.com/rai-opensource/hold)，RAI Institute 和 Boston Dynamics，2026，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[固定提交 f80b04d](https://github.com/rai-opensource/hold/tree/f80b04d384d4ec8922c88deada878c88597a3cf9)。使用[官方已后处理](https://github.com/rai-opensource/hold/blob/f80b04d384d4ec8922c88deada878c88597a3cf9/docs/process.md)的人体 BVH，只纳入原比例非镜像录制。重建固定世界坐标骨架、计算导数和事件、生成匿名片段和区间索引，未改写原片。来源的后处理会影响对真实故障分布的解释。
- [Kuopio gait dataset 1.0.0](https://doi.org/10.5281/zenodo.10559504)，Jere Lavikainen、Paavo Vartiainen、Lauri Stenroth、Pasi Karjalainen、Rami Korhonen、Mimmi Liukkonen、Mika Mononen，2024，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本次未取得校验通过的压缩包。适配器按设计仅处理首包的 mocap C3D 与元数据，排除 Invalid_trials。标记和测力平台在同次 C3D 内对时，与 HOLD 无配对关系。对外仅报告匿名编号和聚合验证。
- 随附的 Motion-Curation-v3 合成示例及新增程序化用例独立标记。真实轨迹上的人工注入只用于检验已知故障。
- 数据、仓库代码、人工裁决分别管理。上游许可仅说明上游数据，未暗示作者背书。原始包、身份表和传感器原始数组不提交到云端。
