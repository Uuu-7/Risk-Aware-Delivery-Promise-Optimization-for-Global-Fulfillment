# 最终本地目录

核心代码直接位于根目录子文件夹，不再嵌套 project/。所有运行命令从解压后的根目录执行。

| 路径 | 用途 |
|---|---|
| src/、scripts/ | 最终建模依赖和训练、校验、推理入口；官方评分脚本在src/tools/ |
| configs/requirements/ | 训练、推理与界面的依赖锁定文件 |
| configs/ | 最终固定配方 |
| artifacts/ | 运输清单、runs/下模型校准器和回执、submissions/下正式预测 |
| data/ | 官方训练/测试CSV与字段说明；原始CSV不打包 |
| docs/ | 方法、结果、复现说明、AI记录，evidence/下精简对照证据 |
| ui/、app.py、.streamlit/ | 界面样式、入口和Streamlit配置 |
| deliverables/ | 唯一最终提交材料目录：报告、说明单、AI记录、标准结果、代码模型ZIP与校验文件 |
| .venv/、.venv-ui/ | 已配置的本地环境，不随代码包提交 |

根目录launch_ui.ps1可直接调用界面入口；新电脑先运行scripts/setup_ui.ps1。冻结成果校验：python scripts/delivery.py verify。完整重放另提供官方测试CSV；从头训练另备官方训练CSV后执行reproduce。

GitHub包含核心代码、冻结模型、提交材料及原始数据无损分卷；独立代码模型ZIP另供直接复核。历史实验和测试不包含在最终交付包中，历史验收记载不代表这些测试仍保留于目录。整理未重新训练或改动正式预测。
