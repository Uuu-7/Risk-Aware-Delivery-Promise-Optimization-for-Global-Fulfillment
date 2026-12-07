# 最终本地目录

根目录只有 project/ 和 deliverables/ 两个主要文件夹，以及双语首页和界面启动脚本。所有命令从 project/ 执行。

| project/ 内部 | 用途 |
|---|---|
| configs/requirements/ | 训练、推理与界面的依赖锁定文件 |
| src/、scripts/ | 最终方案必要依赖和执行入口 |
| configs/、artifacts/ | 固定配方与交付文件指纹 |
| data/ | 官方训练/测试CSV及字段说明，不随代码包提交 |
| reports/runs/、submissions/ | 冻结模型、校准器、元数据、必要对照和最终预测 |
| app.py、ui/、.streamlit/ | 界面、样式与Streamlit配置 |
| docs/、evidence/、tools/ | 方法、结果、复现说明、AI记录、关键对照及官方评分实现 |
| .venv/、.venv-ui/ | 已配置的训练和界面环境 |

需要提交的文件都在根目录 deliverables/。完整代码模型ZIP同样使用 project/ 子目录结构，不包含原始CSV和虚拟环境。

部分源码采用历史名称，但属于最终实现的传递依赖。历史实验与测试已清理，可从GitHub归档分支追溯。


GitHub源码分发说明：原始CSV、虚拟环境、冻结模型及完整预测不随仓库发布；从源码复现需提供官方CSV。精确重放和完整界面使用另附的独立成果包及其运输清单。
