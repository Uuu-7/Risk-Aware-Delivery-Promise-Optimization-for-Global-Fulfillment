# 面向全球履约的风险感知送达承诺优化

[English](README.md) | **简体中文**

仓库保留 project/ 核心项目目录，交付材料另外提供：

| 文件夹 | 放什么 |
|---|---|
| [project/](project/) | 核心代码、固定配置、依赖锁定、说明和精简结果证据 |
| 单独交付 | 报告、说明单、AI记录、预测CSV和完整代码模型ZIP，不放入源码仓库 |

依赖文件统一收在 `project/configs/requirements/`。Streamlit 配置位于 project/；虚拟环境、原始CSV、冻结权重与完整预测成果不上传。

## 使用

源码从头复现：先将官方训练和测试CSV放入 project/data/，然后运行：

```powershell
Set-Location project
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/requirements/requirements-p3.lock.txt
.\.venv\Scripts\python.exe scripts/delivery.py reproduce --output-dir reproduced/o5_refit
```

需要精确复核已验收模型或运行完整界面时，使用赛事另附的独立代码模型ZIP，并按包内README操作。不同打包布局的运输清单不要混用。详细方法和运行说明见 [项目中文说明](project/README.zh-CN.md)。

当前开发平均严格版 A 为 124.0984，官方测试成绩未知；整理没有重新训练或改动正式预测。
