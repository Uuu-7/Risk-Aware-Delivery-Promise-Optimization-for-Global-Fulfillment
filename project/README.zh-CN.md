# 面向全球履约的风险感知送达承诺优化

**Risk-Aware Delivery Promise Optimization for Global Fulfillment**  
SHEIN AI Challenge · 全球智能履约 · F4

[English](README.md) | **简体中文**

根据包裹流入仓库时已知的信息，预测从支付起算的承诺送达小时数，在承诺长度、准时率和严重超时风险之间取舍。采用固定 LightGBM 分位数模型与独立成熟队列校准，附本地演示界面。

## 结果与限制

| 方法 | 两个开发窗口平均严格版 A，越低越好 |
|---|---:|
| B2 基线 | 343.4498 |
| m14 原始模型 | 238.7839 |
| 原队列校准 | 222.0286 |
| O5 成熟独立校准 | **124.0984** |

O5 比原始 m14 低 48.03%。这些是反复使用的开发窗口，不能作为新增盲测或官方测试分数。MAE 从 75.7065 增至 93.1184 小时，收益主要来自更保守的承诺降低风险罚项；仍有服务商尾部风险未达标，未验证线上收益。官方测试 A 未知。

最终采用 100 万条拟合、685,170 条独立校准，生成 911,415 条唯一包裹预测。原验收已完整重放校准基础预测和全部测试模型加校准器输出。原环境总耗时 242.313 秒，未测峰值内存。

## 仓库保留范围

本地目录保留最终方案、完整必要依赖、界面和精简实验结果。历史运行脚本、试验配置与过程文档移至[开发归档分支](https://github.com/Uuu-7/Delivery-Promise-Optimization/tree/archive/full-development-20261207)。部分源码文件沿用历史名称，因为最终实现存在传递依赖；原封存源码字节保留。

源码仓库不含官方原始CSV、冻结模型或虚拟环境。补充官方数据后可从头复现最终训练、独立校准和预测；精确校验及完整界面请使用赛事另附的独立代码模型ZIP，按包内README运行。

历史实验与测试不再保留于本地交付目录，可在上面的归档分支查看。目录用途见 [本地目录说明](docs/LOCAL_LAYOUT.md)。

## 运行

需要 Python 3.12，原环境为 3.12.16。在项目根目录运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/requirements/requirements-p3.lock.txt

# 仅适用于另附的完整成果包；源码仓库请先执行 reproduce
.\.venv\Scripts\python.exe scripts/delivery.py verify

# 另放入官方 data/test_202609.csv，完整原生预测重放
.\.venv\Scripts\python.exe scripts/delivery.py verify --full

# 另放入官方 data/train_202608_0920.csv 和测试CSV，从头训练及独立校准
.\.venv\Scripts\python.exe scripts/delivery.py reproduce --output-dir reproduced/o5_refit

# 冻结推理，输出路径必须全新
.\.venv\Scripts\python.exe scripts/delivery.py predict --input data/test_202609.csv --output reproduced/new_predictions.csv

```

跨平台重新训练可能存在数值差异。复现汇总记录预测指纹是否一致；不会替换已验收候选。精确验证优先使用冻结模型重放。

补充成果后启动界面：

```powershell
.\scripts\setup_ui.ps1
.\scripts\run_ui.ps1
```

访问 http://127.0.0.1:8501，包含结果总览、包裹查询、CSV 批量预测下载及服务商分析。界面不触发重新训练；测试预测分布与有标签开发风险分开显示。本地地址不是公网 Demo。

## 方法与证据

- [方法、时间边界及固定配方](docs/METHOD.md)
- [实验对照、结果和局限](docs/RESULTS.md)
- [复现、成果包与校验范围](docs/REPRODUCTION.md)
- [界面说明](docs/UI_GUIDE.md)
- [AI 协作记录](docs/AI_COLLABORATION.md)

最终候选 SHA256：`fd3e5d957b4db8a9db44f1278556feca1c3fdd4cffbfe001214f20fb7e404a70`。仅使用 Codex 协作，参赛者自报约 25 小时；具体模型子版本与费用未可靠留档。完整报告、作品说明单和标准结果CSV另随赛事材料提交。
