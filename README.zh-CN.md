# 面向全球履约的风险感知送达承诺优化

**Risk-Aware Delivery Promise Optimization for Global Fulfillment**  
SHEIN AI Challenge 2026 · 全球智能履约 · F4

[English](README.md) | **简体中文**

包裹流入仓库时，利用当时已知的信息给出合理的送达承诺，在等待时长、准时率和严重超时风险之间取舍。采用固定分位数模型与独立成熟队列校准，提供真实冻结推理界面和可复核成果。

![全球智能履约工作台：真实本地界面](docs/images/overview.png)

## 项目结果

| 开发平均严格A，越低越好 | 最终拟合 | 独立校准 | 已验收测试预测 |
|---:|---:|---:|---:|
| **124.0984** | **1,000,000条** | **685,170条** | **911,415条** |

输出是**从支付起算的承诺小时数**，决策时点是流入仓库。承诺截止时间=支付时间+预测小时数；预测不早于已流逝时长。它不是实际签收时间，也不是保证兑现的送达概率。

| 对照方案 | 同两个开发窗口平均严格A | 结论 |
|---|---:|---|
| B2基线 | 343.4498 | 业务对照 |
| raw m14分位数模型 | 238.7839 | 基模型对照 |
| O1：B2融合10% / 20% | 240.0403 / 242.4322 | 拒绝 |
| O2：服务商加权 | 344.5358 | 拒绝 |
| O3：剩余时效目标 | 236.2731 | 小幅改善，未叠加 |
| O4：因果历史特征 | 251.1137 | 拒绝 |
| 原队列校准 | 222.0286 | 队列对照 |
| **O5：成熟独立校准** | **124.0984** | 最终固定协议 |

O5相对raw m14的开发平均A下降**48.03%**。这些窗口已反复用于开发，**不是新增盲测或官方测试成绩**。MAE由75.7065增至93.1184小时，收益主要来自更保守的承诺降低分组罚项；仍有服务商尾部风险未达标。时间漂移、较旧拟合数据与未完成慢件选择偏差仍存在，未测量线上收益或峰值内存。**官方测试A未知。**

严格A=绝对均值误差ME+500×各服务商准时率低于90%的缺口之和+500×严重超时率高于3%的缺口之和。严重超时指实际时效超过承诺24小时；ME不等于MAE。[官方评分实现](src/tools/score.py)。

## 技术路线与设计依据

```mermaid
flowchart LR
    A[仓库流入时可知信息] --> B[仅拟合期学习预处理：19字段到33维]
    B --> C[LightGBM Q50 / Q90 / Q97]
    C --> D[修复分位数交叉]
    D --> E[基础承诺：max Q90, Q97减24小时]
    F[独立成熟校准标签] --> G[有界服务商残差偏移]
    E --> H[应用偏移与已流逝时间下限]
    G --> H
    H --> I[标准CSV与精确重放]
```

- **只学拟合数据：**类别字典、缺失中位数、0.999截尾和特征顺序均冻结；去掉绝对日期索引，不使用样本加权。
- **控制规模：**每分位数200轮、8线程、31叶、叶最少100条、学习率0.05、max_bin=127、seed=42，最多100万条拟合。
- **联合承诺：**`base=max(修复后的Q90,修复后的Q97-24)`。
- **独立校准：**队列最小观察年龄21天，服务商收缩k=1000、最少100条、6小时裕量、偏移限制[0,48]小时；未知服务商用冻结全局回退。
- **可审计：**核对原始文件和角色指纹；抽样前整个拟合池与完整校准队列零交集，不用最终校准成绩挑参数。

最终参考时点为**2026-09-21 00:00**，使用原CSV时钟：

| 角色 | 流入条件 | 已知签收标签条件 |
|---|---|---|
| 拟合池 | issue≤08/24 00:00 | sign<09/07 00:00 |
| 独立校准 | 08/24 00:00<issue≤08/31 00:00 | sign<09/21 00:00 |

2,504,853条合格拟合池固定抽取100万条；校准完整队列686,900条，已知685,170条、不可用1,730条。成熟度也改变日历构成，不能将全部收益因果归于标签缺失减少。[方法说明](docs/METHOD.md) · [实验与局限](docs/RESULTS.md)。

## 界面展示

真实本地Streamlit界面采用冻结模型与校准器，不触发训练。它是参赛演示，不是已部署的公网服务。

| 包裹查询 | 批量预测 |
|---|---|
| ![包裹查询](docs/images/parcel.png) | ![批量预测](docs/images/batch.png) |

![服务商分析：测试分布与冻结偏移](docs/images/providers.png)

| 页面 | 功能 |
|---|---|
| 结果总览 | 开发对照、验收规模、方法流程和回执 |
| 包裹查询 | 基础承诺、实际应用偏移、最终时长及可选截止日期 |
| 批量预测 | 字段检查、冻结推理、标准CSV及明细下载，最多10,000行/20MB |
| 服务商分析 | 无标签测试分布、冻结校准偏移，另行展示历史开发风险 |

不会把测试预测分布写成测试准确率或准时率。拒绝未来字段，未知类别使用冻结回退。[界面使用说明](docs/UI_GUIDE.md)。

## 运行教程：Windows / PowerShell

需要Python **3.12**，原环境为**3.12.16**。以下命令都从仓库根目录执行。

```powershell
git clone https://github.com/Uuu-7/Risk-Aware-Delivery-Promise-Optimization-for-Global-Fulfillment.git
cd Risk-Aware-Delivery-Promise-Optimization-for-Global-Fulfillment
```

### 1. 启动界面

仓库已包含冻结模型与必要成果。首次安装创建独立`.venv-ui`：

```powershell
.\scripts\setup_ui.ps1
.\launch_ui.ps1
```

打开 **http://127.0.0.1:8501**，保持终端运行；按Ctrl+C停止。主要冻结推理和已有成果展示不要求先还原原始CSV；查询支付/流入日期需要原始测试CSV。

### 2. 复核已验收成果

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/requirements/requirements-p3.lock.txt
.\.venv\Scripts\python.exe scripts/delivery.py verify
```

该命令检查当前运输清单、全部保存的测试校准政策及2,000条原生输入探针，无需原始CSV。**原最终验收**已完整重放685,170条校准基础预测和911,415条测试模型加校准器输出；轻量命令不等于再跑一次完整校准重放。

### 3. 还原原始CSV

原始CSV以**无损gzip分卷**存放在[data/raw/](data/raw/)。由于[GitHub阻止常规Git上传超过100 MiB的单文件](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)，每卷不超过45 MiB。还原脚本仅依赖Python标准库，核对每卷指纹、还原后字节数和SHA256；已有CSV不一致时拒绝覆盖。

```powershell
py -3.12 scripts/restore_data.py
# 仅解压并计算指纹，不额外写一份CSV
py -3.12 scripts/restore_data.py --verify-only
```

还原得到`data/train_202608_0920.csv`（5,267,074行）与`data/test_202609.csv`（911,415行），合计约**3.45 GB**。请另留出分卷、环境和复现输出的磁盘空间。原始CSV指纹记录在data/raw/manifest.json及交付清单；Git忽略解压后的大CSV，提交的分卷可还原其完全相同的字节。

### 4. 全量重放、推理与从头复现

```powershell
# 还原官方测试CSV后，完整重放911415条原生预测
.\.venv\Scripts\python.exe scripts/delivery.py verify --full

# 冻结推理，输出路径必须全新
.\.venv\Scripts\python.exe scripts/delivery.py predict --input data/test_202609.csv --output reproduced/new_predictions.csv

# 较长任务：重建角色和抽样，从头训练并独立校准
.\.venv\Scripts\python.exe scripts/delivery.py reproduce --output-dir reproduced/o5_refit
```

复现核对原角色指纹，并在summary.json记录bit_exact_prediction_match。跨平台重训位级一致性不作保证，冻结模型重放是主要精确检查。原最终流程耗时242.313秒，包含训练、校准、预测和验收；不是通用速度或纯推理延迟承诺。

## 目录结构

```text
README.md / README.zh-CN.md   默认英文和中文指南
launch_ui.ps1                界面启动入口
app.py / ui/ / .streamlit/    界面、素材和配置
src/                         最终方案与必要传递依赖
scripts/                     环境安装、训练、推理、验收和原始数据还原
configs/requirements/        固定依赖
configs/final_recipe.json    固定训练和校准配方
artifacts/                   冻结模型、预测、元数据、回执和运输清单
data/raw/                    无损原始数据分卷及指纹
data/*_字段说明.md           官方字段说明
docs/                        方法、结果、AI记录、精简证据和真实界面截图
deliverables/                最终提交材料
```

不提交虚拟环境、Git内部文件、缓存、密钥或解压后的大CSV。历史实验入口和测试目录已清理；部分模块沿用历史名称，因为最终实现存在传递依赖。历史回执可能引用已省略的过程产物；当前支持的最终入口是scripts/delivery.py。

## 最终提交材料

| 材料 | 文件 |
|---|---|
| 方案报告，10页，前2页含作品说明单 | [报告PDF](deliverables/01_方案报告_HSE_F4.pdf) |
| AI协作记录 | [AI记录PDF](deliverables/02_AI协作记录_HSE_F4.pdf) |
| 标准预测，仅pkg_no,pred_hours | [预测CSV](deliverables/03_预测结果_HSE_F4.csv) |
| 独立源码与冻结模型包 | [代码模型ZIP](deliverables/04_最终代码与模型_HSE_F4.zip) |
| 已录制的演示 | [演示视频](deliverables/05_演示视频_HSE_F4.mp4) |
| 完整性校验 | [SHA256SUMS](deliverables/SHA256SUMS.txt) |

标准预测SHA256：`fd3e5d957b4db8a9db44f1278556feca1c3fdd4cffbfe001214f20fb7e404a70`。ZIP是独立运行交付包，不递归包含整个仓库；原始CSV通过仓库另存的分卷还原。仓库上传不代表已经在赛事平台正式提交。

## AI协作与来源

仅使用**OpenAI Codex**协助代码初稿与迭代、分析、测试、纠错、界面和文档。参赛者运行本地长任务、回传日志并决定取舍。具体模型子版本与费用未可靠核实；此前自报投入约**25小时**，后续整理不自动增加估算。[AI协作详情](docs/AI_COLLABORATION.md)。

LightGBM、NumPy/pandas/SciPy、Streamlit和Altair遵循各自许可证。数据与评分代码由官方题包提供，未使用外部训练数据；SHEIN标识来源见[素材说明](ui/assets/README.md)。[第三方声明](THIRD_PARTY_NOTICES.md)。本项目为参赛作品，不是SHEIN官方产品。
