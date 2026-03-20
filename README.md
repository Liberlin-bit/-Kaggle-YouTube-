# 数据驱动的可解释智能决策系统

> 基于YouTube趋势数据的AI增强内容运营决策支持系统

[![Python版本](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-orange.svg)](https://scikit-learn.org/)
[![Anthropic](https://img.shields.io/badge/Anthropic-Claude-green.svg)](https://anthropic.com/)

---

## 📋 目录

- [项目简介](#项目简介)
- [系统架构](#系统架构)
- [技术栈](#技术栈)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [使用指南](#使用指南)
- [配置说明](#配置说明)
- [输出说明](#输出说明)
- [模块详解](#模块详解)
- [算法说明](#算法说明)
- [常见问题](#常见问题)

---

## 项目简介

### 1.1 项目背景

本系统是一个面向内容创作者和数据分析师的智能决策支持工具，通过对YouTube趋势视频数据的深度分析，为内容策略制定提供数据驱动的建议。

### 1.2 核心功能

- **数据处理**：支持大规模CSV数据的流式读取和采样处理
- **特征工程**：构建31个多维度特征，涵盖时间、内容、互动和频道特征
- **多模型融合**：整合统计分析、线性回归和KMeans聚类三种分析方法
- **可解释性分析**：基于特征重要性提供决策解释
- **AI增强决策**：利用大语言模型生成可执行的策略建议

### 1.3 系统目标

```
数据 → 特征 → 模型 → 融合 → 解释 → 决策
```

实现从原始数据到可执行策略的完整链路。

---

## 系统架构

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         数据层 (Data Layer)                       │
│                    YouTube趋势视频数据集                          │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│                     数据处理层 (Preprocessing)                   │
│              缺失值处理 │ 类型转换 │ 时间解析 │ 数据清洗           │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│                    特征工程层 (Feature Engineering)               │
│   时间特征 │ 互动特征 │ 内容特征 │ 频道特征                        │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│                      算法层 (Algorithm Layer)                    │
│          统计分析 │ 线性回归 │ KMeans聚类                        │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│                      融合层 (Fusion Layer)                       │
│              统一输出格式 │ 跨模型洞察整合                         │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│                    可解释性层 (Explainability)                    │
│           特征重要性 │ 统计证据 │ 聚类解释 │ 操作建议              │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│                      LLM决策层 (LLM Agent)                       │
│              Anthropic Claude API │ 策略生成                      │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 数据流程

```
原始CSV数据
    │
    ├─→ 数据加载器 (分块读取/采样)
    │
    ├─→ 数据预处理器
    │      ├─ 缺失值处理
    │      ├─ ISO 8601时长解析
    │      ├─ 日期时间解析
    │      └─ 异常值过滤
    │
    ├─→ 特征工程
    │      ├─ 时间特征 (6个)
    │      ├─ 互动特征 (5个)
    │      ├─ 内容特征 (12个)
    │      └─ 频道特征 (8个)
    │
    ├─→ 模型分析
    │      ├─ 统计分析
    │      ├─ 回归分析
    │      └─ 聚类分析
    │
    ├─→ 结果融合
    │
    ├─→ 可解释性分析
    │
    └─→ LLM决策生成
```

---

## 技术栈

### 3.1 核心技术

| 类别 | 技术 | 版本 | 用途 |
|------|------|------|------|
| **编程语言** | Python | 3.10+ | 主要开发语言 |
| **数据处理** | pandas | ≥1.5.0 | 数据加载和预处理 |
| **数值计算** | NumPy | ≥1.21.0 | 数值运算 |
| **机器学习** | scikit-learn | ≥1.0.0 | 回归、聚类、评估 |
| **大语言模型** | Anthropic SDK | ≥0.18.0 | LLM API调用 |
| **环境管理** | python-dotenv | ≥1.0.0 | 环境变量管理 |

### 3.2 技术选型理由

#### pandas
- 成熟稳定的数据处理库
- 支持大数据集的分块读取，避免内存溢出
- 丰富的数据清洗和转换功能

#### scikit-learn
- 完善的机器学习工具链
- 内置多种评估指标
- 与pandas DataFrame无缝集成

#### Anthropic Claude
- 高质量的策略生成能力
- 支持复杂推理和数据分析
- 丰富的上下文理解能力

### 3.3 环境要求

- **操作系统**：Windows / macOS / Linux
- **Python版本**：3.10 或更高
- **内存**：建议8GB以上（处理大数据时）
- **磁盘空间**：根据数据集大小而定

---

## 项目结构

```
Stream_analysis/
│
├── main.py                     # 系统主入口
├── requirements.txt            # Python依赖包
├── 框架.md                     # 项目设计文档
│
├── .vscode/                    # VS Code配置
│   └── settings.json           # Python解释器配置
│
├── config/                    # 配置文件目录
│   ├── settings.json           # 系统配置文件
│   └── .env.example            # 环境变量示例
│
├── data/                       # 数据目录
│   ├── dataloader.py           # 数据加载模块
│   ├── preprocessor.py         # 数据预处理模块
│   └── datasets/               # 数据集存放目录
│       └── youtube_trending_videos_global.csv
│
├── features/                   # 特征工程模块
│   ├── time_features.py        # 时间特征
│   ├── engagement_features.py   # 互动特征
│   ├── content_features.py      # 内容特征
│   ├── channel_features.py      # 频道特征
│   └── feature_engineering.py   # 特征工程入口
│
├── models/                     # 机器学习模型
│   ├── regression.py           # 线性回归模型
│   ├── clustering.py           # KMeans聚类模型
│   └── statistics.py           # 统计分析模型
│
├── fusion/                     # 结果融合模块
│   └── fusion.py               # 多模型结果融合
│
├── explain/                    # 可解释性模块
│   └── explain.py              # 特征解释和洞察生成
│
├── llm/                        # LLM决策模块
│   └── llm_agent.py            # Anthropic API集成
│
├── pipeline/                   # 流程管道模块
│   └── pipeline.py             # 完整分析流程
│
└── output/                     # 输出目录
    ├── results.json            # 结构化分析结果
    └── results_report.txt       # 可读性报告
```

---

## 快速开始

### 4.1 环境配置

#### 1. 创建并激活Python环境

```bash
# 使用conda创建环境
conda create -n stream_analyst python=3.10 -y
conda activate stream_analyst

# 或使用virtualenv
python -m venv stream_analyst
# Windows
stream_analyst\Scripts\activate
# Linux/macOS
source stream_analyst/bin/activate
```

#### 2. 安装依赖

```bash
pip install -r requirements.txt
```

#### 3. 配置环境变量

复制环境变量示例文件并编辑：

```bash
# Linux/macOS
cp config/.env.example .env
nano .env

# Windows (PowerShell)
copy config/.env.example .env
notepad .env
```

填入您的Anthropic API密钥：

```env
ANTHROPIC_API_KEY=sk-ant-xxxxx-your-key-here
ANTHROPIC_BASE_URL=https://api.anthropic.com/v1
```

### 4.2 运行系统

#### 基本运行

```bash
python main.py
```

#### 自定义参数运行

```bash
# 采样1000条数据
python main.py -s 1000

# 跳过LLM分析（快速测试）
python main.py --no-llm

# 指定数据文件和采样量
python main.py -d data/datasets/your_data.csv -s 5000

# 指定输出路径
python main.py -o my_results.json

# 预测模式：给定视频特征，预测播放量
python main.py --predict '{"hour": 18, "duration": 600, "category": 1, "channel_avg": 5000000}'

# 评估模式：在测试集上评估模型性能
python main.py --evaluate

# 组合使用
python main.py -s 2000 --no-llm -o custom_results.json
```

### 4.3 查看结果

分析完成后，结果会保存在 `output/` 目录下：

```bash
# 查看结构化JSON结果
cat output/results.json | python -m json.tool | less

# 查看可读性报告
cat output/results_report.txt
```

---

## 使用指南

### 5.1 命令行参数

| 参数 | 简写 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--data` | `-d` | str | `data/datasets/youtube_trending_videos_global.csv` | 数据文件路径 |
| `--sample` | `-s` | int | 2000 | 采样数量 |
| `--no-llm` | - | flag | False | 跳过LLM分析 |
| `--output` | `-o` | str | `output/results.json` | 输出文件路径 |
| `--config` | `-c` | str | `config/settings.json` | 配置文件路径 |
| `--predict` | `-p` | str | None | 预测模式：输入视频特征JSON，预测播放量 |
| `--evaluate` | `-e` | flag | False | 评估模式：在测试集上评估模型性能 |

### 5.2 配置文件说明

编辑 `config/settings.json` 来自定义系统行为：

```json
{
  "data": {
    "path": "data/datasets/youtube_trending_videos_global.csv",
    "sample_size": 2000,
    "min_views": 1000
  },
  "models": {
    "regression": {
      "test_size": 0.2,
      "random_state": 42
    },
    "clustering": {
      "max_k": 6,
      "min_k": 2
    }
  },
  "llm": {
    "enabled": true,
    "model_name": "claude-sonnet-4-20250514",
    "temperature": 0.7,
    "max_tokens": 2000
  }
}
```

### 5.3 数据格式要求

系统支持YouTube趋势视频数据集，应包含以下关键字段：

| 字段名 | 类型 | 必需 | 说明 |
|--------|------|------|------|
| `video_view_count` | int | 是 | 视频播放量 |
| `video_like_count` | int | 是 | 点赞数 |
| `video_comment_count` | int | 是 | 评论数 |
| `video_published_at` | datetime | 是 | 发布时间 |
| `video_title` | str | 是 | 视频标题 |
| `video_category_id` | int | 是 | 视频类别ID |
| `video_duration` | str | 否 | 时长(ISO 8601格式) |
| `channel_subscriber_count` | int | 否 | 频道订阅数 |

---

## 5.4 预测与评估模式

### 5.4.1 预测模式 (`--predict`)

给定视频特征，预测其播放量：

```bash
python main.py --predict '{"hour": 18, "duration": 600, "category": 1, "channel_avg": 5000000}'
```

**输入特征说明**：

| 简写 | 完整名 | 类型 | 说明 |
|------|--------|------|------|
| `hour` | publish_hour | int | 发布小时(0-23) |
| `day` | publish_day_of_week | int | 星期(0-6，0=周一) |
| `month` | publish_month | int | 月份(1-12) |
| `duration` | duration_seconds | int | 视频时长(秒) |
| `category` | category_id | int | 视频类别ID |
| `channel_avg` | channel_avg_views | int | 频道历史平均播放量 |
| `title` | title_length | str | 视频标题(自动计算长度) |
| `description` | description_length | str | 视频描述(自动计算长度) |

**输出示例**：

```
【视频播放量预测】
  输入特征:
    • hour: 18
    • duration: 600
    • category: 1
    • channel_avg: 5000000

  【预测结果】
    预测播放量: 6.02M
    模型R²分数: 0.997
    模型质量: 优秀
```

### 5.4.2 评估模式 (`--evaluate`)

在测试集上评估模型性能，验证预测准确性：

```bash
python main.py --evaluate
```

**输出示例**：

```
【模型评估】
  测试样本数: 98
  R²分数: 0.973
  平均绝对误差: 4.02M
  平均百分比误差: 35.2%
  模型质量: 良好

  评估摘要: 测试集98样本，R²=0.973，平均误差35.2%
```

**评估指标说明**：

| 指标 | 说明 | 质量标准 |
|------|------|----------|
| R²分数 | 模型解释的方差比例 | >0.9优秀，>0.7良好，>0.5中等 |
| MAE | 平均绝对误差 | 越小越好 |
| MAPE | 平均百分比误差 | <50%较好，<20%优秀 |

---

## 配置说明

### 6.1 环境变量

| 变量名 | 必需 | 说明 |
|--------|------|------|
| `ANTHROPIC_API_KEY` | 是 | Anthropic API密钥 |
| `ANTHROPIC_BASE_URL` | 否 | API端点地址(可选) |

### 6.2 配置文件结构

```json
{
  "data": {
    "path": "数据文件路径",
    "sample_size": 采样数量,
    "min_views": 最低播放量过滤
  },
  "preprocessing": {
    "dropna_threshold": 缺失值阈值,
    "fillna_strategy": "填充策略"
  },
  "features": {
    "time_features": ["时间特征列表"],
    "engagement_features": ["互动特征列表"],
    "content_features": ["内容特征列表"],
    "channel_features": ["频道特征列表"]
  },
  "models": {
    "regression": {
      "test_size": 测试集比例,
      "random_state": 随机种子
    },
    "clustering": {
      "max_k": 最大聚类数,
      "min_k": 最小聚类数
    }
  },
  "llm": {
    "enabled": 是否启用LLM,
    "model_name": "模型名称",
    "temperature": 生成温度,
    "max_tokens": 最大token数
  },
  "output": {
    "save_models": 是否保存模型,
    "save_results": 是否保存结果
  }
}
```

---

## 输出说明

### 7.1 结构化输出 (results.json)

```json
{
  "stat": {
    "basic": { ... },
    "time": { ... },
    "category": { ... },
    "correlation": { ... }
  },
  "model": {
    "performance": { "r2_score": 0.97, ... },
    "top_features": { ... },
    "coefficients": { ... }
  },
  "cluster": {
    "n_clusters": 4,
    "profiles": { ... },
    "silhouette_score": 0.14
  },
  "fused": {
    "stat": { ... },
    "model": { ... },
    "cluster": { ... },
    "insights": ["洞察1", "洞察2", ...]
  },
  "explanation": {
    "feature_importance": { ... },
    "statistical_evidence": { ... },
    "cluster_interpretation": [ ... ],
    "actionable_insights": ["建议1", "建议2", ...]
  },
  "decision": {
    "raw_response": "LLM原始响应",
    "core_insights": ["核心结论1（含数据依据）", "核心结论2", "核心结论3"],
    "content_strategy": ["内容策略1", "内容策略2", "内容策略3"],
    "timing_strategy": ["时间策略1", "时间策略2"],
    "growth_strategy": ["增长策略1", "增长策略2"],
    "risks": ["风险提示1", "风险提示2"],
    "structured": { ... }
  }
}
```

### 7.2 文本报告 (results_report.txt)

```
============================================================
YouTube视频分析可解释性报告
============================================================

【特征重要性】
  • channel_avg_views: 正向影响 (重要性: 21407033.194)
  • relative_to_channel_avg: 正向影响 (重要性: 2911303.083)
  ...

【统计证据】
  推荐发布时间: [5, 1, 8]点
  推荐类别: [0]

【聚类分析】
  • 簇0(1342样本): 长视频, 午间发布 (占比68.5%)
  • 簇1(618样本): 长视频, 小频道主 (占比31.5%)

【可操作建议】
  • 重点优化方向: channel_avg_views, relative_to_channel_avg
  • 推荐发布时间: [5, 1, 8]点
===========================================================
```

### 7.3 LLM决策示例输出

```
【LLM决策建议】
  【核心结论】
    • 频道历史平均播放量(channel_avg_views)是预测成功的绝对核心因素
    • 周末发布对播放量有显著负向影响（差距47%）
    • 非高峰时段发布效果反而更好
  【内容策略】
    • 优先制作类别0内容
    • 标题长度需纳入优化（重要性28.8万）
  【时间策略】
    • 首选发布时间：5点、1点、8点
    • 严格避开周末
  【风险提示】
    ⚠ 模型R²虽高但聚类轮廓系数仅0.143，策略可能不稳定
    ⚠ channel_avg_views存在因果倒置风险
```

---

## 模块详解

### 8.1 数据层 (data/)

#### dataloader.py
- **YouTubeDataLoader**: 数据加载器类
  - `load_data()`: 加载数据
  - `filter_data()`: 数据过滤
  - `get_data_overview()`: 数据概览

#### preprocessor.py
- **DataPreprocessor**: 数据预处理器类
  - `_handle_missing_values()`: 缺失值处理
  - `_parse_duration()`: ISO 8601时长解析
  - `_parse_datetime()`: 日期时间解析
  - `_clean_numeric_fields()`: 数值字段清洗
  - `_filter_valid_rows()`: 有效行过滤

### 8.2 特征工程层 (features/)

#### 时间特征 (time_features.py)
| 特征名 | 类型 | 说明 |
|--------|------|------|
| `publish_hour` | int | 发布小时(0-23) |
| `publish_day_of_week` | int | 星期几(0-6) |
| `publish_month` | int | 发布月份 |
| `is_weekend` | int | 是否周末 |
| `is_peak_hour` | int | 是否高峰时段(17-21点) |
| `trending_gap_days` | float | 发布到热门的天数 |

#### 互动特征 (engagement_features.py)
| 特征名 | 类型 | 说明 |
|--------|------|------|
| `engagement_rate` | float | 点赞率(likes/views) |
| `comment_ratio` | float | 评论率(comments/views) |
| `interaction_score` | float | 综合互动分数 |
| `likes_per_view` | float | 每播放量点赞数 |
| `comments_per_view` | float | 每播放量评论数 |

#### 内容特征 (content_features.py)
| 特征名 | 类型 | 说明 |
|--------|------|------|
| `title_length` | int | 标题长度 |
| `title_word_count` | int | 标题词数 |
| `title_has_numbers` | int | 标题含数字 |
| `title_has_question` | int | 标题含问号 |
| `description_length` | int | 描述长度 |
| `has_description` | int | 是否有描述 |
| `tags_count` | int | 标签数量 |
| `has_tags` | int | 是否有标签 |
| `duration_minutes` | float | 时长(分钟) |
| `duration_category` | int | 时长分类(0-4) |
| `definition_encoded` | int | 清晰度编码 |
| `category_id` | int | 类别ID |

#### 频道特征 (channel_features.py)
| 特征名 | 类型 | 说明 |
|--------|------|------|
| `subscriber_rank` | int | 订阅数分位(0-4) |
| `is_large_channel` | int | 是否大频道(>100万) |
| `is_medium_channel` | int | 是否中等频道 |
| `log_subscriber_count` | float | 订阅数对数 |
| `channel_video_count` | int | 频道视频数 |
| `log_channel_video_count` | float | 视频数对数 |
| `channel_avg_views` | float | 频道平均播放量 |
| `relative_to_channel_avg` | float | 相对频道平均表现 |

### 8.3 模型层 (models/)

#### 线性回归 (regression.py)
- **RegressionModel**: 播放量预测模型
  - 目标变量：video_view_count
  - 评估指标：R², MSE, RMSE, MAE
  - 特征重要性：基于系数绝对值
  - 保存scaler和model对象供预测使用

#### KMeans聚类 (clustering.py)
- **ClusteringModel**: 视频分群模型
  - 最优K值：通过轮廓系数确定
  - 聚类分析：各簇特征统计

#### 统计分析 (statistics.py)
- **StatisticsAnalyzer**: 统计分析模型
  - 基础统计：均值、中位数、分位数
  - 时间分析：最佳发布时间
  - 类别分析：各类别表现
  - 相关性分析：特征间相关性

### 8.4 预测器 (models/predictor.py)

#### predictor.py
- **Predictor**: 视频播放量预测器
  - **predict()**: 基于训练好的模型预测新视频的播放量
  - **evaluate_on_data()**: 在给定数据上评估模型性能
  - **特征转换**: 将用户输入转换为模型所需格式
  - **结果格式化**: 自动格式化播放量数字(K/M/B)

**使用示例**：
```python
from pipeline.pipeline import DecisionPipeline
from models.predictor import create_predictor_from_pipeline

pipeline = DecisionPipeline()
pipeline.run(sample_size=2000, use_llm=False)

predictor = create_predictor_from_pipeline(pipeline)
result = predictor.predict({
    "hour": 18,
    "duration": 600,
    "category": 1,
    "channel_avg": 5000000
})
print(f"预测播放量: {result['formatted']}")
```

### 8.4 融合层 (fusion/)

#### fusion.py
- **fuse_results()**: 多模型结果融合
  - 整合统计、回归、聚类结果
  - 生成统一格式输出
  - 提炼跨模型洞察

### 8.5 可解释性层 (explain/)

#### explain.py
- **explain_model()**: 模型可解释性分析
  - 特征重要性解释
  - 统计证据说明
  - 聚类结果解读
  - 可操作建议生成

### 8.6 LLM决策层 (llm/)

#### llm_agent.py
- **LLMAgent**: LLM决策代理
  - 基于Anthropic Claude API
  - 生成数据驱动的策略建议
  - 结构化JSON输出解析

**决策Prompt设计特点**：
- 强调"数据驱动决策"而非普通分析
- 明确约束：每条建议必须引用数据依据
- 禁止泛泛而谈，要求具体可执行
- 输出严格结构化：核心结论、内容策略、时间策略、增长策略、风险提示

**决策输出结构**：
| 字段 | 说明 |
|------|------|
| `core_insights` | 最重要的3条核心结论（含数据依据） |
| `content_strategy` | 具体的内容策略（时长/类型/风格） |
| `timing_strategy` | 明确的发布时间建议 |
| `growth_strategy` | 如何提升播放量的策略 |
| `risks` | 潜在风险和注意事项 |

### 8.7 流程管道 (pipeline/)

#### pipeline.py
- **DecisionPipeline**: 完整分析流程
  - 9步流水线执行
  - 结果保存和报告生成
  - 异常处理和日志

**新增方法**：

| 方法 | 说明 | 返回值 |
|------|------|--------|
| `predict(features_dict)` | 预测新视频播放量 | 预测结果JSON |
| `evaluate()` | 在测试集上评估模型 | 评估指标JSON |
| `_prepare_features()` | 转换用户输入为模型特征 | DataFrame |
| `_format_features_for_display()` | 格式化特征显示 | 字典 |

---

## 算法说明

### 9.1 线性回归

**原理**：使用最小二乘法拟合特征与目标变量(播放量)的线性关系。

```
y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
```

**评估指标**：
- R²：决定系数，表示模型解释的方差比例
- RMSE：均方根误差
- MAE：平均绝对误差

### 9.2 KMeans聚类

**原理**：将视频分为K个群体，使得簇内方差最小。

**最优K值确定**：
- 轮廓系数(Silhouette Score)：衡量聚类质量
- 肘部法则(Elbow Method)：观察inertia变化

### 9.3 统计分析

**方法**：
- 描述性统计：均值、中位数、标准差、分位数
- 分组分析：按时间、类别、国家分组统计
- 相关性分析：皮尔逊相关系数

---

## 常见问题

### Q1: 运行时内存不足怎么办？

**A**: 减小采样数量，或使用分块处理：

```bash
python main.py -s 500  # 采样500条
```

### Q2: LLM API调用失败？

**A**: 检查以下几点：
1. 环境变量是否正确设置
2. API密钥是否有效
3. 网络连接是否正常

或使用 `--no-llm` 跳过LLM分析。

### Q3: 特征重要性显示为0？

**A**: 可能是以下原因：
1. 数据量太少
2. 特征方差为0
3. 存在多重共线性

### Q4: 如何处理更大的数据集？

**A**: 在 `config/settings.json` 中调整：
```json
{
  "data": {
    "sample_size": 10000,
    "chunk_size": 5000
  }
}
```

### Q5: 如何自定义特征？

**A**: 在 `features/` 目录下添加新的特征模块，并在 `feature_engineering.py` 中集成。

### Q6: 预测功能的准确性如何？

**A**: 预测准确性取决于多个因素：
1. **模型质量**：查看R²分数，>0.9表示优秀，>0.7表示良好
2. **输入完整性**：提供完整的特征信息可提高预测准确性
3. **数据分布**：预测数据应与训练数据分布相似

建议使用 `--evaluate` 命令先评估模型在测试集上的表现，再决定是否使用预测功能。

```bash
# 先评估模型
python main.py --evaluate

# 根据评估结果决定是否使用预测
python main.py --predict '{"hour": 18, "duration": 600, "category": 1}'
```

---

## 更新日志

### v1.2.0 (2026-03-20)
- **新增预测功能**：支持 `--predict` 参数，基于训练模型预测视频播放量
- **新增评估功能**：支持 `--evaluate` 参数，在测试集上评估模型性能
- **新增predictor.py**：独立预测器模块，支持批量预测和评估
- **命令行增强**：新增 `-p/--predict` 和 `-e/--evaluate` 参数

### v1.1.0 (2026-03-20)
- **LLM决策优化**：重构Prompt设计，强调数据驱动决策
- **输出结构升级**：新增core_insights、growth_strategy、risks字段
- **修复Bug**：自动创建输出目录，消除KMeans警告
- **配置优化**：调整max_tokens至2000

### v1.0.0 (2026-03-20)
- 初始版本发布
- 支持YouTube趋势数据分析
- 集成Anthropic Claude API
- 多模型融合分析

---

## 贡献指南

欢迎提交Issue和Pull Request！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建Pull Request

---

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

---

## 联系方式

- 项目主页：https://github.com/your-username/Stream_analysis
- 问题反馈：https://github.com/your-username/Stream_analysis/issues

---

*本项目仅供学习和研究使用*
