# 🎱 双色球查询 Agent

使用 **LangChain 1.0.5 + LangGraph** 创建的智能代理，可以查询双色球开奖号码。

## ✨ 支持的模型

| 模型 | 提供商 | 标识 |
|------|--------|------|
| 🟢 GPT-4o | OpenAI | `gpt-4o` |
| 🟣 Claude Opus 4.5 | Anthropic | `claude-opus-4-5` |

## ✨ LangChain 1.0.5 新特性

本项目使用了 LangChain 1.0.5 的以下新特性：

- **LangGraph `create_react_agent`**: 新版本推荐的 Agent 创建方式
- **RunnableConfig**: 通过配置传递中间件回调
- **多模型支持**: 支持 OpenAI 和 Anthropic 模型
- **改进的 Callback 系统**: 更完善的中间件机制
- **状态管理**: 基于 LangGraph 的图状态管理

## 项目结构

```
langchain/
├── lottery_agent.py    # 主程序
├── requirements.txt    # 依赖包
├── env_example.txt     # 环境变量示例
├── agent_log.txt       # 运行日志（自动生成）
└── README.md           # 说明文档
```

## 🚀 快速开始

### 1. 安装依赖

```bash
cd /Users/admin/Documents/GitHub/langchain
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# 创建 .env 文件
cat > .env << EOF
# OpenAI (GPT-4o)
OPENAI_API_KEY=your-openai-api-key-here

# Anthropic (Claude Opus 4.5)
ANTHROPIC_API_KEY=your-anthropic-api-key-here
EOF
```

### 3. 运行程序

```bash
# 交互式选择模型
python lottery_agent.py

# 或直接指定模型
python lottery_agent.py gpt      # 使用 GPT-4o
python lottery_agent.py claude   # 使用 Claude Opus 4.5
```

## 🤖 模型选择

### 方式一：交互式选择

```bash
python lottery_agent.py
```

程序会显示模型选择菜单：
```
============================================================
🤖 请选择要使用的模型:
============================================================
  1. 🟢 GPT-4o (OpenAI)
  2. 🟣 Claude Opus 4.5 (Anthropic)
============================================================

请输入选项 (1 或 2，默认为 1):
```

### 方式二：命令行参数

```bash
# GPT-4o
python lottery_agent.py gpt
python lottery_agent.py gpt4o
python lottery_agent.py openai

# Claude Opus 4.5
python lottery_agent.py claude
python lottery_agent.py opus
python lottery_agent.py anthropic
```

### 方式三：代码中调用

```python
from lottery_agent import main, ModelType

# 使用 GPT-4o
main(ModelType.GPT_4O)

# 使用 Claude Opus 4.5
main(ModelType.CLAUDE_OPUS)

# 或使用便捷函数
from lottery_agent import run_with_gpt4o, run_with_claude
run_with_gpt4o()
run_with_claude()
```

## ⚙️ 中间件机制详解

LangChain 1.0.5 使用 `RunnableConfig` 配置中间件，本项目实现了三个中间件：

### 1. LotteryMiddleware - 监控中间件

功能：
- 监控 LLM 调用次数和 Token 使用
- 追踪工具调用
- 记录执行时间
- 生成执行摘要

### 2. LoggingMiddleware - 日志中间件

功能：
- 记录所有交互到 `agent_log.txt`
- 带时间戳的日志条目
- 自动保存

### 3. ContextLimitMiddleware - 上下文限制中间件

功能：
- 限制最大迭代次数
- 防止无限循环
- 保护资源消耗

## 🔧 工具列表

| 工具名 | 功能 | 装饰器 |
|--------|------|--------|
| `get_lottery_date` | 获取昨天的日期 | `@tool` |
| `search_lottery_numbers` | 搜索指定日期的开奖号码 | `@tool` |
| `get_lottery_rules` | 获取双色球游戏规则 | `@tool` |

## 📝 代码示例

### 创建支持多模型的 Agent

```python
from lottery_agent import create_lottery_agent, create_llm, ModelType

# 创建 GPT-4o Agent
agent_gpt, config = create_lottery_agent(ModelType.GPT_4O)

# 创建 Claude Agent
agent_claude, config = create_lottery_agent(ModelType.CLAUDE_OPUS)

# 或单独创建 LLM
llm_gpt = create_llm(ModelType.GPT_4O)
llm_claude = create_llm(ModelType.CLAUDE_OPUS)
```

### 使用中间件

```python
from langchain_core.runnables import RunnableConfig
from lottery_agent import LotteryMiddleware, LoggingMiddleware

# 创建配置
config = RunnableConfig(
    callbacks=[
        LotteryMiddleware(),
        LoggingMiddleware(),
    ],
    run_name="my-agent",
)

# 运行 Agent
result = agent.invoke({"messages": [...]}, config=config)
```

## 📊 运行输出示例

```
============================================================
🎱 双色球号码查询 Agent
============================================================
📦 LangChain 1.0.5 + LangGraph
🤖 模型: 🟣 Claude Opus 4.5 (Anthropic)
⚙️  中间件: 监控 | 日志 | 上下文限制
============================================================

📝 用户查询: 请帮我查询昨天的双色球开奖号码

🚀 [监控中间件] LLM 调用 #1
🔧 [监控中间件] 工具调用: get_lottery_date
📤 [监控中间件] 输出: 2024年12月06日
...

📊 [监控中间件] 执行摘要
⏱️  执行时间: 3.25 秒
🔢 LLM 调用次数: 2
📊 总 Token 使用: 1250
🔧 工具调用次数: 2
```

## ⚠️ 注意事项

- 本程序中的开奖号码为**模拟数据**
- 如需获取真实开奖号码，请访问[中国福利彩票官网](https://www.cwl.gov.cn/)
- 彩票有风险，投注需谨慎
- 使用 Claude 模型需要 Anthropic API Key

## 🔗 参考文档

- [LangChain 1.0 官方文档](https://python.langchain.com/)
- [LangGraph 文档](https://langchain-ai.github.io/langgraph/)
- [LangChain Anthropic](https://python.langchain.com/docs/integrations/chat/anthropic/)
- [LangChain OpenAI](https://python.langchain.com/docs/integrations/chat/openai/)

## License

MIT
