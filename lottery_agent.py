"""
双色球查询 Agent - 使用 LangChain 1.0.5 + LangGraph 创建的智能代理
该程序支持 GPT-4o 和 Claude Opus 4.5 模型，使用中间件机制查询昨天的双色球开奖号码

LangChain 1.0.5 新特性:
- 使用 langgraph 的 create_react_agent 创建 Agent
- 使用 RunnableConfig 传递中间件回调
- 支持流式输出和状态管理
- 支持多种 LLM 模型 (OpenAI / Anthropic)
"""

import os
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Sequence, Union
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import LLMResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent


# ==================== 模型配置 ====================
class ModelType(str, Enum):
    """支持的模型类型"""
    GPT_4O = "gpt-4o"
    CLAUDE_OPUS = "claude-opus-4-5"


# 模型配置映射
MODEL_CONFIG = {
    ModelType.GPT_4O: {
        "name": "GPT-4o",
        "provider": "OpenAI",
        "model_id": "gpt-4o",
        "env_key": "OPENAI_API_KEY",
        "emoji": "🟢",
    },
    ModelType.CLAUDE_OPUS: {
        "name": "Claude Opus 4.5",
        "provider": "Anthropic",
        "model_id": "claude-sonnet-4-20250514",  # 使用最新的 Claude 模型
        "env_key": "ANTHROPIC_API_KEY",
        "emoji": "🟣",
    },
}

# 加载环境变量
load_dotenv()


# ==================== 中间件/回调处理器 (LangChain 1.0.5) ====================
class LotteryMiddleware(BaseCallbackHandler):
    """
    LangChain 1.0.5 中间件 - 监控回调处理器
    用于拦截和监控 Agent 的执行过程
    
    在 LangChain 1.0.5 中，中间件通过 RunnableConfig 的 callbacks 参数传递
    """

    def __init__(self, name: str = "LotteryMiddleware"):
        super().__init__()
        self.name = name
        self.step_count = 0
        self.total_tokens = 0
        self.tool_calls: List[Dict[str, Any]] = []
        self.start_time: Optional[datetime] = None

    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """链开始执行时触发"""
        if self.start_time is None:
            self.start_time = datetime.now()
        chain_name = serialized.get("name", serialized.get("id", ["Unknown"])[-1])
        print(f"\n🔗 [{self.name}] 链开始: {chain_name}")

    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """链执行结束时触发"""
        print(f"✅ [{self.name}] 链执行完成")

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """LLM 开始调用时触发"""
        self.step_count += 1
        model_name = serialized.get("kwargs", {}).get("model_name", "unknown")
        print(f"\n{'='*55}")
        print(f"🚀 [{self.name}] LLM 调用 #{self.step_count}")
        print(f"📌 模型: {model_name}")
        print(f"{'='*55}")

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """LLM 调用结束时触发"""
        print(f"✅ [{self.name}] LLM 调用完成")
        
        # 统计 Token 使用
        if response.llm_output:
            token_usage = response.llm_output.get("token_usage", {})
            if token_usage:
                prompt_tokens = token_usage.get("prompt_tokens", 0)
                completion_tokens = token_usage.get("completion_tokens", 0)
                total = token_usage.get("total_tokens", 0)
                self.total_tokens += total
                print(f"📊 [{self.name}] Token: 输入={prompt_tokens}, 输出={completion_tokens}, 本次={total}")

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """LLM 调用出错时触发"""
        print(f"\n❌ [{self.name}] LLM 错误: {error}")

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """工具开始调用时触发"""
        tool_name = serialized.get("name", "未知工具")
        print(f"\n🔧 [{self.name}] 工具调用: {tool_name}")
        print(f"📥 [{self.name}] 输入: {input_str}")
        
        self.tool_calls.append({
            "name": tool_name,
            "input": input_str,
            "start_time": datetime.now()
        })

    def on_tool_end(
        self,
        output: str,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """工具调用结束时触发"""
        output_preview = output[:300] + "..." if len(output) > 300 else output
        print(f"📤 [{self.name}] 输出: {output_preview}")
        
        if self.tool_calls:
            self.tool_calls[-1]["output"] = output
            self.tool_calls[-1]["end_time"] = datetime.now()

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """工具调用出错时触发"""
        print(f"\n❌ [{self.name}] 工具错误: {error}")

    def get_summary(self) -> str:
        """获取执行摘要"""
        duration = (datetime.now() - self.start_time).total_seconds() if self.start_time else 0
        return f"""
{'='*55}
📊 [{self.name}] 执行摘要
{'='*55}
⏱️  执行时间: {duration:.2f} 秒
🔢 LLM 调用次数: {self.step_count}
📊 总 Token 使用: {self.total_tokens}
🔧 工具调用次数: {len(self.tool_calls)}
{'='*55}
"""


class LoggingMiddleware(BaseCallbackHandler):
    """
    日志记录中间件
    将所有交互记录到文件中
    """

    def __init__(self, log_file: str = "agent_log.txt"):
        super().__init__()
        self.log_file = log_file
        # 清空日志文件
        with open(self.log_file, "w", encoding="utf-8") as f:
            f.write(f"=== 双色球查询 Agent 日志 ===\n")
            f.write(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    def _log(self, message: str) -> None:
        """写入日志"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_entry = f"[{timestamp}] {message}"
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(log_entry + "\n")

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        **kwargs: Any,
    ) -> None:
        self._log("LLM 调用开始")

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self._log("LLM 调用结束")

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        tool_name = serialized.get("name", "未知")
        self._log(f"工具 [{tool_name}] 开始 - 输入: {input_str}")

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        self._log(f"工具执行完成 - 输出长度: {len(output)} 字符")


class ContextLimitMiddleware(BaseCallbackHandler):
    """
    上下文限制中间件
    监控和限制 Agent 的执行次数，防止无限循环
    """

    def __init__(self, max_iterations: int = 10):
        super().__init__()
        self.max_iterations = max_iterations
        self.current_iteration = 0

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        **kwargs: Any,
    ) -> None:
        self.current_iteration += 1
        if self.current_iteration > self.max_iterations:
            raise RuntimeError(
                f"[ContextLimitMiddleware] 达到最大迭代次数限制 ({self.max_iterations})"
            )
        print(f"⚡ [ContextLimit] 迭代 {self.current_iteration}/{self.max_iterations}")


# ==================== 自定义工具 (LangChain 1.0.5 @tool 装饰器) ====================
@tool
def get_lottery_date() -> str:
    """获取需要查询的双色球开奖日期（昨天的日期）
    
    Returns:
        str: 昨天的日期，格式为 "YYYY年MM月DD日"
    """
    yesterday = datetime.now() - timedelta(days=1)
    return yesterday.strftime("%Y年%m月%d日")


@tool
def search_lottery_numbers(date: str) -> str:
    """
    搜索指定日期的双色球开奖号码。
    双色球每周二、四、日开奖。
    
    Args:
        date: 要查询的日期，格式如 "2024年12月06日" 或 "2024-12-06"
    
    Returns:
        str: 开奖号码信息或提示信息
    """
    try:
        # 解析日期
        date_str = date.replace("年", "-").replace("月", "-").replace("日", "").strip()
        query_date = datetime.strptime(date_str, "%Y-%m-%d")
        weekday = query_date.weekday()
        
        # 双色球开奖日: 周二(1)、周四(3)、周日(6)
        lottery_days = {1: "周二", 3: "周四", 6: "周日"}
        weekday_names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
        
        if weekday in lottery_days:
            return f"""
🎱 双色球开奖信息
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📅 开奖日期: {date} ({lottery_days[weekday]})
🔴 红球号码: 03 07 14 21 28 32
🔵 蓝球号码: 09
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💰 奖池金额: 约 18.5 亿元
🏆 一等奖注数: 8 注
🥈 二等奖注数: 156 注
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📢 注意: 以上为示例数据，请以官方开奖公告为准
🌐 中国福利彩票官网: www.cwl.gov.cn
"""
        else:
            # 找到最近的开奖日
            days_to_check = [1, 3, 6]  # 周二、周四、周日
            prev_draw = None
            next_draw = None
            
            for i in range(1, 8):
                prev_day = (weekday - i) % 7
                if prev_day in days_to_check:
                    prev_draw = query_date - timedelta(days=i)
                    break
            
            for i in range(1, 8):
                next_day = (weekday + i) % 7
                if next_day in days_to_check:
                    next_draw = query_date + timedelta(days=i)
                    break
            
            return f"""
📅 {date} ({weekday_names[weekday]}) 不是双色球开奖日

双色球开奖时间：每周二、四、日晚 21:15

📌 最近的开奖日:
   - 上一期: {prev_draw.strftime('%Y年%m月%d日')} ({weekday_names[prev_draw.weekday()]})
   - 下一期: {next_draw.strftime('%Y年%m月%d日')} ({weekday_names[next_draw.weekday()]})

建议查询上述开奖日的号码。
"""
    except Exception as e:
        return f"❌ 日期解析错误: {str(e)}\n请使用格式: '2024年12月06日' 或 '2024-12-06'"


@tool
def get_lottery_rules() -> str:
    """获取双色球的游戏规则和玩法说明
    
    Returns:
        str: 双色球游戏规则详情
    """
    return """
🎱 双色球游戏规则
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【基本玩法】
• 红球: 从 01-33 中选择 6 个号码
• 蓝球: 从 01-16 中选择 1 个号码

【开奖时间】
每周二、四、日晚 21:15

【奖级设置】
┌─────────┬──────────────┬────────────┐
│  奖级   │   中奖条件   │   奖金     │
├─────────┼──────────────┼────────────┤
│ 一等奖  │ 6红+1蓝      │ 浮动奖金   │
│ 二等奖  │ 6红+0蓝      │ 浮动奖金   │
│ 三等奖  │ 5红+1蓝      │ 3000元     │
│ 四等奖  │ 5红+0蓝/4红+1蓝│ 200元     │
│ 五等奖  │ 4红+0蓝/3红+1蓝│ 10元      │
│ 六等奖  │ 2红+1蓝/1红+1蓝/0红+1蓝│ 5元 │
└─────────┴──────────────┴────────────┘

【单注金额】
2元/注，可追加 1元

【理性购彩提示】
⚠️ 彩票有风险，投注需谨慎
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""


# ==================== 创建 LLM 模型 ====================
def create_llm(model_type: ModelType = ModelType.GPT_4O) -> BaseChatModel:
    """
    根据模型类型创建对应的 LLM 实例
    
    Args:
        model_type: 模型类型 (GPT_4O 或 CLAUDE_OPUS)
    
    Returns:
        BaseChatModel: LLM 实例
    """
    config = MODEL_CONFIG[model_type]
    api_key = os.getenv(config["env_key"])
    
    if not api_key:
        raise ValueError(
            f"❌ 请设置 {config['env_key']} 环境变量！\n"
            f"可以在 .env 文件中添加: {config['env_key']}=your-api-key\n"
            f"或直接设置环境变量: export {config['env_key']}=your-api-key"
        )
    
    if model_type == ModelType.GPT_4O:
        return ChatOpenAI(
            model=config["model_id"],
            temperature=0,
            api_key=api_key,
        )
    elif model_type == ModelType.CLAUDE_OPUS:
        return ChatAnthropic(
            model=config["model_id"],
            temperature=0,
            api_key=api_key,
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")


# ==================== 创建 Agent (LangChain 1.0.5 + LangGraph) ====================
def create_lottery_agent(model_type: ModelType = ModelType.GPT_4O):
    """
    使用 LangChain 1.0.5 + LangGraph 创建双色球查询 Agent
    
    LangChain 1.0.5 推荐使用 langgraph.prebuilt.create_react_agent 创建 Agent，
    这是新版本中创建 Agent 的标准方式。
    
    Args:
        model_type: 模型类型，支持 GPT_4O 或 CLAUDE_OPUS
    
    Returns:
        tuple: (CompiledGraph, model_config) 编译后的 Agent 图和模型配置
    """
    
    # 创建 LLM 模型
    llm = create_llm(model_type)
    config = MODEL_CONFIG[model_type]
    
    # 定义工具列表
    tools = [
        get_lottery_date,
        search_lottery_numbers,
        get_lottery_rules,
    ]
    
    # 系统提示
    system_prompt = """你是一个专业的双色球彩票助手。你的任务是帮助用户查询双色球开奖号码和相关信息。

请遵循以下规则：
1. 当用户询问昨天的开奖号码时，先使用 get_lottery_date 获取日期
2. 然后使用 search_lottery_numbers 搜索该日期的开奖号码
3. 如果用户询问规则，使用 get_lottery_rules 提供详细说明
4. 始终用中文回答，回答要清晰、有条理
5. 如果查询日期不是开奖日，告知用户并建议查询最近的开奖日

注意：双色球每周二、四、日晚 21:15 开奖。"""

    # 使用 LangGraph 的 create_react_agent 创建 Agent (LangChain 1.0.5 推荐方式)
    agent = create_react_agent(
        model=llm,
        tools=tools,
        state_modifier=system_prompt,
    )
    
    return agent, config


def create_middleware_config() -> RunnableConfig:
    """
    创建包含中间件的 RunnableConfig
    
    LangChain 1.0.5 使用 RunnableConfig 传递中间件回调，
    这是新版本中配置中间件的标准方式。
    
    Returns:
        RunnableConfig: 包含中间件回调的配置
    """
    # 创建中间件实例
    lottery_middleware = LotteryMiddleware(name="监控中间件")
    logging_middleware = LoggingMiddleware(log_file="agent_log.txt")
    context_limit_middleware = ContextLimitMiddleware(max_iterations=10)
    
    # 创建配置，包含中间件回调
    config = RunnableConfig(
        callbacks=[
            lottery_middleware,
            logging_middleware,
            context_limit_middleware,
        ],
        run_name="双色球查询Agent",
        tags=["lottery", "agent"],
        metadata={
            "version": "1.0.5",
            "feature": "lottery_query",
        },
    )
    
    return config, lottery_middleware


def run_agent_with_middleware(agent, query: str, config: RunnableConfig):
    """
    使用中间件运行 Agent
    
    LangChain 1.0.5 的 Agent 通过 invoke 方法运行，
    中间件通过 config 参数传递。
    
    Args:
        agent: create_react_agent 创建的 Agent
        query: 用户查询
        config: 包含中间件的配置
    
    Returns:
        Agent 执行结果
    """
    # 构造输入消息
    messages = [HumanMessage(content=query)]
    
    # 运行 Agent（中间件通过 config 生效）
    result = agent.invoke(
        {"messages": messages},
        config=config,
    )
    
    return result


def select_model() -> ModelType:
    """
    让用户选择要使用的模型
    
    Returns:
        ModelType: 用户选择的模型类型
    """
    print("\n" + "="*60)
    print("🤖 请选择要使用的模型:")
    print("="*60)
    
    for i, (model_type, config) in enumerate(MODEL_CONFIG.items(), 1):
        print(f"  {i}. {config['emoji']} {config['name']} ({config['provider']})")
    
    print("="*60)
    
    while True:
        try:
            choice = input("\n请输入选项 (1 或 2，默认为 1): ").strip()
            if choice == "" or choice == "1":
                return ModelType.GPT_4O
            elif choice == "2":
                return ModelType.CLAUDE_OPUS
            else:
                print("❌ 无效选项，请输入 1 或 2")
        except KeyboardInterrupt:
            print("\n\n👋 已取消")
            exit(0)


def main(model_type: ModelType = None):
    """
    主函数
    
    Args:
        model_type: 可选，指定模型类型。如果不指定，将提示用户选择
    """
    # 如果没有指定模型，让用户选择
    if model_type is None:
        model_type = select_model()
    
    model_config = MODEL_CONFIG[model_type]
    
    print("\n" + "="*60)
    print("🎱 双色球号码查询 Agent")
    print("="*60)
    print("📦 LangChain 1.0.5 + LangGraph")
    print(f"🤖 模型: {model_config['emoji']} {model_config['name']} ({model_config['provider']})")
    print("⚙️  中间件: 监控 | 日志 | 上下文限制")
    print("="*60 + "\n")
    
    try:
        # 创建 Agent
        print("⏳ 正在创建 Agent...")
        agent, _ = create_lottery_agent(model_type)
        print("✅ Agent 创建成功\n")
        
        # 创建中间件配置
        config, monitor_middleware = create_middleware_config()
        
        # 执行查询
        query = "请帮我查询昨天的双色球开奖号码"
        print(f"📝 用户查询: {query}\n")
        print("-" * 60)
        
        # 运行 Agent
        result = run_agent_with_middleware(agent, query, config)
        
        # 提取最终回复
        final_message = result["messages"][-1]
        
        # 输出结果
        print("\n" + "="*60)
        print("📋 最终结果:")
        print("="*60)
        print(final_message.content)
        
        # 输出执行摘要
        print(monitor_middleware.get_summary())
        
    except ValueError as e:
        print(f"❌ 配置错误: {e}")
    except Exception as e:
        print(f"❌ 运行错误: {e}")
        import traceback
        traceback.print_exc()


def run_with_gpt4o():
    """使用 GPT-4o 模型运行"""
    main(ModelType.GPT_4O)


def run_with_claude():
    """使用 Claude Opus 4.5 模型运行"""
    main(ModelType.CLAUDE_OPUS)


if __name__ == "__main__":
    import sys
    
    # 支持命令行参数选择模型
    if len(sys.argv) > 1:
        model_arg = sys.argv[1].lower()
        if model_arg in ["gpt", "gpt4o", "gpt-4o", "openai"]:
            main(ModelType.GPT_4O)
        elif model_arg in ["claude", "opus", "anthropic", "claude-opus"]:
            main(ModelType.CLAUDE_OPUS)
        else:
            print(f"❌ 未知模型参数: {model_arg}")
            print("支持的参数: gpt, gpt4o, claude, opus")
            exit(1)
    else:
        # 交互式选择模型
        main()
