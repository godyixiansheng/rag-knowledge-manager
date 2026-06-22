"""问题路由器实现"""
from typing import Dict, Any
from app.core.factory import Factory, BaseQueryRewriter


@Factory.register_rewriter("router")
class QuestionRouter(BaseQueryRewriter):
    """问题路由器"""

    def __init__(self):
        self.routes = {
            "general": ["什么是", "介绍一下", "解释", "说明", "定义"],
            "technical": ["如何", "怎么", "方法", "步骤", "实现", "配置"],
            "comparison": ["比较", "对比", "区别", "差异", "优缺点"],
            "troubleshooting": ["问题", "错误", "报错", "解决", "修复"],
            "summary": ["总结", "概括", "要点", "核心"],
        }

    def classify(self, query: str) -> str:
        """分类问题类型"""
        for route, keywords in self.routes.items():
            for keyword in keywords:
                if keyword in query:
                    return route
        return "general"

    def rewrite(self, query: str) -> str:
        """根据问题类型路由查询"""
        route = self.classify(query)
        
        prompts = {
            "general": f"请详细解释或介绍：{query}",
            "technical": f"请提供详细的技术实现步骤：{query}",
            "comparison": f"请对比分析：{query}",
            "troubleshooting": f"请分析并提供解决方案：{query}",
            "summary": f"请总结以下内容的核心要点：{query}",
        }
        
        return prompts.get(route, query)
