import os
import json
import re
import anthropic
from dotenv import load_dotenv

load_dotenv()


class LLMAgent:
    def __init__(self, api_key=None, api_url=None, model_name=None):
        self.api_key = api_key or os.getenv('ANTHROPIC_API_KEY')
        self.api_url = api_url or os.getenv('ANTHROPIC_BASE_URL')
        self.model_name = model_name or 'claude-sonnet-4-20250514'
        self.temperature = 0.7
        self.max_tokens = 2000
        
        if not self.api_key:
            raise ValueError("API key is required. Set ANTHROPIC_API_KEY environment variable.")
        
        self.client = anthropic.Anthropic(
            api_key=self.api_key,
            base_url=self.api_url if self.api_url else None
        )
    
    def generate_strategy(self, fused_results, explanation):
        prompt = self._build_prompt(fused_results, explanation)
        
        try:
            response = self._call_llm(prompt)
            return self._parse_response(response)
        except Exception as e:
            return {
                'raw_response': f"LLM调用失败: {str(e)}",
                'core_insights': [],
                'content_strategy': [],
                'timing_strategy': [],
                'growth_strategy': [],
                'risks': [],
                'structured': {}
            }
    
    def _build_prompt(self, fused_results, explanation):
        stat = fused_results.get('stat', {})
        model = fused_results.get('model', {})
        cluster = fused_results.get('cluster', {})
        insights = fused_results.get('insights', [])
        
        time_info = stat.get('time', {})
        category_info = stat.get('category', {})
        correlation_info = stat.get('correlation', {})
        
        performance = model.get('performance', {})
        top_features = model.get('top_features', {})
        coefficients = model.get('coefficients', {})
        
        prompt = f"""你是一个"数据驱动的内容策略决策系统"，而不是普通分析师。

你的任务不是总结，而是：基于数据做出明确决策。

=====================
【输入数据】

统计分析：
- 最佳发布时间: {time_info.get('best_hours', [])}
- 高峰时段效果: {time_info.get('peak_hour_effect', {})}
- 热门类别: {category_info.get('top_categories', [])}
- 周末vs工作日: {time_info.get('weekend_vs_weekday', {})}
- 数据洞察: {insights[:5]}
- 与播放量相关性最高的因素: {list(correlation_info.get('top_correlations', {}).keys())[:5] if correlation_info.get('top_correlations') else []}

模型结果：
- 模型R²分数: {performance.get('r2_score', 'N/A')}
- 关键特征(按重要性): {list(top_features.keys())[:8] if top_features else []}
- 特征影响系数: {self._format_coefficients(coefficients)}

聚类分析：
- 聚类数量: {cluster.get('n_clusters', 0)}
- 轮廓系数: {cluster.get('silhouette_score', 0):.3f}
- 聚类概况: {self._format_clusters(cluster.get('profiles', {}))}

可解释性：
- 特征重要性排名: {explanation.get('feature_importance', {}).get('ranking', {})}
- 可操作建议: {explanation.get('actionable_insights', [])[:3]}

=====================

【任务要求】

你必须输出一个"结构化决策"，格式如下：

1. 核心结论（最重要的3条）
2. 内容策略（具体到：时长 / 类型 / 风格）
3. 发布时间策略（明确时间段）
4. 增长策略（如何提升播放量）
5. 风险提示（如果有）

=====================

【约束】

- 每一条建议必须"引用数据依据"
- 不允许泛泛而谈（例如"提高质量"这种废话）
- 必须像在给一个真实创作者下指令
- 优先级要明确（最重要 → 次要）
- 如果某项数据不足以支撑结论，明确说明"数据不足以支撑该建议"

=====================

【输出格式（必须严格）】

请直接输出JSON，不要有任何其他文字：

{{
  "core_insights": ["结论1（含数据依据）", "结论2（含数据依据）", "结论3（含数据依据）"],
  "content_strategy": ["策略1", "策略2", "策略3"],
  "timing_strategy": ["时间建议1", "时间建议2"],
  "growth_strategy": ["增长策略1", "增长策略2"],
  "risks": ["风险提示1（如有）", "风险提示2（如有）"]
}}"""

        return prompt
    
    def _format_coefficients(self, coefficients):
        if not coefficients:
            return "无数据"
        
        formatted = []
        for k, v in list(coefficients.items())[:5]:
            direction = "正向" if v > 0 else "负向"
            formatted.append(f"{k}({direction}:{abs(v):.0f})")
        return ", ".join(formatted) if formatted else "无数据"
    
    def _format_clusters(self, profiles):
        if not profiles:
            return "无聚类数据"
        
        formatted = []
        for cid, profile in list(profiles.items())[:3]:
            size = profile.get('size', 0)
            percentage = profile.get('percentage', 0)
            mean = profile.get('mean', {})
            
            desc_parts = []
            if 'duration_minutes' in mean:
                dm = mean['duration_minutes']
                if dm < 5:
                    desc_parts.append("短视频")
                elif dm < 15:
                    desc_parts.append("中视频")
                else:
                    desc_parts.append("长视频")
            
            if 'publish_hour' in mean:
                ph = mean['publish_hour']
                desc_parts.append(f"{int(ph)}点发布")
            
            desc = ", ".join(desc_parts) if desc_parts else "普通"
            formatted.append(f"簇{cid}({size}样本,{percentage:.0f}%): {desc}")
        
        return "; ".join(formatted)
    
    def _call_llm(self, prompt):
        message = self.client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system="你是一个专业的数据分析师，擅长从YouTube数据中提取可操作的洞察。你的建议要具体、可执行、有数据支撑。必须严格按照要求的JSON格式输出，不要输出任何其他内容。",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        return message
    
    def _parse_response(self, response):
        content = ""
        if hasattr(response, 'content'):
            if isinstance(response.content, list):
                content = "".join([block.text if hasattr(block, 'text') else str(block) 
                                 for block in response.content])
            else:
                content = str(response.content)
        
        structured = self._parse_json_response(content)
        
        return {
            'raw_response': content,
            'core_insights': structured.get('core_insights', []),
            'content_strategy': structured.get('content_strategy', []),
            'timing_strategy': structured.get('timing_strategy', []),
            'growth_strategy': structured.get('growth_strategy', []),
            'risks': structured.get('risks', []),
            'structured': structured,
            'usage': {
                'input_tokens': response.usage.input_tokens if hasattr(response.usage, 'input_tokens') else 0,
                'output_tokens': response.usage.output_tokens if hasattr(response.usage, 'output_tokens') else 0
            }
        }
    
    def _parse_json_response(self, content):
        json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        matches = re.findall(json_pattern, content, re.DOTALL)
        
        for match in matches:
            try:
                parsed = json.loads(match)
                if all(key in parsed for key in ['core_insights', 'content_strategy', 'timing_strategy', 'growth_strategy', 'risks']):
                    return parsed
            except json.JSONDecodeError:
                continue
        
        json_start = content.find('{')
        json_end = content.rfind('}') + 1
        if json_start != -1 and json_end > json_start:
            try:
                return json.loads(content[json_start:json_end])
            except json.JSONDecodeError:
                pass
        
        return {
            'core_insights': [content[:500]] if content else [],
            'content_strategy': [],
            'timing_strategy': [],
            'growth_strategy': [],
            'risks': []
        }


def generate_strategy(fused_results, explanation, api_key=None, api_url=None):
    agent = LLMAgent(api_key=api_key, api_url=api_url)
    return agent.generate_strategy(fused_results, explanation)
