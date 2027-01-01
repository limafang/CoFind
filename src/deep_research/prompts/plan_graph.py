"""Plan-graph prompts: particle views, Ask comparison, and actual M-side update."""

import json
from .output_examples import ACTUAL_GRAPH_EXAMPLE

COMPARE_PROMPT_VERSION = "plan-graph.compare.v11-feasibility"

GRAPH_PROMPT = """## Goal
根据研究计划、进度和用户人设，组织一张最适合这个用户的概念图。

## Instructions
计划说明研究了什么；进度说明目前知道什么。不要把任务完成当作事实已确定，也不要补造结果。
人设中的已表达条件优先；粒子倾向只是对未确定偏好的假设。保留用户表达过的例外。
自由安排内容的分组、层级与重点，并指出接下来最值得研究什么；不必照抄计划目录。
组织图时关注该人设下哪些证据会改变实际选择，而非只改变章节重点。保留实施条件和
不兼容方案的关系：某个偏好下应优先查可行性时，不要直接研究尚不适用的细节。
未提供的用户资源、使用环境、渠道、期限等仍未知；若它们是当前取舍的前提，
在相关概念中明确该条件未定，但不能编造具体值，也不能为制造图分歧故意改写事实。

## Output Format
只返回 JSON，不需要 claim、引用连边或评分：
```json
{
  "concepts": [
    {
      "title": "主题",
      "parent": null
    }
  ],
  "next_research": [
    "具体研究方向"
  ]
}
```
parent 是本次概念数组从 0 开始的位置，根节点为 null。允许多个根节点，表示并列主题，不必强行添加共同根节点；每个非根节点只有一个有效父节点，不允许自指或环。概念保持简洁，建议 12 个左右；后续研究最多 3 项，没有就留空。
"""

COMPARE_PROMPT = """## Goal
根据共同历史、人设和各自研究图，找出值得向用户澄清的取舍。研究状态包含已有材料的用途与未来探索。

## Decide
先检查输入图及 next_research 是否存在材料用途或探索方向的实质分歧。只有对应这些已出现的分歧，才提出候选问题；不要为了提问补造新的情境或图差异。若只有章节/措辞差别，直接返回空 issues，不展开无关取舍。
最多提出两个候选问题，每个关联一个现有偏好轴；系统按收益选择提问组合。没有合适问题返回空 issues。
known 写已明确的条件；unresolved 写用户仍需提供什么，以及回答如何影响研究。外部产品/政策事实交给研究核实。已知选择规则无需再确认，除非有证据支持的新条件超出原规则。
分别判断：
- answer：只根据共同历史和人设预测用户回答。偏好不是实际条件，重视某项能力不等于拥有某个资源、资格或实际用量。没有依据就预测“不确定”，不要替用户补事实。同一选择规则用同一答案编号。
- role、future：忠实概括已经生成的图和 next_research，不能从预测答案反推。材料用途分为 core 核心比较、condition 可行性条件、explain 解释取舍、exclude 排除依据、background 背景。章节位置不代表用途；可一起执行的探索不因分组或顺序不同而拆开。
图有分歧不等于问题能消除分歧；多个用户可以给出相同回答而仍有不同的图。保留真实差异，不为提高或降低收益修改标签。

## Ask Naturally
询问用户自己的需求、情况或取舍，不要求用户决定章节、研究顺序或技术方案。保持简短，不把未核实事实写成问题前提。
当一个已出现的取舍依赖用户实际条件时，优先问清该条件与取舍的关系，而不是要求用户
在缺少适用前提时直接选择专业方案。不要把事实条件伪装成连续偏好轴；问题仍必须
关联现有轴及已观察到的图分歧。已回答的条件不要重复问，具体答案优于反复询问泛化倾向。
若研究进度明确提供了相关发现，用一两句中性说明解释这一取舍的实际后果，再提问；
只引用输入中已确认的内容，不发明数字、产品比较或劝导用户选某一边。
允许用户说明不确定、范围、条件或其他选择，不能用强迫二选一代替澄清。
同一取舍需要多个相关条件时，可换行问最多三个小问题；不顺带增加其他主题。允许范围和部分回答。answers 表示整组问题的联合回答模式，不逐项累加收益，也不强迫填全未知项。

## Output Format
只返回 JSON。answers 和 future_options 各 2–4 项；每个 issue 的 states 覆盖所有输入 sample，每人恰好一项。编号从0开始。
```json
{
  "issues": [{
    "topic": "取舍", "axis_id": "现有轴",
    "known": "已明确条件", "unresolved": "用户信息缺口及影响",
    "answers": ["回答甲", "回答乙"],
    "future_options": ["探索甲", "探索乙"],
    "states": [{"sample": 0, "role": "core", "future": 0, "answer": 0}],
    "question": "直接发给用户的问题"
  }]
}
```
"""

ACTUAL_GRAPH_PROMPT = (
    """## Goal
根据当前用户信念、真实回答和研究计划进度，更新实际使用的研究概念图。

## Instructions
图表达已有内容如何组织及下一步查什么，不是某个假想用户的图。保留重要的不确定条件。
计划进度不等于事实已证实；不要编造证据。概念保持简洁，建议12个左右，next_research最多3项。
next_research只写研究器可用现有材料或外部检索完成的核查/比较，不写“让用户先确定某项选择”。
用户尚不能决定时，指出什么选项差异、适用条件或后果值得查清，以帮助其判断；
只有私人记录才能确定的条件保留为未知，已有证据足以支持条件性结论时不强行新增研究。
使用目标的assessment辨认已有支持和缺口，不能因状态为done就把缺口视为已解决。

## World Stability
比较本轮最终图与输入的轮初图：核心内容、材料用途或后续事实探索是否实质改变。
措辞变化、新的候选提问和无关紧要的细节不算变化。有轮初图就不能声称是首轮；没有则changed=true。
回答后更新也与同一轮初图比较，不能只与回答前的中间图比较。

## Output Format
只返回JSON：
```json
{
  "shared_graph": {
    "concepts": [
      {
        "title": "主题",
        "parent": null
      }
    ],
    "next_research": [
      "具体探索"
    ]
  },
  "world_change": {
    "changed": true,
    "reason": "具体变化或稳定的理由"
  }
}
```
parent为本次概念数组从0开始的位置，只有一个根节点，其parent为null。
"""
    + ACTUAL_GRAPH_EXAMPLE
)


FIXED_CATALOG_INSTRUCTION = """本次用于回答前后对比，保留 fixed_catalog 的顺序和所有字段原文，
只重新填写 states；不要新增、删除或改写问题和选项。"""

OPEN_CATALOG_INSTRUCTION = """只生成仍缺用户信息的问题；外部事实缺口或同一需求下的组织安排不单独构成提问理由。
历史答案见 Input.history；保持单一偏好轴，预测答案不从图的布局反推。"""


def render_particle_graph_prompt(query, plan, persona, history, *, user_factors=False):
    data = {"query": query, "plan": plan, "persona": persona, "observed_answers": list(history)}
    from .user_factors import GRAPH

    return f"""{GRAPH if user_factors else GRAPH_PROMPT}
## Input
{json.dumps(data, ensure_ascii=False, indent=2)}
"""


def render_comparison_prompt(payload, sample_count, catalog=None, *, user_factors=False):
    data = dict(payload)
    if catalog is not None:
        data["fixed_catalog"] = catalog
    if user_factors:
        from .user_factors import COMPARE

        return COMPARE + "\nInput data:\n" + json.dumps(data, ensure_ascii=False)
    mode = FIXED_CATALOG_INSTRUCTION if catalog is not None else OPEN_CATALOG_INSTRUCTION
    return f"""{COMPARE_PROMPT}
## Mode
{mode}

## Sample Coverage
共有 {sample_count} 个人；每题 states 恰好 {sample_count} 项。
sample 必须覆盖 {list(range(sample_count))}。
同一个回答可对应多个人，不能按答案数填写。

## Input
{json.dumps(data, ensure_ascii=False, separators=(",", ":"))}
"""


def render_actual_graph_prompt(payload):
    return f"""{ACTUAL_GRAPH_PROMPT}
## Input
{json.dumps(payload, ensure_ascii=False, indent=2)}
"""
