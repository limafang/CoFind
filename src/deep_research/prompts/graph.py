import json

PROMPT_VERSION = "2026-09-18.graph.v7"


def render_projection_prompt(graph, user_context, compact):
    # Concepts are referenced by position, never by ID. Asking a model to copy opaque
    # identifiers was the largest error surface in this call: it had to reproduce a
    # 16-character hash for every concept and every claim, and it invented plausible-looking
    # hashes for concepts it created. Identifiers are the system's bookkeeping. Claim
    # references keep the same treatment (request-local claim_1 aliases).
    # Never pass an embedded old user_context as a second, conflicting user state.
    current = graph.projection.to_dict()
    aliases = {cid: f"claim_{index}" for index, cid in enumerate(graph.claims, 1)}
    concepts = current.get("concepts", [])
    positions = {concept["id"]: index for index, concept in enumerate(concepts)}
    supplied = [
        {"ref": index, "title": concept["title"], "parent": positions.get(concept.get("parent_id"))}
        for index, concept in enumerate(concepts)
    ]
    links = [
        {
            "concept": positions[link["concept_id"]],
            "claim_id": aliases[link["claim_id"]],
            "role": link["role"],
        }
        for link in current.get("claim_links", [])
    ]
    return f"""You are the argument projection editor. Organize the supplied corpus into a
compact concept tree for this user's question and context. A concept is a meaningful
intermediate argument, premise, tradeoff, condition, exception or open question.
Region and concept mean the same thing here. Research plan goals are not mandatory sections.
Use at most 18 concepts, at most 4 levels including root. Array order is reading order.
The supplied concepts are the current canonical organization. Continue an existing concept
by giving its ref and keep its title unless its meaning genuinely changed. Continuing a
concept does NOT require preserving its parent, reading order or claim membership. Do not
create or rename a concept merely to improve wording. Create a
new concept only when an existing one would distort a genuinely decision-relevant
distinction supported by the supplied claims. Keep unaffected concepts and links unchanged.
The user state determines HOW claims are organized, not just the wording of the context.
First identify which distinctions and dependencies matter under this state, then organize
the supplied claims around them, continuing existing concepts wherever their meaning still fits.
You may reparent concepts, change sibling reading order, regroup claims, or split/merge
concepts when that better expresses a supported distinction for this user's inquiry.
For example, comparing projects by funding feasibility may group regional funding claims
under a cross-region financing concept; comparing by research fit may group the same
material as feasibility conditions under relevant project/region concepts. These are
illustrations, not required structures. Do not invent facts or new preferences to match them.
An unchanged graph is valid when the organization already fits this state. Do not copy
the baseline solely because every claim is factually relevant, and do not manufacture
differences merely because the context changed. Link a claim to multiple concepts when
useful. Put irrelevant claims in pending; pending is not a request to fabricate a new topic.
Preserve counterevidence and uncertainty.
Adapt emphasis and conditional conclusions to the user's needs, never factual truth.
Do not browse, use tools, or edit files. No new claims or evidence. Use neutral topic titles:
conclusions belong in the report, not in this tree.
Do not extrapolate benchmarks across different comparators/workloads, turn anecdotal
thresholds into database limits, assume reverse migrations are easy, or present legal
analogies as definitive rulings. Expose limitations instead.

Question: {graph.query}
User context: {user_context or "No additional preferences supplied; show balanced tradeoffs."}
Supplied concepts (continue one by its ref): {json.dumps(supplied, ensure_ascii=False)}
Supplied claim links: {json.dumps(links, ensure_ascii=False)}
Compact corpus (claim_1 etc are request-local references; copy them exactly): {json.dumps(compact, ensure_ascii=False)}

Return only this JSON object (no corpus, no report):
{{"concepts":[
{{"ref":0,"title":"Question","parent":null}},
{{"ref":1,"title":"Argument","parent":0}},
{{"title":"A distinction the supplied concepts cannot express","parent":0}}],
"claim_links":[{{"concept":1,"claim_id":"claim_1","role":"supports|qualifies|contradicts"}}]}}

Numbering rules:
- ref is a position in the SUPPLIED concepts list. Omit ref for a concept you are creating.
- parent and claim_links[].concept are positions in the concepts array YOU return, from 0.
- Exactly one returned concept has parent null; that one is the root.
- Every claim reference must be one of the supplied claim_N. Never write an identifier.
- Omit any claim you do not link, and do not list unlinked claims anywhere: the system
  derives the pending set from the links.
"""


PROMPT_VERSION_STRUCTURE = "2026-09-14.structure.v2"

STRUCTURE_PROMPT = """## Goal
你是论证结构编辑。本次只需判断**一个**用户的论证结构。

研究问题：
{query}

【本次要判断的用户】（这是唯一的判断对象；不要考虑其他用户，不要对齐任何未展示的结构）
{state}

现有论证节点（这是当前的论证结构，作为候选集合使用；用方括号里的编号指代它们）：
{nodes}

以下是全部 {n} 条材料：

{claims}

任务：对这个用户，给出三件事。

一、每条材料服务于哪个节点。
  - 取值为上面列出的节点编号（例如 0 或 3），或 "background"。
  - "background" 的含义是：**这条材料对这个用户没有作用**。
  - **强制性规则**：只要这条材料讲的是一个这个用户明确排除的地区、方向或路径，就必须标为 "background"，
    不管这条材料本身写得多好、多详细。用户说不考虑的地方，材料再有用也是无关的。
  - 反过来，只有确实无关时才标 background；不要把"重要程度较低"当成无关。
  - 必须给出全部 {n} 条，一条不少。

二、给上面列出的每个节点一个**不超过 8 个字**的短标签，用于下文指代它
  （例如"北美院校""资助与义务""直博门槛""就业签证"）。标签要能让人一眼看出这一支讲什么。
  以节点编号为键。

三、上面列出的每个节点的角色（只能取 primary / supporting / not_needed 三者之一）。
  - primary    这个节点是这个用户做决定时的关键环节
  - supporting 次要支撑
  - not_needed 这个用户不需要这一支（即使某些材料还能勉强挂上去）

判断依据是"在这个用户的处境下，这条材料/这个节点有没有用"，不是材料的字面主题。
不要为了制造差异而改动；如果这个用户下结构与现状一致，如实给出即可。
材料键只用上面提供的 claim_1、claim_2 等短编号；节点只用方括号编号。不要输出哈希 ID。

只返回这个 JSON：
{{"mapping":{{"claim_1":"1","claim_2":"background"}},
 "labels":{{"0":"北美院校","1":"资助与义务"}},
 "roles":{{"0":"primary","1":"not_needed"}},
 "notes":"一句话说明判断依据"}}"""


QUESTIONS_PROMPT = """## Goal
一个研究系统为**同一个研究问题**保留了多个假设的用户状态。它需要判断：问哪一个问题最值得。

研究问题：
{query}

候选的问题维度（每个维度给出两端的含义）：
{axes}

被假设的用户状态（不是用户的真实回答）：
{samples}

任务：提出不超过 3 个**澄清问题**，预测每个假设状态会选择的答案标签。
- 问题要能让回答把上面这些状态区分开，从而减少"不同状态下结论不同"的不确定性。
- 每个问题的 answers 是长度恰好为 {k} 的字符串数组，按上述状态的出现顺序逐个给出标签。同一答案用同一简短中文标签。
- 不要输出状态编号，不要仅列出几种答案选项；数组中每一项对应一个状态，因此同一标签通常会重复多次。
- 只提出问题，不要模拟回答，不要更新任何东西。

只返回这个 JSON：
{{"questions":[{{"axis_id":"某个维度的 id","text":"问题","answers":["第一个状态的答案标签","第二个状态的答案标签","继续直到全部 {k} 个状态"]}}]}}"""

RESEARCH_STATE_INSTRUCTION = """

补充两个必填数组（与 mapping、roles、labels 放在同一个 JSON 中）：
"purposes": ["clarify", "conclusion"],
"next_actions": ["explain", "research"]
以上仅示意格式；两个数组必须按节点编号从 0 开始的顺序覆盖全部节点，长度等于节点数。
roles 只表示重要性；purposes 只表示用途，严禁在 purposes 中填写 primary/supporting/not_needed。
purposes 表示材料当前的作用：
- conclusion：支撑当前结论或实际候选路径；clarify：帮助用户理解取舍、表达偏好；
- both：兼有上述作用；background：保留作背景或解释排除原因。
next_actions 表示该分支下一步最需要什么：
- research：还有重要世界事实需查证；explain：已有材料足够，先解释后果；
- ask：世界后果已清楚，主要等待用户选择；hold：无需继续推进。
假设用户状态仅用于条件化推演，不是已确认用户事实。不同假设可以产生完全相同的状态。
澄清材料当前有用不等于还需要搜索；被排除的路径仍可保留简短解释。
不要因为展示了材料就假设用户已经理解，不要为了制造分歧强行更换分类。
"""


RESEARCH_STRUCTURE_PROMPT = """## Goal
## Goal
为一个假设用户判断条件化研究状态。这是假设推演，不是真实用户回答。
研究问题：{query}
假设用户：
{state}

候选内容分支（使用短编号，无需改名）：
{nodes}

已有的 {n} 条材料：
{claims}

返回两部分：
1. mapping：每条材料服务于哪个分支，值为分支编号，或 background（与该用户无关）。
   必须覆盖全部材料；被排除路径的材料若仍可解释取舍，可保留在相应分支。
2. branches：每个分支恰好一条记录，node 使用上面的编号。记录顺序任意，不能漏项。
   role 表示重要性：primary（决策关键）、supporting（次要支撑）、not_needed（不需要）。
   purpose 只判断【当前已有材料】的用途：conclusion（支撑结论或候选路径）、
     clarify（解释取舍帮助形成偏好）、both（两者兼有）、background（背景或排除解释）。
   next_action 只判断【接下来】需要什么：research（查世界事实）、explain（解释已有材料）、
     ask（等待用户选择）、hold（不再推进）。
用途和行动独立：已有材料帮助理解导师资助的不确定性时 purpose 可以是 clarify，
仍需核实招生名额时 next_action 可以是 research。research/ask 绝不能填在 purpose 中。
节点标题可能描述调查任务；请判断材料的作用，不要将标题中的动作当作用途。
没有材料的分支不代表已经得到结论。不要假定用户读过就理解，不要故意制造粒子差异。
不输出 labels、notes 或平行数组，使用已有分支标题。

只返回 JSON，以下为格式示意，实际覆盖全部材料和全部分支：
{{"mapping":{{"claim_1":"0"}},"branches":[
{{"node":0,"role":"primary","purpose":"clarify","next_action":"research"}}]}}
"""
