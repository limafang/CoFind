"""One call renders all sampled personas; sampling stays in belief/ modules."""

import json

PERSONA_PROMPT = """## Goal
把用户偏好分布及其采样结果，转换成一组简洁、自然的中文用户人设。
每个采样对应一种可能的当前用户状态，不是真实用户的新回答。

## Instructions
轴的 low/high 是坐标 -2/+2 的含义；按各轴的采样值表达方向与强度，0 附近表示无明显偏向。
均值和协方差描述分布，不要用均值覆盖各个采样的差异。rho 是可澄清程度，不是偏好强度；权重也不是偏好强度。
用户已表达的条件和例外适用于所有人设；采样只具体化仍不确定的部分，不能改写成新的绝对禁令。
每段概括背景、各维度倾向和重要条件，不编造经历。每段约 250–400 字。
每段都要保留影响选择的条件例外，不能为压缩字数省去。不要把低端和高端读反；逐个采样核对，不凭上一段续写。

## Output Format
只返回一个 JSON 字符串数组，长度与采样数相同，严格对应输入采样的顺序。不要编号、解释或其他字段。
"""


def render_persona_prompt(data):
    if "particles" in data["distribution"]:
        from .user_factors import PERSONAS

        return PERSONAS + "\nInput data:\n" + json.dumps(data, ensure_ascii=False)
    return f"""{PERSONA_PROMPT}
## Input
{json.dumps(data, ensure_ascii=False, indent=2)}
"""
