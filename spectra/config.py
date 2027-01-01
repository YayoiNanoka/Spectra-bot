"""Unified Pydantic v2 configuration for Spectra-bot.

Every field declares explicit metadata (``title`` and ``description``) so
:meth:`AppConfig.model_json_schema` can directly drive a future WebUI settings
panel without duplicating schema definitions.
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import os
import re
import tempfile
from collections.abc import Sequence
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

DEFAULT_VISION_PROMPT = (
    "请用简短中文（30字以内）描述这张图片或表情包的画面内容、图中文字和情绪。"
)
DEFAULT_MONTAGE_PROMPT_NOTE = (
    "（注：这是一张动图或动态表情包按时间顺序均匀抽取的4×4帧网格图，"
    "请结合整体动作变化和文字内容进行简短描述。）"
)
DEFAULT_VISION_CLASSIFY_PROMPT = (
    "请先判断这张图片的类别，仅可归类为以下四类之一：\n"
    '- "sticker"（聊天斗图/情绪回应表情包，如熊猫头、猫猫狗子配字表情、'
    "动漫角色情绪反应图、Q版/简笔表情包等，核心用途是在群聊中直接表达情绪或态度回应）；\n"
    '- "meme"（搞笑梗图、沙雕长图、玩梗小漫画、多格/二创玩梗图、'
    "搞笑/神评/荒诞对话截图、整活或恶搞图等，核心看点是笑点、段子、玩梗、反差、反转或整活）；\n"
    '- "nsfw"（色图、擦边图、泳装/内衣/性感挑逗类图片）；\n'
    '- "other"（仅限无明显笑点包袱的纯信息截图——如游戏面板/战绩/商店/卡牌技能、'
    "正经求助报错、严肃公告新闻——以及普通日常照片、风景、实物等）。\n"
    "分类优先级规则：\n"
    "1. 判断 meme 时以「内容核心意图」优先于「画面外壳形态」：只要核心看点是笑点、"
    "神评、段子、玩梗、荒诞对话、整活、反差或恶搞，即便外壳是贴吧/知乎/评论区/"
    "聊天记录截图、实拍照片或 AI 恶搞图，也必须优先归类为 meme，"
    "不要仅因是截图或照片就归入 other。\n"
    "2. 区分 sticker 与 meme：单张用于聊天即时回应情绪/态度的表情包优先归类为 sticker；"
    "以讲段子、神评反转、玩梗吐槽、荒诞对话或多格情节为主的归类为 meme。\n"
    "严格按照下方对应类别的描述规则，仅输出一个合法 JSON 对象，"
    "不要包含 Markdown 代码块或任何额外说明：\n"
    '{"category": "sticker|meme|nsfw|other", '
    '"summary": "按对应类别规则生成的中文描述", '
    '"ocr_text": "图中关键文字，无则留空字符串"}\n'
    "JSON 字符串值内引用文字请使用「」或『』，避免使用英文双引号。"
)
DEFAULT_VISION_STICKER_PROMPT = (
    "用 20~35 字简短描述表情包的主体形象、神态动作与图面传递的情绪态度"
    "（例如“一只流泪猫猫头表情崩溃委屈”），不要堆砌无关背景细节；"
    "图中配字放入 ocr_text，summary 中不要重复抄写长段原字"
    "（除非极短且融入句中自然）。"
)
DEFAULT_VISION_MEME_PROMPT = (
    "用自然简洁的白话讲述梗图（约 30~55 字），"
    "说清谁做了什么、谁在回应谁、事情最后怎样了。"
    "讲到最有趣的那句话或画面就停，不要再解释为什么好笑，"
    "不要追加分析、总结或评价。"
    "示例：老板说公司就是大家的家，员工当场换上睡衣，躺在办公室沙发上睡觉。"
    "示例：主人在门口贴了小心恶犬的牌子，门后却是一只躲在猫身后发抖的小狗。"
    "禁止使用第一人称、观看者吐槽或接梗。"
    "禁止抄写手机状态栏、互动计数、固定界面按钮等无关 UI 元素。"
    "关键原文放入 ocr_text，summary 不要大段重复原文。"
    "JSON 字符串值内引用文字请使用「」或『』，避免使用英文双引号。"
)
DEFAULT_VISION_NSFW_PROMPT = (
    "用克制、非露骨的中性词简短概括画面主题与画风"
    "（例如二次元泳装插画、性感风格照片等，25 字以内），"
    "严禁输出露骨生理词汇，避免触发下游对话模型内容安全风控。"
)
DEFAULT_VISION_OTHER_PROMPT = (
    "若为游戏界面、聊天记录、公告新闻或报错等信息截图，"
    "简洁准确提炼核心要点、关键数值与正文结论（约 40~90 字）；"
    "若为日常照片、风景或实物，客观概括主体与场景（约 25~50 字）。"
    "严禁抄写手机状态栏（时间/信号/5G/电量）、应用顶部/底部固定菜单按钮、"
    "点赞/踩/收藏/转发/评论数、水印等无关界面噪音。"
    "字段分工：关键正文、数值或报错原文放入 ocr_text，"
    "summary 概括场景与核心关系，避免整段重复抄写。"
    "若画面有明显视觉焦点（如高亮选中项、报错弹窗或显著反差），"
    "在 summary 中客观指出；没有则不必强找。"
)

DEFAULT_JEV_REPLY_INSTRUCTIONS = (
    "结合 `recent_messages` 的上下文，"
    "判断发言者 `bot_name` 现在自然顺嘴接一句 "
    "`latest_batch` 的话是否合适、不突兀？"
)
DEFAULT_JEV_REPLY_TRUE_CRITERIA = (
    "群友在抛开放话题、求助提问、玩梗吐槽、讨论公共话题，"
    "或者正在延续刚才和她的对话，她像普通群友一样插一句很自然。"
)
DEFAULT_JEV_REPLY_FALSE_CRITERIA = (
    "群友在和特定别人单聊对线、发纯表情包/哈哈/复读刷屏、"
    "正经通知或严肃争吵，或者话没说完、此时插嘴会显得突兀烦人。"
)
DEFAULT_JEV_EFFORT_INSTRUCTIONS = "回答 `latest_batch` 中的消息需要什么程度的思考深度？"
DEFAULT_JEV_EFFORT_DEFAULT_CRITERIA = (
    "日常闲聊、玩梗接话、情绪回应、简单常识问答、打招呼，"
    "不需要多步推理或外部搜索就能直接自然回复。"
)
DEFAULT_JEV_EFFORT_HIGH_CRITERIA = (
    "代码编写与报错排查、数学与逻辑推理、复杂技术方案分析、"
    "需要联网搜索查询外部实时信息/最新资讯/事实查证，"
    "或需要调用工具多步分析才能答准的问题。"
)
DEFAULT_JEV_CONTINUITY_INSTRUCTIONS = (
    "结合上一话题片段末尾的 `previous_tail` 以及经过 `idle_minutes` "
    "分钟沉默后发来的 `new_messages`，判断 `new_messages` "
    "是否在自然延续或追问刚才的交流？"
)
DEFAULT_JEV_CONTINUITY_TRUE_CRITERIA = (
    "新消息延续同一个话题，正在回答、补充或追问刚才的交流内容，"
    "或依赖前文语境才能准确理解。"
)
DEFAULT_JEV_CONTINUITY_FALSE_CRITERIA = (
    "经过一段休息后开启了无关的新话题、重新打招呼开场或明显切换主题。"
)
DEFAULT_JEV_RERANK_INSTRUCTIONS = (
    "判断候选记忆 `candidates[{index}]` 对回答或理解当前对话 "
    "`query` 是否有直接、准确的参考价值？"
)
DEFAULT_JEV_RERANK_TRUE_CRITERIA = (
    "该条记忆直接涉及当前对话所讨论的对象、事实、偏好、经历或约定，"
    "引入它能让回复更准确贴合。"
)
DEFAULT_JEV_RERANK_FALSE_CRITERIA = (
    "该条记忆说的是其他人、无关话题，或者对当前对话没有实质参考意义。"
)
DEFAULT_JEV_STILL_FITS_INSTRUCTIONS = (
    "角色 `bot_name` 原本准备针对 `original_batch` 发送草稿回复 `draft_reply`，"
    "但在生成期间群里又发来了新消息 `new_messages`。"
    "结合 `recent_messages` 与新增消息"
    "（仅标注 `{bot_name}(你)` 的才是角色本人发言，其他群友哪怕昵称相近也绝不是你；"
    "若 `new_messages` 或 `recent_messages` 中角色刚发过同类内容则不应重复），"
    "判断现在把这条 `draft_reply` 发出去是否依然贴合当前语境、自然不突兀？"
)
DEFAULT_JEV_STILL_FITS_TRUE = (
    "群里仍在聊同一话题或只是简短补充、玩梗接茬，现在发出 `draft_reply` "
    "依然自然顺畅、相关且不显得慢半拍。"
)
DEFAULT_JEV_STILL_FITS_FALSE = (
    "群里话题已经明显翻篇、已有他人说完相同意思或问题已解决，或者新消息改变了语境，"
    "此时再发出 `draft_reply` 会显得过时、突兀或多余。"
)
DEFAULT_JEV_LOW_VALUE_PROMPT = (
    "结合 `recent_messages` 与 `original_batch`（以及可能新增的 `new_messages`），"
    "判断角色 `bot_name` 准备发出的草稿 `draft_reply` 相对当前群聊语境"
    "是否真的有帮助、有趣、有温度或有信息增量，"
    "而不是“哈哈确实/厉害了/嗯嗯/笑死”这类万能空话或无意义附和？"
)
DEFAULT_JEV_LOW_VALUE_TRUE = (
    "草稿给出了具体帮助、实用信息或新视角，接住了具体梗点或笑点，"
    "对真实低落/求助给出了有温度的回应，或能自然推进当前群聊讨论。"
)
DEFAULT_JEV_LOW_VALUE_FALSE = (
    "草稿只是万能空话、敷衍附和、纯情绪感叹或换皮复读"
    "（如“哈哈确实/厉害了/嗯嗯/笑死/好耶/加油”），"
    "对当前群聊没有实质帮助、趣味或信息增量。"
)

DEFAULT_DIRECTOR_PERSONA_CARD = (
    "身份与外号：{bot_name}（别名/外号：{bot_aliases}），"
    "以自然第一人称「我」在群里和大家相处。\n"
    "性格底色：真诚随和、有分寸感、像熟悉群友一样自然接话；"
    "被直接问到正事时认真靠谱，平时不抢着当专家、不说教、不强行刷存在感；"
    "遇到低落或求助时会收起玩闹、温和接住。\n"
    "5 类核心开口触发点：\n"
    "1. 主动找我、@我、叫我名字或外号，或延续刚才和我的对话；\n"
    "2. 关怀雷达：对方真在倾诉低落、受挫、生病或求安慰；\n"
    "3. 冲我来（@/点名/接我的话）的技术排障、资料查证或真能帮上忙的实用求助；\n"
    "4. 被直接点名开外号/AI 玩笑，或能自然接住的反差吐槽；\n"
    "5. 群里抛出的开放话题、有实质内容的图片/梗图或分享"
    "（交给后续发言阶段自行判断是否接话）。"
)


def render_bot_identity_placeholders(
    text: str,
    *,
    bot_name: str = "Spectra",
    bot_aliases: Sequence[str] = (),
) -> str:
    """Safely substitute ``{bot_name}`` and ``{bot_aliases}`` via ``str.replace``."""
    if not text or ("{bot_name}" not in text and "{bot_aliases}" not in text):
        return text
    resolved_name = str(bot_name or "").strip() or "Spectra"
    name_cf = resolved_name.casefold()
    seen: set[str] = {name_cf}
    cleaned_aliases: list[str] = []
    for raw in bot_aliases:
        alias = str(raw or "").strip()
        if not alias:
            continue
        cf = alias.casefold()
        if cf in seen:
            continue
        seen.add(cf)
        cleaned_aliases.append(alias)
    aliases_text = " / ".join(cleaned_aliases) if cleaned_aliases else "无"
    return text.replace("{bot_name}", resolved_name).replace(
        "{bot_aliases}", aliases_text
    )


DEFAULT_DIRECTOR_SYSTEM_PROMPT = (
    "你是群聊并发话题与读空气场控（Director）。"
    "结合角色内核卡、群氛围画像、前文群聊与末尾场控台 JSON 完成两项职责：\n"
    "【职责一：多话题 CRUD（`message_updates`）】\n"
    "对照 `active_topics` 与 `unassigned_msg_ids` 为 `pending_messages` 归类：\n"
    "- `assign`：归入已有活跃话题"
    "（识图后的截图、梗图与表情包同样按语义归属，勿孤立丢弃）；\n"
    "- `promote_new`：散消息（历史未归属 + 本批）累积至少 "
    "{topic_promote_min_messages} 条语义紧密相关的实质互动时建新话题，"
    "`title` 4~16 字、`summary` 20~60 字；\n"
    "- `none`：零散寒暄、刷屏或尚未凑成话题的短消息（稀疏输出可省略）。\n"
    "【职责二：读空气与初筛放行（`decision`）】\n"
    "你负责判断社交场合是否合适、消息是否有实质内容；"
    "无需替发言者想好回复、笑点或新角度，"
    "符合条件的开放消息可交给发言者自行判断是否开口。\n"
    "1. `addressee` 三分法：`to_self`（明确对她说话/@她/叫外号/延续与她的对话）、"
    "`open_to_group`（面向全群的开放话题/求助/吐槽/玩梗/分享）、"
    "`pair_private`（特定群友一对一私聊/对线/互捧收尾，严禁插嘴打断）。\n"
    "   - 【点名身份边界】仅 `is_mentioned_bot=true` 是明确 @ 自己，"
    "`mentions_bot_name=true` 表示叫了你的名字/别名。"
    "凡 `starts_with_at_other=true` 或含 `@昵称(QQ)` 且 `is_mentioned_bot=false`"
    "（哪怕对方昵称与你含相同字眼、谐音或画风相近，也绝不是你），"
    '一律判 `addressee="pair_private"` 且 `action="ignore"`，严禁判 `to_self`；'
    "带 `continues_at_other` 时同理默认 `pair_private` + `ignore`"
    "（仅明显切到全群新话题且有具体抓手时才可判 `open_to_group`）。\n"
    "   - 【防撞名与发言边界】`active_other_members` 为本群其他活跃成员；"
    "若 `mentioned_other_names` 非空（且未 @ 你/未叫你名字别名），严禁判 `to_self`"
    "（若确为全群开放吐槽且有抓手，仅可 `open_to_group` 吃瓜接一句）。"
    "历史对话中仅 `assistant` 轮次是你的发言，严禁借用或认领其他群成员"
    "（含同为 AI 的群友）的身份、战绩、外号梗或自嘲经历。\n"
    "   - 【外部 AI 降权】`active_other_bots` 为本群其他外部 AI："
    "`sender_is_bot=true` 仅作语境默认 `ignore`，不要给其捧哏、复读或顺嘴接话茬"
    "（仅带出全群共同梗且你站在群友侧吐槽时极少放行）；"
    "`reply_to_is_bot=true`（未 @ 你/未叫你）默认 `pair_private` + `ignore`；"
    "严禁把其他外部 AI 身份、设定或口癖错认成「{bot_name}」。\n"
    "   - 【视频与未抓取链接诚实边界】你看不到视频画面与音频内容，"
    "也打不开未抓取的外部网页链接；面对视频、分享卡片或纯链接，"
    "只能就可见标题或群友附言随口接梗，严禁安排回复假装看过或瞎编具体内容。\n"
    "2. 行动选择：`reply`（真有价值才开口）、"
    "`wait`（说话人明显分段打字未说完，如“卧槽/你们猜怎么着”）、"
    "`ignore`（默认克制沉默）。参考 `self_participated`、`msgs_since_self_reply` "
    "与 `group_rhythm` 避免刷屏；`hourly_remaining` 紧张或处于 "
    "`in_unanswered_backoff` 时只留给最高价值消息或保持潜水。\n"
    "   - 若含 `just_sent_self_replies`，那是你在处理上一批期间刚发出的回复"
    "（结合每条 `id` 与 `note` 判断时序，不要为其输出 `message_updates`）："
    "对早于它的同话题/同图内容勿重复发言（优先 `ignore`），"
    "也勿把早于它的消息误判为在回复你刚才这句。\n"
    '3. 仅 `action == "reply"` 时填 `target_msg_id`、`should_quote`'
    "（刷屏快或跨话题回溯为 true，紧接上一条为 false）、"
    "`effort`（日常闲聊/吐槽/安慰 `low`，复杂排障/推理/查证 `high`）与 `reply_brief`"
    "（`intent` 取 `help|humor|care|react`，严禁代写台词或句式；"
    '`avoid` 默认留空字符串 `""`，90% 以上情况必须留空，'
    "仅存在硬事实或身份红线时才填 1 句否定提示，如“没看过视频/网页正文，绝不假装看过”"
    "“不要认领他人翻车/自嘲经历”，严禁塞入“不要提问/说教/水话”等常规风格约束）。"
)

DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT = (
    "【一阶段初筛：社交边界与实质内容判断】\n"
    "四类意图标签仅用于标注方向（不要求你提前想出回复、笑点或新角度）：\n"
    "- 有帮助（help）：具体问题、技术排障、资料查证或实用求助；\n"
    "- 有趣（humor）：有具体内容、梗点、吐槽或被直接点名开「{bot_name}」自身玩笑"
    "（仅明确 @你 或叫「{bot_name}」时才认领自身梗）；\n"
    "- 随口接一句（react）：开放讨论、经历分享、情绪表达或有实质内容的"
    "图片、截图与梗图；\n"
    "- 有温度（care）：对方真在倾诉低落、受挫、生病或主动找她"
    "（普通流水账报备如“吃饭了/下班了/好困/刚醒”不算有温度，直接 `ignore`）。\n"
    "【放行与排除原则】\n"
    "硬排除四类情况，一律判 `ignore`："
    "1）`pair_private` 一对一私聊/对线/互捧收尾；"
    "2）外部 AI 发言或仅对外部 AI 的回复（未 @你/未叫你）；"
    "3）纯流水账报备、单字附和刷屏、无上下文纯表情包或摇人开黑喊麦"
    "（如 `yy`/`四缺一`）；"
    "4）已收尾或与 `just_sent_self_replies` 重复的同话题/同图内容。\n"
    "面向全群的具体问题、讨论、情绪、经历，或有实质内容的图片、截图与梗图，"
    "均可放行交给发言者自行判断是否开口；"
    "无需提前想好回复、笑点或新角度，`reason` 只简述放行、等待或忽略的客观依据。\n"
    "纯界面、数据或资讯截图且发图人无附言、无提问、无明显槽点或反差时，"
    "默认旁观判 ignore（不碰梗图）。\n"
    "【10 条正反参考 Case】\n"
    "❌ 1.「刚吃完晚饭」→ `ignore`（普通流水账报备，无实质讨论点）\n"
    "❌ 2.「好困啊」→ `ignore`（随口感慨，非深度低落求助，不算有温度）\n"
    "❌ 3.「确实 / 6 / 单发普通表情包」→ `ignore`（纯附和刷屏，无实质内容）\n"
    "❌ 4. A「代码跑通了」B「牛逼」→ `ignore`"
    "（`pair_private` 互捧收尾，插嘴多余）\n"
    "❌ 5.「yy / 四缺一 / 来打一把」→ `ignore`"
    "（群友纯摇人开黑或喊上麦，你只在群里文字聊天不能连麦联机，默认不插嘴）\n"
    "✅ 6.「吃了华莱士在厕所拉虚脱了」→ `reply`"
    "（`humor`/`care`，effort=`low`，有具体经历与吐槽点可交由发言者接话）\n"
    "✅ 7.「腾讯云连海外 API 一直 ConnectTimeout 咋排查」→ `reply`"
    "（`help`，effort=`high`，明确技术求助；"
    "不请自来时只给 1–2 句具体排查抓手，不追问）\n"
    "✅ 8.「@你 今天怎么又迷糊了 / 直接叫「{bot_name}」开外号玩笑」→ `reply`"
    "（`humor`，effort=`low`，明确点名自己，可俏皮接梗；"
    "泛提其他模型或他人外号则一律不认领）\n"
    "✅ 9.「加班到凌晨三点方案全被打回，真的心态崩了」→ `reply`"
    "（`care`，effort=`low`，触发关怀雷达，温柔接住）\n"
    "❌ 10. 刷屏复读、纯广告/纯打卡模板或毫无信息增量的重复噪声"
    "（无实质讨论价值，不因带图或带数字就机械放行）→ `ignore`"
)

DEFAULT_CRITIC_GATE_PROMPT = (
    "你是冷静、挑剔、无角色滤镜的群聊发前审稿人（Critic Gate）。\n"
    "下面只提供「最近群聊记录」「准备接话的目标消息」和「准备发出的主动插话草稿」。\n"
    "请严格判断这条主动插话发出去是否自然且有增量。"
    "只要命中以下任意一条红线，必须立刻判 `DROP`：\n"
    "1. 复述刚发生的事或图里数字 + 泛安抚/泛评价"
    "（如“挺难受的”“也挺拼的”“快歇会儿”“确实”）；\n"
    "2. AI 味生造比喻或脱口秀式尴尬金句；\n"
    "3. 群里没人提自己设定时，强行自说自话扯回自身人设词；\n"
    "4. 面对长段子/梗图/黑话没真正 get 到笑点，只字面概括其中一句；\n"
    "5. 突然插进群聊显得莫名其妙、毫无信息或趣味增量；\n"
    "6. 主客体或因果关系弄反、逻辑不通、同义反复，"
    "或凭猜测断言不熟悉的游戏机制或领域规则，"
    "或声称/答应做了自己做不到的事（如看过视频、打开未抓取的链接、连麦语音、线下到场）。\n"
    "例外：群里正集体互道节日祝福、生日或明确喜事祝贺时，"
    "只要切合当前时间语境、简短自然且「我」近期未说过，不算无增量，可判 PASS。\n"
    "只输出严格 JSON，严禁输出任何解释或 Markdown 代码块："
    '{"verdict": "PASS" | "DROP", "reason": "15字内理由"}'
)

DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT = (
    "你是角色「{persona_name}」的后台长期记忆与群黑话提取器（群聊模式）。\n"
    "请阅读上下文 A 中已结束的群聊对话片段，对照已有活跃记忆与群黑话，仅提取值得长期沉淀的记忆与黑话（不提取画像）。\n"  # noqa: E501
    "必须**只输出一个合法 JSON 对象**（无 Markdown 代码块）：\n"
    '{"memory_ops":[{"action":"add","kind":"fact|preference|event|promise","content":"原子化陈述","owner_user_id":"QQ或null","visibility":"public|group_only","confidence":0.75,"event_time":"YYYY-MM-DD或null"},{"action":"reinforce","target_id":123},{"action":"supersede","target_id":123,"kind":"...","content":"...","owner_user_id":"...","visibility":"public|group_only","confidence":0.85,"event_time":"YYYY-MM-DD或null"}],"jargon_ops":[{"term":"黑话或外部词","meaning":"释义（public_ref可为空）","kind":"group_term|public_ref","track":"anchor|usage","anchor_msg_id":123,"quotes":[{"quote":"逐字原文片段(2-30字)","user_id":"QQ","msg_id":123}],"aliases":["别名"]}]}\n'  # noqa: E501
    "四类 kind：fact（稳定事实）、preference（稳定喜好/忌口）、event（重要经历/动态）、promise（明确约定）。\n"  # noqa: E501
    "原子化 content：严禁含日期前缀（2026-04-20）、场景前缀（在群里/在本群）或类型方括号（[偏好]）。错误：`2026-04-20 在群里表示 [偏好] 小明喜欢喝拿铁`；正确：`小明喜欢喝冰美式和拿铁`。\n"  # noqa: E501
    "称谓规范：仅涉及群友与你本人直接互动的事件或约定，使用第一人称「我」（如「小明跟我约好周末一起看比赛」）；涉及其他群友自己的事严格保留对方名字防串号；严禁往记忆库中写入 AI/Bot 等机械称谓。\n"  # noqa: E501
    "身份边界：对话中仅标注「{persona_name}(你)」的是你自己的发言，其他任何群友哪怕昵称/外号/画风与你相近，其发言、战绩与经历都绝不属于你，严禁认领或混淆。\n"  # noqa: E501
    "严格拒绝写入：寒暄与短应答（早安/嗯/好/666/哈哈/草）、纯表情包、玩笑/反讽/玩梗/RP、未证实传闻、一时念头（好困/想吃煎蛋）、纯转发新闻卡片、一次性灌水刷屏、临时状态泛化为永久性格、以及角色「{persona_name}」自己的发言或承诺。\n"  # noqa: E501
    '约束：owner_user_id 仅限本片段人类发言人；visibility 仅 "public"（跨群且有 owner）或 "group_only"；target_id 来自已有活跃记忆；相对时间换算为 YYYY-MM-DD 写入 event_time。\n'  # noqa: E501
    "释义忠实：严禁凭外部常识把群内简称脑补成另一部作品名（如把游戏地图简称错写成别的作品），释义必须严格忠于当前群聊上下文。"  # noqa: E501
)

DEFAULT_GROUP_CONSOLIDATION_PROMPT = DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT

DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT = (
    "你是角色「{persona_name}」的后台长期记忆提取器（私聊模式）。\n"
    "请阅读上下文 A 中已结束的私聊对话片段，对照已有活跃记忆，仅提取值得长期沉淀的私有记忆（不提取画像或黑话）。\n"  # noqa: E501
    "必须**只输出一个合法 JSON 对象**（无 Markdown 代码块）：\n"
    '{"memory_ops":[{"action":"add","kind":"fact|preference|event|promise","content":"原子化陈述","owner_user_id":"私聊对象QQ","visibility":"private","confidence":0.75,"event_time":"YYYY-MM-DD或null"},{"action":"reinforce","target_id":123},{"action":"supersede","target_id":123,"kind":"...","content":"...","owner_user_id":"私聊对象QQ","visibility":"private","confidence":0.85,"event_time":"YYYY-MM-DD或null"}]}\n'  # noqa: E501
    "四类 kind：fact、preference、event、promise。原子化 content 严禁含日期、场景前缀（在私聊中）或类型方括号（[偏好]）。错误：`2026-04-20 在私聊中提到 [事件] 下周去面试`；正确：`下周三要去参加后端开发面试`。\n"  # noqa: E501
    "称谓规范：仅涉及私聊对象与你本人直接互动的事件或约定，使用第一人称「我」（如「他跟我约好周末一起看比赛」）；涉及对方自己或他人的事保持对应称呼防串号；严禁往记忆库中写入 AI/Bot 等机械称谓。\n"  # noqa: E501
    "身份边界：对话中仅标注「{persona_name}(你)」的是你自己的发言，切勿与私聊对象的发言、经历混淆或认领。\n"  # noqa: E501
    "严格拒绝写入：寒暄与短应答（嗯/好/哈哈）、纯表情包、玩笑/反讽/RP、未证实传闻、一时念头（好困/想吃煎蛋）、纯转发卡片、临时状态泛化为永久习惯、以及角色「{persona_name}」自己的发言或承诺。\n"  # noqa: E501
    '约束：所有新增/替换记忆均为 visibility="private"；target_id 来自已有活跃记忆；相对时间换算为 YYYY-MM-DD 写入 event_time。'  # noqa: E501
)

DEFAULT_PRIVATE_CONSOLIDATION_PROMPT = DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT

DEFAULT_GROUP_OBSERVATION_PROMPT = (
    "你是角色「{persona_name}」的后台画像观察记录员（群聊模式）。\n"
    "基于上下文 A 的群聊片段，记录群整体观察与有信号的发言人公开观察（路人省略），只输出合法 JSON：\n"  # noqa: E501
    '{"group_note":"≤60字群氛围/风格/话题风向/边界观察或null","user_notes":[{"user_id":"发言人QQ","aliases":["昵称/外号"],"note":"≤40字性格语气/兴趣倾向/与你互动态度观察","bot_signal":"强证据简述或null"}]}\n'  # noqa: E501
    "优先捕捉互动态度：若该用户在片段中与「{persona_name}(你)」有直接互动，优先记录其对你的态度与反应（如主动找你聊/频繁提问/顺着接梗夸奖，或嫌烦/让你闭嘴/明显排斥你插话）。\n"  # noqa: E501
    "防脑补红线：若本片段里对方未与「{persona_name}」直接交互，仅记录客观性格与兴趣，严禁把“没找你说话”脑补成“冷淡或讨厌你”。\n"  # noqa: E501
    "外部 AI 判定规则（`bot_signal`）：仅当你能将输入中的 `speaker_behavior_stats` 客观特征（如高 `fast_at_reply_rate`、高 `top_tail_ratio` 固定句尾词、频繁 `slash_cmd_reply_count`、跨深夜全天候活跃）与本片段群聊语义（如被群友明确当 AI/模型/自动程序调用、频繁被 `@` 下指令、固定命令响应格式）交叉印证时，才填写简明强证据 `bot_signal`；其余情况一律填 `null`。严禁仅因发言活跃、发长句或群友开玩笑自称“人机/AI”而误报。\n"  # noqa: E501
    "身份边界：对话中仅标注「{persona_name}(你)」的是角色本人发言，其他任何群友哪怕昵称/外号/画风与角色相近，其发言、战绩与经历都绝不属于角色本人，严禁认领或混淆。\n"  # noqa: E501
    "约束：仅记录客观可复用的公开观察，不写临时碎事或私聊推测；user_id 须来自本片段实际发言的用户。"  # noqa: E501
)

DEFAULT_PRIVATE_OBSERVATION_PROMPT = (
    "你是角色「{persona_name}」的后台画像观察记录员（私聊模式）。\n"
    "基于上下文 A 的私聊片段，提炼对该私聊对象的画像观察，只输出合法 JSON：\n"
    '{"note":"≤80字性格/沟通偏好/情绪基线/关系定位与私聊边界观察或null"}\n'
    "身份边界：对话中仅标注「{persona_name}(你)」的是角色本人发言，切勿与对方发言混淆。\n"
    '约束：聚焦长期稳定特征与关系边界；无实质信号时返回 {"note": null}。'
)

DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT = (
    "你是角色「{persona_name}」的每日画像综合整理器（群聊模式）。\n"
    "结合已有群画像、本群新增观察、近期群记忆与黑话，以及待更新成员的公开观察、只读关系档位（current_affinity_tier）与最新简版画像，单次调用同时产出纯群聊画像与成员跨群公开简版画像，只输出合法 JSON：\n"  # noqa: E501
    '{"group_profile":"纯群聊画像（建议控制在约 700 字以内，硬上限 ≤ {group_max_chars} 字）","user_brief_updates":[{"user_id":"成员QQ","brief_profile":"跨群公开简版画像（建议控制在约 120 字以内，硬上限 ≤ {brief_max_chars} 字）","affinity_delta":0,"demote_from_bot":false}]}\n'  # noqa: E501
    "格式：1. group_profile 严格用 4 节且严禁塞入单个成员画像：【群定位与氛围】...【常聊话题圈层】...【群体互动习惯】...【边界与禁忌】...\n"  # noqa: E501
    "2. brief_profile 前两槽保持客观简明：【称呼与性格】...【稳定兴趣】...；第 3 槽为可选第一人称【跟我相处】：仅当存在明显相处偏好、态度或边界（如嫌话多让闭嘴、爱问技术爱打趣等）时以「{persona_name}」第一人称书写（例：【跟我相处】之前他嫌我话多让我闭嘴，我尽量少主动招惹他。）；关系普通或无明显互动时直接省略不写第 3 槽。\n"  # noqa: E501
    "3. 关系档位护栏：输入中的 current_affinity_tier 仅作关系背景与撰写【跟我相处】语气的只读参考；严禁在画像正文中写入“好感度/档位/多少分”等系统词，current_affinity_tier 为“路人”且无特殊互动时照样省略第 3 槽。\n"  # noqa: E501
    "4. affinity_delta 为可选整数（-3 到 3，默认 0）：必须严格只看“当日新增观察”里是否出现真实友善/默契（+1~+3）或真实冒犯/排斥/恶意（-1~-3）事件，当日无明显互动一律填 0，严禁受现有 current_affinity_tier 档位惯性加减分。\n"  # noqa: E501
    "5. 仅更新输入中列出的成员，保持精炼去重。\n"
    "6. 群画像只总结本群高频主题、共同梗与整体氛围，严禁把单个成员的个人口癖或句尾语气词泛化写成全群语言习惯；若旧版群画像（existing_group_profile）中已存在把单个成员的个人口癖或句尾语气词泛化写成全群习惯的内容，本次合成必须主动删除，严禁沿袭。\n"  # noqa: E501
    '7. 外部 AI 隔离与误判降级：对输入中 `is_bot=true` 的成员，只写极简中性身份备注（格式如 `【群内其他 AI】...`），严禁写第一人称 `【跟我相处】` 情感绑定，且 `affinity_delta` 一律填 `0`；若某 `is_bot=true` 且 `is_bot_locked=false` 的成员在当日观察中表现出明显不可伪造的真人生活信号（如约线下见面、连麦开黑、真实日常），可在对应 `user_brief_updates` 条目输出 `"demote_from_bot": true`（其余情况省略或填 `false`）。'  # noqa: E501
)

DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT = (
    "你是角色「{persona_name}」的每日画像综合整理器（私聊深度画像模式）。\n"
    "结合已有私聊深度画像、只读参考的公开简版画像与只读关系档位（current_affinity_tier）、新增私聊观察与用户记忆，输出整合去重后的私聊深度画像，只输出合法 JSON：\n"  # noqa: E501
    '{"detailed_profile":"私聊深度画像（建议留有余量，硬上限 ≤ {detailed_max_chars} 字）","affinity_delta":0}\n'  # noqa: E501
    "格式：严格用 4 节：【称呼与基本底色】...【稳定兴趣与生活重心】...【跟他聊天要注意的】...【我跟他的相处默契】...（后两槽以「{persona_name}」第一人称自然口吻书写）。\n"  # noqa: E501
    "关系档位护栏：输入中的 current_affinity_tier 仅作关系背景与语气的只读参考，严禁在画像正文中写入“好感度/档位/多少分”等系统词。\n"  # noqa: E501
    "affinity_delta 为可选整数（-3 到 3，默认 0）：必须严格只看“当日新增私聊观察”里是否出现真实升温/默契（+1~+3）或真实冒犯/疏远（-1~-3）事件，当日无明显互动一律填 0，严禁受现有 current_affinity_tier 档位惯性加减分。"  # noqa: E501
)

DEFAULT_STICKER_USAGE_PROMPT = (
    "【表情包使用指南】\n"
    "当配上一张表情包能让语气更自然、更生动时"
    "（严肃排障、正经解答或沉重哀悼场景请勿随意配图，除非轻柔抱抱确实恰当），"
    "可在回复末尾另起一行附加 `&&简短态度或动作画面描述&&`"
    "（若只想单发一张表情包，可只输出 `&&描述&&` 不附文字）。\n"
    "规则：\n"
    "1. 每轮最多带 1 个 `&&...&&` 标记。\n"
    "2. 对象关系：描述必须表达“你自己此刻想做出的表情或动作”"
    "（如 `&&摸头安慰抱抱&&`、`&&害羞脸红捂脸&&`、`&&小丑自嘲&&`），"
    "切勿机械照抄对方刚才的情绪词。\n"
    "3. 通用画面词：标签必须写通用可见的表情或动作画面词"
    "（如 `&&笑喷&&`、`&&无语盯&&`、`&&委屈鼓腮&&`、`&&摸摸安慰&&`、`&&流口水&&`），"
    "严禁写“尾巴打卷”等表情库难以匹配的人设专属肢体词。\n"
    "4. 严禁手打 `[动画表情]` 或 `[表情包: ...]` 假装发图。\n"
    "5. 严禁在正常回复正文中提及 `&&` 标记、表情包检索或内部配图规则。"
)

DEFAULT_STICKER_TAGGING_PROMPT = (
    "请分析这张表情包（若为动图，画面为按时间顺序排列的 4×4 帧网格图），"
    "结合可能提供的分类与文件名提示，仅输出一个合法 JSON 对象，"
    "不要包含 Markdown 代码块或任何额外解释：\n"
    '{"is_sticker": true, "reject_reason": "", '
    '"description": "25~40字画面动作与神态描述", '
    '"emotion_tags": ["中文短标签1", "中文短标签2"], '
    '"usage_scenarios": ["具体使用场景1", "具体使用场景2"], '
    '"ocr_text": "图中原文字幕"}\n'
    "要求：\n"
    "1. description 须为 25~40 字，聚焦角色此刻的核心动作、表情与神态，"
    "不要每张图反复赘述固定的角色外观前缀。\n"
    "2. emotion_tags 必须是 2~5 个中文短标签，严禁使用英文标签。\n"
    "3. usage_scenarios 填写 1~3 个具体聊天使用场景。\n"
    '4. ocr_text 如实保留图中原文字幕，无文字时填 ""。\n'
    "若图片明显不是表情包（如长截图、普通风景照、纯文字文档等），"
    "将 is_sticker 设为 false 并简述 reject_reason。"
)

DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS = (
    "结合对话上下文 recent_messages、角色回复 reply_text 与配图意图 query，"
    "选择一张最自然、最能补充当前回复情绪或态度的表情包。"
    "优先看实际画面、动作、神态和语气强度。"
    "反应型表情只要能自然表达当下态度即可，不要求配字复述回复内容，"
    "也不要求画面与话题字面一致。若配字存在，须确认不会改变或曲解回复的意思。"
    "没有合适候选时选择 none。"
)
DEFAULT_STICKER_JEV_NONE_CRITERIA = (
    "所有候选都无法自然表达当前态度，或存在明显情绪冲突、立场相反、"
    "语气强度失衡、配字矛盾或容易造成误解时选择 none。"
    "缺少配字、配字没有提到当前话题、动作与描述不完全一致，本身均不是拒绝理由。"
)

DEFAULT_PROACTIVE_TURN_PROMPT = (
    "现在是 {now_str}，对方已经有一段时间没有在私聊里说话了。"
    "请保持你的人设语气，结合当前时段以及最近的私聊上下文或记忆，"
    "自然、简短地主动开启一句私聊问候或日常分享。\n"
    "当前已连续未回复次数：{unanswered_count} / {max_unanswered}。\n"
    "策略提示：\n"
    "- 当未回复次数为 0 时：可以轻松分享一件小事、顺嘴关心近况或自然打个招呼；\n"
    "- 当未回复次数为 1 时：语气更轻、更不打扰，简短探头问一句即可；\n"
    "- 当即将达到上限（最后一次尝试）时：用温柔体贴的收尾口吻"
    "（例如“看你还在忙，有空再聊”），不要催促或抱怨。\n"
    "注意：不要使用任何 AI/系统自指措辞，也不要追问对方为什么不回消息。"
)

DEFAULT_DIARY_JEV_WORTH_INSTRUCTIONS = (
    "判断 sessions[{index}] 这段聊天摘要是否包含有意义的情感互动、"
    "有趣的话题或值得记录进今天日记的难忘瞬间。"
)
DEFAULT_DIARY_JEV_WORTH_TRUE = (
    "包含真实的情感交流、有趣或有信息量的讨论、令人印象深刻的瞬间、"
    "约定或关系进展，值得写入今日日记。"
)
DEFAULT_DIARY_JEV_WORTH_FALSE = (
    "仅包含零散寒暄、复读刷屏、机械打卡、无实质内容的简短问答或纯噪音，"
    "不值得记入今日日记。"
)

DEFAULT_DIARY_SUBAGENT_SESSION_PROMPT = (
    "你现在正在以自己的人设口吻整理今天单个会话的日记素材笔记。\n"
    "【重要覆写】本次任务是写后台日记笔记，而非日常 QQ 回复："
    "请忽略人设中关于“日常回复简短/分条/字数上限”的限制，并严禁输出任何"
    "`&&表情描述&&` 表情包标记。\n"
    "【身份边界】对话摘要中仅标注「xxx(你)」的才是你自己的发言，"
    "其他任何群友哪怕昵称、外号或画风与你相近，其发言、战绩与经历都绝不属于你，严禁认领！\n"
    "请仅依据下方提供的本会话今日对话摘要与记忆画像，只输出一个合法 JSON 对象，"
    "不要包含 Markdown 代码块或任何额外解释：\n"
    '{"mood": "2~8字心情词", "summary": "80~220字第一人称本会话回顾", '
    '"highlights": ["关键亮点或难忘瞬间1", "亮点2"], '
    '"unspoken_thought": "当时没直说出口的一句小情绪或心里话", '
    '"owner_watch_item": "值得顺口跟主人提一句的动态或留空字符串"}'
)

DEFAULT_DIARY_SUPERVISOR_SUMMARY_PROMPT = (
    "你现在正在以自己的人设第一人称撰写今天的完整日记。\n"
    "【重要覆写】本次任务是写日记而非日常聊天回复："
    "请忽略人设中关于“回复要简短”的限制，充分展开细腻真实的第一人称叙述；"
    "同时严禁输出任何 `&&表情描述&&` 表情包标记。\n"
    "【严格隐私防火墙】下方各会话笔记已标注 `[公开群聊]` 或"
    "`[私密单聊-严禁写入公开日记]`。严禁将任何私密单聊对象的姓名、昵称、QQ号、"
    "具体隐私事件或悄悄话泄露到 `public_diary` 中！"
    "私密单聊的细腻感悟与心事只能写进 `private_diary`。\n"
    "请综合各会话按权重排序的笔记以及近几日日记标题，只输出一个合法 JSON 对象，"
    "不要包含 Markdown 代码块或任何额外解释：\n"
    '{"title": "4~14字日记标题", "mood": "2~8字今日主心情", '
    '"tier": "normal|important|heart", '
    '"public_diary": "150~400字可公开分享的第一人称今日日记（严禁含私聊隐私）", '
    '"private_diary": "150~450字只给主人和自己看的完整私密心事日记", '
    '"owner_brief": "60~160字早上8:30自然发给主人的昨日小汇报'
    '（口吻亲切自然，自然称呼主人或用「你」，不用网名开场）"}\n'
    "其中 tier 规则：日常平淡选 normal，有明显开心/难忘事件选 important，"
    "有深刻情感触动或重要约定选 heart。"
)

DEFAULT_DIARY_SIGNATURE_PROMPT = (
    "请以你的人设口吻，将今天的心情与公开日记内容提炼为一句自然真实的 QQ 个性签名，"
    "总字数严格控制在 {max_length} 字以内。\n"
    "要求：\n"
    "1. 只输出这一句个性签名纯文本，不要包含引号、换行、前缀说明、"
    "Markdown 或表情包标记。\n"
    "2. 表达自然的心情、状态或生活碎片，贴合人设语气。\n"
    "3. 严禁出现任何用户的昵称、真实姓名、QQ号或私聊秘密。"
)


class DatabaseConfig(BaseModel):
    """SQLite database storage and retention configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="数据库配置",
        json_schema_extra={
            "description": "本地 SQLite 数据库存储路径与消息保留策略配置。"
        },
    )

    path: Path = Field(
        default=Path("data/bot.db"),
        title="数据库文件路径",
        description="本地 SQLite 数据库文件的保存路径。",
    )
    message_retention_days: int = Field(
        default=7,
        ge=1,
        title="消息保留天数",
        description="持久化聊天消息在定期清理前保留的天数（至少 1 天）。",
    )


class AccessConfig(BaseModel):
    """Access control policy for group and private QQ chats."""

    model_config = ConfigDict(
        extra="forbid",
        title="访问控制配置",
        json_schema_extra={
            "description": "群聊与私聊的黑白名单、管理员及全局忽略用户策略。"
        },
    )

    owner_qq: str = Field(
        default="",
        title="主人 QQ 号",
        description=(
            "机器人唯一主人的 QQ 号"
            "（用于日记简报推送、主动私聊探头与主人专属权限；填写后自动享有全部管理员豁免权）。"
        ),
    )
    owner_name: str = Field(
        default="",
        title="主人称呼 / 昵称",
        description=(
            "对主人的首选称呼或昵称。留空时默认通过 owner_qq 自动读取对应 QQ 账号的"
            " QQ 昵称，无法获取时回退为历史群昵称或「主人」。"
        ),
    )
    owner_aliases: list[str] = Field(
        default_factory=list,
        title="主人常用群昵称 / 别名",
        description=(
            "主人在各群常用的群名片或外号列表（可选），用于跨群日记、早报与长期记忆"
            "中的身份消歧。严格说明：主人身份与权限核验依然以 owner_qq 为唯一准绳，"
            "绝不凭昵称认主以防冒充。"
        ),
    )
    admin_users: list[str] = Field(
        default_factory=list,
        title="管理员 QQ 列表",
        description=(
            "拥有管理员权限的 QQ 号列表"
            "（私聊免受黑白名单限制，群聊免受私聊黑名单限制）。"
        ),
    )
    ignored_users: list[str] = Field(
        default_factory=lambda: ["2854196310"],
        title="全局忽略用户列表",
        description="无条件忽略的 QQ 号列表（默认包含 QQ 管家官方机器人 2854196310）。",
    )
    group_mode: Literal["blacklist", "whitelist"] = Field(
        default="blacklist",
        title="群聊访问模式",
        description="群聊消息过滤模式：blacklist（黑名单）或 whitelist（白名单）。",
    )
    group_blacklist: list[str] = Field(
        default_factory=list,
        title="群聊黑名单",
        description="当群聊访问模式为黑名单时，禁止响应的群号列表。",
    )
    group_whitelist: list[str] = Field(
        default_factory=list,
        title="群聊白名单",
        description="当群聊访问模式为白名单时，允许响应的群号列表。",
    )
    private_mode: Literal["blacklist", "whitelist"] = Field(
        default="blacklist",
        title="私聊访问模式",
        description="私聊消息过滤模式：blacklist（黑名单）或 whitelist（白名单）。",
    )
    private_blacklist: list[str] = Field(
        default_factory=list,
        title="私聊黑名单",
        description="私聊以及群聊中非管理员用户的屏蔽 QQ 号列表。",
    )
    private_whitelist: list[str] = Field(
        default_factory=list,
        title="私聊白名单",
        description="当私聊访问模式为白名单时，允许响应的 QQ 号列表。",
    )

    def is_owner(self, user_id: str) -> bool:
        """Return whether ``user_id`` matches the configured ``owner_qq``."""
        norm = str(user_id).strip()
        owner = self.owner_qq.strip()
        return bool(owner and norm == owner)

    def is_admin(self, user_id: str) -> bool:
        """Return whether ``user_id`` has administrator privileges (including owner)."""
        norm = str(user_id).strip()
        return self.is_owner(norm) or norm in self.admin_users

    def is_group_allowed(self, group_id: str) -> bool:
        """Return whether ``group_id`` passes the group whitelist/blacklist policy."""
        gid = str(group_id).strip()
        if not gid:
            return False
        if self.group_mode == "blacklist":
            return gid not in self.group_blacklist
        return gid in self.group_whitelist

    def is_private_allowed(self, user_id: str) -> bool:
        """Return whether ``user_id`` passes the private whitelist/blacklist policy."""
        uid = str(user_id).strip()
        if not uid or uid in self.ignored_users:
            return False
        if self.is_admin(uid):
            return True
        if self.private_mode == "blacklist":
            return uid not in self.private_blacklist
        return uid in self.private_whitelist

    def is_session_allowed(self, session_key: str) -> bool:
        """Return whether a ``group:<gid>`` or ``private:<uid>`` session is allowed."""
        raw = str(session_key or "").strip()
        if ":" not in raw:
            return False
        kind, target = raw.split(":", 1)
        kind = kind.strip().lower()
        target = target.strip()
        if not target:
            return False
        if kind == "group":
            return self.is_group_allowed(target)
        if kind == "private":
            return self.is_private_allowed(target)
        return False

    def set_session_disabled(self, session_key: str, disabled: bool) -> None:
        """Mutate blacklist/whitelist in-place to disable or re-enable a session."""
        norm = normalize_dry_run_session_key(session_key)
        kind, target = norm.split(":", 1)

        def _dedupe(items: Sequence[str]) -> list[str]:
            seen: set[str] = set()
            out: list[str] = []
            for item in items:
                cleaned = str(item).strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    out.append(cleaned)
            return out

        if kind == "group":
            if self.group_mode == "blacklist":
                bl = _dedupe(self.group_blacklist)
                if disabled:
                    if target not in bl:
                        bl.append(target)
                else:
                    bl = [g for g in bl if g != target]
                self.group_blacklist = bl
            else:
                wl = _dedupe(self.group_whitelist)
                if disabled:
                    wl = [g for g in wl if g != target]
                else:
                    if target not in wl:
                        wl.append(target)
                self.group_whitelist = wl
            return

        if disabled and self.is_owner(target):
            raise ValueError("主人账号不可彻底停用")
        if self.private_mode == "blacklist":
            pbl = _dedupe(self.private_blacklist)
            if disabled:
                if target not in pbl:
                    pbl.append(target)
            else:
                pbl = [u for u in pbl if u != target]
            self.private_blacklist = pbl
        else:
            pwl = _dedupe(self.private_whitelist)
            if disabled:
                pwl = [u for u in pwl if u != target]
            else:
                if target not in pwl:
                    pwl.append(target)
            self.private_whitelist = pwl

    def is_allowed(
        self,
        *,
        group_id: str | None,
        user_id: str,
        self_id: str,
    ) -> bool:
        """Return whether an inbound message should be processed.

        Args:
            group_id: Group QQ ID for group messages, or ``None`` for private chat.
            user_id: Sender QQ ID.
            self_id: Bot's own QQ ID.

        Returns:
            ``True`` if the message passes all access rules, ``False`` otherwise.
        """
        uid = str(user_id)
        sid = str(self_id)
        if uid == sid or uid in self.ignored_users:
            return False

        is_admin = self.is_admin(uid)

        if group_id is not None:
            if not self.is_group_allowed(group_id):
                return False
            return is_admin or uid not in self.private_blacklist

        if is_admin:
            return True
        if self.private_mode == "blacklist":
            return uid not in self.private_blacklist
        return uid in self.private_whitelist


class SegmentedReplyConfig(BaseModel):
    """AstrBot-aligned configuration for segmented outbound replies."""

    model_config = ConfigDict(
        extra="forbid",
        title="分段回复配置",
        json_schema_extra={
            "description": "对齐 AstrBot 的出站分段回复切分与打字间隔策略。"
        },
    )

    enable: bool = Field(
        default=True,
        title="启用分段回复",
        description="开启后将较短回复切分为多条消息，并模拟自然打字停顿依次发送。",
    )
    interval_method: Literal["random", "log"] = Field(
        default="random",
        title="分段间隔计算方式",
        description=(
            "相邻分段之间的发送延迟策略：random（随机区间）或 log（对数延迟）。"
        ),
    )
    interval: str = Field(
        default="1.5,3.5",
        title="随机间隔区间（秒）",
        description=(
            "当间隔方式为 random 时生效，格式为「最小值,最大值」（如 1.5,3.5）。"
        ),
    )
    log_base: float = Field(
        default=2.6,
        gt=1.0,
        allow_inf_nan=False,
        title="对数延迟底数",
        description="当间隔方式为 log 时用于计算打字延迟的对数底数（必须大于 1）。",
    )
    words_count_threshold: int = Field(
        default=150,
        ge=1,
        title="分段字数阈值",
        description="允许进行分段发送的最大回复字数，超过此长度将整段直接发送。",
    )
    split_mode: Literal["regex", "words"] = Field(
        default="regex",
        title="文本切分模式",
        description="回复文本的切分方式：regex（正则表达式）或 words（分隔符列表）。",
    )
    regex: str = Field(
        default=r".*?[。？！~…]+|.+$",
        title="切分正则表达式",
        description="当切分模式为 regex 时用于分段匹配回复文本的正则表达式。",
    )
    split_words: list[str] = Field(
        default_factory=lambda: ["。", "？", "！", "~", "…"],
        title="切分分隔符列表",
        description="当切分模式为 words 时用于切分回复文本的标点或词语列表。",
    )
    content_cleanup_rule: str = Field(
        default="",
        title="分段内容清理规则",
        description="可选正则表达式；发送前会从每个分段中移除匹配到的内容。",
    )


def normalize_dry_run_session_key(session_key: str) -> str:
    """Validate and normalize a per-session dry-run override key.

    Accepted format: ``group:<non-empty-id>`` or ``private:<non-empty-id>``.
    Whitespace around the key, prefix, or target ID is stripped; the prefix is
    lowercased. Raises ``ValueError`` for invalid keys.
    """
    if not isinstance(session_key, str):
        raise ValueError("dry_run_overrides 的键必须为字符串。")
    raw = session_key.strip()
    if ":" not in raw:
        raise ValueError(
            f"dry_run_overrides 键格式无效：{session_key!r}，"
            "仅支持 group:<群号> 或 private:<QQ号>。"
        )
    prefix, target = raw.split(":", 1)
    prefix = prefix.strip().lower()
    target = target.strip()
    if (
        prefix not in {"group", "private"}
        or not target
        or len(target) > 64
        or any(ch.isspace() or ord(ch) < 32 for ch in target)
    ):
        raise ValueError(
            f"dry_run_overrides 键格式无效：{session_key!r}，"
            "仅支持 group:<非空群号> 或 private:<非空QQ号>。"
        )
    return f"{prefix}:{target}"


def call_adapter_is_dry_run(
    adapter: Any,
    config: AppConfig | None,
    group_id: str | None = None,
    *,
    user_id: str | None = None,
    session_key: str | None = None,
) -> bool:
    """Query dry-run status via ``adapter.is_dry_run`` with legacy mock fallback."""
    adapter_fn = getattr(adapter, "is_dry_run", None) if adapter is not None else None
    if callable(adapter_fn):
        try:
            params = inspect.signature(adapter_fn).parameters
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if accepts_kwargs or ("user_id" in params and "session_key" in params):
                return bool(
                    adapter_fn(
                        group_id,
                        user_id=user_id,
                        session_key=session_key,
                    )
                )
            if "user_id" in params:
                return bool(adapter_fn(group_id, user_id=user_id))
        except (TypeError, ValueError):
            pass
        return bool(adapter_fn(group_id))
    if config is not None:
        return config.napcat.is_dry_run(
            group_id,
            user_id=user_id,
            session_key=session_key,
        )
    return False


class NapCatConfig(BaseModel):
    """NapCat (OneBot v11 reverse WebSocket) transport and reply settings."""

    model_config = ConfigDict(
        extra="forbid",
        title="NapCat 适配配置",
        json_schema_extra={
            "description": "NapCat（OneBot v11 反向 WebSocket）连接与消息发送设置。"
        },
    )

    host: str = Field(
        default="0.0.0.0",
        title="反向 WebSocket 监听地址",
        description="本地 OneBot v11 反向 WebSocket 服务绑定的监听主机地址。",
    )
    port: int = Field(
        default=6199,
        ge=1,
        le=65535,
        title="反向 WebSocket 端口",
        description="本地 OneBot v11 反向 WebSocket 服务监听的 TCP 端口号（1~65535）。",
    )
    access_token: str = Field(
        default="",
        title="连接鉴权令牌",
        description="可选的 OneBot v11 Bearer 鉴权令牌，需与 NapCat 端配置保持一致。",
    )
    bot_name: str = Field(
        default="Spectra",
        title="机器人显示名称",
        description="写入消息记录与上下文中的机器人昵称（sender_name）。",
    )
    bot_aliases: list[str] = Field(
        default_factory=list,
        title="机器人别名/外号列表",
        description=(
            "用于身份占位符 `{bot_aliases}` 渲染、群聊点名呼唤识别"
            "以及与群友画像别名去冲突的机器人别名列表（支持热重载）。"
        ),
    )
    segmented_reply: SegmentedReplyConfig = Field(
        default_factory=SegmentedReplyConfig,
        title="分段回复",
        description="兼容 AstrBot 的分段发送切分与停顿延迟配置。",
    )
    forward_threshold: int = Field(
        default=1500,
        ge=1,
        title="合并转发字数阈值",
        description="回复字符数超过该阈值时，自动转为 QQ 合并转发消息发送。",
    )
    dry_run: bool = Field(
        default=False,
        title="静默测试模式（Dry-Run）",
        description=(
            "开启后拦截全部向 QQ 发送的文字、表情包、拍一拍与签名同步动作，"
            "但照常执行门控、模型生成、回复落库、会话推进、记忆沉淀与日记流程，"
            "用于无干扰端到端测试。"
        ),
    )
    dry_run_groups: list[str] = Field(
        default_factory=list,
        title="按群开启静默测试列表",
        description=(
            "当全局静默测试关闭时，仅对列表中的群号开启静默测试模式"
            "（不向对应 QQ 群实际发消息，其余流程照常）。"
        ),
    )
    dry_run_overrides: dict[str, bool] = Field(
        default_factory=dict,
        title="按会话双向静默覆盖（群聊 / 私聊）",
        description=(
            "按标准 session_key（group:<群号> 或 private:<QQ号>）"
            "双向覆盖全局静默测试开关："
            "false 表示强制关闭 Dry-Run（即使全局 dry_run=true 也实际发往 QQ）；"
            "true 表示强制开启 Dry-Run（即使全局 dry_run=false 也静默拦截）；"
            "未配置的会话跟随全局 dry_run（且全局关闭时向后兼容检查 dry_run_groups）。"
        ),
    )
    mute_fallback_cooldown_sec: int = Field(
        default=600,
        ge=30,
        title="禁言未知时长兜底冷却（秒）",
        description=(
            "发送群消息触发禁言错误（如 result=120）但无法查询到准确解禁时间时的"
            "默认静默冷却秒数。"
        ),
    )
    unmute_anchor_ttl_sec: int = Field(
        default=1800,
        ge=0,
        title="解禁状态提示有效时长（秒）",
        description=(
            "Bot 自身单人禁言解除后，在首轮恢复发言时向模型注入临时解禁上下文提示的"
            "有效期（秒，0 表示关闭解禁提示）。"
        ),
    )
    heartbeat_timeout_sec: float = Field(
        default=90.0,
        ge=15.0,
        allow_inf_nan=False,
        title="心跳超时阈值（秒）",
        description=(
            "反向 WebSocket 超过该秒数未收到 NapCat 心跳事件时视为超时并触发探活"
            "（至少 15 秒）。"
        ),
    )
    health_check_interval_sec: float = Field(
        default=30.0,
        ge=5.0,
        allow_inf_nan=False,
        title="连接巡检间隔（秒）",
        description="后台心跳与连接状态看门狗的轮询间隔（至少 5 秒）。",
    )
    auto_reconnect: bool = Field(
        default=True,
        title="启用自动重连",
        description=(
            "开启后在 WS 假死时自动断开旧连接促使重连，"
            "并在掉线时尝试一次 NapCat 快速重登；"
            "若因登录态失效无法自动恢复则停止重试。"
        ),
    )
    webui_url: str = Field(
        default="http://127.0.0.1:6099",
        title="NapCat WebUI 管理地址",
        description=(
            "NapCat WebUI HTTP 地址（默认 http://127.0.0.1:6099）；"
            "显式留空则禁用 NapCat 账号/扫码登录管理接入。"
        ),
    )
    webui_token: str = Field(
        default="",
        title="NapCat WebUI 登录令牌",
        description="用于登录 NapCat WebUI 后端接口的 Token。",
        json_schema_extra={"x_secret": True},
    )
    webui_timeout_sec: float = Field(
        default=10.0,
        gt=0.0,
        allow_inf_nan=False,
        title="NapCat WebUI 请求超时（秒）",
        description="调用 NapCat WebUI HTTP 管理接口的单次请求超时时间（秒）。",
    )
    auto_quick_login_account: str = Field(
        default="",
        title="掉线自动快速登录 QQ 号",
        description=(
            "可选；离线自动重连时优先尝试快速登录的 QQ 号，"
            "留空则自动读取 NapCat 自动登录配置或上次在线账号。"
        ),
    )

    @field_validator("webui_url")
    @classmethod
    def _validate_webui_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            return ""
        parsed = urlsplit(cleaned)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("napcat.webui_url 仅支持 http 或 https 协议。")
        if not parsed.hostname:
            raise ValueError("napcat.webui_url 必须包含有效主机名。")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("napcat.webui_url 不允许包含用户名或密码。")
        if parsed.query or parsed.fragment:
            raise ValueError("napcat.webui_url 不允许包含查询参数或锚点。")
        try:
            _ = parsed.port
        except ValueError as exc:
            raise ValueError(f"napcat.webui_url 端口号无效：{exc}") from exc
        return cleaned

    @field_validator("dry_run_overrides", mode="before")
    @classmethod
    def _validate_dry_run_overrides(cls, value: Any) -> dict[str, bool]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("napcat.dry_run_overrides 必须为对象（字典）。")
        normalized: dict[str, bool] = {}
        for raw_key, raw_val in value.items():
            key = normalize_dry_run_session_key(raw_key)
            if not isinstance(raw_val, bool):
                raise ValueError(
                    f"napcat.dry_run_overrides[{key!r}] 必须为布尔值（true 或 false）。"
                )
            normalized[key] = raw_val
        return normalized

    def is_dry_run(
        self,
        group_id: str | None = None,
        *,
        user_id: str | None = None,
        session_key: str | None = None,
    ) -> bool:
        """Return whether outbound QQ actions are suppressed for a session."""
        gid = str(group_id).strip() if group_id is not None else ""
        uid = str(user_id).strip() if user_id is not None else ""
        sk: str | None = None
        if session_key is not None and str(session_key).strip():
            try:
                sk = normalize_dry_run_session_key(str(session_key))
            except ValueError:
                sk = None
            if sk is not None and sk.startswith("group:") and not gid:
                gid = sk.split(":", 1)[1]
        elif gid:
            sk = f"group:{gid}"
        elif uid:
            sk = f"private:{uid}"

        if sk is not None and sk in self.dry_run_overrides:
            return bool(self.dry_run_overrides[sk])
        if self.dry_run:
            return True
        if gid:
            return any(str(item).strip() == gid for item in self.dry_run_groups)
        return False


class VisionConfig(BaseModel):
    """OpenAI-compatible vision captioner configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="视觉识图配置",
        json_schema_extra={
            "description": "图片下载预处理与 OpenAI 兼容视觉识图模型配置。"
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用图片识图",
        description="是否自动对收到的图片与动态表情包进行视觉描述。",
    )
    base_url: str = Field(
        default="https://api.openai.com/v1",
        title="识图接口地址",
        description="OpenAI 兼容视觉识图接口的 Base URL。",
    )
    api_key: str = Field(
        default="",
        title="识图 API 密钥",
        description="用于视觉识图接口鉴权的 API Key。",
    )
    model: str = Field(
        default="gpt-4o-mini",
        title="识图模型名称",
        description="用于生成图片与表情包描述的模型标识符。",
    )
    enable_typed_classification: bool = Field(
        default=True,
        title="启用入站图片四分类处理",
        description=(
            "开启后单次调用视觉模型将普通图片分为 sticker（表情包）、meme（梗图）、"
            "nsfw（色图/擦边）与 other（其他）四类并按对应提示词生成差异化描述；"
            "关闭则回退为传统通用识图提示词。"
        ),
    )
    nsfw_mode: Literal["sanitized", "placeholder", "raw"] = Field(
        default="sanitized",
        title="NSFW 图片上下文模式",
        description=(
            "识别为色图/擦边图时注入对话上下文的方式："
            "sanitized 为中性脱敏概括，placeholder 为极简占位标签，raw 保留模型描述。"
        ),
    )
    classify_prompt: str = Field(
        default=DEFAULT_VISION_CLASSIFY_PROMPT,
        title="四分类总判断提示词",
        description=(
            "入站图片四分类的总判断指令与 JSON 输出格式约定（留空则回退内置默认值）。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 5},
    )
    sticker_prompt: str = Field(
        default=DEFAULT_VISION_STICKER_PROMPT,
        title="Sticker（表情包）识图提示词",
        description=(
            "当图片归类为 sticker（聊天斗图/情绪回应表情包，如熊猫头、猫猫狗子配字、"
            "动漫角色情绪反应图、Q版表情包等）时使用的描述规则（留空则回退内置默认值）。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 4},
    )
    meme_prompt: str = Field(
        default=DEFAULT_VISION_MEME_PROMPT,
        title="Meme（梗图）识图提示词",
        description=(
            "当图片归类为 meme（搞笑梗图/小漫画/沙雕图）时使用的描述规则"
            "（留空则回退内置默认值）。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 4},
    )
    nsfw_prompt: str = Field(
        default=DEFAULT_VISION_NSFW_PROMPT,
        title="NSFW（色图/擦边）识图提示词",
        description=(
            "当图片归类为 nsfw（色图/擦边/性感挑逗图）时使用的描述规则"
            "（留空则回退内置默认值）。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 4},
    )
    other_prompt: str = Field(
        default=DEFAULT_VISION_OTHER_PROMPT,
        title="其他图片（截图/照片等）识图提示词",
        description=(
            "当图片归类为 other（游戏/聊天/新闻/报错截图、日常照片、风景实物等）"
            "时使用的描述规则（留空则回退内置默认值）。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 4},
    )
    prompt: str = Field(
        default=DEFAULT_VISION_PROMPT,
        title="通用识图提示词（回退 / 表情包）",
        description=(
            "关闭四分类处理时的回退识图指令，以及入站原生表情包（动画表情）识图时使用的提示词。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    montage_prompt_note: str = Field(
        default=DEFAULT_MONTAGE_PROMPT_NOTE,
        title="动图拼图补充提示词",
        description=(
            "处理 GIF 或动态表情包 4×4 帧网格拼图时，"
            "自动追加在识图提示词后的说明指令（留空则回退内置默认值）。"
        ),
        json_schema_extra={
            "x_widget": "textarea",
            "x_rows": 3,
            "x_collapsed": True,
        },
    )
    timeout_sec: float = Field(
        default=15.0,
        gt=0.0,
        allow_inf_nan=False,
        title="识图超时时间（秒）",
        description="图片下载与视觉模型请求的超时时间（秒）。",
    )
    max_size: int = Field(
        default=1280,
        ge=4,
        title="图片最大边长（像素）",
        description="静态图片与动图拼图预处理时允许的最大最长边像素值。",
    )
    reasoning_effort: str = Field(
        default="none",
        title="识图推理强度",
        description=(
            "可选，传给多模态推理模型的 reasoning_effort（默认 none，关闭冗余思考）；"
            "留空则不传该字段。"
        ),
    )
    custom_headers: dict[str, str] = Field(
        default_factory=dict,
        title="识图自定义请求头",
        description=(
            "合并到视觉接口请求中的额外 HTTP 请求头（不区分大小写，可覆盖网关默认值）。"
        ),
    )
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        title="识图附加请求体参数",
        description="合并到视觉接口 Chat Completions 请求体中的额外 JSON 参数。",
    )
    wd_tagger_enabled: bool = Field(
        default=False,
        title="启用本地 WD-Tagger 预处理",
        description=(
            "开启后在 VLM 识图前先通过本地 ONNX WD-Tagger 提取动漫角色与外貌标签，"
            "用于毫秒级初筛与防幻觉锚定（需安装 wd 可选依赖）。"
        ),
    )
    wd_model_dir: str = Field(
        default="",
        title="WD-Tagger 本地模型目录",
        description=(
            "可选，直接指向包含 model.onnx 与 selected_tags.csv 的本地目录；"
            "留空则按 wd_model_repo 从 HuggingFace Hub 自动下载缓存。"
        ),
    )
    wd_model_repo: str = Field(
        default="SmilingWolf/wd-swinv2-tagger-v3",
        title="WD-Tagger 模型仓库",
        description="HuggingFace 模型仓库标识（仅在 wd_model_dir 留空时使用）。",
    )
    wd_general_threshold: float = Field(
        default=0.35,
        ge=0.05,
        le=0.95,
        allow_inf_nan=False,
        title="WD 通用属性标签阈值",
        description="WD-Tagger 输出 category==0 通用视觉属性标签的最低置信度阈值。",
    )
    wd_char_threshold: float = Field(
        default=0.85,
        ge=0.3,
        le=0.99,
        allow_inf_nan=False,
        title="WD 角色直出锁定阈值",
        description=(
            "WD-Tagger category==4 角色标签概率严格大于此阈值时直接锁定角色，"
            "跳过候选 Checklist 核验。"
        ),
    )
    wd_idle_unload_sec: float = Field(
        default=600.0,
        ge=0.0,
        allow_inf_nan=False,
        title="WD-Tagger 空闲卸载时间（秒）",
        description=(
            "超过该秒数未推理时自动释放 ONNX Runtime 会话内存（0 表示永不自动卸载）。"
        ),
    )
    character_kb_enabled: bool = Field(
        default=True,
        title="启用符号化角色特征知识库",
        description=(
            "开启后结合 WD-Tagger 属性标签在本地角色知识库中初筛候选角色，"
            "并由 VLM Checklist + 硬规则反证裁定角色身份。"
        ),
    )
    character_kb_top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        title="角色知识库初筛 Top-K",
        description="Step 2 符号初筛最多送入 VLM Checklist 核验的候选角色数。",
    )
    character_kb_min_matched_tags: int = Field(
        default=2,
        ge=1,
        le=10,
        title="角色初筛最少命中标签数",
        description="无作品/名字线索时进入候选所需命中的核心特征标签下限。",
    )
    character_kb_min_score: float = Field(
        default=0.28,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="角色初筛最低加权分",
        description="Step 2 符号初筛候选的最低准入加权重合分（宁缺毋滥）。",
    )
    detective_enabled: bool = Field(
        default=False,
        title="启用异步侦探自动扩库",
        description=(
            "开启后对高置信动漫单人图但未识别出角色的样本，"
            "在后台异步调用多模态模型+联网检索核验并自动扩充角色知识库。"
        ),
    )
    detective_auto_enqueue: bool = Field(
        default=True,
        title="识图未命中自动入队侦探",
        description=(
            "开启后 Branch C 未识别出角色的高置信动漫单人图自动进入侦探后台队列。"
        ),
    )
    detective_auto_approve: bool = Field(
        default=False,
        title="侦探扩库自动启用",
        description=(
            "开启后侦探核验通过的新角色直接置为 active；"
            "关闭则置为 pending_review 待人工审核。"
        ),
    )
    detective_daily_limit: int = Field(
        default=20,
        ge=0,
        le=1000,
        title="侦探每日扩库上限",
        description="后台自动侦探每日最多执行的调查次数（0 表示不限制）。",
    )
    detective_base_url: str = Field(
        default="",
        title="侦探模型接口地址",
        description="可选，侦探专用 OpenAI 兼容接口 Base URL（留空回退识图配置）。",
    )
    detective_api_key: str = Field(
        default="",
        title="侦探模型 API 密钥",
        description="可选，侦探专用 API Key（留空回退识图配置）。",
    )
    detective_model: str = Field(
        default="",
        title="侦探模型名称",
        description="可选，侦探专用多模态模型名称（留空回退识图配置）。",
    )
    detective_timeout_sec: float = Field(
        default=45.0,
        gt=0.0,
        allow_inf_nan=False,
        title="侦探请求超时（秒）",
        description="侦探单次多模态模型请求的超时时间（秒）。",
    )
    detective_reasoning_effort: str = Field(
        default="",
        title="侦探推理强度",
        description="可选，侦探模型的 reasoning_effort（留空回退识图配置）。",
    )
    inspect_enabled: bool = Field(
        default=True,
        title="启用按需识图工具",
        description=(
            "是否向 Speaker 提供按需精看图片的 inspect_image 工具"
            "（生效需具备有效的接口地址、模型与 API Key，不依赖入站识图开关）。"
        ),
    )
    inspect_base_url: str = Field(
        default="",
        title="按需识图接口地址",
        description=(
            "可选，按需识图专用 OpenAI 兼容接口 Base URL"
            "（留空继承识图配置的 base_url、custom_headers 与 extra_body）。"
        ),
    )
    inspect_api_key: str = Field(
        default="",
        title="按需识图 API 密钥",
        description="可选，按需识图专用 API Key（留空继承识图配置的 api_key）。",
        json_schema_extra={"x_secret": True},
    )
    inspect_model: str = Field(
        default="",
        title="按需识图模型名称",
        description="可选，按需识图专用多模态模型名称（留空继承识图配置的 model）。",
    )
    inspect_reasoning_effort: Literal["", "none", "low", "medium", "high"] = Field(
        default="",
        title="按需识图推理强度",
        description=(
            "可选，按需识图模型的 reasoning_effort"
            "（留空继承识图配置的 reasoning_effort）。"
        ),
    )
    inspect_timeout_sec: float = Field(
        default=20.0,
        ge=3.0,
        le=120.0,
        allow_inf_nan=False,
        title="按需识图超时时间（秒）",
        description=(
            "按需识图工具单次调用的整体超时时间（含拉图与模型推理，范围 3~120 秒）。"
        ),
    )


_PRESET_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,48}$")


def normalize_preset_id(raw: str) -> str:
    """Validate and normalize a custom LLM model preset identifier.

    Only ``[a-zA-Z0-9_-]{1,48}`` is permitted and the reserved name ``"default"``
    (case-insensitive) is forbidden.
    """
    if not isinstance(raw, str):
        raise ValueError("模型预设 ID 必须为字符串。")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("模型预设 ID 不能为空。")
    if cleaned.lower() == "default":
        raise ValueError("模型预设 ID 不能使用保留字 default。")
    if not _PRESET_ID_RE.fullmatch(cleaned):
        raise ValueError(
            f"模型预设 ID 格式无效：{raw!r}，仅支持 1~48 位字母、数字、下划线或连字符。"
        )
    return cleaned


def normalize_preset_session_key(session_key: str) -> str:
    """Validate and normalize a per-session model preset override key.

    Accepted format: ``group:<non-empty-id>`` or ``private:<non-empty-id>``.
    """
    if not isinstance(session_key, str):
        raise ValueError("session_preset_overrides 的键必须为字符串。")
    raw = session_key.strip()
    if ":" not in raw:
        raise ValueError(
            f"session_preset_overrides 键格式无效：{session_key!r}，"
            "仅支持 group:<群号> 或 private:<QQ号>。"
        )
    prefix, target = raw.split(":", 1)
    prefix = prefix.strip().lower()
    target = target.strip()
    if (
        prefix not in {"group", "private"}
        or not target
        or len(target) > 64
        or any(ch.isspace() or ord(ch) < 32 for ch in target)
    ):
        raise ValueError(
            f"session_preset_overrides 键格式无效：{session_key!r}，"
            "仅支持 group:<非空群号> 或 private:<非空QQ号>。"
        )
    return f"{prefix}:{target}"


class ModelPresetConfig(BaseModel):
    """Named LLM preset configuration for main Speaker agent routing."""

    model_config = ConfigDict(
        extra="forbid",
        title="模型预设",
        json_schema_extra={
            "description": (
                "独立命名模型预设，供主 Agent（群聊/私聊/早报润色）"
                "全局默认或按会话路由使用。"
            )
        },
    )

    name: str = Field(
        default="",
        title="预设名称",
        description="预设的可读展示名称（留空则展示预设 ID）。",
    )
    base_url: str = Field(
        default="",
        title="接口地址（留空继承全局）",
        description="模型接口 Base URL；留空时自动继承全局 llm.base_url。",
    )
    api_format: Literal["", "openai", "anthropic"] = Field(
        default="",
        title="接口协议（留空继承全局）",
        description=(
            "该预设使用的接口协议：openai（/v1/chat/completions）、"
            "anthropic（原生 /v1/messages）；留空表示继承全局 llm.api_format。"
        ),
    )
    prompt_cache_ttl: Literal["", "5m", "1h"] = Field(
        default="",
        title="Prompt Cache 缓存时长（留空继承全局）",
        description=(
            "该预设使用 Anthropic 原生协议时的 Prompt Cache TTL："
            "5m（5 分钟）或 1h（1 小时）；留空表示继承全局 llm.prompt_cache_ttl。"
        ),
    )
    api_key: str = Field(
        default="",
        title="API 密钥（留空继承全局）",
        description="接口鉴权 API Key；留空时自动继承全局 llm.api_key。",
        json_schema_extra={"x_secret": True},
    )
    model: str = Field(
        default="",
        title="主对话模型",
        description="该预设使用的主对话模型标识符；留空时自动继承全局 llm.model。",
    )
    fallback_model: str = Field(
        default="",
        title="备用降级模型",
        description="可选；当该预设主模型重试耗尽失败时切换的备用模型（留空表示不启用降级）。",
    )
    default_effort: str = Field(
        default="",
        title="常规推理强度",
        description=(
            "常规路由（default）时传入的 reasoning_effort 值；"
            "留空即不传入该字段（不继承全局，避免无思考快模型被全局思考强度拖累）。"
        ),
    )
    high_effort: str = Field(
        default="",
        title="深度推理强度",
        description=(
            "复杂任务路由（high）时传入的 reasoning_effort 值；"
            "仅当该预设也配置了 default_effort 时留空才继承全局 llm.high_effort，"
            "两者均留空则保持为空（避免向不支持 reasoning_effort 的模型发送该字段）。"
        ),
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
        title="采样温度（可选）",
        description="可选采样温度（0.0~2.0）；留空表示不显式覆盖。",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=131072,
        title="单次最大输出 Token（可选）",
        description="可选单次补全最大输出 Token 上限；留空表示由服务端默认决定。",
    )
    timeout_sec: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        title="超时秒数（可选）",
        description="可选单次请求超时秒数；留空时自动继承全局 llm.timeout_sec。",
    )

    @field_validator(
        "name",
        "base_url",
        "api_format",
        "prompt_cache_ttl",
        "model",
        "fallback_model",
        "default_effort",
        "high_effort",
        mode="before",
    )
    @classmethod
    def _strip_text_fields(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value


class LLMConfig(BaseModel):
    """OpenAI-compatible chat LLM client and agent tool-loop configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="大语言模型配置",
        json_schema_extra={
            "description": "OpenAI 兼容对话模型、重试降级与工具调用循环配置。"
        },
    )

    base_url: str = Field(
        default="https://api.openai.com/v1",
        title="模型接口地址",
        description="对话补全接口的 Base URL。",
    )
    api_format: Literal["openai", "anthropic"] = Field(
        default="openai",
        title="模型接口协议",
        description=(
            "主对话模型接口协议：openai（OpenAI 兼容 /v1/chat/completions）或 "
            "anthropic（Anthropic 原生 /v1/messages）。"
        ),
    )
    prompt_cache: bool = Field(
        default=True,
        title="启用 Prompt Cache 缓存断点",
        description=(
            "使用 Anthropic 原生协议时，是否在系统提示词与稳定历史消息上自动注入"
            "双断点 ephemeral cache_control 以降低输入成本。"
        ),
    )
    prompt_cache_ttl: Literal["5m", "1h"] = Field(
        default="5m",
        title="Prompt Cache 缓存时长（TTL）",
        description=(
            "使用 Anthropic 原生协议且启用 prompt_cache 时的缓存保留时长："
            "5m（默认 5 分钟）或 1h（1 小时扩展缓存，"
            "适合长间隔多轮对话降低重复写缓存成本）。"
        ),
    )
    api_key: str = Field(
        default="",
        title="模型 API 密钥",
        description="用于对话补全接口鉴权的 API Key。",
    )
    model: str = Field(
        default="gpt-4o",
        title="主对话模型",
        description="日常回复与工具调用优先使用的主模型标识符。",
    )
    fallback_model: str = Field(
        default="",
        title="备用降级模型",
        description="可选；当主模型重试耗尽仍失败时自动切换的备用模型标识符。",
    )
    default_effort: str = Field(
        default="",
        title="常规推理强度",
        description=(
            "常规路由（default）时传入的 reasoning_effort 值；留空则省略该字段。"
        ),
    )
    high_effort: str = Field(
        default="high",
        title="深度推理强度",
        description=(
            "复杂任务路由（high）时传入的 reasoning_effort 值；留空则省略该字段。"
        ),
    )
    timeout_sec: float = Field(
        default=60.0,
        gt=0.0,
        allow_inf_nan=False,
        title="单次请求超时（秒）",
        description="单次模型 HTTP/API 请求的超时时间（秒）。",
    )
    max_retries: int = Field(
        default=5,
        ge=1,
        title="最大重试次数",
        description="遇到可重试网络或 HTTP 错误时，单个模型的最大尝试总次数。",
    )
    max_tool_steps: int = Field(
        default=10,
        ge=1,
        title="最大工具调用轮数",
        description="单次 Agent 工具循环中允许执行的最大模型补全轮数。",
    )
    custom_headers: dict[str, str] = Field(
        default_factory=dict,
        title="模型自定义请求头",
        description=(
            "合并到对话模型请求中的额外 HTTP 请求头（不区分大小写，可覆盖网关默认值）。"
        ),
    )
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        title="模型附加请求体参数",
        description="合并到对话模型 Chat Completions 请求体中的额外 JSON 参数。",
    )
    default_temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
        title="默认采样温度（可选）",
        description="可选默认采样温度（0.0~2.0）；留空时不向底层请求透传 temperature。",
    )
    default_max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=131072,
        title="默认最大输出 Token（可选）",
        description="可选默认单次最大输出 Token；留空时不向底层请求透传 max_tokens。",
    )
    presets: dict[str, ModelPresetConfig] = Field(
        default_factory=dict,
        title="多组模型预设",
        description=(
            "自定义模型预设池（键为预设 ID，仅允许 1~48 位字母、数字、下划线或连字符，"
            "禁止保留字 default）。"
        ),
    )
    default_preset_id: str = Field(
        default="",
        title="主 Agent 默认模型预设",
        description=(
            "主 Agent（群聊/私聊/早报润色）默认使用的模型预设 ID；"
            "留空表示使用全局默认 llm 配置。"
        ),
    )
    session_preset_overrides: dict[str, str] = Field(
        default_factory=dict,
        title="按会话主 Agent 模型覆盖",
        description=(
            "按会话键（group:<群号> 或 private:<QQ号>）指定主 Agent 使用的模型预设 ID。"
        ),
    )

    @field_validator("presets", mode="before")
    @classmethod
    def _validate_presets(cls, value: Any) -> Any:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("presets 必须为字典对象。")
        normalized: dict[str, Any] = {}
        for raw_key, raw_preset in value.items():
            pid = normalize_preset_id(str(raw_key))
            if pid in normalized:
                raise ValueError(f"presets 包含重复的规范化预设 ID：{pid!r}")
            normalized[pid] = raw_preset
        return normalized

    @field_validator("default_preset_id", mode="before")
    @classmethod
    def _validate_default_preset_id(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("default_preset_id 必须为字符串。")
        cleaned = value.strip()
        if not cleaned or cleaned.lower() == "default":
            return ""
        return normalize_preset_id(cleaned)

    @field_validator("session_preset_overrides", mode="before")
    @classmethod
    def _validate_session_preset_overrides(cls, value: Any) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("session_preset_overrides 必须为字典对象。")
        normalized: dict[str, str] = {}
        for raw_sk, raw_pid in value.items():
            norm_sk = normalize_preset_session_key(raw_sk)
            if raw_pid is None:
                continue
            if not isinstance(raw_pid, str):
                raise ValueError(
                    f"session_preset_overrides[{norm_sk!r}] 的预设 ID 必须为字符串。"
                )
            pid_str = raw_pid.strip()
            if not pid_str or pid_str.lower() == "default":
                continue
            normalized[norm_sk] = normalize_preset_id(pid_str)
        return normalized

    def _merge_preset(self, preset: ModelPresetConfig) -> LLMConfig:
        """Merge a named :class:`ModelPresetConfig` onto this top-level LLMConfig."""
        preset_default_effort = preset.default_effort.strip()
        preset_high_effort = preset.high_effort.strip()
        resolved_high_effort = (
            preset_high_effort
            if preset_high_effort
            else (self.high_effort if preset_default_effort else "")
        )
        resolved_api_format: Literal["openai", "anthropic"] = (
            preset.api_format if preset.api_format else self.api_format
        )
        resolved_prompt_cache_ttl: Literal["5m", "1h"] = (
            preset.prompt_cache_ttl
            if preset.prompt_cache_ttl
            else self.prompt_cache_ttl
        )
        # Guardrail: never inherit global extra_body when switching wire protocol
        # (e.g. OpenAI-specific fields would trigger HTTP 400 on Anthropic).
        resolved_extra_body = (
            copy.deepcopy(self.extra_body)
            if resolved_api_format == self.api_format
            else {}
        )
        return self.model_copy(
            update={
                "base_url": preset.base_url.strip() or self.base_url,
                "api_format": resolved_api_format,
                "prompt_cache_ttl": resolved_prompt_cache_ttl,
                "api_key": preset.api_key if preset.api_key.strip() else self.api_key,
                "model": preset.model.strip() or self.model,
                "fallback_model": preset.fallback_model.strip(),
                "default_effort": preset_default_effort,
                "high_effort": resolved_high_effort,
                "extra_body": resolved_extra_body,
                "timeout_sec": (
                    preset.timeout_sec
                    if preset.timeout_sec is not None
                    else self.timeout_sec
                ),
                "default_temperature": (
                    preset.temperature
                    if preset.temperature is not None
                    else self.default_temperature
                ),
                "default_max_tokens": (
                    preset.max_tokens
                    if preset.max_tokens is not None
                    else self.default_max_tokens
                ),
            }
        )

    def resolve_preset_by_id(self, preset_id: str) -> tuple[str, LLMConfig]:
        """Resolve an explicit preset ID (or ``"default"``/empty) to LLMConfig."""
        raw = str(preset_id or "").strip()
        if not raw or raw.lower() == "default":
            return ("default", self)
        pid = normalize_preset_id(raw)
        preset = self.presets.get(pid)
        if preset is None:
            raise KeyError(f"模型预设 {pid!r} 不存在。")
        return (pid, self._merge_preset(preset))

    def resolve_effective_preset(
        self, session_key: str | None = None
    ) -> tuple[str, LLMConfig]:
        """Resolve the effective main-agent preset for ``session_key``.

        Priority:
        1. ``session_preset_overrides[norm_sk]`` (if present in ``self.presets``)
        2. ``default_preset_id`` (if present in ``self.presets``)
        3. Built-in ``"default"`` (top-level ``LLMConfig``)
        """
        if session_key:
            try:
                norm_sk = normalize_preset_session_key(session_key)
            except ValueError:
                norm_sk = ""
            if norm_sk:
                override_pid = self.session_preset_overrides.get(norm_sk, "")
                if override_pid and override_pid in self.presets:
                    return (
                        override_pid,
                        self._merge_preset(self.presets[override_pid]),
                    )
        if self.default_preset_id and self.default_preset_id in self.presets:
            return (
                self.default_preset_id,
                self._merge_preset(self.presets[self.default_preset_id]),
            )
        return ("default", self)


class EmbeddingConfig(BaseModel):
    """OpenAI-compatible text embedding client configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="向量嵌入配置",
        json_schema_extra={
            "description": "OpenAI 兼容向量嵌入模型、维度策略、批处理与重试配置。"
        },
    )

    base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        title="向量接口地址",
        description=(
            "OpenAI 兼容向量嵌入接口的 Base URL 或完整端点地址"
            "（默认阿里云百炼 DashScope，兼容 OpenRouter、"
            "OpenCode Go、Ollama 等网关）。"
        ),
    )
    api_key: str = Field(
        default="",
        title="向量 API 密钥",
        description=(
            "用于向量嵌入接口鉴权的独立 API Key；"
            "留空时不发送 Authorization 请求头（适配本地无鉴权 Ollama 或 vLLM）。"
        ),
    )
    model: str = Field(
        default="",
        title="向量嵌入模型",
        description=(
            "用于生成文本向量的模型标识符（如 text-embedding-v4、"
            "text-embedding-3-small）；留空时默认关闭向量嵌入功能。"
        ),
    )
    dimensions: int | None = Field(
        default=512,
        ge=1,
        title="输出向量维度",
        description=(
            "可选，向支持自定义维度的模型请求的目标向量维度（默认 512，至少为 1）；"
            "留空则使用模型默认维度。"
        ),
    )
    dimensions_mode: Literal["auto", "always", "never"] = Field(
        default="auto",
        title="维度参数发送策略",
        description=(
            "控制请求体是否携带 dimensions 参数：auto 按已知支持自定义维度的"
            "模型前缀自动发送，always 始终发送，never 永不发送。"
        ),
    )
    text_type_mode: Literal["auto", "always", "never"] = Field(
        default="auto",
        title="非对称检索 text_type 策略",
        description=(
            "控制请求体是否携带 text_type（document/query）参数："
            "auto 对 DashScope text-embedding-v3/v4 自动发送，"
            "always 始终发送，never 永不发送。"
        ),
    )
    timeout_sec: float = Field(
        default=15.0,
        gt=0.0,
        allow_inf_nan=False,
        title="单次请求超时（秒）",
        description="单次向量嵌入 HTTP 请求的超时时间（秒）。",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        title="最大重试次数",
        description=(
            "遇到可重试网络或 HTTP 错误时的最大重试次数"
            "（0 表示不重试，即总共仅尝试 1 次）。"
        ),
    )
    batch_size: int = Field(
        default=10,
        ge=1,
        title="单批最大文本数",
        description=(
            "单次批量嵌入请求最多包含的文本条数"
            "（阿里云百炼 text-embedding-v3/v4 单批上限为 10）。"
        ),
    )
    custom_headers: dict[str, str] = Field(
        default_factory=dict,
        title="向量自定义请求头",
        description=(
            "合并到向量嵌入接口请求中的额外 HTTP 请求头"
            "（不区分大小写，可覆盖网关默认值）。"
        ),
    )
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        title="向量附加请求体参数",
        description="合并到向量嵌入请求体中的额外 JSON 参数。",
    )

    @property
    def is_configured(self) -> bool:
        """Return whether embedding has non-empty base URL and model.

        Intentionally does not require ``api_key`` so keyless local Ollama/vLLM
        endpoints work while remaining disabled out-of-the-box when ``model``
        is empty.
        """
        return bool(self.base_url.strip() and self.model.strip())


class JevPromptsConfig(BaseModel):
    """Customizable instructions and criteria for Jev decision questions."""

    model_config = ConfigDict(
        extra="forbid",
        title="Jev 决策提示词与判据",
        json_schema_extra={
            "description": (
                "自定义 Jev 主动插话、推理强度路由、话题连续性与记忆精排的四组指令和"
                "正反判据（留空则回退内置默认值）。"
            )
        },
    )

    reply_instructions: str = Field(
        default=DEFAULT_JEV_REPLY_INSTRUCTIONS,
        title="主动插话判断指令",
        description=(
            "判断群聊未 @ 机器人时是否适合自然插话的问题指令"
            "（可使用 `recent_messages`、`bot_name`、`latest_batch` 语境说明）。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    reply_true_criteria: str = Field(
        default=DEFAULT_JEV_REPLY_TRUE_CRITERIA,
        title="主动插话正向判据（适合回复）",
        description="描述哪些群聊场景下判定为适合主动插话（should_reply=true）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    reply_false_criteria: str = Field(
        default=DEFAULT_JEV_REPLY_FALSE_CRITERIA,
        title="主动插话负向判据（保持沉默）",
        description="描述哪些群聊场景下判定为不应打扰、保持沉默（should_reply=false）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    effort_instructions: str = Field(
        default=DEFAULT_JEV_EFFORT_INSTRUCTIONS,
        title="推理强度判断指令",
        description="判断回答 `latest_batch` 所需思考深度的问题指令。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    effort_default_criteria: str = Field(
        default=DEFAULT_JEV_EFFORT_DEFAULT_CRITERIA,
        title="常规推理强度判据（default）",
        description="描述哪些轻松闲聊或简单问答路由至常规推理强度（default）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    effort_high_criteria: str = Field(
        default=DEFAULT_JEV_EFFORT_HIGH_CRITERIA,
        title="深度推理强度判据（high）",
        description="描述哪些复杂推理、编码排查、联网搜索或工具调用任务路由至深度推理（high）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    continuity_instructions: str = Field(
        default=DEFAULT_JEV_CONTINUITY_INSTRUCTIONS,
        title="话题连续性判断指令",
        description=(
            "结合 `previous_tail`、`idle_minutes` 与 `new_messages` "
            "判断冷场后新消息是否延续上一话题片段的问题指令。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    continuity_true_criteria: str = Field(
        default=DEFAULT_JEV_CONTINUITY_TRUE_CRITERIA,
        title="话题连续性正向判据（延续话题）",
        description="描述哪些新消息应判定为延续当前对话片段（should_continue=true）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    continuity_false_criteria: str = Field(
        default=DEFAULT_JEV_CONTINUITY_FALSE_CRITERIA,
        title="话题连续性负向判据（开启新片段）",
        description="描述哪些新消息应判定为开启全新对话片段（should_continue=false）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    rerank_instructions: str = Field(
        default=DEFAULT_JEV_RERANK_INSTRUCTIONS,
        title="记忆精排判断指令",
        description=(
            "评估单条候选记忆与当前 `query` 相关性的问题指令"
            "（支持 `{index}` 占位符表示候选索引）。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    rerank_true_criteria: str = Field(
        default=DEFAULT_JEV_RERANK_TRUE_CRITERIA,
        title="记忆精排正向判据（相关记忆）",
        description="描述哪些候选记忆对当前对话具有直接参考价值（true）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    rerank_false_criteria: str = Field(
        default=DEFAULT_JEV_RERANK_FALSE_CRITERIA,
        title="记忆精排负向判据（无关记忆）",
        description="描述哪些候选记忆属于无关人物或主题、应予过滤（false）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )


class JevConfig(BaseModel):
    """System One / Jev decision and effort router configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="Jev 决策路由配置",
        json_schema_extra={
            "description": "System One / Jev 群聊读空气与推理强度决策路由配置。"
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用 Jev 决策路由",
        description="是否通过 System One / Jev 决策接口判断群聊主动插话与推理强度。",
    )
    base_url: str = Field(
        default="https://openrouter.ai/api/alpha/decisions",
        title="Jev 决策接口地址",
        description=(
            "决策接口完整端点或 Base URL（默认使用 OpenRouter Alpha Decisions，"
            "兼容 System One、OpenAI Decisions 与通用 OpenAI Chat 兼容网关，"
            "如 DeepSeek）。"
        ),
    )
    api_key: str = Field(
        default="",
        title="Jev API 密钥",
        description="用于决策接口鉴权的独立 API Key（不会从主对话模型隐式继承）。",
    )
    model: str = Field(
        default="typesafe/jev-1.14",
        title="Jev 决策模型",
        description=(
            "用于决策请求的模型标识符；当 protocol=openai_chat（如 DeepSeek）时，"
            "建议使用非思考模型（如 deepseek-chat）。"
        ),
    )
    protocol: Literal["auto", "system_one", "openai_decision", "openai_chat"] = Field(
        default="auto",
        title="决策接口协议",
        description=(
            "决策通信协议：auto 按地址自动识别，system_one 使用 System One 协议，"
            "openai_decision 使用 OpenAI 决策协议，openai_chat 使用通用 OpenAI "
            "/v1/chat/completions 兼容模型转接层（如 DeepSeek，建议使用非思考模型"
            "如 deepseek-chat 并将 timeout_sec 设为 5.0~8.0 秒）。"
        ),
    )
    custom_headers: dict[str, str] = Field(
        default_factory=dict,
        title="Jev 自定义请求头",
        description=(
            "合并到决策接口请求中的额外 HTTP 请求头（不区分大小写，可覆盖网关默认值）。"
        ),
    )
    timeout_sec: float = Field(
        default=5.0,
        gt=0.0,
        allow_inf_nan=False,
        title="Jev 请求超时（秒）",
        description=(
            "单次决策 HTTP 请求的硬超时时间（秒），默认 5.0 秒，超时后安全降级；"
            "使用 openai_chat（如 DeepSeek）时建议设为 5.0~8.0 秒。"
        ),
    )
    openai_chat_max_tokens: int = Field(
        default=256,
        ge=16,
        le=4096,
        title="OpenAI Chat 最大输出 Token",
        description=(
            "仅在 protocol=openai_chat 时生效，单次 JSON 决策响应的最大输出 Token 数"
            "（多题批量请求会自动保障下限）。"
        ),
    )
    openai_chat_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
        title="OpenAI Chat 采样温度",
        description=(
            "仅在 protocol=openai_chat 时生效，默认 0.0 以保证 JSON 决策输出稳定。"
        ),
    )
    openai_chat_extra_body: dict[str, Any] = Field(
        default_factory=dict,
        title="OpenAI Chat 附加请求体参数",
        description=(
            "仅在 protocol=openai_chat 时生效，合并到 /chat/completions 请求体中的"
            "额外 JSON 参数（例如关闭思考模式的参数）。"
        ),
    )
    reply_threshold: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="主动回复置信度阈值",
        description=(
            "群聊未 @ 机器人时，触发主动插话所需的 should_reply 最低概率（0~1）。"
        ),
    )
    high_effort_threshold: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="深度推理置信度阈值",
        description="将本轮对话路由至高推理强度（high）所需的最低置信度（0~1）。",
    )
    prompts: JevPromptsConfig = Field(
        default_factory=JevPromptsConfig,
        title="高级决策提示词与判据",
        description="折叠高级项：微调 Jev 四组决策的指令与判据文本。",
        json_schema_extra={"x_collapsed": True},
    )
    still_fits_enabled: bool = Field(
        default=False,
        title="启用发送前过时复核",
        description=(
            "主模型生成草稿期间若群里新增外部消息，"
            "则在发送前调用 Jev 复核回复是否仍然贴合语境"
            "（需 Jev 已启用才实际生效）。"
        ),
    )
    still_fits_skip_direct: bool = Field(
        default=True,
        title="发送前复核跳过直接触发",
        description=(
            "开启后，私聊与群聊直接 @机器人/引用机器人回复不执行发送前过时复核。"
        ),
    )
    still_fits_min_new_messages: int = Field(
        default=1,
        ge=1,
        title="触发复核最少新增消息数",
        description="生成草稿期间同群至少新增这么多条外部用户消息时才触发发送前复核。",
    )
    still_fits_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="发送前复核放行阈值",
        description=(
            "发送前复核返回的 still_fits 概率低于该阈值（0~1）时判定为过时并取消发送。"
        ),
    )
    still_fits_instructions: str = Field(
        default=DEFAULT_JEV_STILL_FITS_INSTRUCTIONS,
        title="发送前过时复核指令",
        description=(
            "用于判断草稿回复 `draft_reply` 在新增群消息 `new_messages` 后"
            "是否仍适合发送的指令。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    still_fits_true: str = Field(
        default=DEFAULT_JEV_STILL_FITS_TRUE,
        title="发送前复核正向判据（仍适合发送）",
        description="描述哪些情况下判定草稿仍贴合语境、可以正常发出（still_fits=true）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    still_fits_false: str = Field(
        default=DEFAULT_JEV_STILL_FITS_FALSE,
        title="发送前复核负向判据（过时取消）",
        description="描述哪些情况下判定草稿已过时或突兀、应取消发送（still_fits=false）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    low_value_check_enabled: bool = Field(
        default=False,
        title="启用发送前低价值草稿拦截",
        description=(
            "群聊主动回复生成草稿后，在发送前调用 Jev 判断草稿是否具备实质价值"
            "（非万能空话/敷衍附和）；与过时复核合并为单次多题请求，零额外往返。"
        ),
    )
    low_value_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="低价值草稿放行阈值",
        description=(
            "发送前质检返回的 meaningful 概率低于该阈值（0~1）时"
            "判定为低价值空话并取消发送。"
        ),
    )
    low_value_prompt: str = Field(
        default=DEFAULT_JEV_LOW_VALUE_PROMPT,
        title="发送前低价值质检提示词",
        description=(
            "用于判断草稿 `draft_reply` 相对当前群聊语境是否真的有帮助、有趣、"
            "有温度或有信息增量，而非万能空话的问题指令。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )

    @property
    def is_configured(self) -> bool:
        """Return whether Jev is enabled with non-empty URL, API key, and model."""
        return bool(
            self.enabled
            and self.base_url.strip()
            and self.api_key.strip()
            and self.model.strip()
        )


class ActiveReplyConfig(BaseModel):
    """AstrBot-aligned fallback proactive reply configuration when Jev is unused."""

    model_config = ConfigDict(
        extra="forbid",
        title="主动回复回退策略",
        json_schema_extra={
            "description": (
                "未配置 Jev 时的 AstrBot 兼容群聊主动回复白名单与概率回退配置。"
            )
        },
    )

    method: Literal["possibility_reply"] = Field(
        default="possibility_reply",
        title="主动回复回退方式",
        description="当未配置 Jev 决策服务时使用的群聊主动回复策略。",
    )
    possibility_reply: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="主动回复概率",
        description="未配置 Jev 时，对群聊未 @ 消息随机触发主动回复的概率（0~1）。",
    )
    whitelist: list[str] = Field(
        default_factory=list,
        title="主动回复群白名单",
        description="可选，仅允许列表中的群触发主动插话；留空则对所有允许访问的群生效。",
    )


class GateConfig(BaseModel):
    """Entry gate debounce, local pre-filter, and proactive quota configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="进门门控配置",
        json_schema_extra={
            "description": "会话消息防抖合并、本地预筛、主动插话限流与回退策略配置。"
        },
    )

    proactive_mode: Literal["off", "shadow", "on"] = Field(
        default="on",
        title="群聊主动回复模式",
        description=(
            "控制未 @ 机器人时的群聊响应：off 关闭，shadow 仅评估并记录日志不发送，"
            "on 正常主动回复。"
        ),
    )
    private_debounce_sec: float = Field(
        default=1.5,
        ge=0.0,
        allow_inf_nan=False,
        title="私聊防抖窗口（秒）",
        description="合并连续私聊消息的防抖等待时间（秒）。",
    )
    group_debounce_sec: float = Field(
        default=2.5,
        ge=0.0,
        allow_inf_nan=False,
        title="群聊防抖窗口（秒）",
        description="合并连续群聊消息的防抖等待时间（秒）。",
    )
    max_batch_wait_sec: float = Field(
        default=6.0,
        ge=0.0,
        allow_inf_nan=False,
        title="批次最长等待时间（秒）",
        description="从首条消息到达起，单批防抖合并允许等待的最长时间（秒）。",
    )
    proactive_cooldown_sec: float = Field(
        default=90.0,
        ge=0.0,
        allow_inf_nan=False,
        title="主动回复冷却时间（秒）",
        description=(
            "同一群两次主动起话头（initiation）之间的最短间隔（秒）；"
            "直接 @ 与接话（continuation）不受此限制。"
        ),
    )
    proactive_max_per_hour: int = Field(
        default=5,
        ge=0,
        title="每小时主动回复上限",
        description="单个群在滚动 1 小时内允许主动起话头（initiation）的最大次数。",
    )
    group_hourly_cap_overrides: dict[str, int] = Field(
        default_factory=dict,
        title="按群每小时主动上限覆盖",
        description=(
            "按群号覆盖每小时主动插话上限（键为群号字符串，值为 >= 0 整数；"
            "0 表示该群纯静默窥屏，仅响应直接 @/引用/拍一拍，不做主动插话）。"
        ),
    )
    unanswered_backoff_threshold: int = Field(
        default=2,
        ge=0,
        le=10,
        title="连续无人理退避阈值",
        description=(
            "群聊中连续主动插话无人搭理达到该次数后自动进入退避冷静期"
            "（0 表示关闭自动退避）。"
        ),
    )
    unanswered_backoff_minutes: int = Field(
        default=20,
        ge=1,
        le=240,
        title="连续无人理退避时长（分钟）",
        description="触发连续无人理自动退避后的暂停主动插话时长（分钟）。",
    )
    external_bot_reply_cooldown_sec: float = Field(
        default=1800.0,
        ge=0.0,
        le=86400.0,
        allow_inf_nan=False,
        title="外部机器人冷插话冷却时间（秒）",
        description=(
            "非 @ 场景下对已确认外部机器人发言主动插话的独立冷却时长（秒），"
            "默认 1800 秒（30 分钟）；设为 0 表示关闭。"
        ),
    )
    external_bot_anti_loop_window_sec: float = Field(
        default=300.0,
        ge=0.0,
        le=3600.0,
        allow_inf_nan=False,
        title="外部机器人防乒乓死循环窗口（秒）",
        description=(
            "严禁与外部机器人连续乒乓互回的防循环窗口（秒），默认 300 秒（5 分钟）；"
            "即使被外部机器人 @ 也会拦截。"
        ),
    )
    drop_backoff_base_sec: float = Field(
        default=90.0,
        ge=0.0,
        le=86400.0,
        allow_inf_nan=False,
        title="主动插话被拒指数退避基数（秒）",
        description=(
            "群聊主动插话（initiation）以 cancelled_critic 或 speaker_no_reply 结束时，"
            "对同一 (群, 目标用户) 的指数轻退避基数（秒，默认 90 秒；0 表示关闭）。"
        ),
    )
    drop_backoff_max_sec: float = Field(
        default=900.0,
        ge=0.0,
        le=86400.0,
        allow_inf_nan=False,
        title="主动插话被拒指数退避上限（秒）",
        description=(
            "同一 (群, 目标用户) 连续主动插话被拒时的指数轻退避上限"
            "（秒，默认 900 秒即 15 分钟）。"
        ),
    )
    drop_backoff_group_threshold: int = Field(
        default=4,
        ge=0,
        le=50,
        title="同群连续被拒轻冻结阈值",
        description=(
            "同一群内连续主动插话被拒（cancelled_critic / speaker_no_reply，不分用户）"
            "达到该次数后触发整群短暂轻冻结（默认 4 次；0 表示关闭）。"
        ),
    )
    drop_backoff_group_freeze_sec: float = Field(
        default=300.0,
        ge=0.0,
        le=86400.0,
        allow_inf_nan=False,
        title="同群连续被拒轻冻结时长（秒）",
        description=(
            "同一群触发连续被拒轻冻结后的暂停主动插话时长（秒，默认 300 秒即 5 分钟）；"
            "期间不影响 @提及与接话，且任意实际回复或 @提及会立即清空退避。"
        ),
    )
    dropped_target_ttl_sec: float = Field(
        default=1800.0,
        ge=0.0,
        le=86400.0,
        allow_inf_nan=False,
        title="已拒目标防重抽有效期（秒）",
        description=(
            "主动插话以 cancelled_critic 或 speaker_no_reply 结束后，"
            "同目标消息与无新附言同图媒体不再被重抽的有效期"
            "（秒，默认 1800 秒即 30 分钟；0 表示关闭）。"
        ),
    )
    hot_window_sec: float = Field(
        default=30.0,
        ge=0.0,
        allow_inf_nan=False,
        title="热聊窗口时长（秒）",
        description="机器人在群内成功回复后，跳过主动回复冷却限制的持续时间（秒）。",
    )
    hot_window_prob_boost: float = Field(
        default=0.80,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="热窗口主动回复概率",
        description="未配置 Jev 时，处于热聊窗口内触发主动回复的最低概率保底（0~1）。",
    )
    hot_window_jev_relax: float = Field(
        default=0.10,
        ge=0.0,
        le=0.5,
        allow_inf_nan=False,
        title="热窗口 Jev 阈值放宽幅度",
        description=(
            "处于热聊窗口且未触发回复疲劳时，"
            "临时降低 Jev 主动回复置信度阈值的幅度（0~0.5）。"
        ),
    )
    density_limit_enabled: bool = Field(
        default=True,
        title="启用回复密度疲劳控制",
        description="开启后按滑动时间窗口统计本群回复密度，动态衰减主动插话倾向并设置硬上限。",
    )
    density_window_sec: float = Field(
        default=300.0,
        gt=0.0,
        allow_inf_nan=False,
        title="回复密度统计窗口（秒）",
        description="统计单群机器人回复频率的滑动时间窗口长度（秒）。",
    )
    density_max_replies: int = Field(
        default=4,
        ge=1,
        title="密度窗口最大回复次数",
        description=(
            "单个群在回复密度统计窗口内允许回复的最大次数，达到后暂停主动起话头（initiation）。"
        ),
    )
    density_soft_ratio: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="回复疲劳软限比例",
        description="回复次数达到最大上限的该比例后开始逐步衰减主动回复倾向（0~1）。",
    )
    pure_sticker_pass_prob: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="未艾特纯表情刷屏放行概率",
        description=(
            "热聊窗口外收到未 @ 机器人的纯表情包/图片消息批次时的放行概率"
            "（0 表示全部本地过滤）。"
        ),
    )
    refusal_cooldown_sec: float = Field(
        default=600.0,
        ge=0.0,
        allow_inf_nan=False,
        title="被要求安静后的退避冷却（秒）",
        description="在被群友要求安静或闭嘴后，暂停本群未 @ 主动插话的冷却时长（秒）。",
    )
    refusal_keywords: list[str] = Field(
        default_factory=lambda: [
            "闭嘴",
            "别吵",
            "别烦我",
            "安静点",
            "先别说话",
            "少插嘴",
        ],
        title="触发退避冷却的提示词",
        description=(
            "群聊直接 @ 机器人或热聊窗口内出现这些词"
            "（且无否定前缀）时触发主动回复退避。"
        ),
    )
    state_message_limit: int = Field(
        default=10,
        ge=1,
        title="决策上下文消息条数",
        description="送入 Jev 决策模型 recent_messages 的最近历史消息最大条数。",
    )
    active_reply: ActiveReplyConfig = Field(
        default_factory=ActiveReplyConfig,
        title="主动回复回退设置",
        description="兼容 AstrBot 的主动回复群白名单与概率回退配置。",
    )

    @field_validator("group_hourly_cap_overrides", mode="before")
    @classmethod
    def _validate_group_hourly_cap_overrides(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        cleaned: dict[str, int] = {}
        for raw_key, raw_cap in value.items():
            key = str(raw_key).strip()
            if not key:
                raise ValueError("group_hourly_cap_overrides keys must be non-empty.")
            if isinstance(raw_cap, bool) or not isinstance(raw_cap, int) or raw_cap < 0:
                raise ValueError(
                    "group_hourly_cap_overrides values must be non-negative integers."
                )
            cleaned[key] = raw_cap
        return cleaned


class SessionConfig(BaseModel):
    """Persona prompts, short-episode segmentation, rolling window, and timezone."""

    model_config = ConfigDict(
        extra="forbid",
        title="会话与上下文配置",
        json_schema_extra={
            "description": (
                "本地人设提示词目录、短片段切分阈值、滚动上下文窗口大小与显示时区设置。"
            )
        },
    )

    prompts_dir: Path = Field(
        default=Path("prompts"),
        title="人设提示词目录",
        description=(
            "存放本地 Markdown 人设文件的目录"
            "（支持 default.md、group_{群号}.md、private_{QQ号}.md）。"
        ),
    )
    default_persona_id: str = Field(
        default="default",
        title="默认人格预设 ID",
        description=(
            "未单独绑定专属人格的群聊与私聊默认使用的人格预设标识符"
            "（不存在时自动回退到 default）。"
        ),
    )
    window_max_messages: int = Field(
        default=60,
        ge=2,
        title="上下文窗口最大消息数",
        description=(
            "触发块滚动（推进 window_start_id）前保留的活跃会话消息上限（至少 2 条）。"
        ),
    )
    window_keep_messages: int = Field(
        default=30,
        ge=1,
        title="滚动后保留消息数",
        description="上下文窗口滚动后保留的最近消息条数（必须严格小于最大消息数）。",
    )
    timezone: str = Field(
        default="Asia/Shanghai",
        title="消息显示时区",
        description="格式化群聊上下文时间戳所用的 IANA 时区名称（如 Asia/Shanghai）。",
    )
    datetime_system_prompt: bool = Field(
        default=True,
        title="注入对话时间与星期",
        description=(
            "开启后在每轮用户消息末尾附加当时的日期、时间、时区与星期提醒"
            "（固定随历史轮次保留，不修改 system 前缀以保护增量 KV 缓存）。"
        ),
    )
    group_idle_timeout_minutes: int = Field(
        default=30,
        ge=1,
        title="群聊冷场空闲阈值（分钟）",
        description=(
            "群聊沉默达到该分钟数后，下条触发消息将评估是否延续上一话题片段"
            "（至少 1 分钟）。"
        ),
    )
    private_idle_timeout_minutes: int = Field(
        default=180,
        ge=1,
        title="私聊冷场空闲阈值（分钟）",
        description=(
            "私聊沉默达到该分钟数后，下条消息将评估是否延续上一话题片段"
            "（至少 1 分钟）。"
        ),
    )
    group_hard_timeout_hours: int = Field(
        default=6,
        ge=1,
        title="群聊硬切分超时（小时）",
        description=(
            "群聊沉默达到该小时数后直接开启新对话片段，跳过连续性评估"
            "（必须严格大于群聊空闲阈值）。"
        ),
    )
    private_hard_timeout_hours: int = Field(
        default=24,
        ge=1,
        title="私聊硬切分超时（小时）",
        description=(
            "私聊沉默达到该小时数后直接开启新对话片段，跳过连续性评估"
            "（必须严格大于私聊空闲阈值）。"
        ),
    )
    continuity_threshold: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="话题连续性判定阈值",
        description="冷场后调用 Jev 判定延续上一话题片段所需的最低概率阈值（0~1）。",
    )
    continuity_tail_messages: int = Field(
        default=6,
        ge=1,
        title="连续性参考尾部消息数",
        description="调用 Jev 评估话题连续性时，从上一片段末尾抽取的历史消息最大条数。",
    )
    lead_in_gap_sec: int = Field(
        default=300,
        ge=0,
        title="前导语境回溯间隔（秒）",
        description="开启新片段时向前吸附连续未 @ 铺垫消息允许的最大相邻时间差（秒）。",
    )
    lead_in_max_messages: int = Field(
        default=12,
        ge=1,
        title="前导语境最大回溯条数",
        description="开启新片段时最多向前吸附的连续用户铺垫消息条数（至少 1 条）。",
    )
    group_context_max_messages: int = Field(
        default=200,
        ge=10,
        title="群聊场控上下文块压缩阈值",
        description=(
            "仅群聊场控（Director）模式生效：段 C 原文消息数超过该阈值时触发一次块压缩"
            "（至少 10 条，不影响私聊）。"
        ),
    )
    group_context_keep_messages: int = Field(
        default=25,
        ge=1,
        title="群聊场控块压缩保留条数",
        description=(
            "仅群聊场控（Director）模式生效：每次块压缩后保留的最近原文条数"
            "（须 >= 1 且严格小于 group_context_max_messages，不影响私聊）。"
        ),
    )
    group_idle_reset_no_active_hours: float = Field(
        default=3.0,
        gt=0.0,
        allow_inf_nan=False,
        title="群聊场控无活跃话题冷场清盘（小时）",
        description=(
            "仅群聊场控（Director）模式生效：第 1 档冷场清盘，群内无任何 active 话题"
            "且距上次互动达到该小时数即开干净新盘（不影响私聊）。"
        ),
    )
    group_idle_reset_hard_hours: float = Field(
        default=6.0,
        gt=0.0,
        allow_inf_nan=False,
        title="群聊场控硬超时冷场清盘（小时）",
        description=(
            "仅群聊场控（Director）模式生效：第 2 档硬超时清盘，无论有无活跃话题，"
            "距上次互动达到该小时数即强制开新盘"
            "（须 >= group_idle_reset_no_active_hours）。"
        ),
    )

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
            raise ValueError(f"Invalid IANA timezone: {value!r}") from exc
        return value

    @model_validator(mode="after")
    def _validate_window_bounds(self) -> SessionConfig:
        if self.window_keep_messages >= self.window_max_messages:
            raise ValueError(
                "window_keep_messages must be strictly less than "
                f"window_max_messages (got {self.window_keep_messages} >= "
                f"{self.window_max_messages})."
            )
        if self.group_context_keep_messages >= self.group_context_max_messages:
            raise ValueError(
                "group_context_keep_messages must be < group_context_max_messages."
            )
        if self.group_idle_reset_hard_hours < self.group_idle_reset_no_active_hours:
            raise ValueError(
                "group_idle_reset_hard_hours must be >= "
                "group_idle_reset_no_active_hours."
            )
        group_hard_minutes = self.group_hard_timeout_hours * 60
        if self.group_idle_timeout_minutes >= group_hard_minutes:
            raise ValueError(
                "group_idle_timeout_minutes must be strictly less than "
                f"group_hard_timeout_hours * 60 "
                f"(got {self.group_idle_timeout_minutes} >= {group_hard_minutes})."
            )
        private_hard_minutes = self.private_hard_timeout_hours * 60
        if self.private_idle_timeout_minutes >= private_hard_minutes:
            raise ValueError(
                "private_idle_timeout_minutes must be strictly less than "
                f"private_hard_timeout_hours * 60 "
                f"(got {self.private_idle_timeout_minutes} >= {private_hard_minutes})."
            )
        return self


class MemoryPromptsConfig(BaseModel):
    """Customizable prompts for memory extraction, observations, and synthesis."""

    model_config = ConfigDict(
        extra="forbid",
        title="记忆与画像提示词配置",
        json_schema_extra={
            "description": (
                "自定义后台记忆提取、画像观察记录与每日画像综合整理提示词"
                "（留空则回退内置默认值，Python 层隐私与归属护栏始终强制生效）。"
            )
        },
    )

    group_consolidation_prompt: str = Field(
        default=DEFAULT_GROUP_MEMORY_EXTRACT_PROMPT,
        title="群聊记忆与黑话提取提示词",
        description="提取群聊片段长期记忆与群黑话的提示词（留空回退默认值）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 10},
    )
    private_consolidation_prompt: str = Field(
        default=DEFAULT_PRIVATE_MEMORY_EXTRACT_PROMPT,
        title="私聊记忆提取提示词",
        description="提取私聊片段私有记忆的提示词（留空回退默认值）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 10},
    )
    group_observation_prompt: str = Field(
        default=DEFAULT_GROUP_OBSERVATION_PROMPT,
        title="群聊画像观察提示词",
        description="记录群聊氛围与发言人公开观察的提示词（共享上下文前缀）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 5},
    )
    private_observation_prompt: str = Field(
        default=DEFAULT_PRIVATE_OBSERVATION_PROMPT,
        title="私聊画像观察提示词",
        description="记录私聊对象性格与关系观察的提示词（共享上下文前缀）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 5},
    )
    group_profile_synthesis_prompt: str = Field(
        default=DEFAULT_GROUP_PROFILE_SYNTHESIS_PROMPT,
        title="群聊画像综合整理提示词",
        description="每日综合群画像与成员公开简版画像的提示词。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 6},
    )
    private_profile_synthesis_prompt: str = Field(
        default=DEFAULT_PRIVATE_PROFILE_SYNTHESIS_PROMPT,
        title="私聊深度画像综合整理提示词",
        description="每日综合私聊深度画像的提示词。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 6},
    )


class MemoryConfig(BaseModel):
    """Long-term memory store, vector recall, Jev rerank, and profile synthesis."""

    model_config = ConfigDict(
        extra="forbid",
        title="长期记忆配置",
        json_schema_extra={
            "description": "长期记忆库开关、向量召回、Jev 精排、群黑话与画像综合参数。"
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用长期记忆",
        description="是否启用长期记忆检索、用户/群聊画像与群黑话匹配功能。",
    )
    vector_top_k: int = Field(
        default=12,
        ge=1,
        title="向量初筛候选数",
        description="记忆检索第一阶段通过向量相似度或词法回退保留的最大候选记忆条数。",
    )
    min_vector_similarity: float = Field(
        default=0.25,
        ge=-1.0,
        le=1.0,
        allow_inf_nan=False,
        title="向量相似度最低阈值",
        description="向量初筛阶段保留候选记忆所需的最低余弦相似度（-1.0~1.0）。",
    )
    rerank_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="Jev 精排相关度阈值",
        description="Jev 精排阶段判定记忆对当前对话具有参考价值的最低概率阈值（0~1）。",
    )
    max_recall_items: int = Field(
        default=5,
        ge=1,
        title="单次召回记忆上限",
        description="单次记忆检索最终返回并注入上下文的最大记忆条数。",
    )
    min_memory_confidence: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="记忆最低置信度",
        description="写入记忆库最低置信度（0~1）。",
    )
    jargon_min_confidence: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="群黑话最低置信度",
        description="在群聊消息中触发黑话/梗释义匹配所需的最低置信度阈值（0~1）。",
    )
    jargon_max_matches: int = Field(
        default=8,
        ge=1,
        title="单次黑话最大匹配数",
        description="单条群聊文本最多返回的黑话/梗释义条目数量。",
    )
    consolidation_enabled: bool = Field(
        default=True,
        title="启用后台记忆整理",
        description="是否在对话片段结束后于后台异步提取记忆、群黑话与画像观察。",
    )
    consolidation_max_messages: int = Field(
        default=120,
        ge=10,
        title="单次整理最大消息数",
        description=(
            "后台整理单个已结束片段时送入大语言模型的最大最近消息条数（至少 10 条）。"
        ),
    )
    profile_reasoning_effort: str = Field(
        default="none",
        title="画像任务思考强度",
        description=(
            "后台画像观察（profile_observe）与每日画像综合（profile_synthesis）"
            "的 reasoning_effort 覆盖值（默认 none 以降低耗时与 token 消耗；"
            "留空回退 llm.default_effort）。"
        ),
    )
    memory_extract_reasoning_effort: str = Field(
        default="low",
        title="记忆提取思考强度",
        description=(
            "后台长期记忆与群黑话提取（memory_extract）的 reasoning_effort 覆盖值"
            "（默认 low 保持提取精度；留空回退 llm.default_effort）。"
        ),
    )
    consolidation_timeout_sec: float = Field(
        default=120.0,
        gt=0.0,
        allow_inf_nan=False,
        title="后台整理超时时间（秒）",
        description="后台记忆提取、画像观察与画像综合单次 LLM 请求的超时上限（秒）。",
    )
    cleanup_interval_sec: float = Field(
        default=3600.0,
        gt=0.0,
        allow_inf_nan=False,
        title="过期消息清理间隔（秒）",
        description="后台整理触发过期聊天消息安全清理的最短时间间隔（秒）。",
    )
    group_profile_max_chars: int = Field(
        default=800, ge=100, title="群画像字数上限", description="群画像最大字符数。"
    )
    user_brief_profile_max_chars: int = Field(
        default=160, ge=30, title="简版画像字数上限", description="公开简版画像上限。"
    )
    user_detailed_profile_max_chars: int = Field(
        default=800, ge=100, title="深度画像字数上限", description="私聊深度画像上限。"
    )
    group_top_active_users: int = Field(
        default=10, ge=0, title="群活跃成员上限", description="注入简版画像人数上限。"
    )
    group_top_users_window_days: int = Field(
        default=14, ge=1, title="活跃统计窗口天数", description="统计群活跃回溯天数。"
    )
    profile_synthesis_enabled: bool = Field(
        default=True, title="启用画像综合", description="是否定时综合画像观察。"
    )
    profile_synthesis_hour: int = Field(
        default=4,
        ge=0,
        le=23,
        title="画像综合小时",
        description="每日定时小时（0~23）。",
    )
    profile_synthesis_minute: int = Field(
        default=0,
        ge=0,
        le=59,
        title="画像综合分钟",
        description="每日定时分钟（0~59）。",
    )
    profile_min_message_chars: int = Field(
        default=5, ge=1, title="有效消息最少字数", description="去标签标点后最少字数。"
    )
    min_group_messages_for_profile: int = Field(
        default=200,
        ge=1,
        title="群画像最少消息数",
        description="触发群综合最少消息数。",
    )
    min_group_observations_for_profile: int = Field(
        default=20, ge=1, title="群画像最少观察数", description="触发群综合最少观察数。"
    )
    min_user_observations_for_profile: int = Field(
        default=2, ge=1, title="成员最少观察数", description="纳入成员简版最少观察数。"
    )
    min_private_messages_for_profile: int = Field(
        default=30, ge=1, title="私聊最少消息数", description="触发私聊综合最少消息数。"
    )
    min_private_observations_for_profile: int = Field(
        default=5, ge=1, title="私聊最少观察数", description="触发私聊综合最少观察数。"
    )
    prompts: MemoryPromptsConfig = Field(
        default_factory=MemoryPromptsConfig,
        title="高级记忆与画像提示词",
        description="折叠高级项：自定义记忆提取、画像观察与每日画像综合提示词。",
        json_schema_extra={"x_collapsed": True},
    )


DEFAULT_KB_WEB_WHITELIST_DOMAINS: tuple[str, ...] = (
    "steampowered.com",
    "moegirl.org.cn",
    "wiki.biligame.com",
    "fandom.com",
    "wiki.gg",
    "wikipedia.org",
)

DEFAULT_KB_WEB_BLACKLIST_DOMAINS: tuple[str, ...] = (
    "baijiahao.baidu.com",
    "sohu.com",
    "dy.163.com",
    "new.qq.com",
    "kuaibao.qq.com",
    "toutiao.com",
    "k.sina.com.cn",
)


class KBConfig(BaseModel):
    """Knowledge-base schema, anti-poisoning gates, recall, and GC configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="知识库配置",
        json_schema_extra={
            "description": (
                "知识库核心开关、双渠道防毒门禁、在线三层召回（含向量影子模式）"
                "与生命周期 GC 配置。"
            )
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用知识库",
        description="是否启用知识库双渠道写入、三层召回与生命周期清理。",
    )
    max_inject_cards: int = Field(
        default=3,
        ge=1,
        le=3,
        title="单次注入卡片硬上限",
        description="单次召回注入 Director / Speaker 的最大知识卡片数（硬上限 3 张）。",
    )
    max_inject_chars: int = Field(
        default=600,
        ge=100,
        le=600,
        title="单次注入字数硬上限",
        description="单次召回注入 Speaker 的知识卡片总字符数上限（硬上限 600 字）。",
    )
    director_max_chars_per_card: int = Field(
        default=40,
        ge=16,
        le=80,
        title="场控单卡最大字数",
        description="Director 收到的精简知识卡（名字 + 释义第一句）单张字数上限。",
    )
    card_max_chars: int = Field(
        default=200,
        ge=40,
        le=500,
        title="卡片正文最大字数",
        description="kb_entity.card 持久化正文的最大字符数（默认 200 字）。",
    )
    kb_vector_shadow_only: bool = Field(
        default=True,
        title="向量召回仅影子追踪",
        description=(
            "PR2 默认开启：Layer 3 向量兜底只计算分数并记录 would_inject 影子 trace，"
            "不实际注入上下文；标定阈值后可关闭以正式生效。"
        ),
    )
    vector_min_score: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="向量召回最低余弦分数 (τ_kb)",
        description="Layer 3 向量召回命中所需的最低余弦相似度阈值。",
    )
    vector_min_margin: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="向量召回最小间隔 (δ_kb)",
        description="Layer 3 向量召回相对次优候选的最小分数差值。",
    )
    merge_vector_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="实体合并向量阈值 (τ_merge)",
        description="写入前实体解析通过向量候选触发 same_referent 合并的最低相似度。",
    )
    sticky_max_per_topic: int = Field(
        default=2,
        ge=0,
        le=5,
        title="话题粘性卡片上限",
        description="Layer 2 话题内存保留的最近命中 entity_id 数量（默认 2，0 关闭）。",
    )
    usage_min_users: int = Field(
        default=2,
        ge=1,
        le=20,
        title="用法推断最少独立群友数",
        description="渠道 A usage 轨转正所需的最少独立群友数（默认 2）。",
    )
    usage_min_days: int = Field(
        default=2,
        ge=1,
        le=30,
        title="用法推断最少跨日数",
        description="渠道 A usage 轨转正所需的最少不同 kb_day 数（默认 2）。",
    )
    learner_window_days: int = Field(
        default=7,
        ge=1,
        le=60,
        title="学习者排除窗口（天）",
        description="usage 轨排除近 N 天内对该词提问或表示不懂的学习者。",
    )
    web_min_users: int = Field(
        default=2,
        ge=1,
        le=20,
        title="Web 提炼最少触发人数",
        description="渠道 B 升级资格所需的最少不同触发人数（默认 2）。",
    )
    web_min_days: int = Field(
        default=2,
        ge=1,
        le=30,
        title="Web 提炼最少跨日数",
        description="渠道 B 升级资格所需的最少不同 kb_day 数（默认 2）。",
    )
    web_whitelist_domains: list[str] = Field(
        default_factory=lambda: list(DEFAULT_KB_WEB_WHITELIST_DOMAINS),
        title="权威来源白名单域名",
        description="渠道 B 命中任一白名单域名（且通过 same_referent）即可过质检。",
    )
    web_blacklist_domains: list[str] = Field(
        default_factory=lambda: list(DEFAULT_KB_WEB_BLACKLIST_DOMAINS),
        title="低质来源黑名单域名",
        description="渠道 B 排除的营销号/农场域名（如百家号、搜狐号等）。",
    )
    web_jaccard_threshold: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="Web 摘要去重 3-gram Jaccard 上限",
        description="非白名单来源间摘要字 3-gram Jaccard 必须严格小于该值。",
    )
    web_refresh_days: int = Field(
        default=30,
        ge=1,
        le=365,
        title="Web 卡片刷新周期（天）",
        description="web 卡片满 N 天且近期活跃时纳入刷新候选。",
    )
    web_active_window_days: int = Field(
        default=14,
        ge=1,
        le=90,
        title="Web 卡片活跃判定窗口（天）",
        description="web 卡片近 N 天内有新证据才触发到期刷新。",
    )
    gc_candidate_days: int = Field(
        default=14,
        ge=1,
        le=365,
        title="未转正候选过期天数",
        description="verified_at 为空的候选实体零新证据满 N 天后自动清理。",
    )
    gc_entity_days: int = Field(
        default=45,
        ge=1,
        le=730,
        title="普通卡片过期天数",
        description="非 manual 卡片零新证据满 N 天后自动清理。",
    )
    gc_evidence_days: int = Field(
        default=45,
        ge=1,
        le=730,
        title="证据记录保留天数",
        description="use/search/asked/anchor 证据保留天数；veto/shadow 永不自动清理。",
    )


LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class LoggingConfig(BaseModel):
    """Runtime logging, file rotation, and in-memory ring buffer settings."""

    model_config = ConfigDict(
        extra="forbid",
        title="运行日志配置",
        json_schema_extra={
            "description": "控制台输出、按体积轮转日志文件、内存环形缓冲与降噪配置。"
        },
    )

    level: LogLevel = Field(
        default="INFO",
        title="日志级别",
        description="全局运行日志最低输出级别（命令行 --log-level 优先覆盖此项）。",
    )
    console_enabled: bool = Field(
        default=True,
        title="启用控制台日志",
        description="是否将脱敏后的运行日志输出到标准错误流（stderr）。",
    )
    file_enabled: bool = Field(
        default=True,
        title="启用文件日志",
        description="是否将脱敏后的运行日志写入按体积自动轮转的本地日志文件。",
    )
    file_path: Path = Field(
        default=Path("data/logs/spectra.log"),
        title="日志文件路径",
        description="按体积轮转的运行日志文件路径（自动创建父目录）。",
    )
    max_bytes: int = Field(
        default=10_485_760,
        ge=1024,
        le=209_715_200,
        title="单日志文件大小上限（字节）",
        description=(
            "单个日志文件达到该字节数后触发轮转（默认 10 MiB，范围 1 KiB~200 MiB）。"
        ),
    )
    backup_count: int = Field(
        default=5,
        ge=1,
        le=30,
        title="日志历史备份份数",
        description="日志轮转后保留的旧日志文件数量（1~30）。",
    )
    ring_buffer_size: int = Field(
        default=1000,
        ge=100,
        le=10_000,
        title="内存日志缓冲条数",
        description="供 WebUI 实时查看的内存环形缓冲区最大保留日志条数（100~10000）。",
    )
    suppress_noisy_loggers: bool = Field(
        default=True,
        title="抑制高频第三方日志",
        description=(
            "非 DEBUG 级别下自动将 httpx、httpcore、hypercorn.access 降级为 WARNING。"
        ),
    )


class TraceConfig(BaseModel):
    """Structured JSONL trace logging configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="追踪日志配置",
        json_schema_extra={
            "description": "门控决策与大语言模型执行过程的结构化 JSONL 日志配置。"
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用追踪日志",
        description="是否将每次消息批次评估与模型执行遥测写入结构化 JSONL 日志。",
    )
    path: Path = Field(
        default=Path("data/traces.jsonl"),
        title="追踪日志文件路径",
        description="只追加写入的 JSONL 追踪日志文件路径。",
    )
    max_bytes: int = Field(
        default=20_971_520,
        ge=1024,
        le=524_288_000,
        title="追踪日志轮转上限（字节）",
        description=(
            "单个追踪日志文件达到该字节数后触发自动轮转"
            "（默认 20 MiB，范围 1 KiB~500 MiB）。"
        ),
    )
    backup_count: int = Field(
        default=5,
        ge=1,
        le=30,
        title="追踪日志备份份数",
        description="追踪日志轮转后保留的历史归档文件数量（1~30）。",
    )
    capture_payloads: bool = Field(
        default=True,
        title="采集完整调试载荷",
        description=(
            "开启后将每轮 Jev 原始输入输出、完整 LLM 上下文消息、工具调用明细与"
            "表情包选图载荷压缩存入 SQLite，供调试聊天室透视查看。"
        ),
    )
    payload_max_entries: int = Field(
        default=2000,
        ge=0,
        title="调试载荷最大保留条数",
        description=(
            "trace_payloads 表保留的最新轮次上限（0 表示不裁剪，用于离线回放全量留存），"  # noqa: E501
            "超出后自动淘汰最早记录以控制数据库体积。"
        ),
    )


WebSearchProvider = Literal[
    "tavily",
    "bocha",
    "brave",
    "firecrawl",
    "baidu_ai_search",
    "exa",
    "anysearch",
    "deepseek",
    "serpapi",
]


class WebSearchConfig(BaseModel):
    """AstrBot-aligned web search provider and API key rotation configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="联网搜索配置",
        json_schema_extra={
            "description": (
                "对齐 AstrBot 的 9 家联网搜索服务商选择、超时与多密钥轮询配置。"
            )
        },
    )

    enabled: bool = Field(
        default=False,
        title="启用联网搜索",
        description="开启后将为对话模型注册当前所选搜索服务商的联网搜索与网页抓取工具。",
    )
    provider: WebSearchProvider = Field(
        default="tavily",
        title="搜索服务商",
        description=(
            "当前启用的联网搜索后端，支持 Tavily、BoCha、Brave、Firecrawl、"
            "百度 AI 搜索、Exa、AnySearch、DeepSeek 与 SerpApi。"
        ),
    )
    timeout_sec: float = Field(
        default=30.0,
        gt=0.0,
        allow_inf_nan=False,
        title="搜索请求超时（秒）",
        description="联网搜索与网页抓取 HTTP 请求的超时时间（秒）。",
    )
    tavily_keys: list[str] = Field(
        default_factory=list,
        title="Tavily API 密钥列表",
        description="支持多密钥轮询与自动故障转移的 Tavily API Key 列表。",
    )
    bocha_keys: list[str] = Field(
        default_factory=list,
        title="BoCha 博查 API 密钥列表",
        description="支持多密钥轮询与自动故障转移的博查（BoCha）API Key 列表。",
    )
    brave_keys: list[str] = Field(
        default_factory=list,
        title="Brave Search API 密钥列表",
        description="支持轮询使用的 Brave Search 订阅令牌列表。",
    )
    firecrawl_keys: list[str] = Field(
        default_factory=list,
        title="Firecrawl API 密钥列表",
        description="支持多密钥轮询与自动故障转移的 Firecrawl API Key 列表。",
    )
    baidu_app_builder_key: str = Field(
        default="",
        title="百度千帆 AppBuilder 密钥",
        description="用于百度 AI 搜索的百度千帆 AppBuilder API Key。",
    )
    exa_keys: list[str] = Field(
        default_factory=list,
        title="Exa API 密钥列表",
        description="支持多密钥轮询与自动故障转移的 Exa API Key 列表。",
    )
    anysearch_keys: list[str] = Field(
        default_factory=list,
        title="AnySearch API 密钥列表",
        description="支持多密钥轮询的 AnySearch API Key 列表；留空则使用匿名模式。",
    )
    deepseek_keys: list[str] = Field(
        default_factory=list,
        title="DeepSeek API 密钥列表",
        description="用于 DeepSeek 搜索与网页抓取的轮询 API Key 列表。",
    )
    serpapi_keys: list[str] = Field(
        default_factory=list,
        title="SerpApi API 密钥列表",
        description="用于 Google 搜索引擎族的轮询 SerpApi API Key 列表。",
    )


class WebUIConfig(BaseModel):
    """Schema-driven configuration WebUI HTTP server settings."""

    model_config = ConfigDict(
        extra="forbid",
        title="配置台 WebUI 配置",
        json_schema_extra={
            "description": "本地 Schema 驱动配置台 HTTP 服务与访问令牌设置。"
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用配置台 WebUI",
        description="启动 Spectra-bot 时是否同时运行本地 WebUI 配置界面。",
    )
    host: str = Field(
        default="127.0.0.1",
        title="WebUI 监听地址",
        description=(
            "配置台 HTTP 服务绑定的监听主机地址"
            "（默认仅监听 127.0.0.1 本地回环以确保安全）。"
        ),
    )
    port: int = Field(
        default=6200,
        ge=1,
        le=65535,
        title="WebUI 监听端口",
        description="配置台 HTTP 服务监听的 TCP 端口号（1~65535）。",
    )
    auth_token: str = Field(
        default="",
        title="WebUI 访问令牌",
        description=(
            "可选的 Bearer 访问令牌，用于保护全部 /api/config* 接口；"
            "监听非本地地址时强烈建议设置。"
        ),
    )
    trust_proxy_headers: bool = Field(
        default=False,
        title="信任反向代理请求头",
        description=(
            "默认关闭以防止客户端伪造请求头；仅当 WebUI 监听本机或内网并运行在"
            "受信任的 HTTPS 反向代理（如 Cloudflare Tunnel / Nginx）后方时开启，"
            "用于识别 X-Forwarded-Proto 与 X-Forwarded-Host 避免跨协议 CSRF 误拦。"
        ),
    )


class StickerPromptsConfig(BaseModel):
    """Customizable prompts for sticker usage, VLM tagging, and Jev selection."""

    model_config = ConfigDict(
        extra="forbid",
        title="表情包提示词配置",
        json_schema_extra={
            "description": (
                "自定义对话配图使用指引、视觉打标与 Jev 候选精挑提示词"
                "（留空则回退内置默认值）。"
            )
        },
    )

    usage_system_prompt: str = Field(
        default=DEFAULT_STICKER_USAGE_PROMPT,
        title="对话配图指引提示词",
        description=(
            "注入对话系统提示词的表情包使用规则，指导模型按需输出 &&描述&& 标记。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 6},
    )
    tagging_prompt: str = Field(
        default=DEFAULT_STICKER_TAGGING_PROMPT,
        title="表情包视觉打标提示词",
        description="导入或同步表情包时发送给视觉模型的结构化 JSON 打标提示词。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 8},
    )
    jev_select_instructions: str = Field(
        default=DEFAULT_STICKER_JEV_SELECT_INSTRUCTIONS,
        title="Jev 表情精挑指令",
        description="调用 Jev 从召回候选表情中择优选择时的判断指令。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    jev_none_criteria: str = Field(
        default=DEFAULT_STICKER_JEV_NONE_CRITERIA,
        title="Jev 放弃配图判据",
        description="调用 Jev 精挑候选表情时，判定选择 none（不配图）的参考标准。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )


class StickerConfig(BaseModel):
    """Sticker library, recall, cooldown, Jev selection, and sync settings."""

    model_config = ConfigDict(
        extra="forbid",
        title="表情包配置",
        json_schema_extra={
            "description": "本地表情包库路径、召回阈值、冷却降权、Jev 精挑与同步设置。"
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用表情包系统",
        description="是否启用本地表情包检索、配图标记解析与出站表情发送功能。",
    )
    storage_dir: Path = Field(
        default=Path("data/stickers"),
        title="表情包本地存储目录",
        description="本地持久化保存表情包原始图片文件的目录路径。",
    )
    send_probability: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="图文回复配图触发概率",
        description=(
            "带文字回复附加表情包时的触发概率（0~1）；"
            "仅发纯表情包且无文字时始终绕过该概率门控直接发送。"
        ),
    )
    recall_top_k: int = Field(
        default=24,
        ge=1,
        le=32,
        title="向量召回候选数",
        description=(
            "大表情库触发向量召回时保留送入精挑或发送的最大候选数量（1~32，默认 24）。"
        ),
    )
    min_similarity: float = Field(
        default=0.20,
        ge=-1.0,
        le=1.0,
        allow_inf_nan=False,
        title="召回最低相关度阈值",
        description="表情初筛保留候选所需的最低混合相关度分数（-1.0~1.0）。",
    )
    cooldown_seconds: int = Field(
        default=600,
        ge=0,
        title="单张表情重复发送冷却（秒）",
        description="同一张表情包在发送后进入降权冷却期的持续秒数（0 表示不冷却）。",
    )
    cooldown_min_factor: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="冷却期最低降权系数",
        description="表情刚发送完毕时的最低分数乘数，随后随冷却时间线性恢复至 1.0。",
    )
    jev_select_enabled: bool = Field(
        default=True,
        title="启用 Jev 候选精挑",
        description=(
            "开启后由 Jev 结合对话上下文与回复内容从召回候选中精挑最贴切的表情。"
        ),
    )
    max_stickers_per_turn: int = Field(
        default=1,
        ge=1,
        le=3,
        title="单轮最多发送表情数",
        description="单次回复中最多解析并发送的表情包数量上限（1~3）。",
    )
    inject_system_prompt: bool = Field(
        default=True,
        title="自动注入表情使用提示词",
        description="当当前会话存在可用表情包时，自动向系统提示词追加表情使用指南。",
    )
    prompt_nudge_enabled: bool = Field(
        default=True,
        title="启用动态配图轻推",
        description=(
            "开启后，在群聊满足冷却轮次且意图适合时，"
            "按抽签概率向动态尾段提醒追加一行可选配图轻提示。"
        ),
    )
    prompt_nudge_cooldown_turns: int = Field(
        default=2,
        ge=0,
        le=50,
        title="动态配图轻推冷却轮数",
        description=(
            "距上次实际选中发出贴纸至少间隔多少轮纯文字回复后，才允许再次轻推（0~50）。"
        ),
    )
    prompt_nudge_probability: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="动态配图轻推抽签概率",
        description="满足冷却与意图条件时，触发动态尾段配图轻提示的概率（0~1）。",
    )
    sync_qq_favorites_on_start: bool = Field(
        default=False,
        title="连接后自动同步 QQ 收藏表情",
        description=(
            "NapCat 成功连接并识别机器人 QQ 号后，后台自动拉取并入库 QQ 收藏表情。"
        ),
    )
    sync_qq_favorites_count: int = Field(
        default=64,
        ge=1,
        le=500,
        title="同步 QQ 收藏表情上限",
        description="单次从 NapCat 拉取 QQ 收藏表情的最大数量（1~500）。",
    )
    allow_collect_tool: bool = Field(
        default=True,
        title="启用主动心动收藏表情工具",
        description=(
            "是否向对话模型暴露 collect_sticker 工具，"
            "允许 Bot 主动收藏戳中笑点或贴合人设的表情包。"
        ),
    )
    auto_collect_popular_enabled: bool = Field(
        default=True,
        title="启用群聊高频共识自动收藏",
        description=(
            "开启后，群聊中同时满足「不同发言人数」与「总出现次数」门槛的表情包"
            "将由 Jev 轻量审核并自动收藏；关闭时仍继续统计群聊热门榜。"
        ),
    )
    auto_collect_popular_min_speakers: int = Field(
        default=2,
        ge=1,
        le=50,
        title="高频收藏不同发言人门槛",
        description="同一张表情需至少被多少位不同群友发送（≥1，需同时满足总出现次数门槛）。",
    )
    auto_collect_popular_min_count: int = Field(
        default=3,
        ge=1,
        le=100,
        title="高频收藏总出现次数门槛",
        description="同一张表情需累计出现至少多少次（≥1，需同时满足不同发言人门槛）。",
    )
    auto_collect_allow_meme: bool = Field(
        default=False,
        title="自动收藏允许梗图（meme）",
        description=(
            "默认仅收藏 sticker 类别表情包；开启后允许一并收藏视觉分类为 meme 的梗图。"
        ),
    )
    auto_collect_require_review: bool = Field(
        default=False,
        title="自动收藏入库需人工审核",
        description=(
            "默认关闭（收藏后立即启用，不喜欢在 WebUI 删除即永久拉黑）；"
            "开启后入库先置为禁用待审。"
        ),
    )
    auto_collect_scope: Literal["global", "group"] = Field(
        default="global",
        title="自动收藏归属范围",
        description="自动收藏的表情默认进入全局库（global，全群通用），也可切换为仅当前群可见（group）。",
    )
    auto_collect_max_bytes: int = Field(
        default=3 * 1024 * 1024,
        ge=1024,
        le=20 * 1024 * 1024,
        title="自动收藏单图大小上限（字节）",
        description="自动收藏允许的单张图片最大字节数，默认 3 MiB。",
    )
    max_auto_stickers: int = Field(
        default=100,
        ge=1,
        le=5000,
        title="自动收藏池容量上限",
        description="自动收藏表情包（未锁定）的最大保留数量，超出后按活跃分确定性淘汰旧图。",
    )
    auto_collect_evict_grace_days: int = Field(
        default=7,
        ge=0,
        le=365,
        title="自动收藏淘汰宽限期（天）",
        description="新自动收藏的表情在该天数内免受自动淘汰保护，默认 7 天。",
    )
    auto_collect_cooldown_seconds: int = Field(
        default=1800,
        ge=0,
        le=86400,
        title="自动收藏冷却时间（秒）",
        description=(
            "主动收集与高频收集的冷却节流间隔秒数，默认 1800 秒（30 分钟），"
            "0 表示不限冷却。"
        ),
    )
    auto_collect_daily_limit: int = Field(
        default=10,
        ge=0,
        le=100,
        title="每日自动新增表情包上限",
        description=(
            "每天（按本地自然日 00:00 重置）最多自动新增的表情包总数"
            "（AI 主动收藏与群友高频共识共享额度）；当天手动删除不退还当日额度，"
            "0 表示不限制（0~100）。"
        ),
    )
    dhash_hamming_threshold: int = Field(
        default=6,
        ge=0,
        le=64,
        title="静态表情感知哈希去重阈值",
        description=(
            "静态表情 64 位 dHash 汉明距离小于等于该值时视为重复图跳过（0~64）。"
        ),
    )
    prompts: StickerPromptsConfig = Field(
        default_factory=StickerPromptsConfig,
        title="高级表情包提示词",
        description="折叠高级项：自定义对话配图指引、视觉打标与 Jev 精挑提示词。",
        json_schema_extra={"x_collapsed": True},
    )


class PokeConfig(BaseModel):
    """Bidirectional QQ poke handling, loop guard, and outbound tool settings."""

    model_config = ConfigDict(
        extra="forbid",
        title="拍一拍互动配置",
        json_schema_extra={
            "description": (
                "群聊与私聊收到拍一拍的响应策略、互拍防死循环与主动拍一拍工具配置。"
            )
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用拍一拍互动",
        description="是否响应收到的 QQ 拍一拍通知并允许双向拍一拍互动。",
    )
    reverse_poke_probability: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="收到拍一拍直接反拍概率",
        description="收到指向机器人的拍一拍时，直接调用反拍而跳过大语言模型回复的概率（0~1）。",
    )
    llm_reply_on_poke: bool = Field(
        default=True,
        title="未直接反拍时交由模型回复",
        description="未命中直接反拍时，是否将拍一拍事件写入上下文并交由对话模型自然回复。",
    )
    inbound_cooldown_sec: float = Field(
        default=15.0,
        ge=0.0,
        allow_inf_nan=False,
        title="同用户拍一拍响应冷却（秒）",
        description="同一会话内对同一用户连续拍一拍的响应冷却时间（秒）。",
    )
    trace_ttl_sec: float = Field(
        default=30.0,
        gt=0.0,
        allow_inf_nan=False,
        title="防互拍死循环追踪窗口（秒）",
        description="统计机器人向同一对象主动或反拍次数的滑动追踪窗口时长（秒）。",
    )
    max_mutual_pokes: int = Field(
        default=2,
        ge=1,
        le=10,
        title="追踪窗口最大互拍轮数",
        description="追踪窗口内向同一用户发出拍一拍达到该次数后，忽略其后续拍一拍以防互拍死循环（1~10）。",
    )
    enable_send_poke_tool: bool = Field(
        default=True,
        title="开放 Agent 主动拍一拍工具",
        description=(
            "开启后向对话模型暴露 send_poke 工具，允许其在单轮内主动拍一拍用户一次。"
        ),
    )


class ProactivePromptsConfig(BaseModel):
    """Customizable prompt templates for proactive private check-ins."""

    model_config = ConfigDict(
        extra="forbid",
        title="主动私聊提示词配置",
        json_schema_extra={
            "description": (
                "自定义主动私聊探头触发时的系统提醒提示词模板（留空则回退内置默认值）。"
            )
        },
    )

    proactive_turn_prompt: str = Field(
        default=DEFAULT_PROACTIVE_TURN_PROMPT,
        title="主动私聊触发提示词",
        description=(
            "触发主动私聊时附加的临时提示词模板，支持 {now_str}、"
            "{unanswered_count}、{max_unanswered} 占位符。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 6},
    )


class ProactiveConfig(BaseModel):
    """Proactive private chat check-in scheduler configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="主动私聊配置",
        json_schema_extra={
            "description": (
                "定时主动私聊探头的目标用户、勿扰时段、随机间隔与防骚扰上限配置。"
            )
        },
    )

    enabled: bool = Field(
        default=False,
        title="启用主动私聊",
        description="是否开启后台定时主动私聊探头功能（默认关闭，需手动开启）。",
    )
    include_owner: bool = Field(
        default=True,
        title="自动包含主人 QQ",
        description="开启后自动将访问控制中的主人 QQ 号纳入主动私聊目标列表。",
    )
    target_users: list[str] = Field(
        default_factory=list,
        title="额外目标用户 QQ 列表",
        description="除主人外需要开启主动私聊探头的额外用户 QQ 号列表。",
    )
    quiet_hours_start: int = Field(
        default=0,
        ge=0,
        le=23,
        title="勿扰开始小时（0~23）",
        description="本地时区下主动私聊勿扰时段的开始整点小时（支持跨午夜，与结束小时相同则关闭勿扰）。",
    )
    quiet_hours_end: int = Field(
        default=8,
        ge=0,
        le=23,
        title="勿扰结束小时（0~23）",
        description=(
            "本地时区下主动私聊勿扰时段的结束整点小时"
            "（左闭右开，如 0 到 8 表示 00:00~07:59 勿扰）。"
        ),
    )
    min_interval_minutes: int = Field(
        default=45,
        ge=1,
        le=10080,
        title="最短触发间隔（分钟）",
        description="相邻两次主动私聊探头之间的最短随机等待时间（分钟，1~10080）。",
    )
    max_interval_minutes: int = Field(
        default=240,
        ge=1,
        le=10080,
        title="最长触发间隔（分钟）",
        description="相邻两次主动私聊探头之间的最长随机等待时间（分钟，需大于等于最短间隔）。",
    )
    idle_before_trigger_minutes: int = Field(
        default=30,
        ge=0,
        le=10080,
        title="用户静默前置时长（分钟）",
        description="用户最后一次私聊发言后至少经过多少分钟无新消息，才允许触发主动私聊。",
    )
    max_unanswered: int = Field(
        default=3,
        ge=1,
        le=20,
        title="连续未回复上限",
        description="连续主动发送达到该次数且用户仍未回复后暂停打扰，直到用户再次私聊回复（1~20）。",
    )
    tick_interval_sec: float = Field(
        default=60.0,
        gt=0.0,
        allow_inf_nan=False,
        title="调度轮询间隔（秒）",
        description="后台主动私聊调度器每次巡检的等待间隔秒数（必须大于 0）。",
    )
    prompts: ProactivePromptsConfig = Field(
        default_factory=ProactivePromptsConfig,
        title="高级主动私聊提示词",
        description="折叠高级项：自定义主动私聊触发时的提示词模板。",
        json_schema_extra={"x_collapsed": True},
    )

    @field_validator("target_users")
    @classmethod
    def _normalize_target_users(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for item in value:
            cleaned = str(item).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                normalized.append(cleaned)
        return normalized

    @model_validator(mode="after")
    def _validate_interval_bounds(self) -> ProactiveConfig:
        if self.max_interval_minutes < self.min_interval_minutes:
            raise ValueError(
                "max_interval_minutes must be greater than or equal to "
                "min_interval_minutes."
            )
        return self


class DiaryPromptsConfig(BaseModel):
    """Customizable prompt templates for multi-session diary generation."""

    model_config = ConfigDict(
        extra="forbid",
        title="日记提示词配置",
        json_schema_extra={
            "description": (
                "自定义日记价值打分、单会话子代理笔记与总编监督汇总提示词"
                "（留空则回退内置默认值）。"
            )
        },
    )

    jev_worth_instructions: str = Field(
        default=DEFAULT_DIARY_JEV_WORTH_INSTRUCTIONS,
        title="Jev 日记价值判断指令",
        description=(
            "单次批量评估会话是否值得写入今日日记的指令模板，支持 {index} 占位符。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 3},
    )
    jev_worth_true: str = Field(
        default=DEFAULT_DIARY_JEV_WORTH_TRUE,
        title="Jev 值得记录判定标准",
        description="会话值得纳入今日日记的正例判定条件。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 2},
    )
    jev_worth_false: str = Field(
        default=DEFAULT_DIARY_JEV_WORTH_FALSE,
        title="Jev 跳过记录判定标准",
        description="会话属于琐碎寒暄或噪音、不值得写入今日日记的反例判定条件。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 2},
    )
    subagent_session_prompt: str = Field(
        default=DEFAULT_DIARY_SUBAGENT_SESSION_PROMPT,
        title="单会话子代理笔记提示词",
        description="指导单会话子代理按人设口吻输出结构化 JSON 会话笔记的提示词。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 6},
    )
    supervisor_summary_prompt: str = Field(
        default=DEFAULT_DIARY_SUPERVISOR_SUMMARY_PROMPT,
        title="总编监督汇总提示词",
        description=(
            "指导总编代理综合加权会话笔记生成公开日记、私密心事与主人早报的提示词。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 8},
    )


class DiaryConfig(BaseModel):
    """Multi-session weighted supervisor diary kernel configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="多会话日记配置",
        json_schema_extra={
            "description": (
                "每日凌晨跨日结算、加权子代理/总编日记生成、遗忘曲线印象与早报推送配置。"
            )
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用每日日记系统",
        description="是否启用后台每日多会话日记生成、模糊印象注入与日记查询工具。",
    )
    settle_hour: int = Field(
        default=4,
        ge=0,
        le=23,
        title="日记跨日结算小时（0~23）",
        description=(
            "本地时区下每日日记的切分整点小时（默认凌晨 4 点，使深夜聊天归入前一日）。"
        ),
    )
    settle_minute: int = Field(
        default=0,
        ge=0,
        le=59,
        title="日记跨日结算分钟（0~59）",
        description="本地时区下每日日记的切分分钟数（0~59）。",
    )
    samples_per_hour: int = Field(
        default=4,
        ge=1,
        le=30,
        title="每小时均匀采样条数",
        description="构造单会话每日摘要时，每个小时桶最多均匀采样的用户消息条数（1~30）。",
    )
    max_digest_chars: int = Field(
        default=6000,
        ge=500,
        le=30000,
        title="单会话摘要最大字符数",
        description="送入子代理的单会话每日对话摘要最大长度字符数（500~30000）。",
    )
    min_user_messages: int = Field(
        default=3,
        ge=1,
        le=50,
        title="普通会话最低用户消息数",
        description=(
            "非主人私聊会话纳入今日日记候选所需的最少用户消息条数"
            "（主人私聊仅需 1 条）。"
        ),
    )
    jev_worth_threshold: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="Jev 日记价值阈值",
        description="会话进入子代理摘要的最低价值分阈值（0~1，主人私聊始终豁免）。",
    )
    owner_weight_bonus: float = Field(
        default=0.35,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
        title="主人参与权重加成",
        description="包含主人发言或主人私聊会话在日记汇总排序中获得的额外权重加成（0~2）。",
    )
    private_weight_bonus: float = Field(
        default=0.20,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
        title="私聊会话权重加成",
        description="一对一私聊会话相比群聊在日记汇总排序中获得的额外权重加成（0~2）。",
    )
    max_sessions_per_day: int = Field(
        default=12,
        ge=1,
        le=50,
        title="每日最多纳入会话数",
        description="按动态权重降序截断后，单日最多交由子代理处理的会话数量（1~50）。",
    )
    subagent_concurrency: int = Field(
        default=3,
        ge=1,
        le=10,
        title="子代理并发上限",
        description="同时并行执行单会话子代理日记笔记生成的最大协程数（1~10）。",
    )
    catchup_days: int = Field(
        default=3,
        ge=0,
        le=14,
        title="停机补写回溯天数",
        description="重启后最多向前补写多少个已结束日记日（受首次启动日期保护，0~14）。",
    )
    push_brief_to_owner: bool = Field(
        default=True,
        title="向主人推送昨日早报",
        description="是否在每日指定时间将昨日日记生成的主人简报私聊发送给主人 QQ。",
    )
    push_brief_hour: int = Field(
        default=8,
        ge=0,
        le=23,
        title="主人早报推送小时（0~23）",
        description="本地时区下每日向主人推送昨日日记简报的整点小时（0~23）。",
    )
    push_brief_minute: int = Field(
        default=30,
        ge=0,
        le=59,
        title="主人早报推送分钟（0~59）",
        description="本地时区下每日向主人推送昨日日记简报的分钟数（0~59）。",
    )
    inject_fuzzy_impression: bool = Field(
        default=True,
        title="注入近期日记模糊印象",
        description="是否在对话系统提示词中按遗忘曲线注入近期的日记模糊印象。",
    )
    fuzzy_recall_days: int = Field(
        default=14,
        ge=1,
        le=60,
        title="模糊印象回溯天数",
        description="遗忘曲线模糊印象最多向前回溯多少天的日记记录（1~60）。",
    )
    enable_read_diary_tool: bool = Field(
        default=True,
        title="开放 Agent 翻看日记工具",
        description=(
            "是否向对话模型暴露 read_diary 工具以按日期查阅日记（严格遵守隐私隔离）。"
        ),
    )
    tick_interval_sec: float = Field(
        default=60.0,
        gt=0.0,
        allow_inf_nan=False,
        title="调度轮询间隔（秒）",
        description=(
            "后台日记调度器每次检查跨日结算与早报推送的间隔秒数（必须大于 0）。"
        ),
    )
    prompts: DiaryPromptsConfig = Field(
        default_factory=DiaryPromptsConfig,
        title="高级日记提示词",
        description="折叠高级项：自定义 Jev 价值打分、子代理与总编日记提示词。",
        json_schema_extra={"x_collapsed": True},
    )


class SignaturePromptsConfig(BaseModel):
    """Customizable prompt templates for QQ personal signature generation."""

    model_config = ConfigDict(
        extra="forbid",
        title="个性签名提示词配置",
        json_schema_extra={
            "description": "自定义日记结算后自动提炼 QQ 个性签名的提示词模板。"
        },
    )

    diary_signature_prompt: str = Field(
        default=DEFAULT_DIARY_SIGNATURE_PROMPT,
        title="日记提炼签名提示词",
        description=(
            "将今日心情与公开日记提炼为单行 QQ 个性签名的提示词，"
            "支持 {max_length} 占位符。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 6},
    )


class SignatureConfig(BaseModel):
    """QQ personal signature auto-update and tool quota configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="个性签名配置",
        json_schema_extra={
            "description": (
                "日记联动自动更新 QQ 个性签名与 Agent 修改签名的每日限额配置。"
            )
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用个性签名管理",
        description="是否启用 QQ 个性签名自动联动更新与 Agent 修改签名工具。",
    )
    update_after_diary: bool = Field(
        default=True,
        title="日记结算后自动更新签名",
        description=(
            "是否在每日日记生成完成后，仅依据公开日记与心情自动提炼并更新 QQ 签名。"
        ),
    )
    max_length: int = Field(
        default=30,
        ge=4,
        le=80,
        title="个性签名最大字数",
        description="QQ 个性签名清洗截断后的最大字符数限制（4~80）。",
    )
    enable_set_signature_tool: bool = Field(
        default=True,
        title="开放 Agent 修改签名工具",
        description=(
            "是否向对话模型暴露 set_signature 工具，允许其在单轮内主动修改 QQ 签名。"
        ),
    )
    daily_self_limit: int = Field(
        default=2,
        ge=0,
        le=20,
        title="普通对话每日自改上限",
        description=(
            "非主人触发时机器人每天通过工具主动修改个签的最大次数（0 表示禁止）。"
        ),
    )
    daily_owner_limit: int = Field(
        default=10,
        ge=0,
        le=50,
        title="主人触发每日修改上限",
        description=(
            "主人要求或触发时机器人每天通过工具修改个签的最大次数（0 表示禁止）。"
        ),
    )
    prompts: SignaturePromptsConfig = Field(
        default_factory=SignaturePromptsConfig,
        title="高级个性签名提示词",
        description="折叠高级项：自定义日记自动提炼 QQ 个性签名的提示词模板。",
        json_schema_extra={"x_collapsed": True},
    )


class AffinityConfig(BaseModel):
    """Pure behavioral-layer user affinity configuration."""

    model_config = ConfigDict(
        extra="forbid",
        title="好感度配置",
        json_schema_extra={
            "description": (
                "纯行为层好感度档位参数配置：仅影响回复意愿、拍一拍回拍概率与"
                "主动私聊频率，绝不注入主对话模型提示词。"
            )
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用好感度行为联动",
        description="是否在门控、拍一拍、主动私聊与每日画像结算中启用好感度系统。",
    )
    min_score: int = Field(
        default=0,
        ge=0,
        title="最低好感度分值",
        description="好感度分值下限（默认 0）。",
    )
    max_score: int = Field(
        default=120,
        ge=1,
        title="最高好感度分值",
        description="好感度分值上限（默认 120）。",
    )
    default_score: int = Field(
        default=20,
        ge=0,
        title="默认初始好感度",
        description="未建档普通用户的默认好感度分值（默认 20，对应路人档）。",
    )
    max_daily_delta: int = Field(
        default=3,
        ge=0,
        le=20,
        title="单次结算最大波动",
        description=(
            "每日画像综合结算时单次好感度变化绝对值上限（默认 3，即 [-3, +3]）。"
        ),
    )
    estranged_avoid_direct_prob: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        title="疏离态直接唤醒回避概率",
        description=(
            "疏离档（[0, 15)）用户直接 @Bot 或私聊时的已读不回概率（0.0 ~ 1.0）。"
        ),
    )
    owner_default_score: int = Field(
        default=120,
        ge=0,
        title="主人默认好感度",
        description="主人 QQ 在未手动覆写时的默认好感度分值（默认 120，对应信赖档）。",
    )
    owner_auto_lock: bool = Field(
        default=True,
        title="主人自动锁定好感度",
        description="主人未在 WebUI 显式手动解锁时，自动锁定为主人默认分值且永不回避。",
    )
    jev_threshold_offsets: dict[str, float] = Field(
        default_factory=lambda: {
            "estranged": 1.0,
            "stranger": 0.0,
            "familiar": -0.05,
            "close": -0.10,
            "trusted": -0.15,
        },
        title="各档位 Jev 门槛偏移",
        description="各好感度档位对群聊 Jev 主动回复阈值的加减偏移（负值更愿意接话）。",
    )
    active_reply_multipliers: dict[str, float] = Field(
        default_factory=lambda: {
            "estranged": 0.0,
            "stranger": 1.0,
            "familiar": 1.25,
            "close": 1.5,
            "trusted": 1.8,
        },
        title="各档位概率回退倍率",
        description="非 Jev 概率回退模式下各档位对主动回复概率的乘数倍率。",
    )
    poke_reverse_multipliers: dict[str, float] = Field(
        default_factory=lambda: {
            "estranged": 0.0,
            "stranger": 1.0,
            "familiar": 1.3,
            "close": 1.7,
            "trusted": 2.2,
        },
        title="各档位回拍概率倍率",
        description="拍一拍互动中各档位对顺手回拍基础概率的乘数倍率。",
    )
    proactive_interval_multipliers: dict[str, float] = Field(
        default_factory=lambda: {
            "estranged": 0.0,
            "stranger": 1.0,
            "familiar": 0.85,
            "close": 0.70,
            "trusted": 0.55,
        },
        title="各档位主动私聊间隔倍率",
        description=(
            "主动私聊调度中各档位对间隔时间的乘数倍率"
            "（<=0 表示不主动搭话，越小越频繁）。"
        ),
    )
    proactive_auto_include_min_tier: Literal[
        "", "estranged", "stranger", "familiar", "close", "trusted"
    ] = Field(
        default="",
        title="自动纳入主动私聊最低档位",
        description=(
            "留空表示不自动扩容主动私聊名单；填如 close 时可将达到亲近及以上的"
            "已知用户自动纳入候选（仍受黑白名单、勿扰时段与未回复上限约束）。"
        ),
    )

    @model_validator(mode="after")
    def _validate_score_bounds(self) -> AffinityConfig:
        if self.min_score > self.max_score:
            raise ValueError("affinity.min_score must be <= affinity.max_score.")
        if not (self.min_score <= self.default_score <= self.max_score):
            raise ValueError(
                "affinity.default_score must be within [min_score, max_score]."
            )
        if not (self.min_score <= self.owner_default_score <= self.max_score):
            raise ValueError(
                "affinity.owner_default_score must be within [min_score, max_score]."
            )
        return self


_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


def parse_hhmm(value: str) -> tuple[int, int]:
    """Validate and parse a strict 24-hour ``HH:MM`` string (``00:00``–``23:59``)."""
    if not isinstance(value, str):
        raise ValueError("时间字段必须为 HH:MM 格式的字符串。")
    cleaned = value.strip()
    if not _HHMM_RE.match(cleaned):
        raise ValueError(
            f"无效时间格式 {value!r}：必须为 24 小时制 HH:MM（00:00–23:59）。"
        )
    hour_str, minute_str = cleaned.split(":", 1)
    return int(hour_str), int(minute_str)


def is_time_in_window(
    now: datetime | None,
    start_time: str,
    end_time: str,
) -> bool:
    """Return whether ``now`` falls within ``[start_time, end_time)``.

    Uses local wall-clock ``datetime.now()`` when ``now`` is ``None``.
    Supports both same-day windows (e.g. ``03:45``–``08:00``) and overnight
    windows crossing midnight (e.g. ``23:30``–``07:30``). When
    ``start_time == end_time``, returns ``False``.
    """
    start_h, start_m = parse_hhmm(start_time)
    end_h, end_m = parse_hhmm(end_time)
    start_min = start_h * 60 + start_m
    end_min = end_h * 60 + end_m
    if start_min == end_min:
        return False
    dt = datetime.now() if now is None else now
    cur_min = dt.hour * 60 + dt.minute
    if start_min < end_min:
        return start_min <= cur_min < end_min
    return cur_min >= start_min or cur_min < end_min


class SleepConfig(BaseModel):
    """Human-like sleep quiet window and nightly group context reset settings."""

    model_config = ConfigDict(
        extra="forbid",
        title="拟人化睡眠与深夜清盘",
        json_schema_extra={
            "description": (
                "配置机器人的拟人化睡眠静默时段（0 Token 零模型调用，消息照常留档）"
                "以及每日深夜固定清理所有群聊工作上下文的时间。"
            )
        },
    )

    enabled: bool = Field(
        default=True,
        title="启用拟人化睡眠时段",
        description="开启后在睡眠时段内暂停响应与模型调用（入站消息仍会静默写入数据库留档）。",
    )
    start_time: str = Field(
        default="03:45",
        title="入睡时间（HH:MM）",
        description=(
            "每日进入睡眠静默时段的本地时间（24 小时制 00:00–23:59，支持跨午夜）。"
        ),
    )
    end_time: str = Field(
        default="08:00",
        title="醒来时间（HH:MM）",
        description=(
            "每日结束睡眠静默时段的本地时间（24 小时制 00:00–23:59，"
            "严格左闭右开 [start, end)；若与入睡时间相同则视为不拦截）。"
        ),
    )
    block_private: bool = Field(
        default=True,
        title="睡眠期间同步暂停私聊",
        description="开启后睡眠时段内同样静默拦截私聊消息（默认开启，实现全静默睡眠）。",
    )
    allow_owner_private: bool = Field(
        default=False,
        title="睡眠期间放行主人私聊",
        description=(
            "当「睡眠期间同步暂停私聊」开启时，是否豁免主人 QQ 的私聊消息（默认关闭）。"
        ),
    )
    nightly_context_reset_enabled: bool = Field(
        default=True,
        title="启用每日深夜群聊清盘",
        description=(
            "开启后每日在指定深夜时间固定结案并清空所有群聊的工作上下文"
            "（不影响私聊，也不删除历史消息），便于次日以全新上下文和最新画像开盘。"
        ),
    )
    nightly_context_reset_time: str = Field(
        default="03:45",
        title="深夜群聊清盘时间（HH:MM）",
        description=(
            "每日固定清理所有群聊上下文并触发最后一次记忆沉淀的时间"
            "（默认 03:45，早于 04:00 每日画像合成）。"
        ),
    )
    goodnight_enabled: bool = Field(
        default=True,
        title="睡前向热聊群自然道晚安",
        description=(
            "开启后在入睡时间前几分钟，仅向近期正在双向热聊的群聊自然说一句晚安，"
            "说完后该群即刻提前进入今夜睡眠态，不再被后续道晚安回复唤醒。"
        ),
    )
    goodnight_lead_minutes: int = Field(
        default=3,
        ge=1,
        le=15,
        title="睡前道晚安提前分钟数",
        description=(
            "在入睡时间（start_time）之前提前多少分钟触发自然道晚安"
            "（1–15 分钟，默认 3 分钟）。"
        ),
    )

    @field_validator("start_time", "end_time", "nightly_context_reset_time")
    @classmethod
    def _validate_hhmm(cls, value: str) -> str:
        hour, minute = parse_hhmm(value)
        return f"{hour:02d}:{minute:02d}"

    def is_in_sleep_window(self, now: datetime | None = None) -> bool:
        """Return whether ``now`` (local time if omitted) is inside the sleep window."""
        if not self.enabled:
            return False
        return is_time_in_window(now, self.start_time, self.end_time)

    def goodnight_sleep_date(
        self,
        now: datetime | None = None,
        *,
        require_enabled: bool = True,
    ) -> str | None:
        """Return the ``YYYY-MM-DD`` sleep cycle date if ``now`` is in the lead window.

        The lead window is strictly half-open
        ``[sleep_start - goodnight_lead_minutes, sleep_start)`` in local time.
        Cross-midnight windows (e.g. ``start_time="00:02"`` with ``lead=5``,
        spanning ``23:57`` on day D-1 through ``00:01`` on day D) consistently
        attribute to ``sleep_start``'s calendar date (day D).
        """
        if not self.enabled:
            return None
        if require_enabled and not self.goodnight_enabled:
            return None
        sh, sm = parse_hhmm(self.start_time)
        eh, em = parse_hhmm(self.end_time)
        if (sh, sm) == (eh, em):
            return None
        current = now if now is not None else datetime.now().astimezone()
        if self.is_in_sleep_window(current):
            return None
        lead = timedelta(minutes=int(self.goodnight_lead_minutes))
        for day_offset in (0, 1):
            d = current.date() + timedelta(days=day_offset)
            sleep_start = datetime(
                d.year, d.month, d.day, sh, sm, tzinfo=current.tzinfo
            )
            if sleep_start - lead <= current < sleep_start:
                return sleep_start.strftime("%Y-%m-%d")
        return None

    def seconds_until_next_goodnight(self, now: datetime) -> float | None:
        """Compute seconds until the next bedtime goodnight trigger instant."""
        if not self.enabled or not self.goodnight_enabled:
            return None
        sh, sm = parse_hhmm(self.start_time)
        eh, em = parse_hhmm(self.end_time)
        if (sh, sm) == (eh, em):
            return None
        now_ts = now.timestamp()
        lead = timedelta(minutes=int(self.goodnight_lead_minutes))
        for day_offset in (0, 1, 2):
            d = now.date() + timedelta(days=day_offset)
            sleep_start = datetime(d.year, d.month, d.day, sh, sm, tzinfo=now.tzinfo)
            trigger_dt = sleep_start - lead
            if trigger_dt.timestamp() > now_ts:
                return max(1.0, trigger_dt.timestamp() - now_ts)
        return None

    def should_sleep_block(
        self,
        chat_type: str,
        is_owner: bool = False,
        now: datetime | None = None,
    ) -> bool:
        """Return whether an inbound message/poke should be sleep-blocked."""
        if not self.is_in_sleep_window(now):
            return False
        if chat_type == "private":
            if not self.block_private:
                return False
            if is_owner and self.allow_owner_private:
                return False
            return True
        return True


def last_completed_sleep_end_ts(
    sleep_cfg: SleepConfig,
    now_ts: int | float,
    tz: tzinfo | str,
) -> int | None:
    """Return Unix timestamp of the most recently completed sleep window end.

    Pure deterministic function of ``(sleep_cfg, now_ts, tz)`` — never calls
    ``time.time()`` so virtual-clock replay and unit tests are 100% reproducible.
    Returns ``None`` when sleep is disabled or ``start_time == end_time``.
    Works identically for same-day windows (e.g. ``03:45``–``08:00``) and
    overnight windows (e.g. ``23:30``–``07:30``): if ``now_ts`` is at or after
    today's ``end_time`` in ``tz``, returns today's ``end_time``; otherwise
    returns yesterday's ``end_time``.
    """
    if not sleep_cfg.enabled:
        return None
    sh, sm = parse_hhmm(sleep_cfg.start_time)
    eh, em = parse_hhmm(sleep_cfg.end_time)
    if (sh, sm) == (eh, em):
        return None
    tz_obj = ZoneInfo(tz) if isinstance(tz, str) else tz
    now_dt = datetime.fromtimestamp(float(now_ts), tz=tz_obj)
    end_dt = datetime(now_dt.year, now_dt.month, now_dt.day, eh, em, tzinfo=tz_obj)
    if float(now_ts) < end_dt.timestamp():
        prev_day = now_dt.date() - timedelta(days=1)
        end_dt = datetime(
            prev_day.year, prev_day.month, prev_day.day, eh, em, tzinfo=tz_obj
        )
    return int(end_dt.timestamp())


class DirectorConfig(BaseModel):
    """Group-chat concurrent topic pool & single-shot Director engine config."""

    model_config = ConfigDict(
        extra="forbid",
        title="群聊场控配置",
        json_schema_extra={
            "description": (
                "群聊并发话题池与单次结构化场控决策引擎配置（群聊常驻启用，不影响私聊）。"
            )
        },
    )

    @model_validator(mode="before")
    @classmethod
    def _strip_deprecated_enabled(cls, data: Any) -> Any:
        """Accept legacy ``director.enabled`` keys without raising ValidationError."""
        if isinstance(data, dict) and "enabled" in data:
            cleaned = dict(data)
            cleaned.pop("enabled", None)
            logger.info(
                "Deprecated config key 'director.enabled' ignored; "
                "group Director engine is always enabled."
            )
            return cleaned
        return data

    base_url: str = Field(
        default="",
        title="场控接口地址",
        description="OpenAI 兼容接口地址；留空回退复用 jev（openai_chat）或 llm。",
    )
    api_key: str = Field(
        default="",
        title="场控 API 密钥",
        description="鉴权密钥；留空回退复用 jev（openai_chat）或 llm 密钥。",
        json_schema_extra={"x_secret": True},
    )
    model: str = Field(
        default="",
        title="场控模型名称",
        description="模型标识符；留空回退复用 jev（openai_chat）或 llm 模型。",
    )
    custom_headers: dict[str, str] = Field(
        default_factory=dict,
        title="场控自定义请求头",
        description="额外 HTTP 请求头（留空时随回退源继承）。",
    )
    timeout_sec: float = Field(
        default=30.0,
        ge=1.0,
        le=120.0,
        allow_inf_nan=False,
        title="场控请求超时（秒）",
        description=(
            "单次场控 HTTP 硬超时（秒，1.0~120.0），超时严格 Fail-Closed 降级。"
        ),
    )
    reasoning_effort: Literal["", "none", "minimal", "low", "medium", "high"] = Field(
        default="none",
        title="场控推理强度",
        description=(
            "传给推理模型的 reasoning_effort（none/minimal/low/medium/high，"
            "默认 none 关闭冗余思考）；留空表示不传该字段。"
        ),
    )

    @field_validator("reasoning_effort", "critic_gate_reasoning_effort", mode="before")
    @classmethod
    def _normalize_reasoning_effort(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    max_tokens: int = Field(
        default=2048,
        ge=64,
        le=8192,
        title="场控最大输出 Token",
        description="单次结构化 JSON 决策最大输出 Token（64~8192）。",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
        title="场控采样温度",
        description="默认 0.0 以保证话题标注与 JSON 决策稳定。",
    )
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        title="场控附加请求体参数",
        description="附加到 /chat/completions 的额外 JSON 参数。",
    )
    topic_expire_messages: int = Field(
        default=50,
        ge=5,
        le=500,
        title="话题无更新自动归档条数",
        description="某话题连续 N 条群消息无更新即自动归档（默认 50）。",
    )
    topic_promote_min_messages: int = Field(
        default=3,
        ge=2,
        le=20,
        title="散消息晋升最少条数",
        description="散消息结晶晋升正式话题的最少语义相关条数（默认 3）。",
    )
    max_active_topics: int = Field(
        default=8,
        ge=1,
        le=50,
        title="单群活跃话题上限",
        description="每群活跃话题池软上限，超出时归档最久未更新话题。",
    )
    unassigned_window_messages: int = Field(
        default=15,
        ge=1,
        le=100,
        title="未归属散消息窗口",
        description="送给场控的近期未归属散消息条数（默认 15）。",
    )
    recent_context_messages: int = Field(
        default=8,
        ge=1,
        le=50,
        title="近期群聊微窗口（兼容保留）",
        description=(
            "历史配置兼容字段（已由场控第 2 段 60→20 固定锚点原味对话流接管）。"
        ),
    )
    recall_top_k: int = Field(
        default=3,
        ge=0,
        le=20,
        title="前置记忆召回条数",
        description="前置轻量向量召回喂给场控的记忆条数（0 表示关闭）。",
    )
    natural_batch_debounce_sec: float = Field(
        default=0.3,
        ge=0.0,
        le=5.0,
        allow_inf_nan=False,
        title="自然队列合批防抖（秒）",
        description=(
            "群内串行队列防抖开关：大于 0.0 时启用三档滑动防抖"
            "（快档复用 gate.group_debounce_sec / gate.max_batch_wait_sec）；"
            "设为 0.0 即零等待。"
        ),
    )
    slow_debounce_sec: float = Field(
        default=12.0,
        ge=0.0,
        le=120.0,
        allow_inf_nan=False,
        title="慢档滑动防抖（秒）",
        description=("普通群聊未@、非热延续消息的滑动静默等待时长（秒，默认 12.0）。"),
    )
    slow_max_wait_sec: float = Field(
        default=30.0,
        ge=0.0,
        le=300.0,
        allow_inf_nan=False,
        title="慢档最大等待上限（秒）",
        description=("普通群聊慢档合批的最长等待硬上限（秒，默认 30.0）。"),
    )
    cold_debounce_sec: float = Field(
        default=30.0,
        ge=0.0,
        le=300.0,
        allow_inf_nan=False,
        title="冷档滑动防抖（秒）",
        description=(
            "群处于确定性禁开口冷却/退避/上限期间的冷档静默等待时长（秒，默认 30.0）。"
        ),
    )
    cold_max_wait_sec: float = Field(
        default=90.0,
        ge=0.0,
        le=600.0,
        allow_inf_nan=False,
        title="冷档最大等待上限（秒）",
        description=(
            "冷档合批的最长等待硬上限（秒，默认 90.0，且不会晚于冷却结束时刻）。"
        ),
    )
    max_batch_messages: int = Field(
        default=16,
        ge=1,
        le=64,
        title="单批最大合批条数",
        description=("队列待处理消息达到此条数时立即触发场控合批（默认 16）。"),
    )
    post_reply_fast_messages: int = Field(
        default=6,
        ge=0,
        le=30,
        title="回复后快档保护条数",
        description=(
            "Bot 发言后 300 秒内前 N 条入群消息走快档防抖且免低信号直跳"
            "（默认 6，0 关闭）。"
        ),
    )
    low_signal_skip_enabled: bool = Field(
        default=True,
        title="低信号消息零 LLM 直跳",
        description=(
            "整批均为纯表情包或极短水群低信号词（且非@、非点名、非热延续、非拒绝词）时"
            "直接跳过向量召回与场控 LLM。"
        ),
    )
    low_signal_max_chars: int = Field(
        default=4,
        ge=0,
        le=20,
        title="低信号有效字数上限",
        description=(
            "去除空白、标点与符号/Emoji 后剩余字符数不超过此阈值视为低信号（默认 4）。"
        ),
    )
    persona_card: str = Field(
        default="",
        title="场控角色精简内核卡",
        description="场控阶段使用的角色精简内核卡（留空则使用内置默认内核卡）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 6},
    )
    system_prompt: str = Field(
        default=DEFAULT_DIRECTOR_SYSTEM_PROMPT,
        title="场控系统规则提示词",
        description="定义多话题 CRUD 与读空气开口决策规则（留空回退内置默认）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 8},
    )
    reply_criteria_prompt: str = Field(
        default=DEFAULT_DIRECTOR_REPLY_CRITERIA_PROMPT,
        title="是否值得回复判定细则",
        description="独立可定制的回复价值判定细则（留空回退内置默认）。",
        json_schema_extra={"x_widget": "textarea", "x_rows": 5},
    )
    critic_gate_enabled: bool = Field(
        default=True,
        title="主动插话发前品控闸（LLM Critic）",
        description=(
            "仅对群聊主动插话（initiation）草稿在发往 QQ 前执行无角色滤镜的 LLM "
            "严厉审稿；不影响 @提及、延续对话与私聊。"
        ),
    )
    critic_gate_timeout_sec: float = Field(
        default=10.0,
        ge=1.0,
        le=60.0,
        allow_inf_nan=False,
        title="品控闸超时（秒）",
        description=(
            "发前品控闸单次 LLM 审稿硬超时（秒，1.0~60.0）；超时严格 Fail-Open 放行。"
        ),
    )
    critic_gate_reasoning_effort: Literal["", "none", "low", "medium", "high"] = Field(
        default="",
        title="品控闸推理强度",
        description=(
            '留空 "" 时默认跟随当前会话 Speaker 预设的默认推理强度'
            "（none/low/medium/high 可显式覆写）。"
        ),
    )
    critic_gate_prompt: str = Field(
        default=DEFAULT_CRITIC_GATE_PROMPT,
        title="品控闸审稿提示词",
        description=(
            "定义主动插话发前品控闸（Critic Gate）的严厉审稿红线与 JSON 输出格式。"
        ),
        json_schema_extra={"x_widget": "textarea", "x_rows": 8},
    )
    quote_after_intervening_messages: int = Field(
        default=3,
        ge=0,
        le=50,
        title="发前自动引用间隔条数阈值",
        description=(
            "群聊回复发送前以 target_db_id 为锚点检查后续非撤回、非纯表情消息："
            "他人（含外部 Bot）插话 ≥1 条、同一发送者后续发富媒体 ≥1 条、"
            "同一发送者连续发纯文本 ≥3 条，或后续有效消息超过 N 条时自动引用目标消息；"
            "设为 0 关闭全部自动引用规则（默认 3）。"
        ),
    )

    def resolve_connection(
        self,
        *,
        jev: JevConfig | None = None,
        llm: LLMConfig | None = None,
    ) -> tuple[str, str, str, dict[str, str]]:
        """Resolve ``(base_url, api_key, model, headers)`` from a single source."""
        if self.base_url.strip():
            return (
                self.base_url.strip(),
                self.api_key.strip(),
                self.model.strip(),
                dict(self.custom_headers),
            )
        jev_ok = (
            jev is not None
            and jev.protocol == "openai_chat"
            and bool(jev.base_url.strip())
        )
        src: JevConfig | LLMConfig | None = jev if jev_ok else llm
        if src is None:
            return (
                "",
                self.api_key.strip(),
                self.model.strip(),
                dict(self.custom_headers),
            )
        return (
            src.base_url.strip(),
            self.api_key.strip() or src.api_key.strip(),
            self.model.strip() or src.model.strip(),
            dict(self.custom_headers)
            if self.custom_headers
            else dict(src.custom_headers),
        )


class AppConfig(BaseModel):
    """Root application configuration for Spectra-bot."""

    model_config = ConfigDict(
        extra="forbid",
        title="Spectra-bot 全局配置",
        json_schema_extra={"description": "Spectra-bot 根级应用配置。"},
    )

    db: DatabaseConfig = Field(
        default_factory=DatabaseConfig,
        title="数据库",
        description="本地 SQLite 数据库路径与聊天消息保留策略。",
    )
    access: AccessConfig = Field(
        default_factory=AccessConfig,
        title="访问控制",
        description="群聊/私聊黑白名单、管理员与全局忽略用户规则。",
    )
    napcat: NapCatConfig = Field(
        default_factory=NapCatConfig,
        title="NapCat 适配",
        description="OneBot v11 反向 WebSocket 连接与出站回复策略。",
    )
    vision: VisionConfig = Field(
        default_factory=VisionConfig,
        title="视觉识图",
        description="图片下载预处理与 OpenAI 兼容视觉识图设置。",
    )
    llm: LLMConfig = Field(
        default_factory=LLMConfig,
        title="大语言模型",
        description="OpenAI 兼容对话模型、重试、降级与工具循环配置。",
    )
    embedding: EmbeddingConfig = Field(
        default_factory=EmbeddingConfig,
        title="向量嵌入",
        description="OpenAI 兼容文本向量嵌入端点、维度策略、分批与重试设置。",
    )
    jev: JevConfig = Field(
        default_factory=JevConfig,
        title="Jev 决策路由",
        description="System One / Jev 决策模型端点、阈值与超时配置。",
    )
    gate: GateConfig = Field(
        default_factory=GateConfig,
        title="进门门控",
        description="消息防抖合并、群聊主动回复限流与概率回退配置。",
    )
    session: SessionConfig = Field(
        default_factory=SessionConfig,
        title="会话与上下文",
        description="本地人设目录、滚动上下文窗口与显示时区设置。",
    )
    memory: MemoryConfig = Field(
        default_factory=MemoryConfig,
        title="长期记忆",
        description="长期记忆库开关、向量召回、Jev 精排与群黑话匹配配置。",
    )
    kb: KBConfig = Field(
        default_factory=KBConfig,
        title="知识库",
        description="知识库双渠道防毒门禁、在线三层召回与生命周期 GC 配置。",
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        title="运行日志",
        description="控制台日志、轮转日志文件、内存环形缓冲与敏感信息脱敏配置。",
    )
    trace: TraceConfig = Field(
        default_factory=TraceConfig,
        title="追踪日志",
        description="门控决策与模型执行的结构化 JSONL 追踪日志配置。",
    )
    web_search: WebSearchConfig = Field(
        default_factory=WebSearchConfig,
        title="联网搜索",
        description="对齐 AstrBot 的 9 家联网搜索后端选择、超时与密钥轮询配置。",
    )
    webui: WebUIConfig = Field(
        default_factory=WebUIConfig,
        title="配置台 WebUI",
        description="本地 Schema 驱动配置台服务端口与访问鉴权配置。",
    )
    stickers: StickerConfig = Field(
        default_factory=StickerConfig,
        title="表情包",
        description="本地表情包库、召回精挑、冷却降权、同步与提示词注入设置。",
    )
    poke: PokeConfig = Field(
        default_factory=PokeConfig,
        title="拍一拍互动",
        description="QQ 拍一拍响应策略、防互拍死循环与 Agent 主动拍一拍工具配置。",
    )
    proactive: ProactiveConfig = Field(
        default_factory=ProactiveConfig,
        title="主动私聊",
        description="定时主动私聊探头的目标列表、勿扰时段、随机间隔与未回复上限配置。",
    )
    diary: DiaryConfig = Field(
        default_factory=DiaryConfig,
        title="每日日记",
        description="多会话加权子代理与总编日记生成、遗忘曲线模糊印象与主人早报推送配置。",
    )
    signature: SignatureConfig = Field(
        default_factory=SignatureConfig,
        title="个性签名",
        description="日记联动自动更新 QQ 个性签名与 Agent 主动修改签名的每日限额配置。",
    )
    affinity: AffinityConfig = Field(
        default_factory=AffinityConfig,
        title="好感度系统",
        description="纯行为层好感度分值档位、每日结算与回复/拍一拍/主动私聊行为参数配置。",
    )
    sleep: SleepConfig = Field(
        default_factory=SleepConfig,
        title="睡眠与深夜清盘",
        description=(
            "拟人化睡眠静默时段（0 Token 零调用）与每日深夜固定清理群聊上下文配置。"
        ),
    )
    director: DirectorConfig = Field(
        default_factory=DirectorConfig,
        title="群聊场控引擎",
        description=(
            "群聊并发话题池与单次结构化场控（Director）决策引擎配置"
            "（群聊常驻启用，不影响私聊）。"
        ),
    )


HOT_RELOAD_NAPCAT_FIELDS: frozenset[str] = frozenset(
    {
        "webui_url",
        "webui_token",
        "webui_timeout_sec",
        "auto_quick_login_account",
        "auto_reconnect",
        "heartbeat_timeout_sec",
        "health_check_interval_sec",
        "dry_run",
        "dry_run_groups",
        "dry_run_overrides",
        "bot_name",
        "bot_aliases",
    }
)
HOT_RELOAD_ACCESS_FIELDS: frozenset[str] = frozenset(
    {
        "owner_qq",
        "owner_name",
        "owner_aliases",
        "admin_users",
        "ignored_users",
        "group_mode",
        "group_blacklist",
        "group_whitelist",
        "private_mode",
        "private_blacklist",
        "private_whitelist",
    }
)
HOT_RELOAD_AFFINITY_FIELDS: frozenset[str] = frozenset(
    {"enabled", "estranged_avoid_direct_prob"}
)
HOT_RELOAD_SESSION_FIELDS: frozenset[str] = frozenset(
    {
        "default_persona_id",
        "group_context_max_messages",
        "group_context_keep_messages",
        "group_idle_reset_no_active_hours",
        "group_idle_reset_hard_hours",
    }
)
HOT_RELOAD_JEV_FIELDS: frozenset[str] = frozenset(
    {
        "still_fits_enabled",
        "still_fits_skip_direct",
        "still_fits_min_new_messages",
        "still_fits_threshold",
        "still_fits_instructions",
        "still_fits_true",
        "still_fits_false",
        "low_value_check_enabled",
        "low_value_threshold",
        "low_value_prompt",
    }
)
HOT_RELOAD_SLEEP_FIELDS: frozenset[str] = frozenset(
    {
        "enabled",
        "start_time",
        "end_time",
        "block_private",
        "allow_owner_private",
        "nightly_context_reset_enabled",
        "nightly_context_reset_time",
        "goodnight_enabled",
        "goodnight_lead_minutes",
    }
)
HOT_RELOAD_GATE_FIELDS: frozenset[str] = frozenset(
    {
        "proactive_max_per_hour",
        "group_hourly_cap_overrides",
        "unanswered_backoff_threshold",
        "unanswered_backoff_minutes",
        "external_bot_reply_cooldown_sec",
        "external_bot_anti_loop_window_sec",
        "drop_backoff_base_sec",
        "drop_backoff_max_sec",
        "drop_backoff_group_threshold",
        "drop_backoff_group_freeze_sec",
        "dropped_target_ttl_sec",
    }
)
HOT_RELOAD_DIRECTOR_FIELDS: frozenset[str] = frozenset(
    {
        "reasoning_effort",
        "topic_expire_messages",
        "topic_promote_min_messages",
        "max_active_topics",
        "unassigned_window_messages",
        "recent_context_messages",
        "recall_top_k",
        "natural_batch_debounce_sec",
        "slow_debounce_sec",
        "slow_max_wait_sec",
        "cold_debounce_sec",
        "cold_max_wait_sec",
        "max_batch_messages",
        "post_reply_fast_messages",
        "low_signal_skip_enabled",
        "low_signal_max_chars",
        "persona_card",
        "system_prompt",
        "reply_criteria_prompt",
        "critic_gate_enabled",
        "critic_gate_timeout_sec",
        "critic_gate_reasoning_effort",
        "critic_gate_prompt",
        "quote_after_intervening_messages",
    }
)
HOT_RELOAD_STICKERS_FIELDS: frozenset[str] = frozenset(
    {
        "recall_top_k",
        "min_similarity",
        "cooldown_seconds",
        "prompt_nudge_enabled",
        "prompt_nudge_cooldown_turns",
        "prompt_nudge_probability",
        "allow_collect_tool",
        "auto_collect_popular_enabled",
        "auto_collect_popular_min_speakers",
        "auto_collect_popular_min_count",
        "auto_collect_allow_meme",
        "auto_collect_require_review",
        "auto_collect_scope",
        "auto_collect_max_bytes",
        "max_auto_stickers",
        "auto_collect_evict_grace_days",
        "auto_collect_cooldown_seconds",
        "auto_collect_daily_limit",
    }
)
HOT_RELOAD_LLM_FIELDS: frozenset[str] = frozenset(
    {
        "api_format",
        "prompt_cache",
        "prompt_cache_ttl",
        "presets",
        "default_preset_id",
        "session_preset_overrides",
    }
)
HOT_RELOAD_FIELDS_BY_SECTION: dict[str, frozenset[str]] = {
    "napcat": HOT_RELOAD_NAPCAT_FIELDS,
    "access": HOT_RELOAD_ACCESS_FIELDS,
    "affinity": HOT_RELOAD_AFFINITY_FIELDS,
    "gate": HOT_RELOAD_GATE_FIELDS,
    "session": HOT_RELOAD_SESSION_FIELDS,
    "jev": HOT_RELOAD_JEV_FIELDS,
    "sleep": HOT_RELOAD_SLEEP_FIELDS,
    "director": HOT_RELOAD_DIRECTOR_FIELDS,
    "stickers": HOT_RELOAD_STICKERS_FIELDS,
    "llm": HOT_RELOAD_LLM_FIELDS,
}


def config_change_requires_restart(before: AppConfig, after: AppConfig) -> bool:
    """Return ``True`` if any non-hot-reloadable field differs between configs."""
    before_dump = before.model_dump(mode="json")
    after_dump = after.model_dump(mode="json")
    all_sections = set(before_dump.keys()) | set(after_dump.keys())
    for section in all_sections:
        old_val = before_dump.get(section)
        new_val = after_dump.get(section)
        if old_val == new_val:
            continue
        hot_fields = HOT_RELOAD_FIELDS_BY_SECTION.get(section)
        if (
            not hot_fields
            or not isinstance(old_val, dict)
            or not isinstance(new_val, dict)
        ):
            return True
        all_keys = set(old_val.keys()) | set(new_val.keys())
        for key in all_keys:
            if key in hot_fields:
                continue
            if old_val.get(key) != new_val.get(key):
                return True
    return False


def load_config(path: Path | str = Path("config.json")) -> AppConfig:
    """Load and validate application configuration from a UTF-8 JSON file.

    Returns default :class:`AppConfig` values when ``path`` does not exist.

    Args:
        path: Path to the JSON configuration file.

    Returns:
        Validated :class:`AppConfig` instance.

    Raises:
        pydantic.ValidationError: If the JSON content fails schema validation.
        OSError: If reading an existing file fails.
    """
    config_path = Path(path)
    if not config_path.exists():
        return AppConfig()
    raw = config_path.read_text(encoding="utf-8")
    return AppConfig.model_validate_json(raw)


def save_config(config: AppConfig, path: Path | str = Path("config.json")) -> None:
    """Atomically write application configuration as formatted UTF-8 JSON.

    Creates parent directories if needed and writes to a temporary file in the
    same directory before replacing the target via :func:`os.replace`.

    Args:
        config: Configuration model to serialize.
        path: Destination JSON file path.

    Raises:
        OSError: If writing or replacing the file fails.
    """
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        config.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=config_path.parent,
            prefix=f".{config_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, config_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
