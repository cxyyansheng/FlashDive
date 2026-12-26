"""Shared command parsing and action policy. No site names or precomputed coordinates."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

MAX_STEPS = 8
MAX_LENGTH = 480
QUOTES = {"“": "”", "「": "」", "『": "』", '"': '"', "《": "》"}
SEPARATOR = re.compile(
    r"\s*(?:[，,。;；、]?\s*(?:然后|接着|随后|最后|再(?=点|打|选|进|查|找|看|去))"
    r"|,?\s*\b(?:and\s+then|then|followed\s+by)\b|[、;；]|(?:->|→))\s*",
    re.I,
)
LEADING = re.compile(
    r"^\s*(?:(?:请|帮我|麻烦|先|依次|按顺序|再|一下|打开|单击|点击|选择|选中|点开|点一下|点|进入)\s*"
    r"|(?:please|first|click|open|press|select|on|the)\s+)+",
    re.I,
)
RISKY = re.compile(
    r"删除|移除|清空|清除|卸载|支付|付款|购买|下单|提交|发送|发帖|共享|转账|注册|登录|登出|退出|授权|同意|赞助|"
    r"上传|下载|安装|重置|关机|执行|格式化|保存|发布|注销|订阅|捐赠|密码|密钥|确认订单|结账|"
    r"\b(?:delete|remove|erase|format|uninstall|install|send|buy|purchase|sponsor|pay|publish|subscribe|submit|"
    r"share|upload|download|donate|checkout|order|execute|reset|sign\s*(?:in|out|up)|"
    r"log\s*(?:in|out)|save|allow|authorize|grant|password|shutdown)\b",
    re.I,
)
NEGATIVE = re.compile(
    r"别点|不要|禁止|不许|不能|取消操作|^停止(?:操作|执行)?[!！。]*$|急停|^stop\b|\b(?:never|cancel|don't|do not)\b",
    re.I,
)


class NoAction(ValueError):
    """A request that cannot safely be executed."""


@dataclass(frozen=True)
class Step:
    text: str
    label: str
    quoted: bool = False


def normalized(s: str) -> str:
    text = unicodedata.normalize("NFKC", s).casefold()
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    return " ".join(text.split()).strip()


def safe_label(text: str) -> bool:
    return bool(normalized(text)) and not RISKY.search(normalized(text))


def reference_query(text: str) -> bool:
    """Allow a reference to a restricted action only for non-interactive document suggestions."""
    if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_LENGTH or "\n" in text:
        return False
    phrase = normalized(text)
    if NEGATIVE.search(phrase) or any(c in text for c in QUOTES) or SEPARATOR.search(phrase):
        return False
    if not re.match(
        r"^(?:(?:请|我想|帮我|去|麻烦|想|我需要)\s*)*(?:查|看看|看|阅读|了解|浏览|找)"
        r"|^(?:please\s+)?(?:read|learn|show|find|where|look up)\b",
        phrase,
    ):
        return False
    mentions = {match.group() for match in RISKY.finditer(phrase)}
    return bool(mentions) and mentions <= {
        "发布",
        "发送",
        "安装",
        "下载",
        "上传",
        "publish",
        "send",
        "install",
        "download",
        "upload",
    }


def split_request(text: str) -> list[str]:
    parts: list[str] = []
    start, i = 0, 0
    while i < len(text):
        if text[i] in QUOTES:
            end = text.find(QUOTES[text[i]], i + 1)
            if end < 0:
                raise NoAction("引号没有配对，请检查指令")
            i = end + 1
            continue
        match = SEPARATOR.match(text, i)
        if match:
            if text[start:i].strip():
                parts.append(text[start:i].strip())
            i = start = match.end()
        else:
            i += 1
    if text[start:].strip():
        parts.append(text[start:].strip())
    return parts


def parse(text: str) -> list[Step]:
    if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_LENGTH:
        raise NoAction(f"请输入 1 至 {MAX_LENGTH} 个字符")
    if NEGATIVE.search(normalized(text)):
        raise NoAction("指令包含否定或停止语义，未执行")
    if not safe_label(text):
        raise NoAction("仅支持浏览和查看，已拦截可能改变数据或账户的操作")
    parts = split_request(text.strip())
    if not 1 <= len(parts) <= MAX_STEPS:
        raise NoAction(f"一次最多执行 {MAX_STEPS} 步")
    plan: list[Step] = []
    for part in parts:
        label = LEADING.sub("", part).strip(" ，,。")
        quoted = bool(label and label[0] in QUOTES)
        if quoted:
            end = QUOTES[label[0]]
            tail = label.find(end, 1)
            if tail < 0 or label[tail + 1 :].strip() not in ("", "按钮", "链接", "菜单"):
                raise NoAction("请在连续操作之间使用“然后”或“、”分隔")
            label = label[1:tail].strip()
        if not label:
            raise NoAction("没有读到目标名称")
        plan.append(Step(part, label, quoted))
    return plan


def exact(step: Step, items: list[dict[str, Any]]) -> int | None:
    for label in dict.fromkeys((step.text, step.label)):
        direct = [i for i, v in enumerate(items) if normalized(v["name"]) == normalized(label)]
        if len(direct) > 1:
            raise NoAction("同名目标有多个，未点击。请换用更具体的描述")
        if len(direct) == 1:
            if not safe_label(items[direct[0]]["name"]):
                raise NoAction("目标可能修改数据，未点击")
            return direct[0]
    return None


def same_target(before: dict, after: dict, tolerance: int = 2) -> bool:
    return (
        before["name"] == after["name"]
        and before["role"] == after["role"]
        and before.get("href") == after.get("href")
        and max(abs(a - b) for a, b in zip(before["xy"], after["xy"], strict=True)) <= tolerance
    )


def checked_point(point: object, rect: list[int], width: int, height: int) -> tuple[int, int]:
    if not isinstance(point, list) or len(point) != 2 or not all(type(v) is int for v in point):
        raise NoAction("落点格式不正确，未点击")
    left, top, right, bottom = rect
    x, y = point
    if not (0 < x < width and 0 < y < height and left <= x < right and top <= y < bottom):
        raise NoAction("落点超出允许的控件区域，未点击")
    return x, y


def practice_request(text: str) -> tuple[str, int]:
    parse(text)
    s = normalized(text).strip(" ！!。.，,")
    match = re.fullmatch(
        r"(?:请|帮我)?(?:每次|每当|当|看到|看见|出现|连续|持续|一直|点击|点|单击|等待|有|在|\s)*"
        r"(?:一个)?蓝(?:色的?|的)?(?:方块|色块|方框|正方形|方形|块)"
        r"(?:出现|时|就|自动|立即|马上|点击|单击|点|它|一下|,|\s|一共|总共|共|连续|重复|的中心|中心)*"
        r"(?:([0-9]{1,3}|一百|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])\s*次)?",
        s,
    )
    if not match:
        match = re.fullmatch(r"(?:please )?(?:click|press) (?:the )?blue square(?: ([0-9]{1,3}) times?)?", s)
    if not match:
        raise NoAction("请描述蓝色方块的点击练习，例如“看到蓝色方块就点击，连续5次”")
    word = (match[1] or "5").replace("两", "二")
    digits = "零一二三四五六七八九"
    if word.isdigit():
        count = int(word)
    elif word == "一百":
        count = 100
    elif "十" in word:
        part, unit = word.split("十")
        count = digits.index(part or "一") * 10 + digits.index(unit or "零")
    else:
        count = digits.index(word)
    if not 1 <= count <= 100:
        raise NoAction("一次可练习 1 至 100 次，按 Esc 可中止")
    return "Click the blue square.", count


def motion_request(text: str) -> tuple[str, int, str, int]:
    parse(text)
    s = re.sub(r"移动中?的?|运动中?的?|\bmoving\s+", "", normalized(text)).strip()
    shades = [("蓝", "blue"), ("红", "red"), ("绿", "green"), ("紫", "purple")]
    for index, (zh, en) in enumerate(shades):
        if zh in s or re.search(r"\b" + en + r"\b", s):
            command = s.replace(zh, "蓝")
            command = re.sub(r"\b" + en + r"\b", "blue", command)
            _, count = practice_request(command)
            if count > 20:
                raise NoAction("移动练习每次最多 20 个目标")
            return f"Click the {en} square.", index, zh + "色方块", count
    raise NoAction("请指定蓝、红、绿或紫色方块，例如“点击移动的红色方块5次”")


def navigation(step: Step) -> str | None:
    if step.quoted:
        return None
    action = re.sub(r"^(?:请|帮我|麻烦|please )", "", normalized(step.text).strip("。!！."))
    aliases = {
        "down": (
            "向下滚动",
            "往下滚",
            "向下滚一屏",
            "向下翻一屏",
            "下翻一屏",
            "向下滚动一屏",
            "scroll down",
            "page down",
        ),
        "up": ("向上滚动", "往上滚", "向上滚一屏", "向上翻一屏", "上翻一屏", "向上滚动一屏", "scroll up", "page up"),
        "back": ("回到上页", "返回上一页", "返回上页", "后退", "go back", "back"),
    }
    return next((key for key, names in aliases.items() if action in names), None)


WORKSPACE_WORDS = {
    "reader": ("离线阅读器", "内置阅读器", "阅读器", "reader", "offline reader"),
    "motion": ("移动目标", "移动练习", "移动目标练习", "motion", "moving targets"),
    "practice": ("动态视觉练习", "视觉练习", "蓝块练习", "practice", "visual practice"),
    "calculator": ("计算器", "calculator", "mate-calc"),
    "mousepad": ("文本编辑器", "编辑器", "mousepad", "mousepad 文本编辑器"),
    "gucharmap": ("字符映射表", "字符表", "gucharmap", "character map"),
    "xarchiver": ("xarchiver", "xarchiver 归档管理器"),
    "engrampa": ("engrampa", "engrampa 归档管理器"),
    "docs": ("python 文档", "python 中文文档", "python docs", "python documentation"),
    "sphinx": ("sphinx 文档", "sphinx 中文文档", "sphinx docs", "sphinx documentation"),
    "pandas": ("pandas 文档", "pandas 英文文档", "pandas docs", "pandas documentation"),
    "numpy": ("numpy 文档", "numpy 英文文档", "numpy docs", "numpy documentation"),
    "pytest": ("pytest 文档", "pytest 英文文档", "pytest docs", "pytest documentation"),
}


def workspace_command(step: Step) -> str | None:
    """A deliberate application switch must name a known workspace. Quoted items stay inside the current app."""
    text = normalized(step.text).strip("，。!！.")
    verb = re.match(
        r"^(?:先|请|帮我|麻烦|请帮我|please )?\s*(?:打开|启动|切换到|切到|进入|转到|open |launch |switch to )\s*", text
    )
    if not verb:
        return None
    label = text[verb.end() :].replace(" ", "")
    for name, terms in WORKSPACE_WORDS.items():
        if any(label == term.replace(" ", "") for term in terms):
            return name
    return None


def note_text(step: Step) -> str | None:
    """Explicit literal insertion in a temporary scratch document. Never evaluate the supplied text."""
    if step.quoted:
        return None
    match = re.match(
        r"^(?:请|帮我|麻烦|please )?\s*(换行|另起一行|new line(?: and)? )?\s*"
        r"(?:输入|写下|写入|追加|键入|type |insert |append )\s*(.*)$",
        step.text,
        re.I | re.S,
    )
    if not match:
        return None
    value = match[2].strip().rstrip("。")
    if len(value) < 3 or QUOTES.get(value[0]) != value[-1] or value[-1] in value[1:-1]:
        raise NoAction("请输入带引号的文字，例如输入「今天的计划」")
    text = value[1:-1]
    if not text.strip() or len(text) > 320 or any(ord(c) < 32 and c != "\n" for c in text):
        raise NoAction("每次可输入 1 至 320 个可见字符")
    return ("\n" if match[1] else "") + text
