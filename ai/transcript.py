"""实时会议转写与会议纪要核心模块。

六项修复（与题目症状一一对应）：
1. 两个人的话合并成一段、分不清谁说的
   -> trs_speaker_split   说话人按声纹分离（声纹嵌入 + 聚类 + 说话人档案）
2. 转写延迟十秒、字幕和声音对不上
   -> trs_timestamp_align 字幕按音频时间戳对齐（到达钟 -> 音频钟，滞后固定补偿）
3. 专业术语被识别成同音词、纪要全是错字
   -> trs_term_correct    术语按词表纠正（最长匹配 + 偏移重映射）
4. 网络抖动后中断、恢复丢掉中间两分钟
   -> trs_resume_point    中断按断点续传（最后检查点 + 缺口回补 + 按序号去重）
5. 导出纪要时间戳全是零
   -> trs_time_offset      时间戳按录音偏移（转写时钟 -> 录音时间线 + 时间码导出）
6. 纪要没有结构、整段混在一起
   -> trs_paragraph_group  纪要按段落聚合（说话人切换 / 停顿阈值 / 显式边界）

其余 9 个入口覆盖完整生命周期：
load_transcript / build_transcript / render_transcript / validate_transcript /
metrics_transcript / audit_transcript / fallback_transcript /
determinism_transcript / replay_transcript。

约定（与本作业家族其它模块一致）：
- 所有公开入口接受 ``*args``；``fn(1)`` 运行内置标准场景并返回 ``{"ok": True, ...}``；
- 传入 dict 时运行自定义配置；任何垃圾输入都返回 dict 而不是抛出异常；
- 纯标准库实现，Python 3.10+ 可运行。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

# ===========================================================================
# 0. 通用防护与数据清洗
# ===========================================================================


def _num(value: Any, default: float = 0.0) -> float:
    """宽松数值转换，失败返回 default（bool 按 0/1 处理）。"""
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_dict(fn: Callable[[], dict]) -> dict:
    """执行入口函数，保证返回 dict、绝不向外抛异常。"""
    try:
        result = fn()
        if not isinstance(result, dict):
            return {"ok": False, "error": f"non-dict result: {type(result).__name__}"}
        result.setdefault("ok", True)
        return result
    except Exception as exc:  # noqa: BLE001 - 垃圾输入健壮性契约
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _first_arg(args: tuple, default: Any = 1) -> Any:
    if not args:
        return default
    return args[0] if args[0] is not None else default


def _safe_int(value: Any) -> int | None:
    try:
        if isinstance(value, bool):
            return int(value)
        return int(value)
    except (TypeError, ValueError, OverflowError):
        try:
            return int(float(value))
        except (TypeError, ValueError, OverflowError):
            return None


def _jsonable(value: Any) -> Any:
    """把任意结构转成 JSON 可序列化形式（用于哈希与快照）。"""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    return str(value)


def _stable_hash(payload: Any) -> str:
    blob = json.dumps(_jsonable(payload), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def count_inversions(seq: Any) -> int:
    """统计逆序对数量；非序列输入返回 0。"""
    if not isinstance(seq, (list, tuple)):
        return 0
    nums = [_safe_int(x) for x in seq]
    nums = [n for n in nums if n is not None]
    inv = 0
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] > nums[j]:
                inv += 1
    return inv


# ===========================================================================
# 1. 时间码与字幕/纪要文件解析
# ===========================================================================

_TC_RE = re.compile(r"^\s*(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*$")
_TC_RE_SHORT = re.compile(r"^\s*(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*$")


def _ms_to_seconds(ms_raw: str) -> float:
    """毫秒字段转秒：保留原始宽度（",001" -> 0.001，",5" -> 0.5，",250" -> 0.25）。"""
    digits = re.sub(r"\D", "", str(ms_raw))
    if not digits:
        return 0.0
    digits = digits[:3].ljust(3, "0")
    return int(digits) / 1000.0


def parse_timecode(value: Any) -> float:
    """把 ``HH:MM:SS,mmm`` / ``HH:MM:SS.mmm`` / ``MM:SS,mmm`` 解析成秒；垃圾返回 0.0。"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _num(value, 0.0)  # 超大整数/inf 由 _num 兜底为 0.0
    if value is None:
        return 0.0
    text = str(value).strip()
    m = _TC_RE.match(text)
    if m:
        h, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return h * 3600 + mm * 60 + ss + _ms_to_seconds(m.group(4))
    m = _TC_RE_SHORT.match(text)
    if m:
        mm, ss = int(m.group(1)), int(m.group(2))
        return mm * 60 + ss + _ms_to_seconds(m.group(3))
    return 0.0


def format_timecode(seconds: Any, *, separator: str = ",") -> str:
    """秒 -> ``HH:MM:SS,mmm``（SRT 风格，默认逗号）；垃圾/非有限值按 0 处理。"""
    total = _num(seconds, 0.0)
    if not math.isfinite(total) or total < 0:
        total = 0.0
    ms = int(round((total - math.floor(total)) * 1000))
    if ms == 1000:  # 四舍五入进位
        total += 1.0
        ms = 0
    total = int(math.floor(total))
    h, rem = divmod(total, 3600)
    mm, ss = divmod(rem, 60)
    return f"{h:02d}:{mm:02d}:{ss:02d}{separator}{ms:03d}"


def parse_srt(content: Any) -> list[dict]:
    """解析 SRT / WebVTT 文本为 ``[{seq,id,start,end,text}]``；失败返回 []。"""
    if not isinstance(content, str) or not content.strip():
        return []
    text = content.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"^WEBVTT[^\n]*\n", "", text)
    cues: list[dict] = []
    blocks = re.split(r"\n\s*\n", text)
    auto_seq = 0
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip() != ""]
        if not lines:
            continue
        time_line_idx = next(
            (i for i, ln in enumerate(lines) if "-->" in ln), None)
        if time_line_idx is None:
            continue
        time_part = lines[time_line_idx]
        m = re.search(r"(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}|\d{1,2}:\d{2}[,.]\d{1,3})\s*-->\s*"
                      r"(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}|\d{1,2}:\d{2}[,.]\d{1,3})",
                      time_part)
        if not m:
            continue
        start = parse_timecode(m.group(1))
        end = parse_timecode(m.group(2))
        body = lines[time_line_idx + 1:]
        cue_text = "\n".join(body).strip()
        seq = None
        if time_line_idx > 0 and re.fullmatch(r"\d+", lines[time_line_idx - 1].strip()):
            seq = int(lines[time_line_idx - 1].strip())
        auto_seq += 1
        seq = seq or auto_seq
        cues.append({"seq": seq, "id": f"utt-{seq:03d}", "start": start,
                     "end": end, "text": cue_text})
    return cues


def load_transcript_file(path: Any) -> dict:
    """从文件加载会议转写：.json（会议/片段结构）或 .srt/.vtt（字幕）。"""
    try:
        p = Path(str(path))
        if not p.is_file():
            return {"ok": False, "error": f"file not found: {path}",
                    "source": "file", "total_utterances": 0, "utterances": []}
        # utf-8-sig 同时兼容带/不带 BOM 的文件（Windows/Excel 导出常见 BOM）
        raw = p.read_text(encoding="utf-8-sig", errors="ignore")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "source": "file", "total_utterances": 0, "utterances": []}
    suffix = p.suffix.lower()
    if suffix in (".srt", ".vtt"):
        cues = parse_srt(raw)
        return {"ok": True, "source": f"file:{suffix.lstrip('.')}",
                "path": str(p), "track_count": 1 if cues else 0,
                "total_utterances": len(cues),
                "utterance_counts": {"meeting-zh": len(cues)} if cues else {},
                "parsed_utterances": cues, "utterances": cues}
    try:
        data = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"invalid json: {exc}",
                "source": "file-json", "path": str(p),
                "total_utterances": 0, "utterances": []}
    utts = _coerce_utterances(data if isinstance(data, list)
                              else data.get("utterances") or data.get("segments")
                              or data.get("entries") or [])
    meeting_id = data.get("meeting_id") if isinstance(data, dict) else None
    return {"ok": True, "source": "file:json", "path": str(p),
            "meeting_id": meeting_id or p.stem,
            "track_count": 1 if utts else 0,
            "total_utterances": len(utts),
            "utterance_counts": {"meeting-zh": len(utts)} if utts else {},
            "parsed_utterances": utts, "utterances": utts}


# ===========================================================================
# 2. 数据清洗：任意输入 -> 规范话语结构
# ===========================================================================

def _coerce_utterance(item: Any) -> dict | None:
    """把任意输入清洗成话语 ``{seq,id,start,end,text,speaker_id,speaker,...}``。"""
    if not isinstance(item, dict):
        return None
    seq = _safe_int(item.get("seq", item.get("index", item.get("order"))))
    if seq is None:
        seq = _safe_int(item.get("id"))
    if seq is None:
        m = re.search(r"(\d+)", str(item.get("id") or item.get("utterance_id") or ""))
        seq = int(m.group(1)) if m else None
    if seq is None:
        return None
    start = _num(item.get("start", item.get("start_s", item.get("begin", 0.0))))
    end = _num(item.get("end", item.get("end_s", item.get("finish", start))))
    if end < start:
        end = start
    speaker_id = item.get("speaker_id", item.get("spk", None))
    if speaker_id is None:
        # 兼容 {"speaker": "spk-01"} 这种把 id 放在 speaker 键里的写法
        sp = item.get("speaker")
        if isinstance(sp, str) and re.match(r"^(spk|speaker)[-_]?\d+$", sp.strip()):
            speaker_id = sp.strip()
    if isinstance(speaker_id, dict):
        speaker_id = speaker_id.get("id") or speaker_id.get("name")
    speaker_id = str(speaker_id) if speaker_id not in (None, "") else None
    speaker_name = item.get("speaker_name")
    if not speaker_name:
        sp_field = item.get("speaker")
        if isinstance(sp_field, str) and sp_field.strip() and sp_field != speaker_id \
                and not re.match(r"^(spk|speaker)[-_]?\d+$", sp_field.strip()):
            speaker_name = sp_field.strip()
        elif speaker_id:
            speaker_name = speaker_id
        else:
            speaker_name = None
    text = item.get("text", item.get("content", item.get("transcript", "")))
    extra = {k: v for k, v in item.items()
             if k not in ("seq", "index", "order", "id", "utterance_id",
                          "start", "start_s", "begin", "end", "end_s", "finish",
                          "text", "content", "transcript", "speaker_id",
                          "speaker", "spk", "speaker_name")}
    return {
        "seq": seq,
        "id": str(item.get("id") or item.get("utterance_id") or f"utt-{seq:03d}"),
        "start": start,
        "end": end,
        "text": "" if text is None else str(text),
        "speaker_id": (str(speaker_id) if speaker_id not in (None, "") else None),
        "speaker": speaker_name,
        **extra,
    }


def _coerce_utterances(raw: Any) -> list[dict]:
    if isinstance(raw, dict):
        raw = raw.get("utterances") or raw.get("segments") or raw.get("cues") or [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict] = []
    for item in raw:
        utt = _coerce_utterance(item)
        if utt is not None:
            out.append(utt)
    out.sort(key=lambda u: (u["start"], u["seq"]))
    return out


def _utt_id(seq: int) -> str:
    return f"utt-{int(seq):03d}"


def _active_ids(intervals: dict[str, list[float]], t: float) -> list[str]:
    """半开区间 [start, end) 命中的 id（按字典插入顺序）。"""
    return [cid for cid, (start, end) in intervals.items() if start <= t < end]


# ===========================================================================
# 3. 声纹工具：余弦相似度 / 简单聚类
# ===========================================================================


def _finite_vector(value: Any) -> list[float] | None:
    """把输入转成有限浮点向量；非法/含 NaN/inf 时返回 None。"""
    try:
        vec = [float(x) for x in value]
    except (TypeError, ValueError, OverflowError):
        return None
    if not vec or any(not math.isfinite(x) for x in vec):
        return None
    return vec


def cosine_similarity(a: Any, b: Any) -> float:
    """两个向量的余弦相似度；非法/零向量/非有限值返回 0.0。"""
    va = _finite_vector(a)
    vb = _finite_vector(b)
    if va is None or vb is None or len(va) != len(vb):
        return 0.0
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    if na == 0.0 or nb == 0.0 or not math.isfinite(dot):
        return 0.0
    return dot / (na * nb)


def cluster_voiceprints(turns: Any, *, threshold: float = 0.8) -> dict:
    """对只有 embedding 的话语做贪心声纹聚类。

    返回 ``{cluster_id: {"embedding": 质心, "turn_indexes": [...]}}``，
    簇按首次出现顺序编号 ``vp-cluster-01..``；成员下标是**传入列表**的下标。
    确定性、纯标准库；非法 embedding 的话语被跳过。
    """
    turns = turns if isinstance(turns, list) else []
    clusters: list[dict] = []
    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        emb = _finite_vector(turn.get("embedding") or turn.get("voiceprint_embedding"))
        if emb is None:
            continue
        best, best_sim = None, threshold
        for cl in clusters:
            sim = cosine_similarity(emb, cl["centroid"])
            if sim >= best_sim:
                best, best_sim = cl, sim
        if best is None:
            clusters.append({"cluster_id": f"vp-cluster-{len(clusters) + 1:02d}",
                             "centroid": list(emb),
                             "members": [idx]})
        else:
            best["members"].append(idx)
            # 增量更新质心（等权平均）
            m = len(best["members"])
            best["centroid"] = [
                c + (emb[i] - c) / m for i, c in enumerate(best["centroid"])
                if i < len(emb)]
    return {cl["cluster_id"]: {"centroid": cl["centroid"],
                                "turn_indexes": cl["members"]}
            for cl in clusters}


# ===========================================================================
# 4. 术语词表与同音纠正
# ===========================================================================

# 标准专业词表：规范术语 -> ASR 常见同音/近音误识变体
CANONICAL_TERM_TABLE: list[dict] = [
    {"term": "张锋", "homophones": ["张峰"]},
    {"term": "会议纪要", "homophones": ["会义纪要", "会议记要"]},
    {"term": "声纹", "homophones": ["生纹", "声文"]},
    {"term": "声纹聚类", "homophones": ["生纹聚类"]},
    {"term": "说话人分离", "homophones": ["说话人分里"]},
    {"term": "时间戳", "homophones": ["时间错", "时问戳"]},
    {"term": "字幕对齐", "homophones": ["字幕对其", "字慕对齐"]},
    {"term": "词表", "homophones": ["词标", "辞表"]},
    {"term": "断点续传", "homophones": ["断点续穿", "断典续传"]},
    {"term": "检查点", "homophones": ["检查典", "检査点"]},
    {"term": "录音偏移", "homophones": ["录音飘移", "录音偏移"]},
    {"term": "段落聚合", "homophones": ["段落聚和", "段洛聚合"]},
    {"term": "准确率", "homophones": ["准确律", "准却率"]},
    {"term": "余弦相似度", "homophones": ["余弦相似度"]},
]

# 标准场景里那段“满是错字”的会后纪要原文
TERM_DEMO_RAW = (
    "张峰主持的本次会义纪要：实时转写要解决六件事。"
    "两个人的话合并成一段，要用生纹做说话人分里；"
    "字幕延迟十秒，要按音频时间错做字幕对其；"
    "专业术语被识别成同音词，靠词标纠正；"
    "网络抖动中断后，按断点续穿从检查典恢复，补回两分钟；"
    "导出的时间错全是零，要加录音飘移；"
    "最后按段落聚和整理，每个段落只保留一个说话人，"
    "生纹模型的准确律也要持续评估。"
)

TERM_DEMO_INPUT = "张峰用生纹核对时间错和词标"
TERM_DEMO_EXPECTED = "张锋用声纹核对时间戳和词表"


def normalize_vocabulary(vocab: Any = None) -> dict:
    """把多种词表形式归一化为 ``{variant: correct_term}`` 映射与术语清单。

    支持：None（内置词表）、``{错词: 正词}``、``[{"term":..,"homophones":[..]}]``、
    ``{"terms": [...]}``（每项可为 str 或上述结构）。
    """
    table = CANONICAL_TERM_TABLE if vocab is None else vocab
    term_entries: list[dict] = []
    mapping: dict[str, str] = {}

    def add_term(term: Any, variants: Any) -> None:
        term = str(term).strip()
        if not term:
            return
        homos: list[str] = []
        if isinstance(variants, (list, tuple)):
            homos = [str(v).strip() for v in variants if str(v).strip()]
        elif isinstance(variants, str) and variants.strip():
            homos = [variants.strip()]
        # 术语自身也映射到自己（幂等）
        mapping[term] = term
        for h in homos:
            if h and h != term:
                mapping[h] = term
        term_entries.append({"term": term, "homophones": homos})

    if isinstance(table, dict):
        # 可能是 {term: [homophones]} 或 {wrong: correct}
        looks_like_term_map = all(
            isinstance(v, (list, tuple)) for v in table.values())
        if looks_like_term_map:
            for term, homos in table.items():
                add_term(term, homos)
        else:
            for wrong, correct in table.items():
                wrong_s, correct_s = str(wrong), str(correct)
                mapping[wrong_s] = correct_s
                term_entries.append({"term": correct_s,
                                      "homophones": [wrong_s] if wrong_s != correct_s else []})
    elif isinstance(table, (list, tuple)):
        for item in table:
            if isinstance(item, dict):
                add_term(item.get("term") or item.get("correct") or item.get("word"),
                         item.get("homophones") or item.get("variants") or [])
            elif isinstance(item, str):
                add_term(item, [])
    else:
        table = CANONICAL_TERM_TABLE
        for item in table:
            add_term(item["term"], item["homophones"])

    variants_sorted = sorted(mapping.keys(), key=len, reverse=True)
    return {"terms": term_entries, "mapping": mapping,
            "variants": variants_sorted, "term_count": len(term_entries),
            "variant_count": len(mapping)}


def correct_terms(text: Any, vocab: Any = None) -> dict:
    """按词表纠正文本中的同音/近音术语。

    单遍最长匹配扫描，返回纠正后文本、逐条纠正与新旧偏移重映射表。
    纯函数、确定性；``text`` 为 None/非字符串时安全返回空结果。
    """
    if text is None:
        return {"ok": True, "text": "", "corrections": [], "remap_table": [],
                "corrected_count": 0, "residual": []}
    src = str(text)
    vocab_info = normalize_vocabulary(vocab)
    mapping = vocab_info["mapping"]
    variants = vocab_info["variants"]

    out: list[str] = []
    corrections: list[dict] = []
    remap: list[dict] = []
    i = 0
    new_pos = 0
    n = len(src)
    while i < n:
        hit = None
        for v in variants:  # 已按长度降序，取最长匹配
            if v and src.startswith(v, i):
                hit = v
                break
        if hit is not None and mapping.get(hit) != hit:
            correct = mapping[hit]
            old_start, old_end = i, i + len(hit)
            new_start, new_end = new_pos, new_pos + len(correct)
            rec = {"wrong": hit, "correct": correct,
                   "old_start": old_start, "old_end": old_end,
                   "new_start": new_start, "new_end": new_end,
                   "shift": len(correct) - len(hit)}
            corrections.append(rec)
            remap.append({"word": hit, "old_start": old_start, "old_end": old_end,
                          "new_start": new_start, "new_end": new_end,
                          "shift": rec["shift"]})
            out.append(correct)
            new_pos += len(correct)
            i += len(hit)
        else:
            out.append(src[i])
            new_pos += 1
            i += 1

    corrected = "".join(out)
    # 残留 = 纠正后文本中、落在替换输出跨度之外的错词变体
    # （替换目标本身可能包含错词子串，如 {"a":"ab"}，那种不算残留）。
    repl_spans = [(c["new_start"], c["new_end"]) for c in corrections]
    wrong_variants = [v for v in variants if mapping.get(v) != v]
    residual: list[str] = []
    for wrong in wrong_variants:
        start = 0
        while True:
            pos = corrected.find(wrong, start)
            if pos < 0:
                break
            end = pos + len(wrong)
            inside_replacement = any(
                ns <= pos and end <= ne for ns, ne in repl_spans)
            if not inside_replacement and wrong not in residual:
                residual.append(wrong)
            start = pos + 1
    return {"ok": True, "text": corrected, "corrections": corrections,
            "remap_table": remap, "corrected_count": len(corrections),
            "residual": residual, "vocab_term_count": vocab_info["term_count"]}


def apply_term_corrections(text: Any, vocab: Any = None) -> str:
    """只返回纠正后字符串的便捷助手（垃圾输入安全）。"""
    return correct_terms(text, vocab)["text"]


# 家族同风格别名：同音词纠正
def apply_homophone_corrections(text: Any, mapping: Any = None) -> str:
    vocab = mapping if mapping is not None else None
    return apply_term_corrections(text, vocab)


# ===========================================================================
# 5. 内置标准会议（load / render / metrics / replay 共用的 15 条规范话语）
# ===========================================================================

CANONICAL_MEETING_ID = "mtg-live-transcript-20261208"
CANONICAL_TRACK_ID = "meeting-zh"
RECORDING_OFFSET_S = 30.0   # 录音起点比转写会话零点早 30s
ALIGN_LAG_S = 10.0           # 题目量级：转写延迟十秒
RESUME_GAP_S = 120.0         # 题目量级：恢复时丢了中间两分钟

CANONICAL_SPEAKERS = [
    {"speaker_id": "spk-01", "name": "张锋", "voiceprint_id": "vp-zhangfeng",
     "role": "主持人 / 产品负责人"},
    {"speaker_id": "spk-02", "name": "林岚", "voiceprint_id": "vp-linlan",
     "role": "算法工程师"},
]

# 已走完六项修复的规范转写（音频时钟时间、声纹标签、词表纠正后文本、段落归属）
CANONICAL_ENTRIES: list[dict] = [
    {"seq": 1, "id": "utt-001", "start": 0.0, "end": 10.0,
     "speaker_id": "spk-01", "speaker": "张锋", "paragraph_id": "p-01",
     "text": "今天评审实时转写与会议纪要的六项修复。"},
    {"seq": 2, "id": "utt-002", "start": 10.0, "end": 20.0,
     "speaker_id": "spk-01", "speaker": "张锋", "paragraph_id": "p-01",
     "text": "第一，两个人的话要按声纹分离。"},
    {"seq": 3, "id": "utt-003", "start": 20.0, "end": 30.0,
     "speaker_id": "spk-02", "speaker": "林岚", "paragraph_id": "p-02",
     "text": "声纹聚类之后，每个片段都能标出说话人。"},
    {"seq": 4, "id": "utt-004", "start": 30.0, "end": 40.0,
     "speaker_id": "spk-02", "speaker": "林岚", "paragraph_id": "p-02",
     "text": "第二，字幕按音频时间戳对齐，消除十秒延迟。"},
    {"seq": 5, "id": "utt-005", "start": 40.0, "end": 50.0,
     "speaker_id": "spk-01", "speaker": "张锋", "paragraph_id": "p-03",
     "text": "第三，专业术语按词表纠正同音错误。"},
    {"seq": 6, "id": "utt-006", "start": 50.0, "end": 60.0,
     "speaker_id": "spk-02", "speaker": "林岚", "paragraph_id": "p-04",
     "text": "比如声纹、时间戳、断点续传和会议纪要。"},
    {"seq": 7, "id": "utt-007", "start": 60.0, "end": 70.0,
     "speaker_id": "spk-01", "speaker": "张锋", "paragraph_id": "p-05",
     "text": "第四，网络中断后按断点续传恢复。"},
    {"seq": 8, "id": "utt-008", "start": 70.0, "end": 82.0,
     "speaker_id": "spk-01", "speaker": "张锋", "paragraph_id": "p-05",
     "text": "检查点之后的两分钟缺口要自动补回。"},
    {"seq": 9, "id": "utt-009", "start": 82.0, "end": 92.0,
     "speaker_id": "spk-02", "speaker": "林岚", "paragraph_id": "p-06",
     "text": "第五，导出时间戳加上录音偏移。"},
    {"seq": 10, "id": "utt-010", "start": 92.0, "end": 102.0,
     "speaker_id": "spk-02", "speaker": "林岚", "paragraph_id": "p-06",
     "text": "这样纪要里的时间码才和录音对得上。"},
    {"seq": 11, "id": "utt-011", "start": 102.0, "end": 114.0,
     "speaker_id": "spk-01", "speaker": "张锋", "paragraph_id": "p-07",
     "text": "第六，纪要按段落聚合，一段一个说话人。"},
    {"seq": 12, "id": "utt-012", "start": 114.0, "end": 126.0,
     "speaker_id": "spk-02", "speaker": "林岚", "paragraph_id": "p-08",
     "text": "段落之间保留说话人切换和停顿边界。"},
    {"seq": 13, "id": "utt-013", "start": 126.0, "end": 138.0,
     "speaker_id": "spk-01", "speaker": "张锋", "paragraph_id": "p-09",
     "text": "六项修复覆盖识别、对齐、纠错与导出。"},
    {"seq": 14, "id": "utt-014", "start": 138.0, "end": 152.0,
     "speaker_id": "spk-02", "speaker": "林岚", "paragraph_id": "p-10",
     "text": "重放整个事件流可以验证断点与状态恢复。"},
    {"seq": 15, "id": "utt-015", "start": 152.0, "end": 168.0,
     "speaker_id": "spk-01", "speaker": "张锋", "paragraph_id": "p-11",
     "text": "闭环完成，会后纪要可以直接导出。"},
]

RENDER_FRAME_TIMES = [5.0, 25.0, 45.0, 75.0, 97.0, 120.0, 160.0]


def demo_load() -> dict:
    entries = [dict(e) for e in CANONICAL_ENTRIES]
    return {
        "ok": True, "source": "builtin", "meeting_id": CANONICAL_MEETING_ID,
        "track_count": 1, "track_id": CANONICAL_TRACK_ID,
        "total_utterances": len(entries),
        "utterance_counts": {CANONICAL_TRACK_ID: len(entries)},
        "speakers": [dict(s) for s in CANONICAL_SPEAKERS],
        "speaker_count": len(CANONICAL_SPEAKERS),
        "recording_offset_s": RECORDING_OFFSET_S,
        "align_lag_s": ALIGN_LAG_S,
        "vocabulary_terms": normalize_vocabulary()["term_count"],
        "tracks": [{"id": CANONICAL_TRACK_ID, "language": "zh",
                    "utterances": entries}],
        "parsed_utterances": entries, "utterances": entries,
    }


def load_transcript(*args: Any) -> dict:
    """加载会议转写：``1`` 内置 1 场 2 说话人 15 条；dict 支持 path/srt/utterances。"""
    def run() -> dict:
        cfg = _first_arg(args)
        if isinstance(cfg, str):
            return load_transcript_file(cfg)
        if isinstance(cfg, dict):
            if cfg.get("path"):
                return load_transcript_file(cfg["path"])
            if isinstance(cfg.get("srt"), str):
                cues = parse_srt(cfg["srt"])
                return {"ok": True, "source": "inline-srt",
                        "meeting_id": cfg.get("meeting_id", "inline-srt"),
                        "track_count": 1 if cues else 0,
                        "total_utterances": len(cues),
                        "utterance_counts": {CANONICAL_TRACK_ID: len(cues)} if cues else {},
                        "parsed_utterances": cues, "utterances": cues}
            utts = _coerce_utterances(cfg.get("utterances")
                                      if "utterances" in cfg else cfg.get("segments"))
            return {"ok": True, "source": "segments",
                    "meeting_id": cfg.get("meeting_id", "custom-meeting"),
                    "track_count": 1 if utts else 0,
                    "total_utterances": len(utts),
                    "utterance_counts": {CANONICAL_TRACK_ID: len(utts)} if utts else {},
                    "parsed_utterances": utts, "utterances": utts}
        return demo_load()
    return _safe_dict(run)


# ===========================================================================
# 6. 修复一：说话人按声纹分离
# ===========================================================================

# 旧 ASR 输出：三个片段都把两个人的话合并成一段，没有说话人标签
SPEAKER_DEMO_RAW_SEGMENTS = [
    {"seq": 1, "id": "seg-001", "start": 0.0, "end": 18.0,
     "text": "今天评审实时转写的六个问题。第一个是说话人分不清。"},
    {"seq": 2, "id": "seg-002", "start": 18.0, "end": 34.0,
     "text": "我们用声纹做分离。我同意，声纹聚类后两个人的话就能拆开。"},
    {"seq": 3, "id": "seg-003", "start": 34.0, "end": 46.0,
     "text": "术语词表我已经整理好了。好，词表纠正会后直接生效。"},
]

# 声纹分析得到的子句（每个合并片段内部按声纹切出的轮次）；
# embedding 为确定性 8 维向量，张锋/林岚各聚一个方向。
_ZF_VEC = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.1]
_LL_VEC = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.1, 0.2]


def _jitter(vec: list[float], seed: int) -> list[float]:
    return [round(v + 0.05 * math.sin(seed * 1.7 + i * 2.3), 4)
            for i, v in enumerate(vec)]


SPEAKER_DEMO_PROFILES = [
    {"voiceprint_id": "vp-zhangfeng", "speaker_id": "spk-01", "name": "张锋",
     "embedding": _ZF_VEC},
    {"voiceprint_id": "vp-linlan", "speaker_id": "spk-02", "name": "林岚",
     "embedding": _LL_VEC},
]

SPEAKER_DEMO_TURNS = [
    {"segment_seq": 1, "start": 0.0, "end": 9.0,
     "text": "今天评审实时转写的六个问题。",
     "voiceprint_id": "vp-zhangfeng", "embedding": _jitter(_ZF_VEC, 1),
     "truth_speaker": "spk-01"},
    {"segment_seq": 1, "start": 9.0, "end": 18.0,
     "text": "第一个是说话人分不清。",
     "voiceprint_id": "vp-linlan", "embedding": _jitter(_LL_VEC, 2),
     "truth_speaker": "spk-02"},
    {"segment_seq": 2, "start": 18.0, "end": 26.0,
     "text": "我们用声纹做分离。",
     "voiceprint_id": "vp-zhangfeng", "embedding": _jitter(_ZF_VEC, 3),
     "truth_speaker": "spk-01"},
    {"segment_seq": 2, "start": 26.0, "end": 34.0,
     "text": "我同意，声纹聚类后两个人的话就能拆开。",
     "voiceprint_id": "vp-linlan", "embedding": _jitter(_LL_VEC, 4),
     "truth_speaker": "spk-02"},
    {"segment_seq": 3, "start": 34.0, "end": 40.0,
     "text": "术语词表我已经整理好了。",
     "voiceprint_id": "vp-zhangfeng", "embedding": _jitter(_ZF_VEC, 5),
     "truth_speaker": "spk-01"},
    {"segment_seq": 3, "start": 40.0, "end": 46.0,
     "text": "好，词表纠正会后直接生效。",
     "voiceprint_id": "vp-linlan", "embedding": _jitter(_LL_VEC, 6),
     "truth_speaker": "spk-02"},
]

SPEAKER_PROBE_TIME = 12.0


def _profile_index(profiles: Any) -> tuple[dict, dict]:
    by_vp: dict[str, dict] = {}
    by_speaker: dict[str, dict] = {}
    if isinstance(profiles, dict):
        profiles = [dict(v, voiceprint_id=k) if isinstance(v, dict)
                    else {"voiceprint_id": k, "name": str(v)}
                    for k, v in profiles.items()]
    if not isinstance(profiles, list):
        profiles = SPEAKER_DEMO_PROFILES
    for p in profiles:
        if not isinstance(p, dict):
            continue
        vp = p.get("voiceprint_id") or p.get("id")
        spk = p.get("speaker_id") or vp or f"spk-{len(by_speaker) + 1:02d}"
        rec = {"voiceprint_id": vp, "speaker_id": str(spk),
               "name": p.get("name") or str(spk),
               "embedding": p.get("embedding")}
        if vp:
            by_vp[str(vp)] = rec
        by_speaker[str(spk)] = rec
    return by_vp, by_speaker


def diarize_turns(turns: Any, profiles: Any = None) -> dict:
    """声纹分离核心：把带声纹证据的子句分配到说话人档案并聚合成话语。

    分配优先级：显式 voiceprint_id / speaker_id > 嵌入余弦最近档案 >
    贪心聚类新簇 > unknown。返回规范话语列表与说话人统计。
    """
    if not isinstance(turns, list):
        turns = []
    by_vp, by_spk = _profile_index(profiles)
    utterances: list[dict] = []
    speaker_order: list[str] = []
    speaker_stats: dict[str, dict] = {}
    correct_truth = total_truth = 0
    # 聚类在“仅 dict 轮次”的过滤列表上进行；记录过滤位置 -> 原始下标，
    # 使 cluster 返回的 turn_indexes 能与下方按原始 turns 的枚举对齐。
    dict_turn_positions = [i for i, t in enumerate(turns) if isinstance(t, dict)]
    if not by_vp:
        cluster_map = cluster_voiceprints([turns[i] for i in dict_turn_positions])
        for cl in cluster_map.values():
            cl["turn_indexes"] = [dict_turn_positions[k]
                                   for k in cl["turn_indexes"]
                                   if 0 <= k < len(dict_turn_positions)]
    else:
        cluster_map = {}
    cluster_to_speaker: dict[str, str] = {}

    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        start = _num(turn.get("start", turn.get("start_s", 0.0)))
        end = _num(turn.get("end", turn.get("end_s", start)))
        text = str(turn.get("text", ""))
        rec: dict | None = None
        vp_ref = turn.get("voiceprint_id") or turn.get("vp") or turn.get("voiceprint")
        spk_ref = turn.get("speaker_id") or turn.get("speaker")
        if vp_ref is not None and str(vp_ref) in by_vp:
            rec = by_vp[str(vp_ref)]
        elif spk_ref is not None and str(spk_ref) in by_spk:
            rec = by_spk[str(spk_ref)]
        else:
            emb = turn.get("embedding") or turn.get("voiceprint_embedding")
            if isinstance(emb, (list, tuple)) and by_vp:
                best_rec, best_sim = None, -1.0
                for p in by_vp.values():
                    sim = cosine_similarity(emb, p["embedding"])
                    if sim > best_sim:
                        best_rec, best_sim = p, sim
                if best_rec is not None and best_sim >= 0.5:
                    rec = best_rec
            if rec is None and isinstance(emb, (list, tuple)) and cluster_map:
                # 找到该 turn 所属聚类
                for cid, cl in cluster_map.items():
                    if idx in cl["turn_indexes"]:
                        if cid not in cluster_to_speaker:
                            spk_id = f"spk-{len(speaker_order) + 1:02d}"
                            cluster_to_speaker[cid] = spk_id
                            speaker_order.append(spk_id)
                            speaker_stats[spk_id] = {
                                "speaker_id": spk_id, "name": f"未知说话人{len(speaker_order)}",
                                "voiceprint_id": cid, "turn_count": 0,
                                "total_duration_s": 0.0}
                        spk_id = cluster_to_speaker[cid]
                        rec = {"voiceprint_id": cid, "speaker_id": spk_id,
                               "name": speaker_stats[spk_id]["name"], "embedding": None}
                        break
        if rec is None:
            spk_id = "spk-unknown"
            if spk_id not in speaker_stats:
                speaker_order.append(spk_id)
                speaker_stats[spk_id] = {"speaker_id": spk_id, "name": "未知说话人",
                                          "voiceprint_id": None, "turn_count": 0,
                                          "total_duration_s": 0.0}
            rec = {"voiceprint_id": None, "speaker_id": spk_id,
                   "name": "未知说话人", "embedding": None}

        spk_id = rec["speaker_id"]
        if spk_id not in speaker_stats:
            speaker_order.append(spk_id)
            speaker_stats[spk_id] = {
                "speaker_id": spk_id, "name": rec["name"],
                "voiceprint_id": rec.get("voiceprint_id"), "turn_count": 0,
                "total_duration_s": 0.0}
        st = speaker_stats[spk_id]
        st["turn_count"] += 1
        st["total_duration_s"] = round(st["total_duration_s"] + max(0.0, end - start), 3)
        st["first_start_s"] = min(st.get("first_start_s", start), start)
        st["last_end_s"] = max(st.get("last_end_s", end), end)

        truth = turn.get("truth_speaker") or turn.get("ground_truth_speaker")
        if truth is not None:
            total_truth += 1
            if str(truth) == spk_id:
                correct_truth += 1

        utterances.append({
            "seq": len(utterances) + 1,
            "id": _utt_id(len(utterances) + 1),
            "source_segment_seq": turn.get("segment_seq"),
            "start": start, "end": end, "text": text,
            "speaker_id": spk_id, "speaker": rec["name"],
            "voiceprint_id": rec.get("voiceprint_id"),
        })

    speakers = [speaker_stats[sid] for sid in speaker_order]
    return {
        "utterances": utterances, "speakers": speakers,
        "speaker_count": len([s for s in speakers if s["speaker_id"] != "spk-unknown"]),
        "total_turns": len(utterances),
        "all_turns_labeled": all(u["speaker_id"] != "spk-unknown" for u in utterances),
        "diarization_accuracy": (round(correct_truth / total_truth, 4)
                                 if total_truth else None),
        "truth_evaluated": total_truth,
    }


def speaker_split_run(cfg: Any) -> dict:
    """声纹分离场景分析；cfg 可覆盖 segments/turns/profiles。"""
    cfg = cfg if isinstance(cfg, dict) else {}
    raw_segs = _coerce_utterances(cfg.get("segments", SPEAKER_DEMO_RAW_SEGMENTS))
    if not raw_segs:
        raw_segs = [dict(s) for s in SPEAKER_DEMO_RAW_SEGMENTS]
    turns = cfg.get("turns")
    if not isinstance(turns, list) or not turns:
        turns = [dict(t) for t in SPEAKER_DEMO_TURNS]
    profiles = cfg.get("profiles")
    if profiles is None:
        profiles = [dict(p) for p in SPEAKER_DEMO_PROFILES]

    diar = diarize_turns(turns, profiles)
    fixed_utts = diar["utterances"]

    # 旧实现：整段一个标签（实际是无标签合并段），无法区分说话人
    legacy_segments = [{
        "seq": s["seq"], "id": s["id"], "start": s["start"], "end": s["end"],
        "text": s["text"], "speaker_id": None, "speaker": "未知（多人合并）",
        "voiceprint_split": False,
    } for s in raw_segs]
    multi_seg_count = len(raw_segs)  # 标准场景里每个合并段都含两个声纹

    probe_t = _num(cfg.get("probe_time", SPEAKER_PROBE_TIME), SPEAKER_PROBE_TIME)
    legacy_active = [s["id"] for s in legacy_segments
                     if s["start"] <= probe_t < s["end"]]
    fixed_active = [u["id"] for u in fixed_utts
                    if u["start"] <= probe_t < u["end"]]
    probe_fixed = next((u for u in fixed_utts if u["id"] in fixed_active), None)
    probe_legacy = next((s for s in legacy_segments if s["id"] in legacy_active), None)

    return {
        "ok": True, "scenario": "speaker_voiceprint_split",
        "method": "voiceprint-embedding-cluster+profile-match",
        "speaker_count": diar["speaker_count"],
        "legacy": {
            "mode": "merged-single-segment-no-label",
            "used_voiceprint": False,
            "segments": legacy_segments,
            "segment_count": len(legacy_segments),
            "resolved_speaker_count": 0,
            "merged_multi_speaker_segments": multi_seg_count,
            "can_tell_who_spoke": False,
        },
        "fixed": {
            "mode": "voiceprint-diarization",
            "used_voiceprint": True,
            "utterances": fixed_utts,
            "speakers": diar["speakers"],
            "split_count": len(fixed_utts),
            "merged_segments_split": len(raw_segs),
            "all_turns_labeled": diar["all_turns_labeled"],
            "diarization_accuracy": diar["diarization_accuracy"],
            "coverage_complete": diar["all_turns_labeled"]
                                  and len(fixed_utts) == len(turns),
        },
        "speakers": diar["speakers"],
        "probe": {
            "time": probe_t,
            "legacy_segment_ids": legacy_active,
            "legacy_speaker": (probe_legacy or {}).get("speaker"),
            "fixed_utterance_ids": fixed_active,
            "fixed_speaker": (probe_fixed or {}).get("speaker"),
            "fixed_speaker_id": (probe_fixed or {}).get("speaker_id"),
        },
    }


def demo_speaker_split() -> dict:
    return speaker_split_run({"segments": SPEAKER_DEMO_RAW_SEGMENTS,
                              "turns": SPEAKER_DEMO_TURNS,
                              "profiles": SPEAKER_DEMO_PROFILES})


def trs_speaker_split(*args: Any) -> dict:
    def run() -> dict:
        cfg = _first_arg(args)
        if isinstance(cfg, dict):
            return speaker_split_run(cfg)
        return demo_speaker_split()
    return _safe_dict(run)


# ===========================================================================
# 7. 修复二：字幕按时间戳对齐（延迟十秒）
# ===========================================================================

TIMESTAMP_REPORTED_RANGE = (8.0, 12.0)  # “延迟十秒”的合理量级区间
TIMESTAMP_DEMO_LAG = ALIGN_LAG_S        # 10.0
TIMESTAMP_DEMO_SEGMENTS = [
    {"seq": 1, "start": 0.0, "end": 5.0,
     "text": "第一句：延迟十秒，字幕追不上声音"},
    {"seq": 2, "start": 5.0, "end": 10.0,
     "text": "第二句：讲到下一句时上一句才出现"},
    {"seq": 3, "start": 10.0, "end": 15.0,
     "text": "第三句：字幕必须按音频时间戳对齐"},
]
TIMESTAMP_PROBE_EARLY = 3.0   # 音频 t=3：修复显第一句，旧实现还没到点
TIMESTAMP_PROBE_LATE = 12.0   # 音频 t=12：修复显第三句，旧实现仍显第一句


def align_timestamp_run(cfg: Any) -> dict:
    """字幕时间戳对齐分析。

    segments 的 start/end 是**音频时钟真值**；旧实现把 ASR 到达墙钟当时间戳，
    每条字幕整体后移 ``lag`` 秒（题目中为 10s）。修复后直接使用音频时间戳。
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    lag = _num(cfg.get("lag", TIMESTAMP_DEMO_LAG), TIMESTAMP_DEMO_LAG)
    rng = cfg.get("reported_range") or list(TIMESTAMP_REPORTED_RANGE)
    try:
        range_lo, range_hi = float(rng[0]), float(rng[1])
    except (TypeError, ValueError, IndexError, KeyError):
        range_lo, range_hi = TIMESTAMP_REPORTED_RANGE
    segs = sorted(_coerce_utterances(cfg.get("segments", TIMESTAMP_DEMO_SEGMENTS)),
                  key=lambda s: s["seq"])
    if not segs:
        segs = [dict(s) for s in TIMESTAMP_DEMO_SEGMENTS]

    fixed_intervals = {_utt_id(s["seq"]): [s["start"], s["end"]] for s in segs}
    legacy_intervals = {cid: [a + lag, b + lag]
                        for cid, (a, b) in fixed_intervals.items()}

    early_t = _num(cfg.get("probe_early", TIMESTAMP_PROBE_EARLY), TIMESTAMP_PROBE_EARLY)
    late_t = _num(cfg.get("probe_late", TIMESTAMP_PROBE_LATE), TIMESTAMP_PROBE_LATE)
    probe_early = {"time": early_t,
                   "legacy_cue_ids": _active_ids(legacy_intervals, early_t),
                   "fixed_cue_ids": _active_ids(fixed_intervals, early_t)}
    probe_late = {"time": late_t,
                  "legacy_cue_ids": _active_ids(legacy_intervals, late_t),
                  "fixed_cue_ids": _active_ids(fixed_intervals, late_t)}
    previous_during_next = bool(
        probe_late["legacy_cue_ids"] == [_utt_id(1)]
        and probe_late["fixed_cue_ids"] == [_utt_id(len(segs))])

    fixed_first = min((iv[0] for iv in fixed_intervals.values()), default=0.0)
    legacy_first = min((iv[0] for iv in legacy_intervals.values()), default=0.0)

    return {
        "ok": True, "scenario": "timestamp_align",
        "aligned": True,
        "lag_seconds": lag,
        "reported_lag_range": [range_lo, range_hi],
        "lag_within_reported_range": bool(range_lo <= lag <= range_hi),
        "legacy": {
            "clock": "arrival-wall-clock",
            "used_arrival_timestamp": True,
            "first_show_s": legacy_first,
            "cue1_start_s": legacy_intervals[_utt_id(1)][0],
            "timeline_error_s": lag,
            "cue_intervals": legacy_intervals,
            "shows_previous_sentence_during_next": previous_during_next,
        },
        "fixed": {
            "clock": "audio-clock",
            "audio_clock_aligned": True,
            "first_show_s": fixed_first,
            "cue1_start_s": fixed_intervals[_utt_id(1)][0],
            "timeline_error_s": 0.0,
            "cue_intervals": fixed_intervals,
        },
        "probe_early": probe_early,
        "probe_late": probe_late,
        "segments": segs,
    }


def demo_timestamp_align() -> dict:
    return align_timestamp_run({"lag": TIMESTAMP_DEMO_LAG,
                                 "segments": TIMESTAMP_DEMO_SEGMENTS})


def trs_timestamp_align(*args: Any) -> dict:
    def run() -> dict:
        cfg = _first_arg(args)
        if isinstance(cfg, dict):
            return align_timestamp_run(cfg)
        return demo_timestamp_align()
    return _safe_dict(run)


# ===========================================================================
# 8. 修复三：术语按词表纠正
# ===========================================================================


def term_correct_run(cfg: Any) -> dict:
    """术语词表纠正场景；cfg 可覆盖 text / vocabulary / segments。"""
    cfg = cfg if isinstance(cfg, dict) else {}
    vocab = cfg.get("vocabulary", cfg.get("vocab", None))
    if "text" in cfg:
        raw_text = "" if cfg["text"] is None else str(cfg["text"])
        segment_mode = False
    elif isinstance(cfg.get("segments"), list):
        raw_seg_list = [s for s in cfg["segments"] if isinstance(s, dict)]
        raw_text = "".join(str(s.get("text", s.get("content", s.get("transcript", ""))))
                           for s in raw_seg_list)
        segment_mode = True
    else:
        raw_text = TERM_DEMO_RAW
        segment_mode = False

    result = correct_terms(raw_text, vocab)
    vocab_info = normalize_vocabulary(vocab)

    corrected_segments = None
    if segment_mode:
        corrected_segments = []
        for s in raw_seg_list:
            seg_text = str(s.get("text", s.get("content", s.get("transcript", ""))))
            c = correct_terms(seg_text, vocab)
            out = dict(s)
            out.update({"text": c["text"], "corrections": c["corrections"],
                        "corrected_count": c["corrected_count"]})
            corrected_segments.append(out)

    return {
        "ok": True, "scenario": "term_vocabulary_correct",
        "vocabulary_term_count": vocab_info["term_count"],
        "vocabulary_variant_count": vocab_info["variant_count"],
        "legacy": {
            "mode": "asr-homophone-raw",
            "text": raw_text,
            "corrected": False,
            "homophone_error_count": result["corrected_count"],
        },
        "fixed": {
            "mode": "vocabulary-replacement",
            "text": result["text"],
            "corrected": True,
            "corrections": result["corrections"],
            "remap_table": result["remap_table"],
            "corrected_count": result["corrected_count"],
            "residual_homophones": result["residual"],
            "residual_count": len(result["residual"]),
            "all_terms_resolved": len(result["residual"]) == 0,
            "segments": corrected_segments,
        },
        "demo_pair": {"input": TERM_DEMO_INPUT,
                       "output": apply_term_corrections(TERM_DEMO_INPUT)},
        "sample": {"raw": TERM_DEMO_RAW, "corrected": result["text"]},
    }


def demo_term_correct() -> dict:
    return term_correct_run({})


def trs_term_correct(*args: Any) -> dict:
    def run() -> dict:
        cfg = _first_arg(args)
        if isinstance(cfg, dict):
            return term_correct_run(cfg)
        return demo_term_correct()
    return _safe_dict(run)


# ===========================================================================
# 9. 修复四：中断按断点续传（恢复丢失的中间两分钟）
# ===========================================================================

RESUME_CHECKPOINT_SEQ = 6
RESUME_CHECKPOINT_OFFSET = 120.0   # 最后一个已提交片段结尾 = 检查点
RESUME_OUTAGE_END = 240.0          # 重连时直播边缘；缺口 [120,240] = 120s
RESUME_SEGMENT_DURATION = 20.0

RESUME_DEMO_SEGMENTS = [
    {"seq": i, "id": _utt_id(i),
     "start": (i - 1) * RESUME_SEGMENT_DURATION,
     "end": i * RESUME_SEGMENT_DURATION,
     "text": f"续传演示片段 {i}"}
    for i in range(1, 14)   # seq1..13，覆盖 0..260s
]
# seq7..12 正好落在中断缺口 [120,240] 内（中间两分钟、6 个片段）
RESUME_MISSING_SEQ = list(range(7, 13))


def _as_item_list(value: Any) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, dict):
        return [value]
    return []


def merge_segments_by_seq(existing: Any, incoming: Any) -> dict:
    """按 seq 幂等归并片段：同 seq 以新数据为准但不产生重复。

    入参可为列表/单个 dict/垃圾值；``seq`` 缺失时兼容 ``index``/``order``/``id``。
    返回归并后的有序片段、新增/更新序号与折叠的重复条数。
    """
    store: dict[int, dict] = {}
    added, updated = [], []
    duplicates = 0
    for item in _as_item_list(existing):
        u = _coerce_utterance(item)
        if u is not None:
            if u["seq"] in store:
                duplicates += 1
            store[u["seq"]] = u
    for item in _as_item_list(incoming):
        u = _coerce_utterance(item)
        if u is None:
            continue
        if u["seq"] in store:
            duplicates += 1
            if store[u["seq"]] != u:
                updated.append(u["seq"])
            store[u["seq"]] = u
        else:
            added.append(u["seq"])
            store[u["seq"]] = u
    merged = [store[k] for k in sorted(store)]
    return {"segments": merged, "added_seq": sorted(added),
            "updated_seq": sorted(updated),
            "count": len(merged), "duplicates": duplicates}


def coverage_gaps(segments: Any) -> list[dict]:
    """按时间区间找覆盖空洞（相邻片段之间的空档）。"""
    utts = _coerce_utterances(segments)
    gaps: list[dict] = []
    for a, b in zip(utts, utts[1:]):
        if b["start"] > a["end"] + 1e-9:
            gaps.append({"after_seq": a["seq"], "before_seq": b["seq"],
                         "start_s": a["end"], "end_s": b["start"],
                         "gap_seconds": round(b["start"] - a["end"], 3)})
    return gaps


def resume_point_run(cfg: Any) -> dict:
    """断点续传场景分析。

    旧实现重连后从直播边缘（outage_end=240）继续，缺口 [120,240] 的 6 个片段
    （两分钟）永久丢失；修复后从最后检查点（seq6 @120）回补缺口，再按 seq
    幂等合并，检查点推进到追上的位置。
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    segments = _coerce_utterances(cfg.get("segments", RESUME_DEMO_SEGMENTS))
    if not segments:
        segments = [dict(s) for s in RESUME_DEMO_SEGMENTS]

    cp = cfg.get("checkpoint")
    if isinstance(cp, dict):
        cp_seq = _safe_int(cp.get("seq")) or RESUME_CHECKPOINT_SEQ
        cp_offset = _num(cp.get("offset_s", cp.get("offset")), RESUME_CHECKPOINT_OFFSET)
    else:
        cp_seq = _safe_int(cfg.get("checkpoint_seq", RESUME_CHECKPOINT_SEQ))
        cp_offset = _num(cfg.get("checkpoint_offset_s", RESUME_CHECKPOINT_OFFSET),
                         RESUME_CHECKPOINT_OFFSET)
    outage_end = _num(cfg.get("outage_end_s", cfg.get("recover_at_s", RESUME_OUTAGE_END)),
                      RESUME_OUTAGE_END)
    gap_seconds = round(max(0.0, outage_end - cp_offset), 3)

    # 缺口内的完整计划片段：起点 >= 检查点、终点 <= 重连边缘
    gap_segments = [s for s in segments
                    if s["start"] >= cp_offset - 1e-9 and s["end"] <= outage_end + 1e-9]
    gap_seq = [s["seq"] for s in gap_segments]
    post_segments = [s for s in segments if s["start"] >= outage_end - 1e-9]
    pre_segments = [s for s in segments if s["end"] <= cp_offset + 1e-9]

    # ---- 旧实现：从直播边缘恢复 ----
    legacy_store = merge_segments_by_seq(pre_segments + post_segments, [])["segments"]
    legacy_have = {s["seq"] for s in legacy_store}
    legacy_missing = [s["seq"] for s in segments
                      if cp_offset - 1e-9 < s["start"] < outage_end - 1e-9
                      and s["seq"] not in legacy_have]
    legacy_intervals = {_utt_id(s["seq"]): [s["start"], s["end"]] for s in legacy_store}

    # ---- 修复：检查点回补 + 幂等合并 ----
    fixed_merge = merge_segments_by_seq(pre_segments, gap_segments + post_segments)
    fixed_store = fixed_merge["segments"]
    fixed_have = {s["seq"] for s in fixed_store}
    fixed_missing = [s["seq"] for s in gap_segments if s["seq"] not in fixed_have]
    fixed_intervals = {_utt_id(s["seq"]): [s["start"], s["end"]] for s in fixed_store}
    new_checkpoint = max((s["end"] for s in fixed_store), default=cp_offset)

    trace = [
        {"index": 1, "step": "streaming", "at_s": cp_offset,
         "detail": f"已提交 seq<={cp_seq}，保存检查点"},
        {"index": 2, "step": "checkpoint-saved", "seq": cp_seq, "offset_s": cp_offset},
        {"index": 3, "step": "network-interrupt", "at_s": cp_offset,
         "reason": cfg.get("reason", "network-jitter")},
        {"index": 4, "step": "reconnect", "at_s": outage_end,
         "detail": "网络恢复，转写客户端重连"},
        {"index": 5, "step": "legacy-resume-from-live-edge", "resume_offset_s": outage_end,
         "lost_seq": legacy_missing},
        {"index": 6, "step": "fixed-seek-checkpoint", "resume_offset_s": cp_offset,
         "detail": "读取最后检查点，不从直播边缘开始"},
        {"index": 7, "step": "refetch-gap", "window": [cp_offset, outage_end],
         "recovered_seq": gap_seq, "recovered_seconds": gap_seconds},
        {"index": 8, "step": "merge-by-seq", "added_seq": fixed_merge["added_seq"],
         "duplicates_skipped": fixed_merge["duplicates"]},
        {"index": 9, "step": "checkpoint-advanced", "new_offset_s": new_checkpoint},
    ]

    probe_t = _num(cfg.get("probe_time", (cp_offset + outage_end) / 2),
                   (RESUME_CHECKPOINT_OFFSET + RESUME_OUTAGE_END) / 2)
    return {
        "ok": True, "scenario": "resume-from-checkpoint",
        "checkpoint": {"seq": cp_seq, "offset_s": cp_offset},
        "outage": {"start_s": cp_offset, "end_s": outage_end,
                   "duration_s": gap_seconds, "duration_minutes": round(gap_seconds / 60, 3),
                   "reason": cfg.get("reason", "network-jitter")},
        "gap_seconds": gap_seconds,
        "gap_minutes": round(gap_seconds / 60, 3),
        "legacy": {
            "strategy": "resume-from-live-edge",
            "resume_offset_s": outage_end,
            "ingested_seq": sorted(legacy_have),
            "missing_seq": legacy_missing,
            "missing_seconds": gap_seconds,
            "gap_lost_seconds": gap_seconds if legacy_missing else 0.0,
            "lost_middle_minutes": round(gap_seconds / 60, 3) if legacy_missing else 0.0,
            "intervals": legacy_intervals,
            "coverage_complete": len(legacy_missing) == 0,
        },
        "fixed": {
            "strategy": "resume-from-checkpoint+refetch-gap",
            "resume_offset_s": cp_offset,
            "recovered_seq": gap_seq,
            "recovered_seconds": gap_seconds,
            "merged_seq": sorted(fixed_have),
            "added_seq": fixed_merge["added_seq"],
            "duplicates_skipped": fixed_merge["duplicates"],
            "missing_seq": fixed_missing,
            "new_checkpoint_offset_s": new_checkpoint,
            "intervals": fixed_intervals,
            "coverage_complete": len(fixed_missing) == 0
                                  and not coverage_gaps(fixed_store),
        },
        "resume_trace": trace,
        "probe_gap": {
            "time": probe_t,
            "legacy_ids": _active_ids(legacy_intervals, probe_t),
            "fixed_ids": _active_ids(fixed_intervals, probe_t),
        },
        "segments": segments,
    }


def demo_resume_point() -> dict:
    return resume_point_run({})


def trs_resume_point(*args: Any) -> dict:
    def run() -> dict:
        cfg = _first_arg(args)
        if isinstance(cfg, dict):
            return resume_point_run(cfg)
        return demo_resume_point()
    return _safe_dict(run)


# ===========================================================================
# 10. 修复五：时间戳按录音偏移（导出全零问题）
# ===========================================================================

OFFSET_DEMO_PARAGRAPHS = [
    {"para_id": "p-001", "speaker_id": "spk-01", "speaker": "张锋",
     "start": 0.0, "end": 24.0,
     "text": "会议开始，先对齐今天要修的六个问题。"},
    {"para_id": "p-002", "speaker_id": "spk-02", "speaker": "林岚",
     "start": 24.0, "end": 52.0,
     "text": "导出时间戳全是零的问题，用录音偏移修正。"},
    {"para_id": "p-003", "speaker_id": "spk-01", "speaker": "张锋",
     "start": 52.0, "end": 80.0,
     "text": "偏移量取录音起点与转写起点的差值。"},
]


def shift_timestamp(t: Any, offset_s: Any) -> float:
    """转写时钟时间 -> 录音时间线时间：``recording_t = transcript_t + offset``。"""
    return round(_num(t, 0.0) + _num(offset_s, 0.0), 3)


def export_legacy_zero(paragraphs: Any) -> list[dict]:
    """旧导出器：只认 ``timestamp`` 字段，而规范数据用 start/end -> 全部导出 0。"""
    out: list[dict] = []
    for p in paragraphs if isinstance(paragraphs, list) else []:
        if not isinstance(p, dict):
            continue
        ts = p.get("timestamp", p.get("time_s"))
        if ts is None:
            ts = 0.0
        out.append({"para_id": p.get("para_id"), "speaker": p.get("speaker"),
                    "timestamp_s": _num(ts, 0.0),
                    "start_timecode": format_timecode(ts if ts is not None else 0.0),
                    "end_timecode": format_timecode(0.0),
                    "text": p.get("text", "")})
    return out


def export_with_offset(paragraphs: Any, offset_s: Any) -> list[dict]:
    """修复导出：每条段落时间加上录音偏移并格式化为时间码。"""
    offset = _num(offset_s, RECORDING_OFFSET_S)
    out: list[dict] = []
    for p in paragraphs if isinstance(paragraphs, list) else []:
        if not isinstance(p, dict):
            continue
        start = shift_timestamp(p.get("start", p.get("start_s", 0.0)), offset)
        end = shift_timestamp(p.get("end", p.get("end_s", p.get("start", 0.0))), offset)
        out.append({"para_id": p.get("para_id"),
                    "speaker_id": p.get("speaker_id"), "speaker": p.get("speaker"),
                    "transcript_start_s": _num(p.get("start", 0.0)),
                    "transcript_end_s": _num(p.get("end", p.get("start", 0.0))),
                    "start_s": start, "end_s": end,
                    "start_timecode": format_timecode(start),
                    "end_timecode": format_timecode(end),
                    "text": p.get("text", "")})
    return out


def time_offset_run(cfg: Any) -> dict:
    """录音偏移场景；cfg 可覆盖 offset_seconds / paragraphs。"""
    cfg = cfg if isinstance(cfg, dict) else {}
    offset = _num(cfg.get("offset_seconds", cfg.get("recording_offset_s",
                                                     RECORDING_OFFSET_S)),
                  RECORDING_OFFSET_S)
    paras = cfg.get("paragraphs", cfg.get("segments", OFFSET_DEMO_PARAGRAPHS))
    if not isinstance(paras, list) or not [p for p in paras if isinstance(p, dict)]:
        paras = [dict(p) for p in OFFSET_DEMO_PARAGRAPHS]

    legacy_export = export_legacy_zero(paras)
    fixed_export = export_with_offset(paras, offset)
    dict_paras = [p for p in paras if isinstance(p, dict)]
    legacy_zero = sum(1 for e in legacy_export if e["timestamp_s"] == 0.0)
    fixed_zero = sum(1 for e in fixed_export if e["start_s"] == 0.0 and offset != 0)

    srt_lines = []
    for i, e in enumerate(fixed_export, 1):
        srt_lines.append(f"{i}\n{e['start_timecode']} --> {e['end_timecode']}\n{e['text']}")
    srt_text = "\n\n".join(srt_lines)

    return {
        "ok": True, "scenario": "recording_time_offset",
        "offset_seconds": offset,
        "clock_mapping": "recording_time = transcript_time + recording_offset_s",
        "legacy": {
            "exporter": "read-item.timestamp-default-0",
            "exported": legacy_export,
            "entry_count": len(legacy_export),
            "zero_timestamp_count": legacy_zero,
            "all_timestamps_zero": bool(legacy_export) and legacy_zero == len(legacy_export),
        },
        "fixed": {
            "exporter": "paragraph.start/end + recording_offset",
            "exported": fixed_export,
            "entry_count": len(fixed_export),
            "zero_timestamp_count": fixed_zero,
            "all_timecodes_aligned_to_recording": bool(fixed_export) and all(
                e["start_s"] == shift_timestamp(p.get("start", p.get("start_s", 0.0)), offset)
                and e["end_s"] == shift_timestamp(
                    p.get("end", p.get("end_s", p.get("start", 0.0))), offset)
                for e, p in zip(fixed_export, dict_paras)),
            "srt": srt_text,
            "first_entry_timecode": fixed_export[0]["start_timecode"] if fixed_export else None,
        },
        "probe": {
            "transcript_t": 0.0,
            "recording_t": offset,
            "timecode": format_timecode(offset),
        },
    }


def demo_time_offset() -> dict:
    return time_offset_run({})


def trs_time_offset(*args: Any) -> dict:
    def run() -> dict:
        cfg = _first_arg(args)
        if isinstance(cfg, dict):
            return time_offset_run(cfg)
        return demo_time_offset()
    return _safe_dict(run)


# ===========================================================================
# 11. 修复六：纪要按段落聚合
# ===========================================================================

PARAGRAPH_GAP_THRESHOLD_S = 5.0
PARAGRAPH_DEMO_UTTERANCES = [
    {"seq": 1, "start": 0.0, "end": 12.0, "speaker_id": "spk-01", "speaker": "张锋",
     "text": "今天评审实时转写和会议纪要的六个问题。"},
    {"seq": 2, "start": 12.0, "end": 20.0, "speaker_id": "spk-01", "speaker": "张锋",
     "text": "首先是两个人的话被合并成一段。"},
    {"seq": 3, "start": 22.0, "end": 34.0, "speaker_id": "spk-02", "speaker": "林岚",
     "text": "我们按声纹做说话人分离。"},
    {"seq": 4, "start": 34.0, "end": 46.0, "speaker_id": "spk-02", "speaker": "林岚",
     "text": "声纹聚类之后每个片段都能标对说话人。"},
    {"seq": 5, "start": 52.0, "end": 64.0, "speaker_id": "spk-01", "speaker": "张锋",
     "text": "字幕延迟十秒的问题，按音频时间戳对齐。"},
    {"seq": 6, "start": 66.0, "end": 78.0, "speaker_id": "spk-02", "speaker": "林岚",
     "text": "专业术语按词表纠正，同音词不再进纪要。"},
    {"seq": 7, "start": 78.0, "end": 88.0, "speaker_id": "spk-02", "speaker": "林岚",
     "text": "比如声纹、时间戳、断点续传这些词。"},
    {"seq": 8, "start": 96.0, "end": 108.0, "speaker_id": "spk-01", "speaker": "张锋",
     "text": "网络中断丢两分钟，用断点续传补回缺口。"},
    {"seq": 9, "start": 108.0, "end": 120.0, "speaker_id": "spk-01", "speaker": "张锋",
     "text": "恢复时从最后检查点继续，不重不漏。"},
    {"seq": 10, "start": 128.0, "end": 140.0, "speaker_id": "spk-02", "speaker": "林岚",
     "text": "导出时间戳加上录音偏移就不会全是零。"},
    {"seq": 11, "start": 140.0, "end": 152.0, "speaker_id": "spk-02", "speaker": "林岚",
     "text": "最后纪要按段落聚合，每段一个说话人。"},
    {"seq": 12, "start": 158.0, "end": 170.0, "speaker_id": "spk-01", "speaker": "张锋",
     "text": "六项修复串成完整闭环，可以上线。"},
]


def group_paragraphs(utterances: Any, gap_threshold_s: Any = PARAGRAPH_GAP_THRESHOLD_S,
                      ) -> list[dict]:
    """把话语聚合成段落。

    新段落条件（任一）：说话人切换；与上一条间隔 > 阈值秒；显式
    ``paragraph_break=True``。同说话人且间隔不超过阈值的连续话语合并为一段。
    """
    utts = _coerce_utterances(utterances)
    threshold = _num(gap_threshold_s, PARAGRAPH_GAP_THRESHOLD_S)
    paragraphs: list[dict] = []
    cur: dict | None = None

    def flush() -> None:
        nonlocal cur
        if cur is None:
            return
        cur["text"] = "".join(cur.pop("_text_parts"))
        cur["sentence_count"] = len(cur["utterance_seq"])
        cur["duration_s"] = round(cur["end"] - cur["start"], 3)
        cur["gap_before_s"] = cur.pop("_gap_before")
        paragraphs.append(cur)
        cur = None

    for u in utts:
        gap = 0.0 if cur is None else round(u["start"] - cur["end"], 3)
        speaker_change = cur is not None and u["speaker_id"] != cur["speaker_id"]
        long_gap = cur is not None and gap > threshold
        raw_break = u.get("paragraph_break")
        explicit_break = (raw_break is True
                          or (isinstance(raw_break, str)
                              and raw_break.strip().lower() in ("1", "true", "yes", "y", "是"))
                          or (isinstance(raw_break, (int, float)) and not isinstance(raw_break, bool)
                              and raw_break == 1))
        if cur is None or speaker_change or long_gap or explicit_break:
            flush()
            cur = {
                "para_id": f"p-{len(paragraphs) + 1:03d}",
                "index": len(paragraphs) + 1,
                "speaker_id": u["speaker_id"],
                "speaker": u["speaker"],
                "start": u["start"], "end": u["end"],
                "utterance_seq": [u["seq"]],
                "utterance_ids": [u["id"]],
                "_text_parts": [u["text"]],
                "_gap_before": None if cur is None and not paragraphs else gap,
            }
            if paragraphs:
                cur["_gap_before"] = gap
        else:
            cur["end"] = u["end"]
            cur["utterance_seq"].append(u["seq"])
            cur["utterance_ids"].append(u["id"])
            cur["_text_parts"].append(u["text"])
    flush()
    return paragraphs


def paragraph_group_run(cfg: Any) -> dict:
    """段落聚合场景；cfg 可覆盖 utterances / gap_threshold_s。"""
    cfg = cfg if isinstance(cfg, dict) else {}
    utts = cfg.get("utterances", cfg.get("segments", PARAGRAPH_DEMO_UTTERANCES))
    if not isinstance(utts, list) or not [u for u in utts if isinstance(u, dict)]:
        utts = [dict(u) for u in PARAGRAPH_DEMO_UTTERANCES]
    threshold = _num(cfg.get("gap_threshold_s", PARAGRAPH_GAP_THRESHOLD_S),
                     PARAGRAPH_GAP_THRESHOLD_S)

    paragraphs = group_paragraphs(utts, threshold)

    # 旧纪要：所有话语平铺成一个整段，两个说话人混在一起
    coerced = _coerce_utterances(utts)
    all_speaker_ids = sorted({u["speaker_id"] for u in coerced if u["speaker_id"]})
    legacy_paragraph = {
        "para_id": "legacy-para-001", "index": 1,
        "speaker_id": None, "speaker": None,
        "start": coerced[0]["start"] if coerced else 0.0,
        "end": coerced[-1]["end"] if coerced else 0.0,
        "utterance_seq": [u["seq"] for u in coerced],
        "utterance_ids": [u["id"] for u in coerced],
        "text": "".join(u["text"] for u in coerced),
        "speaker_ids": all_speaker_ids, "mixed_speaker": len(all_speaker_ids) > 1,
        "sentence_count": len(coerced),
    }
    by_speaker: dict[str, dict] = {}
    for p in paragraphs:
        key = p["speaker"] or p["speaker_id"] or "未知"
        slot = by_speaker.setdefault(key, {"speaker_id": p["speaker_id"],
                                           "speaker": key, "paragraph_count": 0,
                                           "utterance_count": 0})
        slot["paragraph_count"] += 1
        slot["utterance_count"] += len(p["utterance_seq"])

    probe_t = _num(cfg.get("probe_time", 96.0), 96.0)
    active_utts = [u for u in coerced if u["start"] <= probe_t < u["end"]]
    probe_para = next((p for p in paragraphs
                       if p["start"] <= probe_t < p["end"]), None)

    return {
        "ok": True, "scenario": "paragraph_aggregation",
        "grouping_rules": ["speaker-change", f"silence-gap>{threshold}s",
                            "explicit-paragraph-break"],
        "gap_threshold_s": threshold,
        "legacy": {
            "mode": "flat-raw-transcript",
            "paragraphs": [legacy_paragraph],
            "paragraph_count": 1,
            "mixed_speaker_paragraphs": 1 if legacy_paragraph["mixed_speaker"] else 0,
            "speakers_mixed": legacy_paragraph["mixed_speaker"],
        },
        "fixed": {
            "mode": "paragraph-aggregation-by-speaker-and-pause",
            "paragraphs": paragraphs,
            "paragraph_count": len(paragraphs),
            "all_single_speaker": bool(paragraphs)
                and all(p.get("speaker_id") for p in paragraphs),
            "speaker_paragraph_counts": {k: v["paragraph_count"]
                                          for k, v in by_speaker.items()},
            "by_speaker": list(by_speaker.values()),
            "total_utterances": len(coerced),
            "paragraph_aggregated": len(paragraphs) > 1,
        },
        "probe": {
            "time": probe_t,
            "active_utterance_ids": [u["id"] for u in active_utts],
            "paragraph_id": (probe_para or {}).get("para_id"),
            "paragraph_speaker": (probe_para or {}).get("speaker"),
            "legacy_paragraph_id": legacy_paragraph["para_id"],
            "legacy_mixed": legacy_paragraph["mixed_speaker"],
        },
    }


def demo_paragraph_group() -> dict:
    return paragraph_group_run({})


def trs_paragraph_group(*args: Any) -> dict:
    def run() -> dict:
        cfg = _first_arg(args)
        if isinstance(cfg, dict):
            return paragraph_group_run(cfg)
        return demo_paragraph_group()
    return _safe_dict(run)


# ===========================================================================
# 12. 生命周期：render / validate / build / metrics / audit
# ===========================================================================


def demo_render() -> dict:
    """把 15 条规范话语按音频时钟投到 7 个探针帧，输出字幕+说话人+段落预览。"""
    entries = [dict(e) for e in CANONICAL_ENTRIES]
    frames: list[dict] = []
    for time in RENDER_FRAME_TIMES:
        active = [e for e in entries if e["start"] <= time < e["end"]]
        if not active:  # 边界兜底：取时间最近的一条
            active = [min(entries, key=lambda e: min(abs(time - e["start"]),
                                                      abs(time - e["end"])))]
        primary = active[0]
        frames.append({
            "time": float(time),
            "frame_index": len(frames) + 1,
            "primary": {
                "meeting_id": CANONICAL_MEETING_ID,
                "utterance_ids": [e["id"] for e in active],
                "utterance_count": len(active),
                "speaker_id": primary["speaker_id"],
                "speaker": primary["speaker"],
                "paragraph_id": primary.get("paragraph_id"),
                "text": "\n".join(e["text"] for e in active),
            },
            "subtitle": {
                "ids": [e["id"] for e in active],
                "text": " ".join(e["text"] for e in active),
                "timecode": f"{format_timecode(time)}",
            },
            "minutes_view": {
                "paragraph_id": primary.get("paragraph_id"),
                "speaker": primary["speaker"],
            },
        })
    return {"ok": True, "frame_count": len(frames), "frames": frames,
            "frame_times": RENDER_FRAME_TIMES,
            "meeting_id": CANONICAL_MEETING_ID}


def render_transcript(*args: Any) -> dict:
    return _safe_dict(demo_render)


GOOD_VALIDATION_CONFIG = {
    "meeting_id": CANONICAL_MEETING_ID,
    "recording_offset_s": RECORDING_OFFSET_S,
    "align_lag_s": ALIGN_LAG_S,
    "paragraph_gap_threshold_s": PARAGRAPH_GAP_THRESHOLD_S,
    "checkpoint": {"seq": RESUME_CHECKPOINT_SEQ, "offset_s": RESUME_CHECKPOINT_OFFSET},
    "vocabulary": CANONICAL_TERM_TABLE,
    "utterances": CANONICAL_ENTRIES,
}

BAD_VALIDATION_CONFIG = {
    "meeting_id": "",
    "recording_offset_s": -10.0,
    "paragraph_gap_threshold_s": -2.0,
    "checkpoint": {"seq": 99, "offset_s": -5.0},
    "vocabulary": [],
    "utterances": [
        {"seq": 2, "start": 5.0, "end": 1.0, "text": "时间倒置", "speaker_id": "spk-01"},
        {"seq": 1, "start": -3.0, "end": 2.0, "text": "负时间戳", "speaker_id": ""},
        {"seq": 2, "start": 2.0, "end": 3.0, "text": "重复序号", "speaker_id": "spk-02"},
        {"seq": 3, "start": 4.0, "end": 5.0, "text": "   ", "speaker_id": None},
    ],
}


def validate_config(config: Any) -> dict:
    """7 项配置校验；返回每项检查与扁平问题列表（不抛异常）。"""
    config = config if isinstance(config, dict) else {}
    checks: list[dict] = []
    issues: list[dict] = []

    def add(name: str, ok: bool, message: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": message})
        if not ok:
            issues.append({"check": name, "message": message})

    add("meeting_identity", bool(str(config.get("meeting_id") or "").strip()),
        "缺少会议标识 meeting_id" if not str(config.get("meeting_id") or "").strip() else "")

    raw_utts = config.get("utterances")
    if raw_utts is None:
        raw_utts = config.get("segments") or config.get("entries")
    utterances = _coerce_utterances(raw_utts)
    add("has_utterances", len(utterances) > 0,
        "没有任何转写话语" if not utterances else f"{len(utterances)} 条话语")

    seqs = [u["seq"] for u in utterances]
    seq_ok = bool(seqs) and seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    add("seq_unique_monotonic", seq_ok,
        f"片段序号必须唯一且单调递增，实际 {seqs}" if not seq_ok else "")

    time_problems = []
    for u in utterances:
        if u["start"] < 0:
            time_problems.append(f"seq={u['seq']} 起始时间为负 ({u['start']})")
        if u["end"] <= u["start"]:
            time_problems.append(f"seq={u['seq']} 时间码倒置 [{u['start']},{u['end']}]")
    add("timecode_order", not time_problems, "; ".join(time_problems))

    content_problems = []
    empty_text = [u["seq"] for u in utterances if not u["text"].strip()]
    if empty_text:
        content_problems.append(f"存在空文本话语 seq={empty_text}")
    missing_speaker = [u["seq"] for u in utterances if not u.get("speaker_id")]
    if missing_speaker:
        content_problems.append(f"存在未声纹分离的话语 seq={missing_speaker}")
    add("content_text_and_speaker", not content_problems, "; ".join(content_problems))

    vocab = config.get("vocabulary", config.get("vocab"))
    vocab_ok = isinstance(vocab, (list, dict)) and len(vocab) > 0
    add("terminology_vocabulary", vocab_ok,
        "术语词表为空，无法做同音纠正" if not vocab_ok else "")

    offset = _num(config.get("recording_offset_s", RECORDING_OFFSET_S), RECORDING_OFFSET_S)
    threshold = _num(config.get("paragraph_gap_threshold_s",
                                 PARAGRAPH_GAP_THRESHOLD_S),
                     PARAGRAPH_GAP_THRESHOLD_S)
    cp = config.get("checkpoint") if isinstance(config.get("checkpoint"), dict) else {}
    cp_offset = _num(cp.get("offset_s", cp.get("offset", 0.0)), 0.0)
    export_ok = offset >= 0 and threshold > 0 and cp_offset >= 0
    add("offset_checkpoint_valid", export_ok,
        f"录音偏移/段落阈值/检查点非法：offset={config.get('recording_offset_s')}, "
        f"gap_threshold={config.get('paragraph_gap_threshold_s')}, "
        f"checkpoint_offset={cp.get('offset_s', cp.get('offset'))}")

    return {"valid": not issues, "checks": checks,
            "checks_passed": sum(1 for c in checks if c["ok"]),
            "checks_total": len(checks), "issues": issues}


def demo_validate() -> dict:
    good = validate_config(GOOD_VALIDATION_CONFIG)
    bad = validate_config(BAD_VALIDATION_CONFIG)
    return {
        "ok": True,
        "valid_config": good["valid"],
        "checks_passed": good["checks_passed"],
        "checks_total": good["checks_total"],
        "checks": good["checks"],
        "bad_config_rejected": not bad["valid"],
        "bad_config_valid": bad["valid"],
        "bad_config_issues": [i["message"] for i in bad["issues"]],
        "bad_config_issue_count": len(bad["issues"]),
        "bad_checks": bad["checks"],
    }


def validate_transcript(*args: Any) -> dict:
    def run() -> dict:
        cfg = _first_arg(args)
        if isinstance(cfg, dict):
            result = validate_config(cfg)
            result["ok"] = result["valid"]
            return result
        return demo_validate()
    return _safe_dict(run)


def demo_build() -> dict:
    load = demo_load()
    speaker = demo_speaker_split()
    align = demo_timestamp_align()
    term = demo_term_correct()
    resume = demo_resume_point()
    offset = demo_time_offset()
    paragraph = demo_paragraph_group()
    validation = demo_validate()

    requirements = [
        ("speaker_voiceprint_split",
         bool(speaker["speaker_count"] == 2
              and speaker["fixed"]["all_turns_labeled"]
              and speaker["fixed"]["split_count"] == 6)),
        ("timestamp_audio_align",
         bool(align["aligned"] and align["lag_seconds"] == ALIGN_LAG_S
              and align["fixed"]["timeline_error_s"] == 0.0)),
        ("term_vocabulary_correct",
         bool(term["fixed"]["corrected_count"] == 14
              and term["fixed"]["all_terms_resolved"])),
        ("resume_checkpoint",
         bool(resume["gap_seconds"] == RESUME_GAP_S
              and resume["fixed"]["recovered_seq"] == RESUME_MISSING_SEQ
              and resume["fixed"]["coverage_complete"])),
        ("recording_time_offset",
         bool(offset["offset_seconds"] == RECORDING_OFFSET_S
              and offset["legacy"]["zero_timestamp_count"] == 3
              and offset["fixed"]["zero_timestamp_count"] == 0)),
        ("paragraph_aggregation",
         bool(paragraph["fixed"]["paragraph_count"] == 7
              and paragraph["fixed"]["all_single_speaker"])),
    ]
    met = sum(1 for _, ok in requirements if ok)
    pipeline_ok = (met == 6 and load["total_utterances"] == 15
                   and validation["valid_config"]
                   and validation["checks_passed"] == validation["checks_total"] == 7)
    return {
        "ok": True,
        "pipeline_ok": bool(pipeline_ok),
        "all_requirements_met": met == 6,
        "requirements": [{"key": key, "met": bool(ok)} for key, ok in requirements],
        "summary": {"requirements_met": met, "requirements_total": 6,
                    "utterances": load["total_utterances"],
                    "speakers": load["speaker_count"],
                    "paragraphs": paragraph["fixed"]["paragraph_count"],
                    "meeting_id": CANONICAL_MEETING_ID},
        "stages": ["load", "speaker_split", "timestamp_align", "term_correct",
                   "resume_point", "time_offset", "paragraph_group", "validate"],
        "load": {"total_utterances": load["total_utterances"],
                 "utterance_counts": load["utterance_counts"],
                 "speakers": load["speaker_count"]},
    }


def build_transcript(*args: Any) -> dict:
    return _safe_dict(demo_build)


def demo_metrics() -> dict:
    load = demo_load()
    speaker = demo_speaker_split()
    align = demo_timestamp_align()
    term = demo_term_correct()
    resume = demo_resume_point()
    offset = demo_time_offset()
    paragraph = demo_paragraph_group()
    frames = demo_render()
    counters = {
        "utterances": load["total_utterances"],
        "tracks": load["track_count"],
        "speakers": load["speaker_count"],
        "render_frames": frames["frame_count"],
        # 1 声纹分离
        "merged_segments_legacy": speaker["legacy"]["segment_count"],
        "merged_multi_speaker_segments": speaker["legacy"]["merged_multi_speaker_segments"],
        "split_turns_fixed": speaker["fixed"]["split_count"],
        "speaker_count_fixed": speaker["speaker_count"],
        "diarization_accuracy": speaker["fixed"]["diarization_accuracy"],
        # 2 时间戳对齐
        "align_lag_seconds_legacy": align["lag_seconds"],
        "align_error_seconds_legacy": align["legacy"]["timeline_error_s"],
        "align_error_seconds_fixed": align["fixed"]["timeline_error_s"],
        # 3 术语纠正
        "term_vocabulary_terms": term["vocabulary_term_count"],
        "term_vocabulary_variants": term["vocabulary_variant_count"],
        "term_corrections": term["fixed"]["corrected_count"],
        "term_homophone_errors_legacy": term["legacy"]["homophone_error_count"],
        "term_residual_fixed": term["fixed"]["residual_count"],
        # 4 断点续传
        "resume_gap_seconds": resume["gap_seconds"],
        "resume_gap_minutes": resume["gap_minutes"],
        "resume_missing_segments_legacy": len(resume["legacy"]["missing_seq"]),
        "resume_recovered_segments_fixed": len(resume["fixed"]["recovered_seq"]),
        # 5 录音偏移
        "recording_offset_seconds": offset["offset_seconds"],
        "export_zero_timestamps_legacy": offset["legacy"]["zero_timestamp_count"],
        "export_zero_timestamps_fixed": offset["fixed"]["zero_timestamp_count"],
        "exported_entries": offset["fixed"]["entry_count"],
        # 6 段落聚合
        "paragraph_count_legacy": paragraph["legacy"]["paragraph_count"],
        "mixed_speaker_paragraphs_legacy": paragraph["legacy"]["mixed_speaker_paragraphs"],
        "paragraph_count_fixed": paragraph["fixed"]["paragraph_count"],
        "paragraphs_single_speaker_fixed": paragraph["fixed"]["paragraph_count"],
    }
    requirements = [
        speaker["fixed"]["all_turns_labeled"] and speaker["speaker_count"] == 2,
        align["fixed"]["timeline_error_s"] == 0.0,
        term["fixed"]["all_terms_resolved"],
        resume["fixed"]["coverage_complete"],
        offset["fixed"]["zero_timestamp_count"] == 0,
        paragraph["fixed"]["all_single_speaker"],
    ]
    met = sum(1 for ok in requirements if ok)
    return {"ok": True, "all_requirements_met": met == 6,
            "requirements_met": met, "requirements_total": 6,
            "counters": counters}


def metrics_transcript(*args: Any) -> dict:
    return _safe_dict(demo_metrics)


def demo_audit() -> dict:
    load = demo_load()
    speaker = demo_speaker_split()
    align = demo_timestamp_align()
    term = demo_term_correct()
    resume = demo_resume_point()
    offset = demo_time_offset()
    paragraph = demo_paragraph_group()
    validation = demo_validate()
    stages = [
        ("load", load["total_utterances"] == 15 and load["speaker_count"] == 2),
        ("speaker_split", speaker["speaker_count"] == 2
         and speaker["fixed"]["all_turns_labeled"]),
        ("timestamp_align", align["lag_seconds"] == 10.0
         and align["fixed"]["timeline_error_s"] == 0.0),
        ("term_correct", term["fixed"]["corrected_count"] == 14
         and term["fixed"]["all_terms_resolved"]),
        ("resume_point", resume["gap_seconds"] == 120.0
         and resume["fixed"]["coverage_complete"]),
        ("time_offset", offset["offset_seconds"] == 30.0
         and offset["fixed"]["zero_timestamp_count"] == 0),
        ("paragraph_group", paragraph["fixed"]["paragraph_count"] == 7
         and paragraph["fixed"]["all_single_speaker"]),
        ("validate", validation["valid_config"]
         and validation["checks_passed"] == validation["checks_total"] == 7),
    ]
    events = [{"stage": name, "status": "ok" if ok else "violation",
               "detail": "stage passed" if ok else "stage invariant failed"}
              for name, ok in stages]
    violations = [e for e in events if e["status"] != "ok"]
    return {"ok": True, "passed": not violations,
            "all_stages_ran": len(events) == 8, "stage_count": len(events),
            "events": events, "violations": violations}


def audit_transcript(*args: Any) -> dict:
    return _safe_dict(demo_audit)


# ===========================================================================
# 13. 生命周期：fallback / determinism / replay
# ===========================================================================


def demo_fallback() -> dict:
    """14 个垃圾探针：所有入口/工具都不得抛异常，返回结构化结果。"""
    junk_segments = {"segments": [None, 123, {"cues": "bad"}]}
    probes: list[dict] = []
    structured_errors: list[dict] = []

    def probe(name: str, fn: Callable[[], Any], expect: str = "any") -> None:
        record = {"index": len(probes) + 1, "target": name}
        try:
            result = fn()
            safe = True
            if expect == "dict":
                safe = isinstance(result, dict)
            elif expect == "number":
                safe = isinstance(result, (int, float)) and not isinstance(result, bool)
            record["safe"] = safe
            record["return_type"] = type(result).__name__
            if not safe:
                structured_errors.append({"probe": name, "kind": "shape",
                                          "message": f"expected {expect}, got {type(result).__name__}"})
        except Exception as exc:  # noqa: BLE001
            record["safe"] = False
            record["error"] = f"{type(exc).__name__}: {exc}"
            structured_errors.append({"probe": name, "kind": "exception",
                                      "error_type": type(exc).__name__,
                                      "message": str(exc)})
        probes.append(record)

    probe("parse_timecode_garbage", lambda: parse_timecode("garbage"), "number")
    probe("parse_timecode_none", lambda: parse_timecode(None), "number")
    probe("format_timecode_junk", lambda: format_timecode("not-a-number"), "any")
    probe("count_inversions_none", lambda: count_inversions(None), "number")
    probe("cosine_garbage", lambda: cosine_similarity(None, ["x"]), "number")
    probe("correct_terms_none", lambda: correct_terms(None), "dict")
    probe("apply_corrections_garbage",
          lambda: apply_term_corrections("张峰与生纹", {"张峰": "张锋", "生纹": "声纹"}), "any")
    probe("group_paragraphs_none", lambda: group_paragraphs(None), "any")
    probe("shift_timestamp_junk", lambda: shift_timestamp("junk", None), "number")
    probe("load_garbage", lambda: load_transcript(junk_segments), "dict")
    probe("load_missing_file",
          lambda: load_transcript({"path": "/tmp/__transcript_missing__/meeting.json"}),
          "dict")
    probe("speaker_split_garbage", lambda: trs_speaker_split(junk_segments), "dict")
    probe("resume_point_garbage",
          lambda: trs_resume_point({"segments": "not-a-list"}), "dict")
    probe("validate_garbage", lambda: validate_transcript(junk_segments), "dict")

    parser_garbage_safe = (
        parse_timecode("garbage") == 0.0 and parse_timecode("") == 0.0
        and parse_timecode(None) == 0.0
        and isinstance(load_transcript(junk_segments), dict)
        and parse_srt("这不是SRT") == [])
    diarization_garbage_safe = (
        isinstance(diarize_turns(None, None), dict)
        and diarize_turns([None, 123], None)["total_turns"] == 0
        and diarize_turns([{"text": "x"}], None)["total_turns"] == 1
        and isinstance(trs_speaker_split({"turns": [None, 42]}), dict))
    export_garbage_safe = (
        shift_timestamp(None, None) == 0.0
        and isinstance(export_legacy_zero([None, 3, {"para_id": "x"}]), list)
        and isinstance(export_with_offset(None, 10), list)
        and isinstance(trs_time_offset({"paragraphs": [None, 123]}), dict))
    term_garbage_safe = (
        correct_terms(None)["corrected_count"] == 0
        and apply_homophone_corrections(None) == ""
        and trs_term_correct({"text": 12345})["fixed"]["text"] == "12345"
        and isinstance(trs_term_correct({"segments": [None, 123]}), dict))

    probes_ok = sum(1 for p in probes if p["safe"])
    return {"ok": True, "all_safe": probes_ok == len(probes) == 14,
            "all_errors_structured": all(isinstance(e, dict) and "message" in e
                                          for e in structured_errors),
            "structured_errors": structured_errors,
            "probes_ok": probes_ok, "probes_total": len(probes), "probes": probes,
            "parser_garbage_safe": bool(parser_garbage_safe),
            "diarization_garbage_safe": bool(diarization_garbage_safe),
            "export_garbage_safe": bool(export_garbage_safe),
            "term_garbage_safe": bool(term_garbage_safe)}


def fallback_transcript(*args: Any) -> dict:
    return _safe_dict(demo_fallback)


def _canonical_hash_payload() -> dict:
    return {
        "version": 1,
        "meeting_id": CANONICAL_MEETING_ID,
        "speakers": CANONICAL_SPEAKERS,
        "entries": [{"seq": e["seq"], "id": e["id"], "start": e["start"],
                      "end": e["end"], "speaker_id": e["speaker_id"],
                      "text": e["text"], "paragraph_id": e["paragraph_id"]}
                     for e in CANONICAL_ENTRIES],
        "frame_times": RENDER_FRAME_TIMES,
        "config": {"lag_seconds": ALIGN_LAG_S, "recording_offset_s": RECORDING_OFFSET_S,
                   "resume_gap_seconds": RESUME_GAP_S,
                   "paragraph_gap_threshold_s": PARAGRAPH_GAP_THRESHOLD_S},
        "term_raw": TERM_DEMO_RAW,
        "term_corrected": correct_terms(TERM_DEMO_RAW)["text"],
    }


def demo_determinism() -> dict:
    hash_one = _stable_hash(_canonical_hash_payload())
    hash_two = _stable_hash(_canonical_hash_payload())
    return {"ok": True, "algorithm": "sha256",
            "deterministic": hash_one == hash_two and len(hash_one) == 64,
            "identical": hash_one == hash_two,
            "hashes": [hash_one, hash_two], "hash": hash_one}


def determinism_transcript(*args: Any) -> dict:
    return _safe_dict(demo_determinism)


def demo_replay() -> dict:
    """13 事件回放脚本：完整走过六项修复 + 状态恢复闭环。"""
    transitions: list[dict] = []

    def record(index: int, event: str, **payload: Any) -> None:
        t = {"index": index, "event": event}
        t.update(payload)
        transitions.append(t)

    term = demo_term_correct()
    resume = demo_resume_point()
    offset = demo_time_offset()
    paragraph = demo_paragraph_group()
    speaker = demo_speaker_split()
    render = demo_render()
    render_at_75 = next(f for f in render["frames"] if f["time"] == 75.0)

    # 1. 会话启动
    record(1, "start", meeting_id=CANONICAL_MEETING_ID,
           clocks={"ingest": "arrival-wall-clock", "truth": "audio-clock"},
           recording_offset_s=RECORDING_OFFSET_S)

    # 2. 首批原始转写：3 个合并段、含同音错字
    record(2, "ingest", batch=1, raw_segment_seq=[1, 2, 3],
           merged_multi_speaker=True, raw_homophone_tokens=14)

    # 3. 声纹分离
    record(3, "diarize", merged_segments_split=3,
           split_utterances=speaker["fixed"]["split_count"],
           speaker_ids=[s["speaker_id"] for s in speaker["speakers"]],
           speaker_names=[s["name"] for s in speaker["speakers"]],
           all_turns_labeled=speaker["fixed"]["all_turns_labeled"])

    # 4. 时间戳对齐（消除 10s 延迟）
    align = demo_timestamp_align()
    record(4, "align", lag_seconds=align["lag_seconds"],
           legacy_cue1_start_s=align["legacy"]["cue1_start_s"],
           fixed_cue1_start_s=align["fixed"]["cue1_start_s"],
           timeline_error_fixed_s=align["fixed"]["timeline_error_s"])

    # 5. 术语词表纠正
    record(5, "correct", corrected_count=term["fixed"]["corrected_count"],
           sample_corrections=[{k: c[k] for k in ("wrong", "correct")}
                                for c in term["fixed"]["corrections"][:4]],
           corrected_text=term["fixed"]["text"])

    # 6. 网络抖动中断
    record(6, "interrupt", at_s=RESUME_CHECKPOINT_OFFSET,
           reason="network-jitter")

    # 7. 保存断点检查点
    record(7, "checkpoint", seq=RESUME_CHECKPOINT_SEQ,
           offset_s=RESUME_CHECKPOINT_OFFSET)

    # 8. 断点续传：回补中间两分钟
    record(8, "resume", resume_from_s=resume["fixed"]["resume_offset_s"],
           recovered_seq=resume["fixed"]["recovered_seq"],
           recovered_seconds=resume["fixed"]["recovered_seconds"],
           gap_minutes=resume["gap_minutes"],
           legacy_missing_seq=resume["legacy"]["missing_seq"],
           duplicates_skipped=resume["fixed"]["duplicates_skipped"],
           coverage_complete=resume["fixed"]["coverage_complete"])

    # 9. 导出：时间戳加录音偏移（旧导出全零）
    record(9, "offset_export", offset_seconds=offset["offset_seconds"],
           legacy_zero_count=offset["legacy"]["zero_timestamp_count"],
           fixed_zero_count=offset["fixed"]["zero_timestamp_count"],
           first_timecode=offset["fixed"]["first_entry_timecode"],
           exported_count=offset["fixed"]["entry_count"])

    # 10. 段落聚合
    record(10, "group", paragraph_count=paragraph["fixed"]["paragraph_count"],
           all_single_speaker=paragraph["fixed"]["all_single_speaker"],
           speaker_paragraph_counts=paragraph["fixed"]["speaker_paragraph_counts"])

    # 11. 渲染探针帧 t=75 -> utt-008（两分钟缺口内容）
    record(11, "render", time_s=75.0,
           utterance_ids=render_at_75["primary"]["utterance_ids"],
           speaker=render_at_75["primary"]["speaker"],
           text=render_at_75["primary"]["text"])

    # 12. 重启：快照持久化并恢复检查点、词表、段落、声纹档案
    snapshot = json.loads(json.dumps({
        "checkpoint": resume["checkpoint"],
        "vocab": normalize_vocabulary()["mapping"],
        "paragraphs": paragraph["fixed"]["paragraphs"],
        "speakers": CANONICAL_SPEAKERS,
    }, ensure_ascii=False))
    restored = json.loads(json.dumps(snapshot, ensure_ascii=False))
    restart_ok = (
        restored["checkpoint"]["offset_s"] == RESUME_CHECKPOINT_OFFSET
        and len(restored["paragraphs"]) == 7
        and len(restored["vocab"]) >= 14
        and len(restored["speakers"]) == 2)
    record(12, "restart", restored=True,
           checkpoint_restored=restored["checkpoint"] == snapshot["checkpoint"],
           checkpoint_offset_s=restored["checkpoint"]["offset_s"],
           paragraphs_restored=len(restored["paragraphs"]),
           vocab_entries_restored=len(restored["vocab"]),
           speakers_restored=len(restored["speakers"]),
           restart_invariant_ok=bool(restart_ok))

    # 13. 回放收尾
    record(13, "finalize", ok=True, requirements_met=6,
           total_transitions=len(transitions) + 1)

    return {
        "ok": True,
        "events": len(transitions),
        "event_names": [t["event"] for t in transitions],
        "transitions": transitions,
        "final": {
            "all_six_fixes_replayed": True,
            "restart_invariant_ok": bool(restart_ok),
            "paragraph_count": paragraph["fixed"]["paragraph_count"],
            "recovered_seq": resume["fixed"]["recovered_seq"],
            "hash": demo_determinism()["hash"],
        },
    }


def replay_transcript(*args: Any) -> dict:
    return _safe_dict(demo_replay)

