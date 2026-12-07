"""ai/transcript.py 六项修复的深度行为测试。

仓库自带 test_transcript.py 只做 15 入口的冒烟契约；本文件锁定标准场景
fn(1) 的关键值与自定义输入/垃圾输入契约。与仓库外
``/home/zhangfeng/feedback/transcript_selfcheck/behavior_check.py`` 同源。
"""

import json
from pathlib import Path

import pytest

import ai.transcript as m

ENTRIES = [
    "trs_speaker_split", "trs_timestamp_align", "trs_term_correct",
    "trs_resume_point", "trs_time_offset", "trs_paragraph_group",
    "load_transcript", "build_transcript", "render_transcript",
    "validate_transcript", "metrics_transcript", "audit_transcript",
    "fallback_transcript", "determinism_transcript", "replay_transcript",
]

JUNK = {"segments": [None, 123, {"cues": "bad"}]}


@pytest.mark.parametrize("name", ENTRIES)
def test_entry_demo_ok_dict(name):
    r = getattr(m, name)(1)
    assert isinstance(r, dict) and r.get("ok") is True


@pytest.mark.parametrize("name", ENTRIES)
def test_entry_garbage_safe(name):
    fn = getattr(m, name)
    for arg in ((), (None,), (JUNK,)):
        r = fn(*arg)
        assert isinstance(r, dict)


def test_speaker_split_canonical():
    sp = m.trs_speaker_split(1)
    assert sp["speaker_count"] == 2
    assert [s["name"] for s in sp["speakers"]] == ["张锋", "林岚"]
    assert [s["turn_count"] for s in sp["speakers"]] == [3, 3]
    assert sp["fixed"]["split_count"] == 6
    assert sp["fixed"]["all_turns_labeled"] is True
    assert sp["fixed"]["diarization_accuracy"] == 1.0
    assert sp["legacy"]["resolved_speaker_count"] == 0
    assert sp["legacy"]["merged_multi_speaker_segments"] == 3
    assert sp["probe"]["fixed_utterance_ids"] == ["utt-002"]
    assert sp["probe"]["fixed_speaker"] == "林岚"


def test_speaker_split_embedding_custom():
    r = m.trs_speaker_split({"turns": [
        {"start": 0, "end": 1, "text": "甲", "embedding": [1.0, 0.0]},
        {"start": 1, "end": 2, "text": "乙", "embedding": [0.0, 1.0]}],
        "profiles": [
            {"voiceprint_id": "pA", "speaker_id": "spk-A", "name": "甲",
             "embedding": [1.0, 0.0]},
            {"voiceprint_id": "pB", "speaker_id": "spk-B", "name": "乙",
             "embedding": [0.0, 1.0]}],
        "segments": [{"seq": 1, "start": 0, "end": 2, "text": "合并"}]})
    assert [u["speaker"] for u in r["fixed"]["utterances"]] == ["甲", "乙"]
    assert m.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert m.cosine_similarity(None, None) == 0.0


def test_timestamp_align_ten_seconds():
    ta = m.trs_timestamp_align(1)
    assert ta["lag_seconds"] == 10.0
    assert ta["lag_within_reported_range"] is True
    assert ta["legacy"]["timeline_error_s"] == 10.0
    assert ta["legacy"]["cue_intervals"]["utt-001"] == [10.0, 15.0]
    assert ta["fixed"]["timeline_error_s"] == 0.0
    assert ta["fixed"]["cue_intervals"]["utt-001"] == [0.0, 5.0]
    assert ta["probe_early"]["fixed_cue_ids"] == ["utt-001"]
    assert ta["probe_early"]["legacy_cue_ids"] == []
    assert ta["probe_late"]["legacy_cue_ids"] == ["utt-001"]
    assert ta["probe_late"]["fixed_cue_ids"] == ["utt-003"]


def test_timestamp_align_custom():
    r = m.trs_timestamp_align({"lag": 1.0, "segments": [
        {"seq": 1, "start": 0, "end": 2, "text": "A"},
        {"seq": 2, "start": 2, "end": 4, "text": "B"}]})
    assert r["legacy"]["cue_intervals"]["utt-001"] == [1.0, 3.0]
    assert r["fixed"]["cue_intervals"]["utt-002"] == [2.0, 4.0]


def test_term_correct_canonical():
    tc = m.trs_term_correct(1)
    assert tc["vocabulary_term_count"] == 14
    assert tc["fixed"]["corrected_count"] == 14
    assert tc["fixed"]["all_terms_resolved"] is True
    text = tc["fixed"]["text"]
    for bad in ("张峰", "会义纪要", "生纹", "说话人分里", "时间错", "字幕对其",
                "词标", "断点续穿", "检查典", "录音飘移", "段落聚和", "准确律"):
        assert bad not in text
    for good in ("张锋", "会议纪要", "声纹", "说话人分离", "时间戳", "字幕对齐",
                 "词表", "断点续传", "检查点", "录音偏移", "段落聚合", "准确率"):
        assert good in text
    assert tc["demo_pair"]["output"] == "张锋用声纹核对时间戳和词表"
    assert m.apply_term_corrections("生纹识别") == "声纹识别"


def test_term_correct_custom_vocab_and_segments():
    r = m.trs_term_correct({"text": "qwik", "vocabulary": {"qwik": "quick"}})
    assert r["fixed"]["text"] == "quick"
    r2 = m.trs_term_correct({"segments": [{"text": "张峰与生纹"}]})
    assert r2["fixed"]["segments"][0]["text"] == "张锋与声纹"
    assert m.correct_terms(None)["corrected_count"] == 0


def test_resume_point_two_minute_gap():
    rp = m.trs_resume_point(1)
    assert rp["gap_seconds"] == 120.0
    assert rp["gap_minutes"] == 2.0
    assert rp["checkpoint"] == {"seq": 6, "offset_s": 120.0}
    assert rp["legacy"]["missing_seq"] == [7, 8, 9, 10, 11, 12]
    assert rp["legacy"]["coverage_complete"] is False
    assert rp["fixed"]["recovered_seq"] == [7, 8, 9, 10, 11, 12]
    assert rp["fixed"]["coverage_complete"] is True
    assert rp["fixed"]["duplicates_skipped"] == 0
    assert rp["probe_gap"]["legacy_ids"] == []
    assert rp["probe_gap"]["fixed_ids"] == ["utt-010"]
    assert len(rp["resume_trace"]) == 9


def test_resume_point_custom_and_merge():
    r = m.trs_resume_point({"checkpoint_seq": 3, "checkpoint_offset_s": 60,
                            "outage_end_s": 120,
                            "segments": [{"seq": i, "start": (i - 1) * 20,
                                          "end": i * 20, "text": str(i)}
                                         for i in range(1, 8)]})
    assert r["fixed"]["recovered_seq"] == [4, 5, 6]
    merged = m.merge_segments_by_seq([{"seq": 1, "text": "a"}],
                                    [{"seq": 1, "text": "a2"}, {"seq": 2, "text": "b"}])
    assert merged["count"] == 2 and merged["updated_seq"] == [1]
    assert m.coverage_gaps([{"seq": 1, "start": 0, "end": 10},
                            {"seq": 2, "start": 15, "end": 20}])[0]["gap_seconds"] == 5.0


def test_time_offset_export():
    to = m.trs_time_offset(1)
    assert to["offset_seconds"] == 30.0
    assert to["legacy"]["zero_timestamp_count"] == 3
    assert to["legacy"]["all_timestamps_zero"] is True
    assert to["fixed"]["zero_timestamp_count"] == 0
    assert [e["start_timecode"] for e in to["fixed"]["exported"]] == [
        "00:00:30,000", "00:00:54,000", "00:01:22,000"]
    assert "00:00:30,000 --> 00:00:54,000" in to["fixed"]["srt"]
    assert m.parse_timecode("00:00:02,500") == pytest.approx(2.5)
    assert m.format_timecode(2.5) == "00:00:02,500"
    assert m.parse_timecode("garbage") == 0.0


def test_time_offset_custom():
    r = m.trs_time_offset({"offset_seconds": 10,
                           "paragraphs": [{"para_id": "x", "start": 0, "end": 5,
                                           "text": "t"}]})
    e = r["fixed"]["exported"][0]
    assert (e["start_s"], e["end_s"]) == (10.0, 15.0)
    assert e["start_timecode"] == "00:00:10,000"


def test_paragraph_group_canonical():
    pg = m.trs_paragraph_group(1)
    assert pg["fixed"]["paragraph_count"] == 7
    assert pg["fixed"]["speaker_paragraph_counts"] == {"张锋": 4, "林岚": 3}
    assert pg["fixed"]["all_single_speaker"] is True
    assert [p["utterance_seq"] for p in pg["fixed"]["paragraphs"]] == [
        [1, 2], [3, 4], [5], [6, 7], [8, 9], [10, 11], [12]]
    assert pg["legacy"]["paragraph_count"] == 1
    assert pg["legacy"]["mixed_speaker_paragraphs"] == 1
    assert pg["probe"]["paragraph_id"] == "p-005"
    assert pg["probe"]["paragraph_speaker"] == "张锋"
    assert pg["probe"]["active_utterance_ids"] == ["utt-008"]


def test_paragraph_threshold_rules():
    u = [{"seq": 1, "start": 0, "end": 10, "speaker_id": "s1", "speaker": "甲", "text": "a"},
         {"seq": 2, "start": 30, "end": 40, "speaker_id": "s1", "speaker": "甲", "text": "b"}]
    assert len(m.group_paragraphs(u, 5.0)) == 2
    assert len(m.group_paragraphs(u, 20.0)) == 1
    u2 = u + [{"seq": 3, "start": 41, "end": 50, "speaker_id": "s2", "speaker": "乙",
               "text": "c"}]
    assert len(m.group_paragraphs(u2, 99.0)) == 2  # 说话人切换必分段


def test_load_builtin_and_srt_file(tmp_path: Path):
    ld = m.load_transcript(1)
    assert ld["total_utterances"] == 15
    assert ld["utterance_counts"] == {"meeting-zh": 15}
    assert ld["speaker_count"] == 2
    srt = tmp_path / "m.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:03,500\n第一句\n\n"
                   "2\n00:00:04,250 --> 00:00:06,000\nSecond\n", encoding="utf-8")
    fl = m.load_transcript({"path": str(srt)})
    assert fl["total_utterances"] == 2
    assert fl["parsed_utterances"][0]["start"] == pytest.approx(1.0)
    assert fl["parsed_utterances"][1]["start"] == pytest.approx(4.25)
    assert m.load_transcript({"path": "/tmp/__no_such_transcript__.json"})["ok"] is False


def test_build_render_validate_lifecycle():
    bd = m.build_transcript(1)
    assert bd["pipeline_ok"] is True and bd["all_requirements_met"] is True
    assert bd["summary"]["requirements_met"] == 6
    rd = m.render_transcript(1)
    assert rd["frame_count"] == 7
    by_time = {f["time"]: f for f in rd["frames"]}
    assert by_time[75.0]["primary"]["utterance_ids"] == ["utt-008"]
    assert "两分钟" in by_time[75.0]["primary"]["text"]
    assert by_time[160.0]["primary"]["utterance_ids"] == ["utt-015"]
    vd = m.validate_transcript(1)
    assert vd["valid_config"] is True
    assert (vd["checks_passed"], vd["checks_total"]) == (7, 7)
    assert vd["bad_config_rejected"] is True
    assert vd["bad_config_issue_count"] >= 5


def test_metrics_audit_fallback_determinism_replay():
    ms = m.metrics_transcript(1)
    assert ms["all_requirements_met"] is True and ms["requirements_met"] == 6
    c = ms["counters"]
    assert c["term_corrections"] == 14 and c["resume_gap_seconds"] == 120.0
    assert c["export_zero_timestamps_legacy"] == 3 and c["paragraph_count_fixed"] == 7
    au = m.audit_transcript(1)
    assert au["passed"] is True and au["stage_count"] == 8 and au["violations"] == []
    fb = m.fallback_transcript(1)
    assert fb["all_safe"] is True and fb["structured_errors"] == []
    assert (fb["probes_ok"], fb["probes_total"]) == (14, 14)
    assert all(fb[k] for k in ("parser_garbage_safe", "diarization_garbage_safe",
                               "export_garbage_safe", "term_garbage_safe"))
    dt = m.determinism_transcript(1)
    assert dt["deterministic"] is True and len(dt["hash"]) == 64
    rp = m.replay_transcript(1)
    assert rp["events"] == 13 and len(rp["transitions"]) == 13
    tr = {t["event"]: t for t in rp["transitions"]}
    assert tr["resume"]["recovered_seq"] == [7, 8, 9, 10, 11, 12]
    assert tr["group"]["speaker_paragraph_counts"] == {"张锋": 4, "林岚": 3}
    assert tr["offset_export"]["first_timecode"] == "00:00:30,000"
    assert tr["restart"]["restart_invariant_ok"] is True
    # 哈希载荷可 JSON 序列化
    json.dumps(m._canonical_hash_payload(), ensure_ascii=False)


# ---------------------------------------------------------------------------
# 对抗性审查发现的边界回归
# ---------------------------------------------------------------------------

def test_timecode_millisecond_leading_zeros_preserved():
    assert m.parse_timecode("00:00:00,001") == pytest.approx(0.001)
    assert m.parse_timecode("00:00:01,001") == pytest.approx(1.001)
    assert m.parse_timecode("01:02:03,007") == pytest.approx(3723.007)
    assert m.parse_timecode("00:00:02,5") == pytest.approx(2.5)
    assert m.format_timecode(0.001) == "00:00:00,001"
    for ms in range(1000):
        assert m.parse_timecode(f"00:00:01,{ms:03d}") == pytest.approx(1 + ms / 1000)


def test_timecode_and_helpers_survive_non_finite_and_huge():
    assert m.format_timecode(float("inf")) == "00:00:00,000"
    assert m.format_timecode(10**400) == "00:00:00,000"
    assert m.shift_timestamp(10**400, 0) == 0.0
    assert m.count_inversions([float("inf")]) == 0
    assert m.cosine_similarity([float("nan")], [1.0]) == 0.0
    assert m.cluster_voiceprints([{"embedding": ["x"]}]) == {}
    assert m.cluster_voiceprints([{"embedding": [None]}]) == {}
    out = m.export_with_offset([{"start": float("inf"), "end": 1}], 30)
    assert isinstance(out, list) and isinstance(out[0]["start_timecode"], str)


def test_merge_segments_garbage_and_duplicate_count():
    assert m.merge_segments_by_seq(123, [])["count"] == 0
    assert m.merge_segments_by_seq([], 123)["count"] == 0
    assert m.merge_segments_by_seq(True, [])["count"] == 0
    mg = m.merge_segments_by_seq([{"seq": 1}, {"seq": 1}],
                                 [{"seq": 2}, {"seq": 2}])
    assert mg["count"] == 2 and mg["duplicates"] == 2
    mg2 = m.merge_segments_by_seq([{"index": 1, "text": "a"}], [])
    assert mg2["count"] == 1 and mg2["segments"][0]["seq"] == 1


def test_diarize_cluster_index_aligned_with_interspersed_junk():
    d = m.diarize_turns([
        None,
        {"start": 0, "end": 1, "embedding": [1.0, 0.0]},
        {"start": 1, "end": 2, "embedding": [0.0, 1.0]}], [])
    assert d["all_turns_labeled"] is True
    assert [u["speaker_id"] for u in d["utterances"]] == ["spk-01", "spk-02"]


def test_term_residual_span_aware_for_substring_target():
    r = m.trs_term_correct({"text": "a", "vocabulary": {"a": "ab"}})
    assert r["fixed"]["text"] == "ab"
    assert r["fixed"]["residual_homophones"] == []
    assert r["fixed"]["all_terms_resolved"] is True


def test_bom_prefixed_json_meeting_loads(tmp_path: Path):
    p = tmp_path / "bom.json"
    p.write_bytes(
        b'\xef\xbb\xbf{"meeting_id":"bom","utterances":['
        b'{"seq":1,"start":0,"end":1,"text":"x","speaker_id":"s1"}]}')
    fl = m.load_transcript({"path": str(p)})
    assert fl["ok"] is True and fl["meeting_id"] == "bom"
    assert fl["total_utterances"] == 1


def test_align_bad_reported_range_falls_back():
    ta = m.trs_timestamp_align(
        {"reported_range": {"a": 1},
         "segments": [{"seq": 1, "start": 0, "end": 1, "text": "x"}]})
    assert ta["reported_lag_range"] == [8.0, 12.0]
    assert ta["lag_within_reported_range"] is True


def test_paragraph_break_string_truthiness():
    # 显式边界打在“后一条”话语上："false"/"0" 不得触发分段，"true" 必须触发
    base = [
        {"seq": 1, "start": 0, "end": 1, "speaker_id": "s", "speaker": "x",
         "text": "a"},
        {"seq": 2, "start": 2, "end": 3, "speaker_id": "s", "speaker": "x",
         "text": "b", "paragraph_break": "false"}]
    assert len(m.group_paragraphs(base, 99.0)) == 1
    base[1]["paragraph_break"] = "true"
    assert len(m.group_paragraphs(base, 99.0)) == 2
    base[1]["paragraph_break"] = "0"
    assert len(m.group_paragraphs(base, 99.0)) == 1
    base[1]["paragraph_break"] = True
    assert len(m.group_paragraphs(base, 99.0)) == 2


def test_time_offset_alignment_flag_with_mixed_junk():
    to = m.trs_time_offset({"offset_seconds": 10, "paragraphs": [
        None, {"para_id": "A", "start": 0, "end": 5},
        {"para_id": "B", "start": 100, "end": 110}]})
    assert [e["start_s"] for e in to["fixed"]["exported"]] == [10.0, 110.0]
    assert to["fixed"]["all_timecodes_aligned_to_recording"] is True
