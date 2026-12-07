import pytest
import ai.transcript as mod

CASES = [
    ("trs_speaker_split", (1,)),
    ("trs_timestamp_align", (1,)),
    ("trs_term_correct", (1,)),
    ("trs_resume_point", (1,)),
    ("trs_time_offset", (1,)),
    ("trs_paragraph_group", (1,)),
    ("load_transcript", (1,)),
    ("build_transcript", (1,)),
    ("render_transcript", (1,)),
    ("validate_transcript", (1,)),
    ("metrics_transcript", (1,)),
    ("audit_transcript", (1,)),
    ("fallback_transcript", (1,)),
    ("determinism_transcript", (1,)),
    ("replay_transcript", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
