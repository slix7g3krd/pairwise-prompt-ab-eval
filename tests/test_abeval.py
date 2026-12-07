import pytest
import ai.abeval as mod

CASES = [
    ("abe_same_params", (1,)),
    ("abe_dimension_score", (1,)),
    ("abe_sample_independent", (1,)),
    ("abe_export_id", (1,)),
    ("abe_progress_local", (1,)),
    ("abe_blind_mode", (1,)),
    ("load_abeval", (1,)),
    ("build_abeval", (1,)),
    ("render_abeval", (1,)),
    ("validate_abeval", (1,)),
    ("metrics_abeval", (1,)),
    ("audit_abeval", (1,)),
    ("fallback_abeval", (1,)),
    ("determinism_abeval", (1,)),
    ("replay_abeval", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
