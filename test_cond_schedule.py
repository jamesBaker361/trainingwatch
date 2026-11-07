import pytest

from cond_schedule import ConditioningSchedule


def test_cond_then_uncond():
    s = ConditioningSchedule("cond:3,uncond", total_epochs=5, p_uncond=0.1)
    assert [s.phase(e) for e in range(1, 6)] == ["cond"] * 3 + ["uncond"] * 2
    assert s.drop_prob(1) == 0.1 and s.drop_prob(4) == 1.0
    assert s.is_boundary(3) and s.is_boundary(5) and not s.is_boundary(4)


def test_uncond_then_cond_explicit():
    s = ConditioningSchedule("uncond:2,cond:2")
    assert s.total_epochs == 4
    assert [s.phase(e) for e in range(1, 5)] == ["uncond", "uncond", "cond", "cond"]


def test_constant():
    s = ConditioningSchedule("cond", total_epochs=10, p_uncond=0.0)
    assert all(s.phase(e) == "cond" and s.drop_prob(e) == 0.0 for e in range(1, 11))


def test_multi_segment():
    s = ConditioningSchedule("cond:1,uncond:1,cond", total_epochs=4)
    assert [s.phase(e) for e in range(1, 5)] == ["cond", "uncond", "cond", "cond"]


@pytest.mark.parametrize("spec,total", [
    ("cond:3,uncond:3", 5),      # length mismatch
    ("cond,uncond:2", 5),        # open segment not last
    ("foo:3", None),             # bad phase
    ("cond:5,uncond", 5),        # nothing left for last segment
    ("cond:0", None),
])
def test_invalid(spec, total):
    with pytest.raises(ValueError):
        ConditioningSchedule(spec, total_epochs=total)


def test_out_of_range():
    s = ConditioningSchedule("cond:2")
    with pytest.raises(IndexError):
        s.phase(3)
