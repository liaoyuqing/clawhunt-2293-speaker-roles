"""Role mapping tests: host by question ratio, guests by order, unknown, cap."""

from __future__ import annotations

from ipsr.roles import (AUDIENCE, GUEST, HOST, UNDETERMINABLE_RATIO, UNKNOWN,
                        SpeakerInput, fold_overflow, map_roles)


def spk(label, first, texts, duration=1.0):
    return SpeakerInput(label=label, first_seen=first, texts=list(texts),
                        duration=duration)


def test_host_is_the_speaker_asking_most_questions():
    speakers = [spk("spk1", 0.0, ["这个方案怎么定？", "我们先看数据。"]),
                spk("spk2", 1.0, ["我看可以。", "没有问题。"]),
                spk("spk3", 2.0, ["同意。", "收到。"])]
    roles = map_roles(speakers, ["Ada", "Bo"])
    assert roles[0].role == HOST
    assert roles[0].label == "spk1"
    assert [r.role for r in roles[1:]] == [GUEST, GUEST]
    assert [r.display_name for r in roles[1:]] == ["Ada", "Bo"]


def test_guests_follow_appearance_order_not_label_order():
    speakers = [spk("spk2", 5.0, ["好。"]), spk("spk1", 0.0, ["为什么？"]),
                spk("spk3", 1.0, ["明白。"])]
    roles = map_roles(speakers, ["Ada", "Bo"])
    by_label = {r.label: r for r in roles}
    assert by_label["spk1"].role == HOST
    assert by_label["spk2"].display_name == "Bo"   # appeared after spk3
    assert by_label["spk3"].display_name == "Ada"


def test_tie_on_question_ratio_goes_to_the_earlier_appearance():
    speakers = [spk("spk2", 9.0, ["什么？"]), spk("spk1", 1.0, ["什么？"])]
    roles = map_roles(speakers, [])
    assert roles[0].label == "spk1"
    assert roles[0].role == HOST


def test_all_ratios_below_threshold_leave_every_role_unknown():
    speakers = [spk("spk1", 0.0, ["我们开始。"]), spk("spk2", 1.0, ["好的。"])]
    roles = map_roles(speakers, ["Ada"])
    assert all(r.role == UNKNOWN for r in roles)
    assert all(r.display_name == r.label for r in roles)
    assert UNDETERMINABLE_RATIO == 0.05


def test_onsite_source_allows_an_audience_role():
    speakers = [spk("spk1", 0.0, ["大家好，我是主持。", "第一位嘉宾怎么看？"]),
                spk("spk2", 1.0, ["谢谢。"]), spk("spk3", 2.0, ["我也说两句。"]),
                spk("spk4", 3.0, ["台下旁听。"]),]
    roles = map_roles(speakers, ["Ada"], source="onsite")
    roles_by_label = {r.label: r for r in roles}
    assert roles_by_label["spk1"].role == HOST
    assert roles_by_label["spk2"].role == GUEST      # the one named guest
    assert roles_by_label["spk3"].role == AUDIENCE
    assert roles_by_label["spk4"].role == AUDIENCE
    assert roles_by_label["spk4"].display_name == "audience2"
    assert AUDIENCE in {r.role for r in roles}


def test_dialogue_source_never_produces_an_audience_role():
    speakers = [spk("spk1", 0.0, ["你好？"]), spk("spk2", 1.0, ["好。"]),
                spk("spk3", 2.0, ["在。"]), spk("spk4", 3.0, ["嗯。"])]
    roles = map_roles(speakers, ["Ada"], source="dialogue")
    assert AUDIENCE not in {r.role for r in roles}


def test_surplus_guest_names_are_left_unused_and_names_are_not_repeated():
    speakers = [spk("spk1", 0.0, ["为什么？"]), spk("spk2", 1.0, ["因为。"])]
    roles = map_roles(speakers, ["Ada", "Bo", "Cid"])
    names = [r.display_name for r in roles]
    assert names == ["host", "Ada"]
    assert "Bo" not in names and "Cid" not in names


def test_missing_guest_names_fall_back_to_guest_numbers():
    speakers = [spk("spk1", 0.0, ["为什么？"]), spk("spk2", 1.0, ["因为。"])]
    roles = map_roles(speakers, [])
    assert roles[1].display_name == "guest1"


def test_question_ratio_is_reported_per_speaker():
    speakers = [spk("spk1", 0.0, ["这是什么？", "好的。"]), spk("spk2", 1.0, ["嗯。"])]
    roles = map_roles(speakers, [])
    assert roles[0].question_ratio == 0.5
    assert roles[1].question_ratio == 0.0


def test_fold_overflow_maps_the_least_speaking_to_unknown():
    # every speaker asks the same single question, so the host is decided by
    # appearance order and the cap is decided purely by speech time
    speakers = [spk("s%d" % i, float(i), ["为什么？"], duration=float(i + 1))
                for i in range(10)]
    roles = map_roles(speakers, [])
    folded_roles, folded = fold_overflow(roles, {r.label: r.first_seen + 1 for r in roles},
                                         limit=8)
    assert folded == ["s0", "s1"]
    assert len(folded_roles) == 10
    assert sum(1 for r in folded_roles if r.role == UNKNOWN) == 2


def test_empty_speaker_list_returns_empty_roles():
    assert map_roles([], []) == []
