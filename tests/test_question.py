"""Question detection: endings, interrogatives, splitting and ratios."""

from __future__ import annotations

from ipsr.question import INTERROGATIVES, is_question, question_ratio, split_sentences


def test_question_mark_ends_a_question():
    assert is_question("这个方案可行吗？") is True
    assert is_question("Is this the right room?") is True


def test_statement_is_not_a_question():
    assert is_question("我们把数据整理好了。") is False


def test_interrogative_word_counts_without_a_question_mark():
    assert is_question("想确认一下为什么延期。") is True
    assert is_question("先看什么指标。") is True


def test_every_marker_in_the_table_can_trigger():
    for word in INTERROGATIVES:
        assert is_question("关于" + word + "的部分") is True, word


def test_blank_sentence_is_not_a_question():
    assert is_question("   ") is False


def test_split_keeps_terminators_and_drops_empty_pieces():
    got = split_sentences("第一句。第二句？第三句！")
    assert got == ["第一句。", "第二句？", "第三句！"]


def test_split_handles_newlines():
    assert len(split_sentences("a\nb\n")) == 2


def test_ratio_counts_across_all_utterances():
    ratio, hits, total = question_ratio(["这是什么？我们先看。", "好的。"])
    assert (hits, total) == (1, 3)
    assert abs(ratio - 1 / 3) < 1e-3


def test_ratio_of_empty_input_is_zero():
    assert question_ratio([]) == (0.0, 0, 0)
