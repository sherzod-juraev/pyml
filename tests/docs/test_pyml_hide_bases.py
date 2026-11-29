"""Tests for the pyml_hide_bases docs extension.

Only the two pure functions are tested: ``should_hide_base`` (the hiding rule) and
``unwrap_hidden_bases`` (the replacement of a hidden base by its visible ancestors). The autodoc
hook and ``setup`` run only inside a Sphinx build, which the nox session ``docs`` covers.
"""

from abc import ABC

import pytest
from pyml_hide_bases import should_hide_base, unwrap_hidden_bases


class First:
    pass


class Second:
    pass


class Third:
    pass


class Mixin:
    """A public name that some tests list as an internal detail."""


class Helper(First):
    """A public name with a visible parent, listed as an internal detail by some tests."""


class _Hidden(First, Second):
    pass


class _HiddenOne(First):
    pass


class _HiddenTwo(First):
    pass


class _Nested(_Hidden):
    pass


class _OnlyObject:
    pass


class _OnlyHiddenParent(_OnlyObject):
    pass


class _Abstract(ABC, Mixin):
    pass


class TestShouldHideBase:
    @pytest.mark.parametrize("name", ["_Private", "__VeryPrivate", "_"])
    def test_hides_name_starting_with_underscore(self, name):
        base = type(name, (), {})

        result = should_hide_base(base, frozenset())

        assert result is True

    def test_hides_name_listed_in_hidden_names(self):
        result = should_hide_base(Mixin, frozenset({"Mixin"}))

        assert result is True

    def test_keeps_visible_name(self):
        result = should_hide_base(First, frozenset({"Mixin"}))

        assert result is False

    def test_hidden_name_must_match_exactly(self):
        base = type("MixinExtra", (), {})

        result = should_hide_base(base, frozenset({"Mixin"}))

        assert result is False

    def test_object_without_name_is_visible(self):
        base = object()

        result = should_hide_base(base, frozenset({"Mixin"}))  # type: ignore[arg-type]

        assert result is False


class TestUnwrapHiddenBases:
    def test_empty_list_gives_empty_list(self):
        result = unwrap_hidden_bases([], frozenset())

        assert result == []

    def test_visible_bases_are_kept_in_order(self):
        result = unwrap_hidden_bases([Second, First], frozenset())

        assert result == [Second, First]

    def test_visible_object_is_kept(self):
        result = unwrap_hidden_bases([object], frozenset())

        assert result == [object]

    def test_hidden_base_is_replaced_by_its_parents(self):
        result = unwrap_hidden_bases([_Hidden], frozenset())

        assert result == [First, Second]

    def test_nested_hidden_bases_are_unwrapped(self):
        result = unwrap_hidden_bases([_Nested], frozenset())

        assert result == [First, Second]

    def test_listed_public_name_is_replaced_by_its_parents(self):
        result = unwrap_hidden_bases([Helper], frozenset({"Helper"}))

        assert result == [First]

    def test_listed_public_name_is_kept_when_not_listed(self):
        result = unwrap_hidden_bases([Helper], frozenset())

        assert result == [Helper]

    def test_hidden_base_that_only_inherits_from_object_disappears(self):
        result = unwrap_hidden_bases([_OnlyObject], frozenset())

        assert result == []

    def test_nested_hidden_bases_that_only_inherit_from_object_disappear(self):
        result = unwrap_hidden_bases([_OnlyHiddenParent], frozenset())

        assert result == []

    def test_listed_parent_without_visible_ancestor_is_dropped(self):
        result = unwrap_hidden_bases([_Abstract], frozenset({"Mixin"}))

        assert result == [ABC]

    def test_replacement_keeps_the_position_of_the_hidden_base(self):
        after = unwrap_hidden_bases([Third, _Hidden], frozenset())
        before = unwrap_hidden_bases([_Hidden, Third], frozenset())

        assert after == [Third, First, Second]
        assert before == [First, Second, Third]

    def test_class_reached_through_a_hidden_base_is_listed_once(self):
        result = unwrap_hidden_bases([First, _HiddenOne], frozenset())

        assert result == [First]

    def test_class_shared_by_two_hidden_bases_is_listed_once(self):
        result = unwrap_hidden_bases([_HiddenOne, _HiddenTwo], frozenset())

        assert result == [First]

    def test_repeated_visible_base_is_listed_once(self):
        result = unwrap_hidden_bases([First, First], frozenset())

        assert result == [First]

    def test_input_list_is_not_changed(self):
        bases: list[type] = [_Hidden, Third]

        unwrap_hidden_bases(bases, frozenset())

        assert bases == [_Hidden, Third]
