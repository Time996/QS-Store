from xml.etree.ElementTree import Element, SubElement

import pytest

from scripts.check_research import ARCHIVE, validate


def fixtures():
    return [Element("testcase", classname=key.rsplit(".", 1)[0], name=key.rsplit(".", 1)[1]) for key in ARCHIVE]


def test_public_entrypoint_requires_every_archive_test_to_be_discovered():
    items = fixtures()
    assert len(items) == 7
    assert not validate(items, require_archive=True)
    with pytest.raises(SystemExit, match="Missing"):
        validate(items[:-1])
    for item, why in zip(items, ARCHIVE.values(), strict=True):
        SubElement(item, "skipped", message=why)
    assert validate(items) == set(ARCHIVE)
    with pytest.raises(SystemExit, match="Unexpected skip"):
        validate(items, require_archive=True)


def test_other_reasons_and_same_name_outside_expected_class_fail():
    items = fixtures()
    skip = SubElement(items[-1], "skipped", message="other reason")
    with pytest.raises(SystemExit, match="Unexpected skip"):
        validate(items)
    skip.set("message", list(ARCHIVE.values())[-1])
    items[-1].set("classname", "another.module")
    with pytest.raises(SystemExit, match="Unexpected skip"):
        validate(items)
