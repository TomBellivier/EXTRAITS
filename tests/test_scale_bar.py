"""Scale bar: the bar is found by row and column analysis, its label read twice by OCR."""

from __future__ import annotations

import numpy as np
import pytest

from extraits.scale import scale_bar as sb
from extraits.scale.scale_bar import (_read_label, detect_scale_bar, find_bar_candidates,
                                      label_is_short, parse_scale_text)


def _image(h=600, w=900, background=225):
    return np.full((h, w, 3), background, dtype=np.uint8)


def _with_bar(img, x1=200, x2=600, y=480, thick=8, value=0):
    img[y:y + thick, x1:x2] = value
    return img


class FakeReader:
    """Stands for EasyOCR: returns the given texts, one per call."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = 0

    def readtext(self, image, detail=1, paragraph=False, **kwargs):
        text = self.texts[min(self.calls, len(self.texts) - 1)]
        self.calls += 1
        return [([[0, 0], [1, 0], [1, 1], [0, 1]], text, 0.9)] if text else []


# --------------------------------------------------------------------------- #
# finding the bar
# --------------------------------------------------------------------------- #
def test_a_dark_horizontal_bar_is_found_with_its_length():
    best = find_bar_candidates(_with_bar(_image()))[0]
    assert best.orientation == "horizontal"
    assert best.length == pytest.approx(400, abs=2)
    assert best.box[1] == pytest.approx(480, abs=1) and best.box[3] == pytest.approx(487, abs=1)


def test_a_light_bar_on_a_dark_background_is_found_too():
    best = find_bar_candidates(_with_bar(_image(background=20), value=250))[0]
    assert best.length == pytest.approx(400, abs=2)


def test_a_vertical_bar_is_found():
    img = _image()
    img[100:500, 700:708] = 0
    best = find_bar_candidates(img)[0]
    assert best.orientation == "vertical"
    assert best.length == pytest.approx(400, abs=2)
    x1, y1, x2, y2 = best.box
    assert (x1, y1) == pytest.approx((700, 100), abs=2) and y2 == pytest.approx(500, abs=2)


def test_large_images_are_analysed_downsampled_but_measured_in_full_pixels():
    img = _with_bar(_image(h=3000, w=4800), x1=1000, x2=3000, y=2500, thick=20)
    assert find_bar_candidates(img)[0].length == pytest.approx(2000, rel=0.01)


def test_a_bar_touching_the_image_edge_is_found():
    img = _image()
    img[0:8, 300:700] = 0
    best = find_bar_candidates(img)[0]
    assert best.length == pytest.approx(400, abs=2) and best.box[1] == 0


def test_the_frame_line_of_the_image_is_not_a_bar():
    img = _image()
    img[0:3, :] = 0                    # a thin line along the whole top edge
    assert find_bar_candidates(img) == []


def test_a_strip_lighter_than_its_only_neighbour_is_not_a_dark_bar():
    img = _image()
    img[0:20, 300:700] = 120           # grey strip at the top edge...
    img[20:28, 300:700] = 0            # ...above a black bar
    best = find_bar_candidates(img)[0]
    assert best.box[1] == pytest.approx(20, abs=1) and best.length == pytest.approx(400, abs=2)


def test_no_candidate_on_a_uniform_image_or_a_thick_block():
    assert find_bar_candidates(_image()) == []
    img = _image()
    img[100:400, 200:600] = 0          # a dark block, far thicker than a bar
    assert all(c.length < 100 or c.thickness < 50 for c in find_bar_candidates(img))


# --------------------------------------------------------------------------- #
# reading the label
# --------------------------------------------------------------------------- #
def test_a_label_with_a_unit_is_parsed():
    assert parse_scale_text("2 mm") == (2.0, "mm")
    assert parse_scale_text("0,5mm") == (0.5, "mm")
    assert parse_scale_text("500 µm") == (500.0, "µm")


def test_a_label_without_a_unit_is_rejected():
    # A bare number is most often a misread ('3 3', a catalogue number): no scale.
    assert parse_scale_text("3 3") is None
    assert parse_scale_text("Digita 201") is None
    assert parse_scale_text("") is None


def test_a_long_text_is_not_a_scale_bar_label():
    assert label_is_short("5 mm") and label_is_short("F 5 mm")
    assert not label_is_short("rectification targets 50mm x 20mm")
    assert not label_is_short("1 2 3 4 5")


CROP = np.full((60, 200, 3), 225, dtype=np.uint8)


def test_the_value_must_be_confirmed_by_a_second_read():
    reader = FakeReader("5 mm", "5mm")
    assert _read_label(reader, CROP, vertical=False)[0] == 5.0
    assert reader.calls == 2


def test_a_misread_value_is_outvoted_by_the_two_other_reads():
    assert _read_label(FakeReader("71000 um", "1000 µm", "1000 µm"), CROP, False)[0] == 1.0


def test_two_disagreeing_reads_give_no_scale():
    reader = FakeReader("71000 um", "1000 µm", "3 mm", "2 mm", "")
    assert _read_label(reader, CROP, False) is None
    assert reader.calls == 5


def test_two_reads_without_unit_stop_the_reading():
    reader = FakeReader("", "12")
    assert _read_label(reader, CROP, False) is None
    assert reader.calls == 2


def test_a_lost_digit_is_found_in_a_later_read():
    # EasyOCR drops a bold '1' in some reads: a unit alone keeps the reading going.
    reader = FakeReader("mm", "mm", "mm", "1 mm", "1 mm")
    assert _read_label(reader, CROP, False)[0] == pytest.approx(1.0)


def test_end_of_a_decimal_is_not_a_value():
    assert parse_scale_text(",5 mm") is None
    assert parse_scale_text("),5 mm") is None
    assert parse_scale_text("0,5 mm") == (0.5, "mm")


# --------------------------------------------------------------------------- #
# whole detection
# --------------------------------------------------------------------------- #
def test_scale_is_the_bar_length_over_the_value(monkeypatch):
    monkeypatch.setattr(sb, "_ensure_ocr_reader", lambda: FakeReader("2 mm"))
    det = detect_scale_bar(_with_bar(_image()))
    assert det.px_per_mm == pytest.approx(200, rel=0.01)
    assert det.ocr_text == "2 mm" and 0 < det.bar_quality < 1


def test_a_bar_without_a_readable_label_gives_no_scale(monkeypatch):
    monkeypatch.setattr(sb, "_ensure_ocr_reader", lambda: FakeReader("ABC"))
    det = detect_scale_bar(_with_bar(_image()))
    assert det.px_per_mm is None
