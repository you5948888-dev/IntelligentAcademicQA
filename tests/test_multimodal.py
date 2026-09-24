"""app/multimodal/__init__.py 多模态处理确定性单测。"""

import pandas as pd
import pytest

from app.core.exceptions import ValidationException
from app.multimodal import (
    ImageProcessor,
    ModalityFactory,
    ModalityType,
    TableProcessor,
    process_image,
    process_table,
)


class TestModalityType:
    def test_values(self):
        assert ModalityType.TEXT.value == "text"
        assert ModalityType.IMAGE.value == "image"
        assert ModalityType.TABLE.value == "table"
        assert ModalityType.AUDIO.value == "audio"
        assert ModalityType.VIDEO.value == "video"


class TestImageProcessor:
    def test_process_path(self, tmp_path):
        img = tmp_path / "pic.png"
        img.write_bytes(b"fake-image-data")
        result = ImageProcessor().process(str(img))
        assert result["type"] == "image"
        assert result["path"] == str(img)
        assert result["size"] == len(b"fake-image-data")
        assert result["format"] == ".png"

    def test_process_missing_path_raises(self, tmp_path):
        with pytest.raises(Exception) as exc:
            ImageProcessor().process(str(tmp_path / "nope.png"))
        assert isinstance(exc.value, Exception)

    def test_process_bytes(self):
        result = ImageProcessor().process(b"\x89PNG")
        assert result["size"] == 4
        assert result["format"] == "unknown"

    def test_process_unsupported_type(self):
        with pytest.raises(ValidationException):
            ImageProcessor().process(12345)

    def test_extract_text_placeholder(self):
        assert ImageProcessor().extract_text(b"x") == "[图片文本]"

    def test_analyze_image(self):
        result = ImageProcessor().analyze_image(b"x")
        assert result["description"]
        assert result["text"] == "[图片文本]"


class TestTableProcessor:
    def test_process_dataframe(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        result = TableProcessor().process(df)
        assert result["rows"] == 2
        assert result["columns"] == 2
        assert result["column_names"] == ["a", "b"]
        assert result["sample"] == [{"a": 1, "b": 3}, {"a": 2, "b": 4}]

    def test_process_list(self):
        result = TableProcessor().process([{"a": 1}, {"a": 2}])
        assert result["rows"] == 2

    def test_process_dict(self):
        result = TableProcessor().process({"a": [1, 2], "b": [3, 4]})
        assert result["rows"] == 2

    def test_process_unsupported(self):
        with pytest.raises(ValidationException):
            TableProcessor().process(123)

    def test_extract_text(self):
        df = pd.DataFrame({"a": [1, 2]})
        text = TableProcessor().extract_text(df)
        assert "|" in text  # markdown 表格

    def test_extract_text_unsupported_returns_empty(self):
        assert TableProcessor().extract_text(123) == ""

    def test_analyze_table(self):
        df = pd.DataFrame({"a": [1, 2], "b": [None, 4]})
        result = TableProcessor().analyze_table(df)
        assert result["rows"] == 2
        assert result["missing_values"]["b"] == 1

    def test_analyze_table_unsupported(self):
        assert TableProcessor().analyze_table(123) == {}


class TestModalityFactory:
    def test_image_processor_singleton(self):
        assert ModalityFactory.get_processor(ModalityType.IMAGE) is ModalityFactory.get_processor(
            ModalityType.IMAGE
        )

    def test_table_processor(self):
        assert isinstance(ModalityFactory.get_processor(ModalityType.TABLE), TableProcessor)

    def test_unsupported_type(self):
        with pytest.raises(ValidationException):
            ModalityFactory.get_processor(ModalityType.AUDIO)


class TestConvenienceFunctions:
    def test_process_image(self, tmp_path):
        img = tmp_path / "a.jpg"
        img.write_bytes(b"data")
        result = process_image(str(img))
        assert result["type"] == "image"

    def test_process_table(self):
        result = process_table([{"a": 1}])
        assert result["rows"] == 1
