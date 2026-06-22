from rag.ingestion.cleaner import clean_text, is_mostly_cjk


def test_clean_text_collapses_spaces_and_newlines():
    text = " A   B\r\n\r\n\r\n C ​"
    assert clean_text(text) == "A B\n\nC"


def test_is_mostly_cjk():
    assert is_mostly_cjk("这是一个企业业务文档")
    assert not is_mostly_cjk("This is an enterprise document")
