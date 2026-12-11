from hebench.normalize import normalize_text


def test_punct_and_case():
    assert normalize_text("Nike, Shoes!") == "nike shoes"


def test_devanagari_matras_survive():
    assert normalize_text("नाइकी जूते।") == "नाइकी जूते"


def test_nukta_and_chandrabindu_unified():
    assert normalize_text("हज़ार") == normalize_text("हजार")
    assert normalize_text("पाँच") == normalize_text("पांच")


def test_digit_letter_split_and_commas():
    assert normalize_text("rs500") == "rs 500"
    assert normalize_text("₹1,500") == "1500"
