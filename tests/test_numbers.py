import pytest
from hebench.normalize import tokenize
from hebench.numbers import canonicalize_numbers, extract_numbers


@pytest.mark.parametrize("text,expected", [
    ("mujhe 500 se kam", [500]),
    ("paanch sau rupaye", [500]),
    ("five hundred rupees", [500]),
    ("पाँच सौ रुपये", [500]),
    ("do hazaar ka", [2000]),
    ("दो हजार", [2000]),
    ("dus hazaar", [10000]),
    ("ek sau paanch", [105]),
    ("twenty five", [25]),
    ("₹1,500", [1500]),
    ("rs500", [500]),
    ("teen shoes paanch sau tak", [3, 500]),
    ("add kar do", []),          # 'do' as a verb is not a number
    ("ek achha product", []),    # 'ek' as an article is not a number
    ("sau", [100]),
    ("५०० रुपये", [500]),
])
def test_extract(text, expected):
    assert extract_numbers(tokenize(text)) == expected


def test_canonicalize_makes_spoken_and_digit_forms_equal():
    a = canonicalize_numbers(tokenize("mujhe ₹500 se kam"))
    b = canonicalize_numbers(tokenize("mujhe paanch sau se kam"))
    assert a == b


@pytest.mark.parametrize("text,expected", [
    ("nike ke saath puma bhi dikhao", []),   # 'saath' = 'with', not 60
    ("saath hazaar", [60000]),               # still a number next to a multiplier
    ("साठ रुपये", [60]),                     # Devanagari 60 is unambiguous (साथ = with)
])
def test_saath_is_ambiguous(text, expected):
    assert extract_numbers(tokenize(text)) == expected
