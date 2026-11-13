import pytest
import requests

from memcliff.tokenizer import ServerTokenizer


def test_server_tokenizer_calls(requests_mock):
    requests_mock.post("http://x/tokenize", json={"tokens": [1, 2, 3]})
    assert ServerTokenizer("http://x").tokenize("abc") == [1, 2, 3]
    assert requests_mock.last_request.json() == {"content": "abc", "add_special": False}


def test_server_tokenizer_detokenize(requests_mock):
    requests_mock.post("http://x/detokenize", json={"content": "abc"})
    assert ServerTokenizer("http://x/").detokenize([1, 2]) == "abc"
    assert requests_mock.last_request.json() == {"tokens": [1, 2]}


def test_server_tokenizer_apply_template(requests_mock):
    requests_mock.post("http://x/apply-template", json={"prompt": "<u>hi</u>"})
    assert ServerTokenizer("http://x").apply_template("hi") == "<u>hi</u>"
    assert requests_mock.last_request.json() == {
        "messages": [{"role": "user", "content": "hi"}]}


def test_server_tokenizer_raises_on_error(requests_mock):
    requests_mock.post("http://x/tokenize", status_code=500)
    with pytest.raises(requests.HTTPError):
        ServerTokenizer("http://x").tokenize("abc")
