"""Summarizer fallback selection and reporting without network access."""

from types import SimpleNamespace

import pytest

from legroom.compressors.llm_summarizer import LLMSummarizer


@pytest.mark.parametrize('configured', [False, True])
def test_precomputed_fallback_is_used_and_reported(configured, monkeypatch):
    summarizer = LLMSummarizer(api_key='test-only' if configured else None)
    monkeypatch.setattr(summarizer, '_request', lambda *args: None)
    result = summarizer.compress('Original source evidence. ' * 100, fallback='Retained source evidence.')
    assert result.compressed == 'Retained source evidence.'
    assert result.fallback_used
    assert result.summary_prompt_used is configured
    assert result.tokens_saved > 0


def test_fallback_compressor_receives_requested_model(monkeypatch):
    calls = []

    class Fallback:
        def compress(self, content, *, model):
            calls.append(model)
            return SimpleNamespace(compressed='Retained evidence.')

    result = LLMSummarizer().compress('Source evidence. ' * 100, model='gpt-4', fallback=Fallback())
    assert calls == ['gpt-4']
    assert result.fallback_used
    assert result.compressed == 'Retained evidence.'


@pytest.mark.parametrize('fallback', ['', 'inflated ' * 1000])
def test_invalid_fallback_does_not_delete_or_inflate_source(fallback):
    result = LLMSummarizer().compress('Original evidence.', fallback=fallback)
    assert result.compressed == 'Original evidence.'
    assert result.fallback_used


@pytest.mark.asyncio
async def test_async_failure_and_disabled_paths_report_fallback(monkeypatch):
    async def unavailable(*args):
        return None

    for configured in (False, True):
        summarizer = LLMSummarizer(api_key='test-only' if configured else None)
        monkeypatch.setattr(summarizer, '_request_async', unavailable)
        result = await summarizer.compress_async('Original evidence.')
        assert result.compressed == 'Original evidence.'
        assert result.fallback_used


def test_oversized_source_falls_back_without_partial_model_request(monkeypatch):
    from legroom.compressors import llm_summarizer as module

    monkeypatch.setattr(module, '_MAX_SUMMARY_INPUT_TOKENS', 20)
    source = 'Background source evidence. ' * 40 + 'MIDDLE_KEY_73 ' + 'Tail source evidence. ' * 40
    summarizer = LLMSummarizer(api_key='test-only')

    def unexpected_request(*args):
        raise AssertionError('oversized source must not be summarized partially')

    monkeypatch.setattr(summarizer, '_request', unexpected_request)
    result = summarizer.compress(source)
    assert result.compressed == source
    assert result.fallback_used
    assert not result.summary_prompt_used
    assert result.metadata['fallback_reason'] == 'input_token_limit'
    fallback = summarizer.compress(source, fallback='Retained MIDDLE_KEY_73 evidence.')
    assert fallback.compressed == 'Retained MIDDLE_KEY_73 evidence.'


@pytest.mark.asyncio
async def test_async_oversized_source_preserves_entire_document(monkeypatch):
    from legroom.compressors import llm_summarizer as module

    monkeypatch.setattr(module, '_MAX_SUMMARY_INPUT_TOKENS', 20)
    source = 'Background source evidence. ' * 40 + 'MIDDLE_KEY_73 ' + 'Tail source evidence. ' * 40
    summarizer = LLMSummarizer(api_key='test-only')

    async def unexpected_request(*args):
        raise AssertionError('oversized source must not be summarized partially')

    monkeypatch.setattr(summarizer, '_request_async', unexpected_request)
    result = await summarizer.compress_async(source)
    assert result.compressed == source
    assert result.fallback_used
    assert not result.summary_prompt_used
    assert result.metadata['fallback_reason'] == 'input_token_limit'


@pytest.mark.parametrize('document', [
    b'not-json', b'\xff', None, {}, {'choices': []}, {'choices': [{'finish_reason': [], 'message': {'content': 'partial'}}]}, {'choices': [{'message': None}]},
    {'choices': [{'message': {'content': None}}]},
    {'choices': [{'message': {'content': ''}}]},
    {'choices': [{'message': {'content': 'partial'}, 'finish_reason': 'length'}]},
    {'choices': [{'message': {'content': 'refused', 'refusal': 'refusal'}}]},
])
@pytest.mark.parametrize('mode', ['summarize', 'extract_values'])
@pytest.mark.asyncio
async def test_invalid_completion_envelopes_use_fallback_in_both_paths(document, mode, monkeypatch):
    import httpx

    from legroom.compressors import llm_summarizer as module

    body = {'content': document} if isinstance(document, bytes) else {'json': document}
    response = httpx.Response(200, request=httpx.Request('POST', 'https://test.invalid'), **body)
    monkeypatch.setattr(module.httpx, 'post', lambda *args, **kwargs: response)

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            return response

    monkeypatch.setattr(module.httpx, 'AsyncClient', lambda **kwargs: Client())
    summarizer = LLMSummarizer(api_key='test-only')
    source = 'Original source evidence.'
    result = summarizer.compress(source, mode=mode, fallback='Retained evidence.')
    assert result.fallback_used
    assert result.compressed == 'Retained evidence.'
    asynchronous = await summarizer.compress_async(source, mode=mode)
    assert asynchronous.fallback_used
    assert asynchronous.compressed == source


@pytest.mark.parametrize('mode,content', [('summarize', 'Concise evidence.'), ('extract_values', '{"key":"KEY_73"}')])
def test_completed_model_text_is_still_accepted(mode, content, monkeypatch):
    import httpx

    from legroom.compressors import llm_summarizer as module

    response = httpx.Response(200, json={'choices': [
        {'finish_reason': 'stop', 'message': {'content': content}},
    ]}, request=httpx.Request('POST', 'https://test.invalid'))
    monkeypatch.setattr(module.httpx, 'post', lambda *args, **kwargs: response)
    result = LLMSummarizer(api_key='test-only').compress('Original source evidence. ' * 20, mode=mode)
    assert not result.fallback_used
    assert result.summary_prompt_used
    assert 'evidence' in result.compressed if mode == 'summarize' else 'KEY_73' in result.compressed


@pytest.mark.parametrize('summary', ['Original source evidence.', 'Expanded speculative description. ' * 100])
@pytest.mark.asyncio
async def test_summary_without_token_savings_uses_fallback(summary, monkeypatch):
    summarizer = LLMSummarizer(api_key='test-only')
    monkeypatch.setattr(summarizer, '_request', lambda *args: summary)

    async def generated(*args):
        return summary

    monkeypatch.setattr(summarizer, '_request_async', generated)
    source = 'Original source evidence.'
    result = summarizer.compress(source, fallback='Source evidence.')
    assert result.compressed == 'Source evidence.'
    assert result.fallback_used
    assert result.metadata['fallback_reason'] == 'no_token_savings'
    asynchronous = await summarizer.compress_async(source)
    assert asynchronous.compressed == source
    assert asynchronous.fallback_used
    assert asynchronous.metadata['fallback_reason'] == 'no_token_savings'


def test_structured_value_extraction_is_not_rejected_for_representation_overhead(monkeypatch):
    summarizer = LLMSummarizer(api_key='test-only')
    extracted = '{"approval_code": "KEY_73", "source": "explicitly extracted value"}'
    monkeypatch.setattr(summarizer, '_request', lambda *args: extracted)
    result = summarizer.compress('KEY_73', mode='extract_values')
    assert result.compressed == extracted
    assert not result.fallback_used


@pytest.mark.parametrize('base,expected', [
    (None, 'https://api.openai.com/v1/chat/completions'),
    ('https://test.invalid/v1', 'https://test.invalid/v1/chat/completions'),
    ('https://test.invalid/v1/', 'https://test.invalid/v1/chat/completions'),
    ('https://test.invalid/proxy/v1?api-version=example', 'https://test.invalid/proxy/v1/chat/completions?api-version=example'),
    ('https://test.invalid', 'https://test.invalid/chat/completions'),
])
@pytest.mark.asyncio
async def test_summarizer_preserves_base_url_in_every_request_path(base, expected, monkeypatch):
    import httpx

    from legroom.compressors import llm_summarizer as module

    urls = []
    payloads = []

    def respond(url, **kwargs):
        urls.append(url)
        payloads.append(kwargs["json"])
        return httpx.Response(200, json={'choices': [{'message': {'content': '{"value":"KEY_73"}'}, 'finish_reason': 'stop'}]},
                              request=httpx.Request('POST', url))

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, **kwargs):
            return respond(url, **kwargs)

    monkeypatch.setattr(module.httpx, 'post', respond)
    monkeypatch.setattr(module.httpx, 'AsyncClient', lambda **kwargs: Client())
    summarizer = LLMSummarizer(api_base=base, api_key='test-only')
    source = 'Original source evidence. ' * 100
    for mode in ('summarize', 'extract_values'):
        assert not summarizer.compress(source, mode=mode).fallback_used
        assert not (await summarizer.compress_async(source, mode=mode)).fallback_used
    assert urls == [expected] * 4
    assert payloads[0] == payloads[1]
    assert payloads[2] == payloads[3]
    assert [m["role"] for m in payloads[0]["messages"]] == ["system", "user"]
    assert payloads[2]["response_format"] == {"type": "json_object"}
