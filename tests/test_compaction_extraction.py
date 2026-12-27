from __future__ import annotations

import importlib

from test_memory_loop import _load_plugin


def _provider():
    plugin = _load_plugin()
    return plugin.LanceDBMemoryProvider(), importlib.import_module(f"{plugin.__name__}.src.extraction")


def _messages():
    return [{"role": "user", "content": f"synthetic {i}"} for i in range(3)]


def test_successful_precompression_skips_identical_end_once():
    provider, _ = _provider()
    calls = []
    provider._extract_and_store = lambda messages, source: calls.append(source) or []
    messages = _messages()
    provider.on_pre_compress(messages)
    provider.on_session_end(messages)
    provider.on_session_end(messages)
    assert calls == ["pre_compress", "session_end"]


def test_failed_precompression_retries_on_end():
    provider, extraction = _provider()
    calls = []
    provider._extract_and_store = lambda messages, source: calls.append(source) or extraction.ExtractionFailure()
    provider.on_pre_compress(_messages())
    provider.on_session_end(_messages())
    assert calls == ["pre_compress", "session_end"]


def test_changed_messages_and_session_switch_do_not_skip():
    provider, _ = _provider()
    calls = []
    provider._extract_and_store = lambda messages, source: calls.append(source) or []
    provider.on_pre_compress(_messages())
    provider.on_session_end(_messages() + [{"role": "user", "content": "new fact"}])
    provider.on_pre_compress(_messages())
    provider.on_session_switch("another")
    provider.on_session_end(_messages())
    assert calls == ["pre_compress", "session_end", "pre_compress", "session_end"]


def test_provider_failure_is_retryable(monkeypatch):
    provider, extraction = _provider()
    pmod = importlib.import_module(f"{provider.__class__.__module__}")
    calls = []
    def fail(messages, context):
        calls.append(1)
        return extraction.ExtractionFailure()
    monkeypatch.setattr(pmod, "extract", fail)
    provider.on_pre_compress(_messages())
    provider.on_session_end(_messages())
    assert len(calls) == 2

def test_session_switch_waits_for_extraction():
    import threading

    provider, _ = _provider()
    started = threading.Event()
    release = threading.Event()
    switched = threading.Event()

    def extract(messages, source):
        started.set()
        assert release.wait(5)
        return []

    provider._extract_and_store = extract
    worker = threading.Thread(target=provider.on_pre_compress, args=(_messages(),))
    switch = threading.Thread(target=lambda: (provider.on_session_switch("new"), switched.set()))
    worker.start()
    assert started.wait(5)
    switch.start()
    try:
        assert not switched.wait(0.05)
    finally:
        release.set()
        worker.join(5)
        switch.join(5)
    assert switched.is_set()
    assert provider._pre_compress_fingerprint is None
