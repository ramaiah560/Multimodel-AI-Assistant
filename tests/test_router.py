import pytest

from app.core.router import ModalityRouter, RejectedInput, sniff_mime
from app.core.schemas import Modality

R = ModalityRouter(max_bytes=10_000)


@pytest.mark.parametrize("head,expected", [
    (b"%PDF-1.7\n...", Modality.PDF),
    (b"\x89PNG\r\n\x1a\n" + b"\0" * 8, Modality.IMAGE),
    (b"\xff\xd8\xff\xe0\0\x10JFIF", Modality.IMAGE),
    (b"RIFF\0\0\0\0WEBPVP8 ", Modality.IMAGE),
    (b"RIFF\0\0\0\0WAVEfmt ", Modality.AUDIO),
    (b"ID3\x04\0\0", Modality.AUDIO),
    (b"\0\0\0\x20ftypM4A \0\0", Modality.AUDIO),
    (b"\0\0\0\x20ftypisom\0\0", Modality.VIDEO),
    (b"\x1a\x45\xdf\xa3\x01", Modality.VIDEO),
    ("Invoice total: 42 €".encode(), Modality.TEXT),
])
def test_routes_by_magic_bytes(head, expected):
    assert R.route(head, 100, "x").modality == expected


def test_client_extension_is_not_trusted():
    # a PDF renamed to .png is still routed to the document parser
    assert R.route(b"%PDF-1.4", 100, "photo.png").processor == "document_parser"


def test_truncated_utf8_prefix_is_still_text():
    head = "héllo wörld".encode()[:-1]  # cut mid multi-byte char
    assert sniff_mime(head) == "text/plain"


def test_rejects_too_large_empty_and_unknown():
    with pytest.raises(RejectedInput) as e:
        R.route(b"%PDF", 10_001, "a.pdf")
    assert e.value.status_code == 413
    with pytest.raises(RejectedInput):
        R.route(b"%PDF", 0, "a.pdf")
    with pytest.raises(RejectedInput):
        R.route(b"\x00\x01\x02\x03binary", 100, "a.bin")


def test_text_with_odd_extension_rejected():
    with pytest.raises(RejectedInput):
        R.route(b"#!/bin/sh\nrm -rf /", 100, "script.sh")


def test_disabled_modality():
    r = ModalityRouter(10_000, allowed={Modality.PDF})
    with pytest.raises(RejectedInput):
        r.route(b"ID3\x04", 100, "a.mp3")
