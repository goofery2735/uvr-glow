"""The source file's tags and artwork ride onto every stem a run writes.

A separation produces new files, so without this each stem lands as an anonymous
track next to the file it came from. These cover the three formats the app
writes (FLAC, WAV, MP3) plus the two non-cases: a source with nothing to copy,
and a target no writer understands.
"""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

import engine


def _tone():
    return (np.sin(np.linspace(0, 200, 44100)) * 0.1).astype("float32")


def _png():
    return bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000a49444154789c6360000002000100ffff03000006000557bfabd40000000049454e44ae426082"
    )


def _collect():
    entries = []
    return entries, (lambda message, level="info": entries.append((message, level)))


def _tag_flac(path, title, artist, art=True):
    from mutagen.flac import FLAC, Picture

    audio = FLAC(str(path))
    audio["title"] = [title]
    audio["artist"] = [artist]
    audio["album"] = ["The Album"]
    if art:
        picture = Picture()
        picture.type = 3
        picture.mime = "image/png"
        picture.data = _png()
        audio.add_picture(picture)
    audio.save()


def _tag_wav(path, title, artist, art=True):
    from mutagen.id3 import APIC, TALB, TIT2, TPE1
    from mutagen.wave import WAVE

    audio = WAVE(str(path))
    audio.add_tags()
    audio.tags.add(TIT2(encoding=3, text=title))
    audio.tags.add(TPE1(encoding=3, text=artist))
    audio.tags.add(TALB(encoding=3, text="The Album"))
    if art:
        audio.tags.add(APIC(encoding=3, mime="image/png", type=3, desc="", data=_png()))
    audio.save()


def _make_input(tmp_path, suffix, tagger):
    source = tmp_path / f"song{suffix}"
    sf.write(str(source), _tone(), 44100)
    tagger(source, "Song", "Band")
    return source


def test_read_metadata_normalises_across_containers(tmp_path):
    for suffix, tagger in (
        (".flac", _tag_flac),
        (".wav", _tag_wav),
    ):
        source = _make_input(tmp_path, suffix, tagger)
        fields = engine.read_metadata(source)
        assert fields["title"] == "Song"
        assert fields["artist"] == "Band"
        assert fields["album"] == "The Album"


def test_copy_metadata_onto_flac(tmp_path):
    source = _make_input(tmp_path, ".flac", _tag_flac)
    out = tmp_path / "Instrumental_song.flac"
    sf.write(str(out), _tone(), 44100)

    entries, log = _collect()
    engine.copy_metadata(source, [str(out)], log)

    from mutagen.flac import FLAC

    got = FLAC(str(out))
    assert got["title"] == ["Song"]
    assert got["artist"] == ["Band"]
    assert got["album"] == ["The Album"]
    assert len(got.pictures) == 1
    assert entries and entries[-1][1] == "info"
    assert "cover art" in entries[-1][0]


def test_copy_metadata_onto_wav(tmp_path):
    source = _make_input(tmp_path, ".flac", _tag_flac)
    out = tmp_path / "Instrumental_song.wav"
    sf.write(str(out), _tone(), 44100)

    entries, log = _collect()
    engine.copy_metadata(source, [str(out)], log)

    from mutagen.wave import WAVE

    got = WAVE(str(out))
    assert str(got.tags["TIT2"]) == "Song"
    assert str(got.tags["TPE1"]) == "Band"
    assert str(got.tags["TALB"]) == "The Album"
    assert got.tags.getall("APIC")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed to build an MP3")
def test_copy_metadata_onto_mp3(tmp_path):
    wav = tmp_path / "seed.wav"
    sf.write(str(wav), _tone(), 44100)
    source = _make_input(tmp_path, ".flac", _tag_flac)
    out = tmp_path / "Instrumental_song.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), str(out)], check=True
    )

    engine.copy_metadata(source, [str(out)])

    from mutagen import File

    got = File(str(out), easy=True)
    assert got["title"] == ["Song"]
    assert got["artist"] == ["Band"]
    assert got["album"] == ["The Album"]
    from mutagen.id3 import ID3

    assert ID3(str(out)).getall("APIC")


def test_copy_metadata_without_tags_is_a_noop(tmp_path):
    source = tmp_path / "plain.flac"
    sf.write(str(source), _tone(), 44100)
    out = tmp_path / "Instrumental_plain.flac"
    sf.write(str(out), _tone(), 44100)

    entries, log = _collect()
    engine.copy_metadata(source, [str(out)], log)

    from mutagen.flac import FLAC

    assert not FLAC(str(out)).tags
    assert entries == []


def test_copy_metadata_reports_an_untaggable_target(tmp_path):
    source = _make_input(tmp_path, ".flac", _tag_flac)
    out = tmp_path / "Instrumental_song.aiff"
    sf.write(str(out), _tone(), 44100)

    entries, log = _collect()
    engine.copy_metadata(source, [str(out)], log)

    assert any(level == "warn" for _, level in entries), entries
