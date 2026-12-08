"""Lectura, copia y preservación de metadatos, portada y marca de procesado."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mutagen import File as MutagenFile
from mutagen.flac import FLAC, Picture
from mutagen.id3 import (
    APIC,
    COMM,
    ID3,
    TALB,
    TCON,
    TDRC,
    TIT2,
    TPE1,
    TPE2,
    TRCK,
)
from mutagen.mp3 import MP3
from mutagen.mp4 import MP4, MP4Cover
from mutagen.oggvorbis import OggVorbis
from mutagen.wave import WAVE

from . import DEFAULT_SUFFIX, PROCESSED_TAG_MARKER


@dataclass
class CoverArt:
    data: bytes
    mime: str = "image/jpeg"


@dataclass
class TrackMetadata:
    title: str | None = None
    artist: str | None = None
    album: str | None = None
    albumartist: str | None = None
    genre: str | None = None
    date: str | None = None
    tracknumber: str | None = None
    comment: str | None = None
    cover_art: CoverArt | None = None


def _first_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    text = str(value).strip()
    return text or None


def _extract_id3_tags(tags: ID3 | None) -> TrackMetadata:
    meta = TrackMetadata()
    if not tags:
        return meta

    def get_text(frame_id: str) -> str | None:
        frame = tags.get(frame_id)
        if frame is None:
            return None
        if hasattr(frame, "text") and frame.text:
            return str(frame.text[0]).strip() or None
        return str(frame).strip() or None

    meta.title = get_text("TIT2")
    meta.artist = get_text("TPE1")
    meta.album = get_text("TALB")
    meta.albumartist = get_text("TPE2")
    meta.genre = get_text("TCON")
    meta.date = get_text("TDRC") or get_text("TYER")
    meta.tracknumber = get_text("TRCK")

    comments: list[str] = []
    for frame in tags.getall("COMM"):
        for text in frame.text:
            cleaned = str(text).strip()
            if cleaned:
                comments.append(cleaned)
    if comments:
        meta.comment = " | ".join(dict.fromkeys(comments))

    apics = tags.getall("APIC")
    if apics:
        pic = apics[0]
        if pic.data:
            meta.cover_art = CoverArt(data=bytes(pic.data), mime=pic.mime or "image/jpeg")

    return meta


def _extract_vorbis_tags(audio: Any) -> TrackMetadata:
    meta = TrackMetadata()
    meta.title = _first_str(audio.get("title"))
    meta.artist = _first_str(audio.get("artist"))
    meta.album = _first_str(audio.get("album"))
    meta.albumartist = _first_str(audio.get("albumartist"))
    meta.genre = _first_str(audio.get("genre"))
    meta.date = _first_str(audio.get("date"))
    meta.tracknumber = _first_str(audio.get("tracknumber"))

    raw_comments = audio.get("comment") or audio.get("description")
    if isinstance(raw_comments, list):
        cleaned = [str(c).strip() for c in raw_comments if str(c).strip()]
        meta.comment = " | ".join(dict.fromkeys(cleaned)) or None
    else:
        meta.comment = _first_str(raw_comments)

    if isinstance(audio, FLAC) and audio.pictures:
        pic = audio.pictures[0]
        if pic.data:
            meta.cover_art = CoverArt(data=bytes(pic.data), mime=pic.mime or "image/jpeg")
    elif "metadata_block_picture" in audio:
        try:
            raw_b64 = audio["metadata_block_picture"][0]
            pic = Picture(base64.b64decode(raw_b64))
            if pic.data:
                meta.cover_art = CoverArt(data=bytes(pic.data), mime=pic.mime or "image/jpeg")
        except Exception:
            pass

    return meta


def _extract_mp4_tags(audio: MP4) -> TrackMetadata:
    meta = TrackMetadata()
    tags = audio.tags
    if not tags:
        return meta

    meta.title = _first_str(tags.get("\xa9nam"))
    meta.artist = _first_str(tags.get("\xa9ART"))
    meta.album = _first_str(tags.get("\xa9alb"))
    meta.albumartist = _first_str(tags.get("aART"))
    meta.genre = _first_str(tags.get("\xa9gen"))
    meta.date = _first_str(tags.get("\xa9day"))
    meta.comment = _first_str(tags.get("\xa9cmt"))

    trkn = tags.get("trkn")
    if trkn and isinstance(trkn, list) and trkn[0]:
        num, total = trkn[0]
        if num:
            meta.tracknumber = f"{num}/{total}" if total else str(num)

    covr = tags.get("covr")
    if covr:
        cover_item = covr[0]
        mime = (
            "image/png"
            if getattr(cover_item, "imageformat", None) == MP4Cover.FORMAT_PNG
            else "image/jpeg"
        )
        meta.cover_art = CoverArt(data=bytes(cover_item), mime=mime)

    return meta


def extract_metadata(path: Path, ffprobe_tags: dict[str, str] | None = None) -> TrackMetadata:
    """Lee metadatos y portada de MP3, FLAC, WAV, M4A, OGG y AAC."""
    meta = TrackMetadata()
    ext = path.suffix.lower()

    try:
        if ext == ".mp3":
            audio = MP3(path)
            meta = _extract_id3_tags(audio.tags)
        elif ext == ".flac":
            audio = FLAC(path)
            meta = _extract_vorbis_tags(audio)
        elif ext == ".ogg":
            audio = OggVorbis(path)
            meta = _extract_vorbis_tags(audio)
        elif ext == ".m4a":
            audio = MP4(path)
            meta = _extract_mp4_tags(audio)
        elif ext == ".wav":
            audio = WAVE(path)
            meta = _extract_id3_tags(audio.tags)
        else:
            generic = MutagenFile(path, easy=True)
            if generic:
                meta.title = _first_str(generic.get("title"))
                meta.artist = _first_str(generic.get("artist"))
                meta.album = _first_str(generic.get("album"))
                meta.genre = _first_str(generic.get("genre"))
                meta.date = _first_str(generic.get("date"))
                meta.comment = _first_str(generic.get("comment"))
    except Exception:
        # Si mutagen falla en un formato poco estándar, continuamos con ffprobe_tags
        pass

    # Completar campos faltantes con etiquetas de ffprobe (útil para WAV RIFF INFO o AAC)
    if ffprobe_tags:
        meta.title = meta.title or ffprobe_tags.get("title") or ffprobe_tags.get("inam")
        meta.artist = meta.artist or ffprobe_tags.get("artist") or ffprobe_tags.get("iart")
        meta.album = meta.album or ffprobe_tags.get("album") or ffprobe_tags.get("iprd")
        meta.albumartist = meta.albumartist or ffprobe_tags.get("album_artist")
        meta.genre = meta.genre or ffprobe_tags.get("genre") or ffprobe_tags.get("ignr")
        meta.date = meta.date or ffprobe_tags.get("date") or ffprobe_tags.get("icrd")
        meta.tracknumber = meta.tracknumber or ffprobe_tags.get("track")
        probe_comment = ffprobe_tags.get("comment") or ffprobe_tags.get("icmt")
        if probe_comment:
            if not meta.comment:
                meta.comment = probe_comment
            elif probe_comment not in meta.comment:
                meta.comment = f"{meta.comment} | {probe_comment}"

    return meta


def is_already_processed(
    path: Path,
    ffprobe_tags: dict[str, str] | None = None,
    suffix: str = DEFAULT_SUFFIX,
) -> tuple[bool, str]:
    """Determina si el archivo ya fue procesado (por tag de comentario o sufijo _RADIO)."""
    if suffix and path.stem.endswith(suffix):
        return True, f"El nombre ya termina en '{suffix}'."

    meta = extract_metadata(path, ffprobe_tags=ffprobe_tags)
    if meta.comment and PROCESSED_TAG_MARKER in meta.comment:
        return True, f"Ya contiene la marca '{PROCESSED_TAG_MARKER}' en el comentario."

    if ffprobe_tags:
        for key, value in ffprobe_tags.items():
            if PROCESSED_TAG_MARKER in value:
                return True, f"Ya contiene la marca '{PROCESSED_TAG_MARKER}' en '{key}'."

    return False, ""


def build_processed_comment(existing_comment: str | None, preset_name: str) -> str:
    """Conserva el comentario original y agrega la marca de procesado."""
    marker = f"{PROCESSED_TAG_MARKER} [{preset_name}]"
    if not existing_comment:
        return marker
    if PROCESSED_TAG_MARKER in existing_comment:
        return existing_comment
    return f"{existing_comment} | {marker}"


def _write_id3_tags(tags: ID3, meta: TrackMetadata, comment: str) -> None:
    if meta.title:
        tags.setall("TIT2", [TIT2(encoding=3, text=meta.title)])
    if meta.artist:
        tags.setall("TPE1", [TPE1(encoding=3, text=meta.artist)])
    if meta.album:
        tags.setall("TALB", [TALB(encoding=3, text=meta.album)])
    if meta.albumartist:
        tags.setall("TPE2", [TPE2(encoding=3, text=meta.albumartist)])
    if meta.genre:
        tags.setall("TCON", [TCON(encoding=3, text=meta.genre)])
    if meta.date:
        tags.setall("TDRC", [TDRC(encoding=3, text=meta.date)])
    if meta.tracknumber:
        tags.setall("TRCK", [TRCK(encoding=3, text=meta.tracknumber)])

    tags.setall("COMM", [COMM(encoding=3, lang="spa", desc="", text=comment)])

    if meta.cover_art:
        tags.setall(
            "APIC",
            [
                APIC(
                    encoding=3,
                    mime=meta.cover_art.mime,
                    type=3,  # Front cover
                    desc="Cover",
                    data=meta.cover_art.data,
                )
            ],
        )


def _make_flac_picture(cover: CoverArt) -> Picture:
    pic = Picture()
    pic.type = 3  # Front cover
    pic.mime = cover.mime
    pic.desc = "Cover"
    pic.data = cover.data
    return pic


def _parse_track_tuple(tracknumber: str) -> tuple[int, int] | None:
    parts = tracknumber.split("/")
    try:
        num = int(parts[0].strip())
        total = int(parts[1].strip()) if len(parts) > 1 and parts[1].strip() else 0
        return (num, total)
    except ValueError:
        return None


def write_metadata(path: Path, meta: TrackMetadata, preset_name: str) -> None:
    """Escribe metadatos, portada y marca de procesado en el archivo de salida."""
    ext = path.suffix.lower()
    final_comment = build_processed_comment(meta.comment, preset_name)

    if ext == ".mp3":
        audio = MP3(path)
        if audio.tags is None:
            audio.add_tags()
        _write_id3_tags(audio.tags, meta, final_comment)
        audio.save(v2_version=3)
        return

    if ext == ".wav":
        audio = WAVE(path)
        if audio.tags is None:
            audio.add_tags()
        _write_id3_tags(audio.tags, meta, final_comment)
        audio.save()
        return

    if ext == ".flac":
        audio = FLAC(path)
        if meta.title:
            audio["title"] = [meta.title]
        if meta.artist:
            audio["artist"] = [meta.artist]
        if meta.album:
            audio["album"] = [meta.album]
        if meta.albumartist:
            audio["albumartist"] = [meta.albumartist]
        if meta.genre:
            audio["genre"] = [meta.genre]
        if meta.date:
            audio["date"] = [meta.date]
        if meta.tracknumber:
            audio["tracknumber"] = [meta.tracknumber]
        audio["comment"] = [final_comment]
        if meta.cover_art:
            audio.clear_pictures()
            audio.add_picture(_make_flac_picture(meta.cover_art))
        audio.save()
        return

    if ext == ".ogg":
        audio = OggVorbis(path)
        if meta.title:
            audio["title"] = [meta.title]
        if meta.artist:
            audio["artist"] = [meta.artist]
        if meta.album:
            audio["album"] = [meta.album]
        if meta.albumartist:
            audio["albumartist"] = [meta.albumartist]
        if meta.genre:
            audio["genre"] = [meta.genre]
        if meta.date:
            audio["date"] = [meta.date]
        if meta.tracknumber:
            audio["tracknumber"] = [meta.tracknumber]
        audio["comment"] = [final_comment]
        if meta.cover_art:
            pic = _make_flac_picture(meta.cover_art)
            encoded = base64.b64encode(pic.write()).decode("ascii")
            audio["metadata_block_picture"] = [encoded]
        audio.save()
        return

    if ext == ".m4a":
        audio = MP4(path)
        if audio.tags is None:
            audio.add_tags()
        if meta.title:
            audio.tags["\xa9nam"] = [meta.title]
        if meta.artist:
            audio.tags["\xa9ART"] = [meta.artist]
        if meta.album:
            audio.tags["\xa9alb"] = [meta.album]
        if meta.albumartist:
            audio.tags["aART"] = [meta.albumartist]
        if meta.genre:
            audio.tags["\xa9gen"] = [meta.genre]
        if meta.date:
            audio.tags["\xa9day"] = [meta.date]
        if meta.tracknumber:
            parsed = _parse_track_tuple(meta.tracknumber)
            if parsed:
                audio.tags["trkn"] = [parsed]
        audio.tags["\xa9cmt"] = [final_comment]
        if meta.cover_art:
            fmt = (
                MP4Cover.FORMAT_PNG
                if "png" in meta.cover_art.mime.lower()
                else MP4Cover.FORMAT_JPEG
            )
            audio.tags["covr"] = [MP4Cover(meta.cover_art.data, imageformat=fmt)]
        audio.save()
        return
