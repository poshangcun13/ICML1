"""Stage only the original Visual Genome JPEGs named by official GeneCIS templates."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import RawIOBase
import json
from pathlib import Path
import re
import struct
from threading import local
from time import sleep
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import zlib

import requests


ARCHIVES = {
    "images.zip": 9731705982,
    "images2.zip": 5471658058,
}
PRIMARY = "https://cs.stanford.edu/people/rak248/VG_100K_2"
WORKERS = local()
CONTENT_RANGE = re.compile(rb"bytes (\d+)-(\d+)/(\d+)")


def session():
    if not hasattr(WORKERS, "session"):
        WORKERS.session = requests.Session()
    return WORKERS.session


def requested_parts(url, intervals, size):
    ranges = ",".join(f"{a}-{b}" for a, b in intervals)
    response = session().get(url, headers={"Range": f"bytes={ranges}", "Accept-Encoding": "identity"},
                             stream=True, timeout=(15, 90))
    with response:
        if response.status_code != 206:
            raise OSError(f"Expected partial HTTP response, received {response.status_code} from {url}")
        content = response.content
        content_type = response.headers.get("Content-Type", "").lower()
        single = response.headers.get("Content-Range", "")
    if single:
        match = CONTENT_RANGE.fullmatch(single.encode("ascii"))
        if not match:
            raise OSError(f"Invalid Content-Range: {single}")
        lo, hi, total = map(int, match.groups())
        if total != size or len(content) != hi - lo + 1:
            raise OSError(f"Short or mismatched archive range from {url}")
        if all(lo <= a <= b <= hi for a, b in intervals):
            return {span: content[span[0] - lo:span[1] - lo + 1] for span in intervals}
        raise OSError("Server omitted requested archive ranges")
    if not content_type.startswith("multipart/byteranges"):
        raise OSError(f"Unrecognized range reply: {content_type}")
    received = {}
    offset = 0
    while header_end := content.find(b"\r\n\r\n", offset) + 1:
        header_end -= 1
        match = CONTENT_RANGE.search(content[offset:header_end])
        if not match:
            raise OSError("Missing Content-Range in multipart reply")
        lo, hi, total = map(int, match.groups())
        start, stop = header_end + 4, header_end + 5 + hi - lo
        if total != size or stop > len(content):
            raise OSError("Incomplete multipart range payload")
        received[lo, hi] = content[start:stop]
        offset = stop
    if set(received) != set(intervals):
        raise OSError(f"Requested {len(intervals)} ranges, received {len(received)}")
    return received


def get_ranges(url, intervals, size):
    for attempt in range(3):
        try:
            return requested_parts(url, intervals, size)
        except (OSError, requests.RequestException) as exc:
            if attempt == 2:
                if len(intervals) == 1:
                    raise OSError(f"Archive range failed at {intervals[0]} via {url}") from exc
                half = len(intervals)//2
                return {**get_ranges(url, intervals[:half], size), **get_ranges(url, intervals[half:], size)}
            sleep(1 + attempt)


class RemoteZip(RawIOBase):
    def __init__(self, url, size):
        self.url, self.size = url, size
        self.offset = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.offset = max(0, (0, self.offset, self.size)[whence] + offset)
        return self.offset

    def tell(self):
        return self.offset

    def read(self, size=-1):
        size = self.size - self.offset if size < 0 else min(size, self.size - self.offset)
        if size <= 0:
            return b""
        part = self.offset, self.offset + size - 1
        self.offset += size
        return get_ranges(self.url, [part], self.size)[part]


def needed_ids(repo):
    ids = set()
    for task in ("focus_attribute", "change_attribute"):
        samples = json.loads((repo / "genecis" / f"{task}.json").read_text(encoding="utf-8"))
        for sample in samples:
            for image in (sample["reference"], sample["target"], *sample["gallery"]):
                ids.add(int(image["image_id"]))
    return ids


def verify_member(payload, info):
    if payload[:4] != b"PK\x03\x04":
        raise ValueError(f"Bad ZIP local header: {info.filename}")
    name, extra = struct.unpack_from("<HH", payload, 26)
    begin = 30 + name + extra
    compressed = payload[begin:begin + info.compress_size]
    if info.compress_type == ZIP_DEFLATED:
        raw = zlib.decompress(compressed, -15)
    elif info.compress_type == ZIP_STORED:
        raw = compressed
    else:
        raise ValueError(f"Unsupported compression: {info.compress_type}")
    if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC or not raw.startswith(b"\xff\xd8"):
        raise ValueError(f"JPEG archive integrity failure: {info.filename}")
    return raw


def fetch_batch(url, size, infos, out):
    spans = []
    for _, info, end in infos:
        if spans and info.header_offset == spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((info.header_offset, end))
    fetched = get_ranges(url, spans, size)
    part_idx = 0
    for photo, info, end in infos:
        while info.header_offset > spans[part_idx][1]:
            part_idx += 1
        span = spans[part_idx]
        payload = fetched[span][info.header_offset - span[0]:end - span[0] + 1]
        data = verify_member(payload, info)
        final = out / f"{photo}.jpg"
        staging = out / f"{photo}.part"
        staging.write_bytes(data)
        staging.replace(final)
    return len(infos)


def batches(infos, max_files=48, max_bytes=9_000_000):
    group, nbytes = [], 0
    for entry in infos:
        cost = entry[2] - entry[1].header_offset + 1
        if group and (len(group) >= max_files or nbytes + cost > max_bytes):
            yield group
            group, nbytes = [], 0
        group.append(entry)
        nbytes += cost
    if group:
        yield group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base-url", default=PRIMARY)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = needed_ids(args.repo)
    union, jobs = {}, []
    for name, size in ARCHIVES.items():
        url = f"{args.base_url}/{name}"
        with ZipFile(RemoteZip(url, size)) as archive:
            entries = sorted(archive.infolist(), key=lambda x: x.header_offset)
            ends = [i.header_offset - 1 for i in entries[1:]] + [archive.start_dir - 1]
        items = []
        for info, end in zip(entries, ends, strict=True):
            basename = Path(info.filename).name
            if not (basename.endswith(".jpg") and basename[:-4].isdecimal()):
                continue
            photo = int(basename[:-4])
            if photo not in wanted:
                continue
            if photo in union:
                raise ValueError(f"Image {photo} appeared in both archive directories")
            union[photo] = (name, info.file_size, f"{info.CRC:08x}")
            local_path = args.out / f"{photo}.jpg"
            if (local_path.exists() and local_path.stat().st_size == info.file_size
                    and zlib.crc32(local_path.read_bytes()) == info.CRC):
                continue
            items.append((photo, info, end))
        jobs.extend((url, size, group) for group in batches(items))
        print(f"{name}: {len(items)} JPEGs to fetch", flush=True)
    if set(union) != wanted:
        raise ValueError(f"Missing archive members: {sorted(wanted - set(union))[:20]}")
    total = len(wanted) - sum(len(group) for _, _, group in jobs)
    with ThreadPoolExecutor(args.workers) as executor:
        futures = [executor.submit(fetch_batch, url, size, items, args.out) for url, size, items in jobs]
        for j, future in enumerate(as_completed(futures), 1):
            total += future.result()
            if j % 10 == 0 or j == len(futures):
                print(f"Verified {total}/{len(wanted)} JPEGs ({j}/{len(futures)} jobs)", flush=True)
    assert total == len(wanted)
    (args.out.parent / "visual_genome_manifest.json").write_text(json.dumps(
        {"base_url": args.base_url, "archives": ARCHIVES, "images": union}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
