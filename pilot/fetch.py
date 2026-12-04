"""Download the PRISM Repurposing 19Q4 primary-screen files this pilot needs (about 118 MB).

Usage: python pilot/fetch.py [data/raw/prism19q4]
Source: https://doi.org/10.6084/m9.figshare.9393293.v4 (Broad Institute). The data are not in this repo;
check the dataset page for its terms before reusing them. Rerun to resume an interrupted download.
"""
import hashlib, http.client, os, sys, time, urllib.request

FILES = {  # name: (figshare file id, bytes, md5)
    "primary-screen-readme.txt": (20237700, 5919, "0cb01777a60e7bacee187d85159d279e"),
    "primary-screen-cell-line-info.csv": (20237718, 46849, "580b9f0b5118d44f473ffa4efac7e0c2"),
    "primary-screen-replicate-treatment-info.csv": (20237712, 5171151, "7773b82427a0342791ea609b9b5a5d7c"),
    "primary-screen-logfold-change.csv": (20237703, 112957828, "351345427187cb841a18060c18608fc9"),
}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, tmp, size, tries=6):
    """Stream url to tmp, resuming from what is already there after a stall or a dropped connection."""
    for attempt in range(tries):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if have >= size:
            return
        headers = {"User-Agent": "retest-or-explore"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                mode = "ab" if have and r.status == 206 else "wb"   # start over if the range was ignored
                with open(tmp, mode) as f:
                    for block in iter(lambda: r.read(1 << 20), b""):
                        f.write(block)
        except (OSError, http.client.HTTPException) as e:
            print(f"  interrupted ({e.__class__.__name__}); retrying")
            time.sleep(3 * (attempt + 1))
    if not os.path.exists(tmp) or os.path.getsize(tmp) < size:
        raise SystemExit(f"could not download {url}; rerun to resume")


def main(out="data/raw/prism19q4"):
    os.makedirs(out, exist_ok=True)
    for name, (fid, size, digest) in FILES.items():
        path = os.path.join(out, name)
        if os.path.exists(path) and os.path.getsize(path) == size and md5(path) == digest:
            print(f"have {name}")
            continue
        print(f"fetching {name} ({size / 1e6:.1f} MB)")
        tmp = path + ".part"
        download(f"https://ndownloader.figshare.com/files/{fid}", tmp, size)
        if md5(tmp) != digest:
            os.remove(tmp)
            raise SystemExit(f"{name}: checksum mismatch; rerun to download it again")
        os.replace(tmp, path)


if __name__ == "__main__":
    main(*sys.argv[1:])
